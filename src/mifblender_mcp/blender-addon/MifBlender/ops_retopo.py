"""Retopology: an edge loop set to follow the curve of the surface across it (Set Flow), the loops and rings of a quad
mesh and where each one stops, and how dense the mesh is where.

WHAT THIS IS FOR. A loop added to a curved quad mesh (a loop cut, a slid edge, a hand-placed retopo strip) lands on the
straight chord between its neighbours, so the form goes flat along it. Set Flow moves each vertex of the loop onto the
smooth curve through the rings on either side, so the new loop sits where the surface would be.

THE CURVE. For a loop vertex v with ring neighbours a and b across the loop (the two edges of v that are not on the
loop) and their next ring vertices a2 and b2 (continuing straight through a and b, across the quad), the new position is
the middle of the cubic Hermite curve from a to b:

    t0 = the tangent at a of the circle through a2, a, b:  unit((a - a2) |b - a| / |a - a2| + (b - a) |a - a2| / |b - a|)
    t1 = the same at b, through a, b, b2
    theta = the angle between t0 and t1,  m = 2 |b - a| tan(theta / 4) / sin(theta / 2) x tension  (|b - a| at theta 0)
    p = (a + b) / 2 + (t0 - t1) m / 8

The tangent is the three-point circle's, exact on a circle; m is the cubic's circle length (a cubic Bezier's control
arm 4/3 tan(theta / 4) R, three times over), so on rings that lie on a circle p lands on it, and on a straight, evenly
spaced ring p is the midpoint. tension multiplies m (1, the default, is the circle - a design choice; above 1 bulges
past it). mix blends from the vertex's position (0) to p (1).

THE DATA PATH. World space through the object's matrix, written back to mesh.vertices in local space with foreach_set,
in object mode; every figure in the reply is read back off the mesh after the write. A mesh with shape keys is refused
(the base mesh moves under its keys).

LOOPS AND RINGS (retopo_ring_report, read-only). An edge LOOP runs through a vertex of valence 4 whose four faces are
quads, leaving by the one edge that shares no face with the edge it came in on - Blender's Select Loop. Along an open
boundary it follows the boundary through valence-3 vertices. It stops at a pole (an interior vertex of valence other
than 4), at a vertex with a face that is not a quad (nonQuad), or where it meets the boundary from inside (boundary); a
loop that comes back to its first edge is closed. An edge RING crosses each quad to the opposite edge - Blender's Select
Ring - and stops at a boundary edge or a face that is not a quad. Lengths are world units.

DENSITY (retopo_density_map). Each vertex's density figure is the mean world length of its edges; points [x, y, z] give
that figure at the nearest vertex - what Blender's Sample Detail reads under the cursor. A target edge length makes each
vertex's ratio to it; band [low, high] (default [0.5, 2.0], a design choice) counts the vertices too dense (ratio under
low) and too coarse (over high). attribute writes the per-vertex figure (or the ratio) as a FLOAT point attribute, the
only write this op makes.
"""
from __future__ import annotations

import array
import math

import bmesh
import bpy
from mathutils import Vector

from .ops_common import (MifOpError, finite_floats, get_object, reject_unknown, require_editable, shared_data_note, take, take_bool,
                         take_float, take_int)

RETOPO_RING_REPORT_PARAMS = ("object", "name", "kind", "edges", "listLimit")
RETOPO_DENSITY_MAP_PARAMS = ("object", "name", "target", "band", "points", "bins", "attribute", "listLimit")
BINS_KEYS = ("axis", "step")
RETOPO_EDGE_FLOW_PARAMS = ("object", "name", "edges", "vertices", "tension", "mix", "iterations", "dryRun",
                           "listLimit")


def _circle_tangent(p0, p1, p2):
    """The unit tangent at p1 of the circle through p0, p1, p2 (the chords weighted by each other's length); a zero
    vector when two points coincide."""
    u, w = p1 - p0, p2 - p1
    lu, lw = u.length, w.length
    if lu < 1e-12 or lw < 1e-12:
        return u * 0.0
    t = u * (lw / lu) + w * (lu / lw)
    return t.normalized() if t.length > 1e-12 else t


def _beyond(bm_vert, edge):
    """The vertex across the quad from `edge` at bm_vert: bm_vert's one edge that shares no face with `edge` - the ring
    continuing straight through it. None at a pole, a boundary or a non-quad."""
    if len(bm_vert.link_edges) != 4 or bm_vert.is_boundary:
        return None
    faces = set(edge.link_faces)
    cand = [e for e in bm_vert.link_edges if e is not edge and not (set(e.link_faces) & faces)]
    return cand[0].other_vert(bm_vert) if len(cand) == 1 else None


def op_retopo_edge_flow(params):
    """Set an edge loop's vertices onto the smooth curve through the rings on either side (Set Flow), so a loop cut on a
    curved quad surface follows the form instead of its flat chord.

    params:
      object (str)        a mesh, in object or edit mode (edit mode is left to write)
      edges [indices] | vertices [indices]   the loop (or loops) to set: every vertex of these edges, or these vertices
      tension (float)     the tangents' length over the circle's, default 1.0 (a design choice); above 1 bulges more
      mix (0-1)           how far each vertex moves toward the curve, default 1
      iterations (1-50)   repeat, each pass from the last one's positions, default 1
      dryRun (bool)       measure the moves and write nothing
      listLimit (int)     per-vertex rows listed, default 50
    A vertex is set when it has valence 4 with exactly two edges off the set, each continuing through a valence-4,
    non-boundary vertex; any other is skipped and counted by reason (pole, boundary, not two edges across).
    Reply: verticesSet, skipped by reason, maxMove and meanMove (world units, read back off the mesh), and per vertex
    its move.
    """
    reject_unknown(params, RETOPO_EDGE_FLOW_PARAMS, "retopo_edge_flow")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    edges_raw, verts_raw = params.get("edges"), params.get("vertices")
    if (edges_raw is None) == (verts_raw is None):
        raise MifOpError("pass edges (the loop's edge indices) OR vertices (its vertex indices). %s" % tail)
    raw = edges_raw if edges_raw is not None else verts_raw
    key = "edges" if edges_raw is not None else "vertices"
    count = len(me.edges) if key == "edges" else len(me.vertices)
    if not isinstance(raw, (list, tuple)) or not raw:
        raise MifOpError("%s is a non-empty list of indices. %s" % (key, tail))
    bad = [i for i in raw if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < count]
    if bad:
        raise MifOpError("%s %s are not %s indices of '%s' (it has %d). %s" % (key, bad[:10], key[:-1], obj.name,
                                                                               count, tail))
    tension = take_float(params, "tension", default=1.0)
    if not 0.0 <= tension <= 10.0:
        raise MifOpError("tension is 0 to 10 (1 = tangents as long as the span), got %r. %s" % (tension, tail))
    mix = take_float(params, "mix", default=1.0)
    if not 0.0 < mix <= 1.0:
        raise MifOpError("mix is above 0 and at most 1, got %r. %s" % (mix, tail))
    iters = take_int(params, "iterations", default=1)
    if not 1 <= iters <= 50:
        raise MifOpError("iterations is 1-50, got %r. %s" % (iters, tail))
    dry = take_bool(params, "dryRun", default=False)
    limit = take_int(params, "listLimit", default=50)
    if not 0 <= limit <= 100000:
        raise MifOpError("listLimit is a whole number from 0 to 100000, got %r. %s" % (limit, tail))
    if not dry:
        require_editable(obj, "set the edge flow of")
        if me.shape_keys is not None:
            raise MifOpError("'%s' has shape keys, and Set Flow moves the base mesh under them. %s" % (obj.name, tail))
    if obj.mode != "OBJECT" and bpy.context.object is not None:
        bpy.ops.object.mode_set(mode="OBJECT")
    mw = obj.matrix_world
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        if key == "edges":
            sel_edges = {bm.edges[i] for i in raw}
            sel = {v for e in sel_edges for v in e.verts}
        else:
            sel = {bm.verts[i] for i in raw}
            sel_edges = {e for e in bm.edges if e.verts[0] in sel and e.verts[1] in sel}
        plan, skipped = [], {"pole": 0, "boundary": 0, "notTwoAcross": 0, "ringEnds": 0}
        skipped_ids = []
        for v in sorted(sel, key=lambda x: x.index):
            if v.is_boundary:
                skipped["boundary"] += 1
                skipped_ids.append(v.index)
                continue
            if len(v.link_edges) != 4:
                skipped["pole"] += 1
                skipped_ids.append(v.index)
                continue
            across = [e for e in v.link_edges if e not in sel_edges]
            if len(across) != 2:
                skipped["notTwoAcross"] += 1
                skipped_ids.append(v.index)
                continue
            a, b = across[0].other_vert(v), across[1].other_vert(v)
            a2, b2 = _beyond(a, across[0]), _beyond(b, across[1])
            if a2 is None or b2 is None:
                skipped["ringEnds"] += 1
                skipped_ids.append(v.index)
                continue
            plan.append((v.index, a.index, a2.index, b.index, b2.index))
        if not plan:
            raise MifOpError("no vertex of the %d given can be set: %s - each needs valence 4, two edges across the loop "
                             "and a quad ring continuing past both. %s"
                             % (len(sel), ", ".join("%s %d" % kv for kv in skipped.items() if kv[1]), tail))
        pos = {v.index: mw @ v.co for v in bm.verts}
        start = {p[0]: pos[p[0]].copy() for p in plan}
        for _ in range(iters):
            new = {}
            for vi, ai, a2i, bi, b2i in plan:
                a, a2, b, b2 = pos[ai], pos[a2i], pos[bi], pos[b2i]
                d = (b - a).length
                t0, t1 = _circle_tangent(a2, a, b), _circle_tangent(a, b, b2)
                th = t0.angle(t1, 0.0) if t0.length > 0.5 and t1.length > 0.5 else 0.0
                m = d if th < 1e-9 else 2.0 * d * math.tan(th / 4.0) / math.sin(th / 2.0)
                target = (a + b) * 0.5 + (t0 - t1) * (m * tension * 0.125)
                new[vi] = pos[vi].lerp(target, mix)
            pos.update(new)
    finally:
        bm.free()
    inv = mw.inverted_safe()
    out = {"object": obj.name, "tension": tension, "mix": mix, "iterations": iters, "dryRun": dry,
           "verticesGiven": len(sel), "verticesSet": len(plan), "skipped": skipped,
           "skippedVertices": skipped_ids[:limit]}
    if not dry:
        flat = array.array("f", [0.0]) * (3 * len(me.vertices))
        me.vertices.foreach_get("co", flat)
        for vi, *_r in plan:
            lc = inv @ pos[vi]
            flat[3 * vi:3 * vi + 3] = array.array("f", (lc.x, lc.y, lc.z))
        me.vertices.foreach_set("co", flat)
        me.update()
        back = {vi: mw @ me.vertices[vi].co for vi, *_r in plan}
    else:
        back = {vi: pos[vi] for vi, *_r in plan}
    moves = [(vi, (back[vi] - start[vi]).length) for vi, *_r in plan]
    out.update(maxMove=round(max(m for _v, m in moves), 6), meanMove=round(sum(m for _v, m in moves) / len(moves), 6),
               moves=[{"vertex": vi, "move": round(m, 6), "to": [round(x, 6) for x in back[vi]]}
                      for vi, m in moves[:limit]])
    if dry:
        out["note"] = "dryRun: nothing was written; drop it to set the loop"
    else:
        out.update(shared_data_note(obj))
    return out


# --------------------------------------------------------------------------------------------------- ring report
def _all_quads(v):
    return all(len(f.verts) == 4 for f in v.link_faces)


def _loop_next(e, v):
    """(next edge, None) continuing the loop from edge e through vertex v, or (None, the reason it stops)."""
    if e.is_boundary:
        if not v.is_boundary:
            return None, "boundary"
        nxt = [x for x in v.link_edges if x is not e and x.is_boundary]
        if len(nxt) != 1 or len(v.link_edges) != 3:
            return None, "pole"
        if not _all_quads(v):
            return None, "nonQuad"
        return nxt[0], None
    if v.is_boundary:
        return None, "boundary"
    if len(v.link_edges) != 4:
        return None, "pole"
    if not _all_quads(v):
        return None, "nonQuad"
    faces = set(e.link_faces)
    cand = [x for x in v.link_edges if x is not e and not (set(x.link_faces) & faces)]
    if len(cand) != 1:
        return None, "nonQuad"
    return cand[0], None


def _loop_step(e, v):
    nxt, why = _loop_next(e, v)
    return nxt, (nxt.other_vert(v) if nxt is not None else None), why


def _ring_step(e, f):
    """From edge e across quad f: (the opposite edge, the face beyond it, None) or (None, None, the reason it stops)."""
    if f is None:
        return None, None, "boundary"
    if len(f.verts) != 4:
        return None, None, "nonQuad"
    vs = set(e.verts)
    opp = [x for x in f.edges if not (set(x.verts) & vs)]
    if len(opp) != 1:
        return None, None, "nonQuad"
    nxt = opp[0]
    beyond = [g for g in nxt.link_faces if g is not f]
    if len(beyond) > 1:
        return None, None, "nonManifold"
    return nxt, (beyond[0] if beyond else None), None


def _walk(start, step, first_states):
    """Walk a chain of edges both ways from start. step(edge, state) -> (next edge, next state, stop reason).
    Returns (edges in order, closed, [the stop reason at each open end])."""
    chain, ends, closed = [start], [], False
    seen = {start}
    for d, state in enumerate(first_states):
        e, st = start, state
        part = []
        while True:
            nxt, st2, why = step(e, st)
            if nxt is None:
                ends.append(why)
                break
            if nxt is start:
                closed = True
                break
            if nxt in seen:
                ends.append("revisits")
                break
            seen.add(nxt)
            part.append(nxt)
            e, st = nxt, st2
        if closed:
            chain += part
            break
        chain = (list(reversed(part)) + chain) if d == 0 else (chain + part)
    return chain, closed, ends


def _summary(chains, mw, limit, focus):
    ends = {}
    for _e, _closed, why in chains:
        for w in why:
            ends[w] = ends.get(w, 0) + 1
    closed = sum(1 for c in chains if c[1])
    rows = []
    for edges, is_closed, why in chains:
        ids = {e.index for e in edges}
        if focus is not None and not (focus & ids):
            continue
        length = sum(((mw @ e.verts[0].co) - (mw @ e.verts[1].co)).length for e in edges)
        row = {"edges": len(edges), "closed": is_closed, "length": round(length, 6),
               "edgeIndices": [e.index for e in edges][:200]}
        if not is_closed:
            row["ends"] = why
        if focus is not None:
            row["given"] = sorted(focus & ids)
        rows.append(row)
    rows.sort(key=lambda r: (-r["edges"], r["edgeIndices"][:1]))
    return {"count": len(chains), "closed": closed, "open": len(chains) - closed, "ends": ends,
            "rows": rows[:limit]}


def op_retopo_ring_report(params):
    """Every edge loop and edge ring of a quad mesh, whether each one closes, and where and why each open one stops -
    at a pole, a boundary, a triangle or an n-gon. Read-only.

    params:
      object (str)      a mesh in object mode
      kind              LOOPS, RINGS or BOTH (default)
      edges [indices]   list only the loops / rings through these edges (the counts stay whole-mesh)
      listLimit (int)   rows listed per kind, default 50, longest first
    Reply per kind: count, closed, open, ends by reason (pole, boundary, nonQuad, nonManifold, revisits), and rows
    {edges, closed, length (world), ends, edgeIndices}; quads and nonQuads counted over the mesh; rings add
    edgesInNoQuad (edges no ring crosses).
    """
    reject_unknown(params, RETOPO_RING_REPORT_PARAMS, "retopo_ring_report")
    tail = "NOTHING was measured."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    kind = str(take(params, "kind", default="BOTH", kind=str)).strip().upper()
    if kind not in ("LOOPS", "RINGS", "BOTH"):
        raise MifOpError("kind is LOOPS, RINGS or BOTH, got %r. %s" % (kind, tail))
    limit = take_int(params, "listLimit", default=50)
    if not 0 <= limit <= 100000:
        raise MifOpError("listLimit is a whole number from 0 to 100000, got %r. %s" % (limit, tail))
    focus = None
    raw = params.get("edges")
    if raw is not None:
        if not isinstance(raw, (list, tuple)) or not raw:
            raise MifOpError("edges is a non-empty list of edge indices. %s" % tail)
        bad = [i for i in raw if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(me.edges)]
        if bad:
            raise MifOpError("edges %s are not edge indices of '%s' (it has %d). %s" % (bad[:10], obj.name,
                                                                                         len(me.edges), tail))
        focus = set(raw)
    if not len(me.polygons):
        raise MifOpError("'%s' has no faces, so no loop or ring. %s" % (obj.name, tail))
    mw = obj.matrix_world
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.edges.ensure_lookup_table()
        quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        out = {"object": obj.name, "kind": kind, "faces": len(bm.faces), "quads": quads,
               "nonQuads": len(bm.faces) - quads}
        if kind in ("LOOPS", "BOTH"):
            done, chains = set(), []
            for e in bm.edges:
                if e in done or not e.link_faces:
                    continue
                chain = _walk(e, _loop_step, (e.verts[0], e.verts[1]))
                done.update(chain[0])
                chains.append(chain)
            out["loops"] = _summary(chains, mw, limit, focus)
        if kind in ("RINGS", "BOTH"):
            done, chains, lone = set(), [], 0
            for e in bm.edges:
                if e in done:
                    continue
                lf = list(e.link_faces)
                if len(lf) > 2 or not any(len(f.verts) == 4 for f in lf):
                    lone += 1
                    done.add(e)
                    continue
                chain = _walk(e, _ring_step, (lf[0], lf[1] if len(lf) > 1 else None))
                done.update(chain[0])
                chains.append(chain)
            out["rings"] = _summary(chains, mw, limit, focus)
            out["rings"]["edgesInNoQuad"] = lone
    finally:
        bm.free()
    return out


# --------------------------------------------------------------------------------------------------- density map
def _stats(vals):
    if not vals:
        return {"count": 0}
    s = sorted(vals)
    n = len(s)

    def pct(q):
        return round(s[min(n - 1, int(round(q * (n - 1))))], 6)
    return {"count": n, "min": round(s[0], 6), "max": round(s[-1], 6), "mean": round(sum(s) / n, 6),
            "median": pct(0.5), "p5": pct(0.05), "p95": pct(0.95)}


def op_retopo_density_map(params):
    """How dense a mesh is where: each vertex's mean world edge length, its spread, the figure at given points (Sample
    Detail), by band along an axis, against a target edge length - optionally written as a point attribute.

    params:
      object (str)          a mesh in object mode
      target (float)        the edge length wanted, world units: adds each vertex's ratio and the tooDense / tooCoarse
                            counts
      band [low, high]      the ratio band counted as on target, default [0.5, 2.0] (a design choice)
      points [[x, y, z]]    world points: the nearest vertex's mean edge length there (Sample Detail), up to 100
      bins {axis X|Y|Z, step}   world bands along the axis from the lowest vertex, each with its stats
      attribute (str)       write the per-vertex figure (the ratio when target is given) as a FLOAT point attribute
      listLimit (int)       rows of the densest and coarsest vertices listed, default 10
    Reply: vertices, edgeLength stats (edges), vertexDensity stats (per-vertex means), surfaceArea,
    facesPerSquareUnit, samples, bins, target block, densest and coarsest vertices; the attribute block read back.
    """
    reject_unknown(params, RETOPO_DENSITY_MAP_PARAMS, "retopo_density_map")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    target = take_float(params, "target", default=None)
    if target is not None and not target > 0.0:
        raise MifOpError("target is an edge length above 0 (world units), got %r. %s" % (target, tail))
    band = params.get("band")
    if band is not None:
        if target is None:
            raise MifOpError("band is a ratio to target, and no target was given. %s" % tail)
        if not isinstance(band, (list, tuple)) or len(band) != 2:
            raise MifOpError("band is [low, high] ratios to target, got %r. %s" % (band, tail))
        band = finite_floats(list(band), "band")
        if not 0.0 < band[0] < 1.0 < band[1]:
            raise MifOpError("band is [low, high] with 0 < low < 1 < high, got %r. %s" % (band, tail))
    else:
        band = [0.5, 2.0]
    pts = params.get("points")
    if pts is not None:
        if not isinstance(pts, (list, tuple)) or not pts or len(pts) > 100:
            raise MifOpError("points is a list of 1-100 [x, y, z] world points. %s" % tail)
        bad = [p for p in pts if not isinstance(p, (list, tuple)) or len(p) != 3]
        if bad:
            raise MifOpError("each point is [x, y, z], got %r. %s" % (bad[0], tail))
        pts = [Vector(finite_floats(list(p), "points")) for p in pts]
    bins = params.get("bins")
    if bins is not None:
        if not isinstance(bins, dict):
            raise MifOpError("bins is {axis: X|Y|Z, step: world length}, got %r. %s" % (bins, tail))
        extra = sorted(k for k in bins if k not in BINS_KEYS)
        if extra:
            raise MifOpError("bins takes axis and step, not %s. %s" % (", ".join(extra), tail))
        ax = str(bins.get("axis", "Z")).strip().upper()
        if ax not in ("X", "Y", "Z"):
            raise MifOpError("bins.axis is X, Y or Z, got %r. %s" % (bins.get("axis"), tail))
        step = take_float(bins, "step", required=True)
        if not step > 0.0:
            raise MifOpError("bins.step is a world length above 0, got %r. %s" % (step, tail))
        bins = ("XYZ".index(ax), ax, step)
    attr_name = take(params, "attribute", default=None, kind=str)
    limit = take_int(params, "listLimit", default=10)
    if not 0 <= limit <= 10000:
        raise MifOpError("listLimit is 0-10000, got %r. %s" % (limit, tail))
    if not len(me.edges):
        raise MifOpError("'%s' has no edges to measure. %s" % (obj.name, tail))
    if attr_name is not None:
        require_editable(obj, "write a density attribute on")
        if not attr_name.strip() or attr_name.startswith(".") or len(attr_name) > 63:
            raise MifOpError("attribute is a name of 1-63 characters not starting with '.', got %r. %s"
                             % (attr_name, tail))
        old = me.attributes.get(attr_name)
        if old is not None and (old.domain != "POINT" or old.data_type != "FLOAT"):
            raise MifOpError("'%s' already has an attribute %r on %s as %s - give another name. %s"
                             % (obj.name, attr_name, old.domain, old.data_type, tail))
    mw = obj.matrix_world
    world = [mw @ v.co for v in me.vertices]
    nv = len(world)
    sums, cnt, lengths = [0.0] * nv, [0] * nv, []
    for e in me.edges:
        a, b = e.vertices
        d = (world[a] - world[b]).length
        lengths.append(d)
        sums[a] += d
        sums[b] += d
        cnt[a] += 1
        cnt[b] += 1
    dens = [sums[i] / cnt[i] if cnt[i] else None for i in range(nv)]
    have = [i for i in range(nv) if dens[i] is not None]
    area = 0.0
    for p in me.polygons:
        vs = [world[i] for i in p.vertices]
        for k in range(1, len(vs) - 1):
            area += (vs[k] - vs[0]).cross(vs[k + 1] - vs[0]).length * 0.5
    out = {"object": obj.name, "vertices": nv, "verticesMeasured": len(have), "edgeLength": _stats(lengths),
           "vertexDensity": _stats([dens[i] for i in have]), "surfaceArea": round(area, 6),
           "facesPerSquareUnit": round(len(me.polygons) / area, 6) if area > 0 else None}
    order = sorted(have, key=lambda i: dens[i])
    out["densest"] = [{"vertex": i, "meanEdge": round(dens[i], 6), "at": [round(x, 6) for x in world[i]]}
                      for i in order[:limit]]
    out["coarsest"] = [{"vertex": i, "meanEdge": round(dens[i], 6), "at": [round(x, 6) for x in world[i]]}
                       for i in list(reversed(order))[:limit]]
    if pts is not None:
        from mathutils.kdtree import KDTree               # noqa: PLC0415 - the offline stub has no submodule
        kd = KDTree(len(have))
        for i in have:
            kd.insert(world[i], i)
        kd.balance()
        out["samples"] = []
        for p in pts:
            _co, i, d = kd.find(p)
            out["samples"].append({"point": [round(x, 6) for x in p], "vertex": i, "distance": round(d, 6),
                                   "meanEdge": round(dens[i], 6)})
    if bins is not None:
        k, ax, step = bins
        lo = min(world[i][k] for i in have)
        groups = {}
        for i in have:
            groups.setdefault(int((world[i][k] - lo) // step), []).append(dens[i])
        out["bins"] = {"axis": ax, "step": step, "from": round(lo, 6),
                       "rows": [dict(_stats(groups[b]), band=[round(lo + b * step, 6), round(lo + (b + 1) * step, 6)])
                                for b in sorted(groups)]}
    figure = dens
    if target is not None:
        ratio = [d / target if d is not None else None for d in dens]
        dense = [i for i in have if ratio[i] < band[0]]
        coarse = [i for i in have if ratio[i] > band[1]]
        out["target"] = {"edgeLength": target, "band": band, "ratio": _stats([ratio[i] for i in have]),
                         "tooDense": len(dense), "tooCoarse": len(coarse),
                         "onTarget": len(have) - len(dense) - len(coarse),
                         "tooDenseVertices": dense[:limit], "tooCoarseVertices": coarse[:limit]}
        figure = ratio
    if attr_name is not None:
        attr = me.attributes.get(attr_name) or me.attributes.new(attr_name, "FLOAT", "POINT")
        attr.data.foreach_set("value", [f if f is not None else 0.0 for f in figure])
        me.update()
        back = [0.0] * nv
        me.attributes[attr_name].data.foreach_get("value", back)
        wrong = [i for i in have if abs(back[i] - figure[i]) > 1e-5 * max(1.0, abs(figure[i]))]
        out["attribute"] = {"name": attr_name, "holds": "ratio to target" if target is not None else "mean edge length",
                            "min": round(min(back), 6), "max": round(max(back), 6), "readBack": not wrong}
        out.update(shared_data_note(obj))
    return out


OPS = {
    "retopo_edge_flow": op_retopo_edge_flow,
    "retopo_ring_report": op_retopo_ring_report,
    "retopo_density_map": op_retopo_density_map,
}
