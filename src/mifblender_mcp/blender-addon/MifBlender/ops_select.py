"""Mesh selection - index finders that grow, walk, compare and mirror a set of elements, and three edits on a set
(2026-11-29).

WHAT THIS IS FOR. select_faces and select_edges find elements by a description; the jobs after that start from a set
already in hand: everything joined to these faces, the faces like this one, one ring more, the outline of a region, the
path between two vertices, the other side's copy, the vertices a group weighs. Each finder here takes a set of indices
and answers another set of indices - READ-ONLY, nothing written and no selection state touched - to hand to the ops
that act on indices (assign_material_to_faces, delete_mesh_elements, transform_selection, mark_seams, separate_mesh).
Three ops write: hide_mesh_elements (the edit-mode hide flags), duplicate_mesh_elements (a copy in the same mesh) and
sort_mesh_elements (the order of the mesh's elements).

DOMAINS. domain is VERT, EDGE or FACE, and `indices` are indices of that domain on the object's BASE mesh (the mesh as
authored, not the modifier result), which is what the ops that write take. Every reply's index list is capped by
`limit` (default 1024, 0 for all) and its count never is: indicesOmitted counts the rest.

UNITS AND SPACE. Lengths, areas, normals and directions are WORLD space in Blender units (the object's transform
applied), as select_faces measures them; select_mirror works in the object's LOCAL space, because a mesh is symmetric
about its own axes, wherever the object stands.

DATA PATH. Every op reads obj.data through a BMesh made for the call and freed after it; the three writers write that
BMesh back to obj.data with to_mesh and read the result off the mesh (vertices / edges / polygons), not off the BMesh.
"""
import heapq
import math
import random

import bmesh
import bpy
from mathutils import Vector

from .ops_common import (MifOpError, edit_mode_stale, finite_floats, finite_int, get_object, reject_unknown, require_editable,
                         shared_data_note, take, take_bool, take_float, take_int)

_DOMAINS = ("VERT", "EDGE", "FACE")
_LIMIT_DEFAULT = 1024
_READ_TAIL = "NOTHING was measured."
_WRITE_TAIL = "NOTHING was changed."


# ----------------------------------------------------------------------------------------------------- shared helpers

def _read_object(params, op):
    """The mesh object a finder reads. Edit mode is not refused: the reply carries edit_mode_stale's note instead,
    as select_faces does."""
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "MESH":
        raise MifOpError("'%s' is a %s; %s reads a mesh. %s" % (obj.name, obj.type, op, _READ_TAIL))
    return obj


def _write_object(params, what):
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, what)
    return obj


def _domain(params, tail, allowed=_DOMAINS, default="VERT"):
    raw = take(params, "domain", default=default, kind=str)
    word = raw.strip().upper()
    if word in ("VERTEX", "VERTICES", "VERTS"):
        word = "VERT"
    if word not in allowed:
        raise MifOpError("domain is one of %s here, not %r. %s" % (", ".join(allowed), raw, tail))
    return word


def _limit(params, tail):
    limit = take_int(params, "limit", default=_LIMIT_DEFAULT)
    if limit < 0:
        raise MifOpError("limit caps how many indices come back, 0 for all of them; it cannot be negative (%d). The "
                         "count is always exact. %s" % (limit, tail))
    return limit


def _new_bm(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()
    return bm


def _seq(bm, domain):
    return {"VERT": bm.verts, "EDGE": bm.edges, "FACE": bm.faces}[domain]


_WORDS = {"VERT": "vertices", "EDGE": "edges", "FACE": "faces"}


def _indices(params, key, count, domain, obj, tail, required=True):
    """A list of `domain` indices on `obj`, checked against its `count`; sorted, repeats dropped."""
    raw = params.get(key)
    if raw is None:
        if required:
            raise MifOpError("%s is required: a list of %s indices of '%s'. %s" % (key, domain.lower(), obj.name, tail))
        return None
    if not isinstance(raw, (list, tuple)) or not raw:
        raise MifOpError("%s is a list of 1 or more %s indices, not %r. %s" % (key, domain.lower(), raw, tail))
    out = set()
    for i, v in enumerate(raw):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not v.is_integer()):
            raise MifOpError("%s[%d] is %r, not a whole-number index. %s" % (key, i, v, tail))
        v = finite_int(v, "%s[%d]" % (key, i))
        if not 0 <= v < count:
            raise MifOpError("%s[%d] is %d, out of range: '%s' has %d %s, so the highest index is %d. %s"
                             % (key, i, v, obj.name, count, _WORDS[domain], count - 1, tail))
        out.add(v)
    return sorted(out)


def _index(params, key, count, domain, obj, tail):
    v = params.get(key)
    if isinstance(v, bool) or not isinstance(v, int):
        raise MifOpError("%s is one %s index of '%s', not %r. %s" % (key, domain.lower(), obj.name, v, tail))
    if not 0 <= v < count:
        raise MifOpError("%s is %d, out of range: '%s' has %d %s. %s" % (key, v, obj.name, count, _WORDS[domain], tail))
    return v


def _answer(obj, domain, items, limit, **extra):
    """The common reply: the exact count, the capped list and what the cap left out."""
    items = list(items)
    shown = items[:limit] if limit else items
    out = {"object": obj.name, "domain": domain, "count": len(items), "indices": shown,
           "indicesReturned": len(shown), "indicesOmitted": len(items) - len(shown)}
    out.update(extra)
    out.update(edit_mode_stale(obj))
    return out


def _world_normal(obj, n):
    """A local normal through the inverse transpose, unit length (a zero vector stays zero)."""
    w = obj.matrix_world.to_3x3().inverted_safe().transposed() @ n
    return w.normalized() if w.length > 1e-30 else w


def _face_area_world(f, mw):
    pts = [mw @ v.co for v in f.verts]
    acc = Vector((0.0, 0.0, 0.0))
    for i, p in enumerate(pts):
        acc += p.cross(pts[(i + 1) % len(pts)])
    return acc.length * 0.5


def _angle_deg(a, b):
    if a.length < 1e-30 or b.length < 1e-30:
        return None
    c = max(-1.0, min(1.0, a.normalized().dot(b.normalized())))
    return math.degrees(math.acos(c))


# ----------------------------------------------------------------------------------------------------- select_random

SELECT_RANDOM_PARAMS = ("object", "name", "domain", "ratio", "seed", "within", "limit")


def op_select_random(params):
    """A random share of a mesh's vertices, edges or faces - exactly round(ratio x pool) of them, by seed.

    params:
      object (str)        required, a mesh
      domain (str)        VERT (default), EDGE or FACE
      ratio (float)       the share drawn, 0 to 1, default 0.5
      seed (int)          the draw, default 0: the same seed and pool give the same indices
      within (list[int])  draw from these indices only (default every element)
      limit (int)         indices listed, default 1024, 0 for all
    Drawn with Python's random.Random(seed).sample over the pool in index order, so the count is exact, not a
    per-element coin; read-only.
    """
    reject_unknown(params, SELECT_RANDOM_PARAMS, "select_random")
    tail = _READ_TAIL
    obj = _read_object(params, "select_random")
    domain = _domain(params, tail)
    ratio = take_float(params, "ratio", default=0.5)
    if not 0.0 <= ratio <= 1.0:
        raise MifOpError("ratio is the share drawn, 0 to 1, not %r. %s" % (ratio, tail))
    seed = take_int(params, "seed", default=0)
    limit = _limit(params, tail)
    bm = _new_bm(obj)
    try:
        count = len(_seq(bm, domain))
        pool = _indices(params, "within", count, domain, obj, tail, required=False)
    finally:
        bm.free()
    if pool is None:
        pool = list(range(count))
    k = int(math.floor(ratio * len(pool) + 0.5))
    picked = sorted(random.Random(seed).sample(pool, k))
    return _answer(obj, domain, picked, limit, poolCount=len(pool), ratio=ratio, seed=seed,
                   rule="exactly round(ratio x pool) elements, drawn by random.Random(seed).sample over the pool in "
                        "index order")


# ----------------------------------------------------------------------------------------------------- select_linked

SELECT_LINKED_PARAMS = ("object", "name", "domain", "indices", "delimit", "limit")
_DELIMITS = ("SEAM", "SHARP", "MATERIAL", "UV")


def _uv_split(e, f, g, uv):
    """True when faces f and g, across edge e, put a different UV on either end of it."""
    def at(face):
        got = {}
        for loop in face.loops:
            if loop.vert in e.verts:
                got[loop.vert.index] = loop[uv].uv.copy()
        return got
    a, b = at(f), at(g)
    return any((a[k] - b[k]).length > 1e-6 for k in a if k in b)


def op_select_linked(params):
    """Everything joined to a set of elements: the island each seed is on, optionally stopped at seams, sharp edges,
    material changes or UV splits.

    params:
      object (str)          required, a mesh
      domain (str)          VERT (default), EDGE or FACE - the domain of indices and of the answer
      indices (list[int])   the seeds, required
      delimit (list[str])   FACE only: SEAM, SHARP, MATERIAL, UV - edges the walk does not cross (UV: the two faces
                            put different UVs on either end of the edge, on the active UV map)
      limit (int)           indices listed, default 1024, 0 for all
    VERT and EDGE walk vertices through edges; FACE walks faces through shared edges. Read-only.
    """
    reject_unknown(params, SELECT_LINKED_PARAMS, "select_linked")
    tail = _READ_TAIL
    obj = _read_object(params, "select_linked")
    domain = _domain(params, tail)
    raw_delimit = params.get("delimit")
    delimit = []
    if raw_delimit is not None:
        if not isinstance(raw_delimit, (list, tuple)) or any(not isinstance(d, str) for d in raw_delimit):
            raise MifOpError("delimit is a list of %s, not %r. %s" % (", ".join(_DELIMITS), raw_delimit, tail))
        delimit = sorted({d.upper() for d in raw_delimit})
        bad = [d for d in delimit if d not in _DELIMITS]
        if bad:
            raise MifOpError("delimit takes %s, not %s. %s" % (", ".join(_DELIMITS), ", ".join(bad), tail))
        if delimit and domain != "FACE":
            raise MifOpError("delimit stops a walk across FACES at an edge; domain %s walks vertices through edges, "
                             "where it has nothing to stop. Pass domain FACE. %s" % (domain, tail))
    limit = _limit(params, tail)
    bm = _new_bm(obj)
    try:
        seq = _seq(bm, domain)
        seeds = _indices(params, "indices", len(seq), domain, obj, tail)
        uv = bm.loops.layers.uv.active if "UV" in delimit else None
        if "UV" in delimit and uv is None:
            raise MifOpError("delimit UV reads the active UV map, and '%s' has none. %s" % (obj.name, tail))
        islands = []
        seen = set()
        if domain == "FACE":
            def crosses(e, f, g):
                return (("SEAM" in delimit and e.seam) or ("SHARP" in delimit and not e.smooth)
                        or ("MATERIAL" in delimit and f.material_index != g.material_index)
                        or (uv is not None and _uv_split(e, f, g, uv)))
            for s in seeds:
                if s in seen:
                    continue
                group, stack = [], [s]
                seen.add(s)
                while stack:
                    f = bm.faces[stack.pop()]
                    group.append(f.index)
                    for e in f.edges:
                        for g in e.link_faces:
                            if g.index not in seen and not crosses(e, f, g):
                                seen.add(g.index)
                                stack.append(g.index)
                islands.append(sorted(group))
            found = sorted(seen)
        else:
            start = seeds if domain == "VERT" else sorted({v.index for i in seeds for v in bm.edges[i].verts})
            vseen = set()
            vgroups = []
            for s in start:
                if s in vseen:
                    continue
                group, stack = [], [s]
                vseen.add(s)
                while stack:
                    v = bm.verts[stack.pop()]
                    group.append(v.index)
                    for e in v.link_edges:
                        o = e.other_vert(v)
                        if o.index not in vseen:
                            vseen.add(o.index)
                            stack.append(o.index)
                vgroups.append(set(group))
            if domain == "VERT":
                islands = [sorted(g) for g in vgroups]
                found = sorted(vseen)
            else:
                islands = [sorted(e.index for v in g for e in bm.verts[v].link_edges) for g in vgroups]
                islands = [sorted(set(g)) for g in islands]
                found = sorted({i for g in islands for i in g})
        total = len(seq)
    finally:
        bm.free()
    rows = [{"count": len(g), "seeds": [s for s in seeds if s in set(g)][:20]} for g in islands]
    return _answer(obj, domain, found, limit, seedCount=len(seeds), islandCount=len(islands), islands=rows[:50],
                   totalInDomain=total, delimit=delimit,
                   walk="faces through shared edges" if domain == "FACE" else "vertices through edges")


# ----------------------------------------------------------------------------------------------------- select_similar

SELECT_SIMILAR_PARAMS = ("object", "name", "domain", "indices", "compare", "threshold", "comparison", "distance",
                         "limit")
_COMPARE = {
    "FACE": ("AREA", "PERIMETER", "SIDES", "MATERIAL", "NORMAL", "COPLANAR", "SMOOTH"),
    "EDGE": ("LENGTH", "DIRECTION", "FACES", "FACE_ANGLE", "SEAM", "SHARP"),
    "VERT": ("NORMAL", "EDGES", "FACES", "VERTEX_GROUPS"),
}
_ANGULAR = ("NORMAL", "COPLANAR", "DIRECTION", "FACE_ANGLE")
_SCALAR = ("AREA", "PERIMETER", "LENGTH")
_EXACT = ("SIDES", "MATERIAL", "SMOOTH", "FACES", "EDGES", "SEAM", "SHARP", "VERTEX_GROUPS")
_ANGLE_DEFAULT = 1.0        # degrees: a design choice, past float32 noise on a normal, under any modelled bevel
_RELATIVE_DEFAULT = 0.001   # of the reference's own value: a design choice, past float32 noise, under a modelled step
_PLANE_DEFAULT = 1e-4       # world units off the reference plane for COPLANAR: select_edges' extreme tolerance


def _measure(kind, domain, el, obj, mw, deform):
    """The compared value of one element, world space."""
    if domain == "FACE":
        if kind == "AREA":
            return _face_area_world(el, mw)
        if kind == "PERIMETER":
            return sum((mw @ e.verts[0].co - mw @ e.verts[1].co).length for e in el.edges)
        if kind == "SIDES":
            return len(el.verts)
        if kind == "MATERIAL":
            return el.material_index
        if kind == "SMOOTH":
            return bool(el.smooth)
        n = _world_normal(obj, el.normal)
        if kind == "NORMAL":
            return n
        return (n, (mw @ el.calc_center_median()).dot(n))       # COPLANAR: normal and plane offset
    if domain == "EDGE":
        if kind == "LENGTH":
            return (mw @ el.verts[0].co - mw @ el.verts[1].co).length
        if kind == "DIRECTION":
            return mw @ el.verts[1].co - mw @ el.verts[0].co
        if kind == "FACES":
            return len(el.link_faces)
        if kind == "FACE_ANGLE":
            a = el.calc_face_angle(None)
            return None if a is None else math.degrees(a)
        if kind == "SEAM":
            return bool(el.seam)
        return not el.smooth                                     # SHARP
    if kind == "NORMAL":
        return _world_normal(obj, el.normal)
    if kind == "EDGES":
        return len(el.link_edges)
    if kind == "FACES":
        return len(el.link_faces)
    return tuple(sorted(el[deform].keys())) if deform is not None else ()     # VERTEX_GROUPS


def op_select_similar(params):
    """The elements like the given ones by one measure: faces by area, perimeter, sides, material, normal, plane or
    smooth flag; edges by length, direction, face count, face angle, seam or sharp; vertices by normal, edge or face
    count or the vertex groups they are in.

    params:
      object (str)          required, a mesh
      domain (str)          VERT (default), EDGE or FACE
      indices (list[int])   the references, required; an element is similar when it is similar to any of them (so
                            the references are in the answer)
      compare (str)         the measure: FACE AREA | PERIMETER | SIDES | MATERIAL | NORMAL | COPLANAR | SMOOTH;
                            EDGE LENGTH | DIRECTION | FACES | FACE_ANGLE | SEAM | SHARP; VERT NORMAL | EDGES | FACES |
                            VERTEX_GROUPS. Required
      threshold (float)     how far from a reference still matches, in the measure's unit: degrees for NORMAL,
                            COPLANAR, DIRECTION and FACE_ANGLE (default 1), world units or square units for AREA,
                            PERIMETER and LENGTH (default 0.1% of each reference's value); counts and flags match exactly
      comparison (str)      EQUAL (default), GREATER or LESS (the value at least / at most the reference, less / plus
                            the threshold) - for AREA, PERIMETER, LENGTH, SIDES, FACES, EDGES and FACE_ANGLE
      distance (float)      COPLANAR: how far a face's centre may lie off the reference's plane, world units, default
                            1e-4
      limit (int)           indices listed, default 1024, 0 for all
    DIRECTION is undirected (an edge and its reverse are 0 degrees apart). Read-only.
    """
    reject_unknown(params, SELECT_SIMILAR_PARAMS, "select_similar")
    tail = _READ_TAIL
    obj = _read_object(params, "select_similar")
    domain = _domain(params, tail)
    kind = take(params, "compare", kind=str)
    if kind is None:
        raise MifOpError("compare is required: for %s one of %s. %s" % (domain, ", ".join(_COMPARE[domain]), tail))
    kind = kind.strip().upper()
    if kind not in _COMPARE[domain]:
        raise MifOpError("compare for domain %s is one of %s, not %r. %s" % (domain, ", ".join(_COMPARE[domain]),
                                                                          kind, tail))
    comparison = take(params, "comparison", default="EQUAL", kind=str).strip().upper()
    if comparison not in ("EQUAL", "GREATER", "LESS"):
        raise MifOpError("comparison is EQUAL, GREATER or LESS, not %r. %s" % (comparison, tail))
    ordered = kind in _SCALAR or kind in ("SIDES", "FACES", "EDGES", "FACE_ANGLE")
    if comparison != "EQUAL" and not ordered:
        raise MifOpError("comparison %s orders values, and %s has no order (a direction or a flag matches or does "
                         "not). Leave comparison out. %s" % (comparison, kind, tail))
    threshold = take_float(params, "threshold")
    if threshold is not None:
        if kind in _EXACT:
            raise MifOpError("%s is a count or a flag and matches exactly; threshold has nothing to loosen. Leave it "
                             "out. %s" % (kind, tail))
        if threshold < 0.0 or (kind in _ANGULAR and threshold > 180.0):
            raise MifOpError("threshold is %s, not %r. %s" % ("0 to 180 degrees" if kind in _ANGULAR
                                                              else "0 or more", threshold, tail))
    distance = take_float(params, "distance")
    if distance is not None and kind != "COPLANAR":
        raise MifOpError("distance is COPLANAR's off-plane tolerance; compare %s does not read it. %s" % (kind, tail))
    if distance is None:
        distance = _PLANE_DEFAULT
    elif distance < 0.0:
        raise MifOpError("distance is 0 or more world units, not %r. %s" % (distance, tail))
    limit = _limit(params, tail)
    bm = _new_bm(obj)
    try:
        seq = _seq(bm, domain)
        refs = _indices(params, "indices", len(seq), domain, obj, tail)
        mw = obj.matrix_world
        deform = bm.verts.layers.deform.active if kind == "VERTEX_GROUPS" else None
        values = [_measure(kind, domain, el, obj, mw, deform) for el in seq]
        ref_rows = []
        tests = []
        for r in refs:
            rv = values[r]
            if kind in _ANGULAR:
                t = _ANGLE_DEFAULT if threshold is None else threshold
            elif kind in _SCALAR:
                t = abs(rv) * _RELATIVE_DEFAULT if threshold is None else threshold
            else:
                t = 0.0
            tests.append((rv, t))
            show = rv
            if isinstance(rv, Vector):
                show = [round(x, 6) for x in rv.normalized()] if rv.length > 1e-30 else [0.0, 0.0, 0.0]
            elif isinstance(rv, tuple) and kind == "COPLANAR":
                show = {"normal": [round(x, 6) for x in rv[0]], "planeOffset": round(rv[1], 6)}
            elif isinstance(rv, tuple):
                show = [obj.vertex_groups[g].name if g < len(obj.vertex_groups) else g for g in rv]
            elif isinstance(rv, float):
                show = round(rv, 9)
            ref_rows.append({"index": r, "value": show, "threshold": round(t, 9)})

        def similar(v, rv, t):
            if v is None or rv is None:
                return False
            if kind == "NORMAL":
                a = _angle_deg(v, rv)
                return a is not None and a <= t
            if kind == "DIRECTION":
                a = _angle_deg(v, rv)
                return a is not None and min(a, 180.0 - a) <= t
            if kind == "COPLANAR":
                a = _angle_deg(v[0], rv[0])
                return a is not None and a <= t and abs(v[1] - rv[1]) <= distance
            if comparison == "GREATER":
                return v >= rv - t
            if comparison == "LESS":
                return v <= rv + t
            if isinstance(v, (bool, tuple)) or kind in _EXACT:
                return v == rv
            return abs(v - rv) <= t

        found = [i for i, v in enumerate(values) if any(similar(v, rv, t) for rv, t in tests)]
        total = len(seq)
    finally:
        bm.free()
    unit = ("degrees" if kind in _ANGULAR else "world units" if kind in ("PERIMETER", "LENGTH")
            else "square world units" if kind == "AREA" else "exact")
    return _answer(obj, domain, found, limit, compare=kind, comparison=comparison, thresholdUnit=unit,
                   references=ref_rows[:50], totalInDomain=total,
                   distance=distance if kind == "COPLANAR" else None, space="WORLD")


# ----------------------------------------------------------------------------------------------------- grow / shrink

SELECT_GROW_SHRINK_PARAMS = ("object", "name", "domain", "indices", "steps", "faceStep", "limit")


def _neighbours(bm, domain, face_step):
    """{index: set(neighbour indices)} in `domain`."""
    if domain == "VERT":
        return {v.index: {e.other_vert(v).index for e in v.link_edges} for v in bm.verts}
    if domain == "EDGE":
        return {e.index: {o.index for v in e.verts for o in v.link_edges if o is not e} for e in bm.edges}
    if face_step:
        return {f.index: {g.index for v in f.verts for g in v.link_faces if g is not f} for f in bm.faces}
    return {f.index: {g.index for e in f.edges for g in e.link_faces if g is not f} for f in bm.faces}


def op_select_grow_shrink(params):
    """A set of elements grown or shrunk by rings: steps 2 adds two rings of neighbours, -1 takes off the ring on the
    set's edge.

    params:
      object (str)          required, a mesh
      domain (str)          VERT (default), EDGE or FACE
      indices (list[int])   the set, required
      steps (int)           rings, -100 to 100 and not 0: positive grows, negative shrinks. Default 1
      faceStep (bool)       FACE only: neighbours share a vertex (default true, Blender's Face Step) or, false, an edge
      limit (int)           indices listed, default 1024, 0 for all
    Neighbours: vertices joined by an edge, edges sharing a vertex, faces sharing a vertex (or an edge). Shrinking
    drops each element with a neighbour outside the set; the mesh's own open edge does not count as outside. Steps
    stop early when one changes nothing (stoppedEarly). Read-only.
    """
    reject_unknown(params, SELECT_GROW_SHRINK_PARAMS, "select_grow_shrink")
    tail = _READ_TAIL
    obj = _read_object(params, "select_grow_shrink")
    domain = _domain(params, tail)
    steps = take_int(params, "steps", default=1)
    if steps == 0 or not -100 <= steps <= 100:
        raise MifOpError("steps is -100 to 100 and not 0 (positive grows, negative shrinks), not %r. %s"
                         % (steps, tail))
    face_step = take_bool(params, "faceStep", default=True) if "faceStep" in params else None
    if face_step is not None and domain != "FACE":
        raise MifOpError("faceStep says how faces neighbour each other; domain %s does not read it. %s"
                         % (domain, tail))
    face_step = True if face_step is None else face_step
    limit = _limit(params, tail)
    bm = _new_bm(obj)
    try:
        seq = _seq(bm, domain)
        current = set(_indices(params, "indices", len(seq), domain, obj, tail))
        start = len(current)
        nb = _neighbours(bm, domain, face_step)
        total = len(seq)
    finally:
        bm.free()
    rows = []
    for k in range(abs(steps)):
        if steps > 0:
            ring = {n for i in current for n in nb[i]} - current
            current = current | ring
            rows.append({"step": k + 1, "added": len(ring), "count": len(current)})
            changed = bool(ring)
        else:
            edge = {i for i in current if nb[i] - current}
            current = current - edge
            rows.append({"step": k + 1, "removed": len(edge), "count": len(current)})
            changed = bool(edge)
        if not changed:
            break
    early = len(rows) < abs(steps) or (rows and rows[-1].get("added", rows[-1].get("removed")) == 0)
    return _answer(obj, domain, sorted(current), limit, startCount=start, steps=rows, stepsAsked=steps,
                   stoppedEarly=bool(early), totalInDomain=total,
                   faceStep=face_step if domain == "FACE" else None)


# ----------------------------------------------------------------------------------------------------- boundary loop

SELECT_BOUNDARY_LOOP_PARAMS = ("object", "name", "faces", "limit")


def _chains(edges):
    """Ordered vertex chains through `edges` (BMEdges): [(verts, edges, closed)]. A vertex where more than two of the
    edges meet ends a chain there, so two loops touching at a corner come back as separate chains."""
    adj = {}
    for e in edges:
        for v in e.verts:
            adj.setdefault(v, []).append(e)
    left = set(edges)
    out = []
    for first in sorted(edges, key=lambda e: e.index):
        if first not in left:
            continue
        left.discard(first)
        a, b = first.verts
        verts, chain = [a, b], [first]

        def extend(tip, prev_edge, at_end):
            while True:
                nxt = [e for e in adj.get(tip, ()) if e in left]
                if len(adj.get(tip, ())) != 2 or not nxt:
                    return
                e = nxt[0]
                left.discard(e)
                tip = e.other_vert(tip)
                if at_end:
                    verts.append(tip)
                    chain.append(e)
                else:
                    verts.insert(0, tip)
                    chain.insert(0, e)
        extend(b, first, True)
        closed = len(verts) > 2 and verts[0] is verts[-1]
        if not closed:
            extend(a, first, False)
            closed = len(verts) > 2 and verts[0] is verts[-1]
        if closed:
            verts = verts[:-1]
        out.append((verts, chain, closed))
    return out


def op_select_boundary_loop(params):
    """The outline of a set of faces: every edge on exactly one of them, as ordered loops - a region's border, to mark
    as a seam, bevel or fill.

    params:
      object (str)        required, a mesh
      faces (list[int])   the region, required
      limit (int)         edge indices listed (and vertices per loop), default 1024, 0 for all
    replies the edges (domain EDGE), loops [{vertices in order, edges in order, closed, lengthWorld}], and
    onMeshBoundary: how many of the edges are open edges of the mesh itself. Read-only.
    """
    reject_unknown(params, SELECT_BOUNDARY_LOOP_PARAMS, "select_boundary_loop")
    tail = _READ_TAIL
    obj = _read_object(params, "select_boundary_loop")
    limit = _limit(params, tail)
    bm = _new_bm(obj)
    try:
        region = set(_indices(params, "faces", len(bm.faces), "FACE", obj, tail))
        rim = [e for e in bm.edges if sum(1 for f in e.link_faces if f.index in region) == 1]
        mw = obj.matrix_world
        loops = []
        for verts, chain, closed in _chains(rim):
            length = sum((mw @ e.verts[0].co - mw @ e.verts[1].co).length for e in chain)
            vi = [v.index for v in verts]
            ei = [e.index for e in chain]
            loops.append({"vertexCount": len(vi), "vertices": vi[:limit] if limit else vi,
                          "edges": ei[:limit] if limit else ei, "closed": closed, "lengthWorld": round(length, 6)})
        open_rim = sum(1 for e in rim if len(e.link_faces) == 1)
        found = sorted(e.index for e in rim)
        all_region = len(region) == len(bm.faces)
    finally:
        bm.free()
    out = _answer(obj, "EDGE", found, limit, faceCount=len(region), loopCount=len(loops), loops=loops[:50],
                  onMeshBoundary=open_rim)
    if not found:
        out["note"] = ("no edge lies on exactly one of these faces: %s"
                       % ("the region is the whole closed mesh" if all_region else
                          "the region is closed (every edge it has is shared by two of its faces)"))
    return out


# ----------------------------------------------------------------------------------------------------- shortest path

SELECT_SHORTEST_PATH_PARAMS = ("object", "name", "domain", "start", "end", "metric", "limit")


def op_select_shortest_path(params):
    """The shortest path between two vertices along edges, between two edges through their shared vertices, or
    between two faces across shared edges, by world length or by steps.

    EDGE TO EDGE (2026-12-02): Blender's Shortest Path picks edges too, and an edge path was asked for through its
    vertices, which answers the edges walked but not a path that starts and ends on the two given edges. domain EDGE
    walks from edge to edge through a shared vertex - Blender's edge-mode cost, the distance between the two edges'
    midpoints (LENGTH) or 1 a step (STEPS) - and replies the edges in order with both ends in it, the vertices passed
    through (vertices), and edgeLengthWorld, the summed world length of the edges on the path.

    params:
      object (str)    required, a mesh
      domain (str)    VERT (default), EDGE or FACE
      start, end (int)  the two indices, required
      metric (str)    LENGTH (default: world edge lengths, or the distance between face centres) or STEPS (each edge
                      or face crossed counts 1)
      limit (int)     indices listed, default 1024, 0 for all
    replies the path's indices IN ORDER from start to end (indices), edges along it (the edges walked, or for faces
    the edges crossed), steps and lengthWorld; found false when the two are on separate islands. Ties go to the lower
    index, so the same mesh gives the same path. Read-only.
    """
    reject_unknown(params, SELECT_SHORTEST_PATH_PARAMS, "select_shortest_path")
    tail = _READ_TAIL
    obj = _read_object(params, "select_shortest_path")
    domain = _domain(params, tail, allowed=("VERT", "EDGE", "FACE"))
    metric = take(params, "metric", default="LENGTH", kind=str).strip().upper()
    if metric not in ("LENGTH", "STEPS"):
        raise MifOpError("metric is LENGTH or STEPS, not %r. %s" % (metric, tail))
    limit = _limit(params, tail)
    bm = _new_bm(obj)
    try:
        seq = _seq(bm, domain)
        a = _index(params, "start", len(seq), domain, obj, tail)
        b = _index(params, "end", len(seq), domain, obj, tail)
        mw = obj.matrix_world
        if domain == "VERT":
            pos = [mw @ v.co for v in bm.verts]

            def links(i):
                v = bm.verts[i]
                for e in v.link_edges:
                    o = e.other_vert(v).index
                    yield o, e.index, (pos[o] - pos[i]).length
        elif domain == "EDGE":
            pos = [(mw @ e.verts[0].co + mw @ e.verts[1].co) * 0.5 for e in bm.edges]

            def links(i):
                e = bm.edges[i]
                for v in e.verts:
                    for g in v.link_edges:
                        if g is not e:
                            yield g.index, v.index, (pos[g.index] - pos[i]).length
        else:
            pos = [mw @ f.calc_center_median() for f in bm.faces]

            def links(i):
                f = bm.faces[i]
                for e in f.edges:
                    for g in e.link_faces:
                        if g is not f:
                            yield g.index, e.index, (pos[g.index] - pos[i]).length
        best = {a: (0.0, 0)}
        back = {}
        heap = [(0.0, 0, a)]
        while heap:
            d, s, i = heapq.heappop(heap)
            if (d, s) > best.get(i, (math.inf, 0)):
                continue
            if i == b:
                break
            for o, ei, ln in links(i):
                nd = (d + ln, s + 1) if metric == "LENGTH" else (d + 1, s + 1)
                if nd < best.get(o, (math.inf, 0)) or (nd == best.get(o) and i < back[o][0]):
                    best[o] = nd
                    back[o] = (i, ei)
                    heapq.heappush(heap, (nd[0], nd[1], o))
        found = b in best
        path, edges = [], []
        length = 0.0
        if found:
            i = b
            while i != a:
                path.append(i)
                p, ei = back[i]
                edges.append(ei)
                length += (pos[i] - pos[p]).length
                i = p
            path.append(a)
            path.reverse()
            edges.reverse()
        edge_len = None
        if domain == "EDGE" and found:
            edge_len = sum((mw @ bm.edges[i].verts[0].co - mw @ bm.edges[i].verts[1].co).length for i in path)
    finally:
        bm.free()
    if domain == "EDGE":
        # on an edge path the links are the vertices passed through; the path itself is the edges
        out = _answer(obj, domain, path, limit, start=a, end=b, metric=metric, found=found,
                      steps=len(edges) if found else None, lengthWorld=round(length, 6) if found else None,
                      edgeLengthWorld=round(edge_len, 6) if found else None,
                      vertices=(edges[:limit] if limit else edges) if found else [], ordered=True,
                      lengthIs="the distance between consecutive edges' midpoints, summed - Blender's edge-mode cost")
    else:
        out = _answer(obj, domain, path, limit, start=a, end=b, metric=metric, found=found,
                      steps=len(edges) if found else None, lengthWorld=round(length, 6) if found else None,
                      edges=(edges[:limit] if limit else edges) if found else [], ordered=True)
    if not found:
        out["note"] = ("%s %d and %d are on separate islands - no %s joins them" %
                       ({"VERT": "vertices", "EDGE": "edges", "FACE": "faces"}[domain], a, b,
                        "run of faces sharing edges" if domain == "FACE" else "edge path"))
    return out


# ----------------------------------------------------------------------------------------------------- select_mirror

SELECT_MIRROR_PARAMS = ("object", "name", "domain", "indices", "axis", "tolerance", "extend", "limit")
_AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}
_MIRROR_TOL = 1e-4          # local units: select_edges' extreme tolerance, a design choice


def op_select_mirror(params):
    """The mirror image of a set of elements across one of the object's own axes: the vertex, edge or face on the
    other side.

    params:
      object (str)          required, a mesh
      domain (str)          VERT (default), EDGE or FACE
      indices (list[int])   the set, required
      axis (str)            X (default), Y or Z - mirrored across the object's LOCAL plane through its origin
                            (x -> -x for X)
      tolerance (float)     how far a mirrored vertex may land from a vertex and still be its twin, local units,
                            default 1e-4
      extend (bool)         keep the given set in the answer beside its mirror, default false
      limit (int)           indices listed, default 1024, 0 for all
    An edge's twin is the edge joining its vertices' twins, a face's the face on its vertices' twins. replies pairs
    [[from, to]], unmatched (elements whose twin is missing - the mesh is not symmetric there) and onPlane (elements
    that are their own twin). Read-only.
    """
    reject_unknown(params, SELECT_MIRROR_PARAMS, "select_mirror")
    tail = _READ_TAIL
    obj = _read_object(params, "select_mirror")
    domain = _domain(params, tail)
    axis = take(params, "axis", default="X", kind=str).strip().upper().lstrip("+-")
    if axis not in _AXIS_INDEX:
        raise MifOpError("axis is X, Y or Z (the object's own axes), not %r. %s" % (params.get("axis"), tail))
    tol = take_float(params, "tolerance", default=_MIRROR_TOL)
    if not 0.0 < tol <= 1.0:
        raise MifOpError("tolerance is above 0 and at most 1 local unit, not %r. %s" % (tol, tail))
    extend = take_bool(params, "extend", default=False)
    limit = _limit(params, tail)
    k = _AXIS_INDEX[axis]
    from mathutils.kdtree import KDTree      # noqa: PLC0415 - deferred like ops_mesh's, for the offline stubs
    bm = _new_bm(obj)
    try:
        seq = _seq(bm, domain)
        given = _indices(params, "indices", len(seq), domain, obj, tail)
        tree = KDTree(len(bm.verts))
        for v in bm.verts:
            tree.insert(v.co, v.index)
        tree.balance()
        twin_cache = {}

        def twin(v):
            if v.index not in twin_cache:
                m = v.co.copy()
                m[k] = -m[k]
                _co, i, d = tree.find(m)
                twin_cache[v.index] = i if d is not None and d <= tol else None
            return twin_cache[v.index]

        pairs, unmatched = [], []
        for i in given:
            el = seq[i]
            if domain == "VERT":
                t = twin(el)
            else:
                ts = [twin(v) for v in el.verts]
                t = None
                if None not in ts:
                    tv = {bm.verts[j] for j in ts}
                    if domain == "EDGE":
                        t = next((e.index for e in bm.verts[ts[0]].link_edges if set(e.verts) == tv), None)
                    else:
                        t = next((f.index for f in bm.verts[ts[0]].link_faces if set(f.verts) == tv), None)
            if t is None:
                unmatched.append(i)
            else:
                pairs.append([i, t])
    finally:
        bm.free()
    found = sorted({t for _i, t in pairs} | (set(given) if extend else set()))
    on_plane = sum(1 for i, t in pairs if i == t)
    out = _answer(obj, domain, found, limit, axis=axis, space="LOCAL", tolerance=tol, extend=extend,
                  pairs=pairs[:limit] if limit else pairs, unmatched=unmatched[:limit] if limit else unmatched,
                  unmatchedCount=len(unmatched), onPlane=on_plane)
    if unmatched:
        out["note"] = ("%d of the %d given %s have no twin across local %s within %g: the mesh is not symmetric there"
                       % (len(unmatched), len(given), _WORDS[domain], axis, tol))
    return out


# ----------------------------------------------------------------------------------------------------- vertex group

SELECT_BY_VERTEX_GROUP_PARAMS = ("object", "name", "group", "domain", "minWeight", "maxWeight", "limit")


def op_select_by_vertex_group(params):
    """The vertices a vertex group holds, within a weight range - or the edges and faces whose every vertex it holds.

    params:
      object (str)        required, a mesh
      group (str)         the vertex group's name, required
      domain (str)        VERT (default), EDGE (both vertices in) or FACE (every vertex in)
      minWeight (float)   at least this weight (default: any vertex assigned to the group, a weight of 0 included, as
                          Blender's Select does)
      maxWeight (float)   at most this weight
      limit (int)         indices listed, default 1024, 0 for all
    replies count and indices, membersInGroup (every vertex assigned to the group) and the matched vertices' weight
    range. Read-only.
    """
    reject_unknown(params, SELECT_BY_VERTEX_GROUP_PARAMS, "select_by_vertex_group")
    tail = _READ_TAIL
    obj = _read_object(params, "select_by_vertex_group")
    name = take(params, "group", required=True, kind=str)
    group = obj.vertex_groups.get(name)
    if group is None:
        raise MifOpError("'%s' has no vertex group %r. Its groups: %s. %s"
                         % (obj.name, name, ", ".join(g.name for g in obj.vertex_groups[:30]) or "<none>", tail))
    domain = _domain(params, tail)
    lo = take_float(params, "minWeight")
    hi = take_float(params, "maxWeight")
    for key, w in (("minWeight", lo), ("maxWeight", hi)):
        if w is not None and not 0.0 <= w <= 1.0:
            raise MifOpError("%s is a weight from 0 to 1, not %r. %s" % (key, w, tail))
    if lo is not None and hi is not None and hi < lo:
        raise MifOpError("maxWeight %g is below minWeight %g - nothing can match. %s" % (hi, lo, tail))
    limit = _limit(params, tail)
    me = obj.data
    weight = {}
    for v in me.vertices:
        for ge in v.groups:
            if ge.group == group.index:
                weight[v.index] = float(ge.weight)
    keep = {i for i, w in weight.items() if (lo is None or w >= lo) and (hi is None or w <= hi)}
    if domain == "VERT":
        found = sorted(keep)
    elif domain == "EDGE":
        found = [e.index for e in me.edges if e.vertices[0] in keep and e.vertices[1] in keep]
    else:
        found = [p.index for p in me.polygons if all(i in keep for i in p.vertices)]
    ws = [weight[i] for i in keep]
    return _answer(obj, domain, found, limit, group=group.name, membersInGroup=len(weight), verticesMatched=len(keep),
                   minWeight=lo, maxWeight=hi,
                   weightRange=[round(min(ws), 6), round(max(ws), 6)] if ws else None)


# ----------------------------------------------------------------------------------------------------- hide / reveal

HIDE_MESH_ELEMENTS_PARAMS = ("object", "name", "domain", "indices", "action", "invert", "faceSets", "maskMin")


def _hidden_counts(me):
    return {"vertices": sum(1 for v in me.vertices if v.hide), "edges": sum(1 for e in me.edges if e.hide),
            "faces": sum(1 for p in me.polygons if p.hide)}


def _hide_rule(params, obj, domain, tail):
    """(what chose them, sorted element indices) for faceSets or maskMin, or None when neither is given."""
    sets, mask_min = params.get("faceSets"), params.get("maskMin")
    if sets is None and mask_min is None:
        return None
    if params.get("indices") is not None or (sets is not None and mask_min is not None):
        raise MifOpError("give one of indices, faceSets or maskMin - they each choose the elements. %s" % tail)
    me = obj.data
    if sets is not None:
        if domain != "FACE":
            raise MifOpError("faceSets chooses faces: pass domain FACE with it. %s" % tail)
        if not isinstance(sets, (list, tuple)) or not sets or any(
                isinstance(x, bool) or not isinstance(x, int) for x in sets):
            raise MifOpError("faceSets is a non-empty list of face-set ids, got %r. %s" % (sets, tail))
        attr = me.attributes.get(".sculpt_face_set")
        if attr is None or attr.domain != "FACE" or attr.data_type != "INT":
            raise MifOpError("'%s' has no face sets (set_face_sets makes them). %s" % (obj.name, tail))
        vals = [0] * len(me.polygons)
        attr.data.foreach_get("value", vals)
        missing = sorted(set(sets) - set(vals))
        if missing:
            raise MifOpError("'%s' has no face set %s (it has %s). %s" % (obj.name, missing, sorted(set(vals)), tail))
        want = set(sets)
        return "faceSets %s" % sorted(want), [i for i, v in enumerate(vals) if v in want]
    if domain != "VERT":
        raise MifOpError("maskMin chooses vertices: pass domain VERT (the default) with it. %s" % tail)
    lo = take_float(params, "maskMin")
    if not 0.0 < lo <= 1.0:
        raise MifOpError("maskMin is above 0 and at most 1, got %r. %s" % (lo, tail))
    from .ops_sculpt import _mask_read          # noqa: PLC0415 - the mask's two storages, read in one place
    mask, where = _mask_read(me)
    if where is None:
        raise MifOpError("'%s' has no sculpt mask (sculpt_mask makes one). %s" % (obj.name, tail))
    chosen = [i for i, m in enumerate(mask) if m >= lo]
    if not chosen:
        raise MifOpError("no vertex of '%s' is masked at %g or more. %s" % (obj.name, lo, tail))
    return "maskMin %g" % lo, chosen


def op_hide_mesh_elements(params):
    """Hide or reveal a mesh's vertices, edges or faces - the edit-mode and sculpt-mode hide, which keeps them out of
    reach of the tools in those modes.

    params:
      object (str)          required, a mesh in object mode
      domain (str)          VERT (default), EDGE or FACE
      indices (list[int])   the elements; required to HIDE, and REVEAL without them reveals everything
      action (str)          HIDE (default) or REVEAL
      invert (bool)         HIDE: hide every element of the domain EXCEPT the given ones (Blender's Hide Unselected),
                            default false
      faceSets [ids]        (2026-11-29) in place of indices: the faces of these sculpt face sets (domain FACE) -
                            sculpt mode's hide by face set; with invert, every other set (Blender's isolate)
      maskMin (0-1)         (2026-11-29) in place of indices: the vertices masked at maskMin or more (domain VERT) -
                            sculpt mode's Hide Masked; with invert, the unmasked ones
    Hiding an element hides what it is made of where nothing visible still uses it (a hidden face's edges and
    vertices, unless a visible face shares them); revealing does the reverse. Hidden is not deleted: object mode,
    renders and exports still draw the elements. replies hiddenBefore and hiddenAfter, read off the mesh.
    """
    reject_unknown(params, HIDE_MESH_ELEMENTS_PARAMS, "hide_mesh_elements")
    tail = _WRITE_TAIL
    obj = _write_object(params, "hide elements of")
    domain = _domain(params, tail)
    action = take(params, "action", default="HIDE", kind=str).strip().upper()
    if action not in ("HIDE", "REVEAL"):
        raise MifOpError("action is HIDE or REVEAL, not %r. %s" % (action, tail))
    invert = take_bool(params, "invert", default=False)
    if invert and action != "HIDE":
        raise MifOpError("invert hides everything but the given elements; with REVEAL it has no reading. %s" % tail)
    me = obj.data
    by_rule = _hide_rule(params, obj, domain, tail)
    before = _hidden_counts(me)
    bm = _new_bm(obj)
    try:
        seq = _seq(bm, domain)
        given = by_rule[1] if by_rule is not None else _indices(params, "indices", len(seq), domain, obj, tail,
                                                                required=(action == "HIDE"))
        if action == "HIDE":
            chosen = set(given)
            if invert:
                chosen = set(range(len(seq))) - chosen
            for i in sorted(chosen):
                seq[i].hide_set(True)
        elif given is None:
            for s in (bm.verts, bm.edges, bm.faces):
                for el in s:
                    el.hide_set(False)
            chosen = None
        else:
            chosen = set(given)
            for i in given:
                seq[i].hide_set(False)
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    after = _hidden_counts(me)
    attr = {"VERT": me.vertices, "EDGE": me.edges, "FACE": me.polygons}[domain]
    want = action == "HIDE"
    wrong = sorted(i for i in (chosen if chosen is not None else range(len(attr))) if bool(attr[i].hide) != want)
    out = {"object": obj.name, "domain": domain, "action": action, "invert": invert,
           "elements": len(chosen) if chosen is not None else "all", "hiddenBefore": before, "hiddenAfter": after,
           "readBack": not wrong, "notAsAsked": wrong[:50],
           "by": by_rule[0] if by_rule is not None else "indices",
           "note": "hidden is an edit-mode and sculpt-mode state: object mode, renders and exports still draw them"}
    out.update(shared_data_note(obj))
    return out


# ----------------------------------------------------------------------------------------------------- duplicate

DUPLICATE_MESH_ELEMENTS_PARAMS = ("object", "name", "domain", "indices", "offset")


def op_duplicate_mesh_elements(params):
    """Copy a mesh's faces, edges or vertices into the same mesh, moved by a world offset - the copy's indices come
    back for the next op.

    params:
      object (str)          required, a mesh in object mode
      domain (str)          FACE (default), EDGE or VERT: faces copy with their edges and vertices, edges with their
                            vertices, vertices alone (loose)
      indices (list[int])   the elements to copy, required
      offset (list[float])  [x, y, z] in WORLD units the copy is moved by, default [0, 0, 0] (the copy lies on the
                            original - a later transform_selection or separate_mesh takes it from there)
    The copy keeps UVs, materials, smoothing and vertex-group weights, and is not joined to the original. replies
    newVertices, newEdges, newFaces (the copy's indices), the counts before and after, and offsetReadBack: the copy's
    mean world displacement from the original, read off the mesh.
    """
    reject_unknown(params, DUPLICATE_MESH_ELEMENTS_PARAMS, "duplicate_mesh_elements")
    tail = _WRITE_TAIL
    obj = _write_object(params, "duplicate elements of")
    domain = _domain(params, tail, default="FACE")
    raw = params.get("offset")
    if raw is None:
        offset = Vector((0.0, 0.0, 0.0))
    elif not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("offset is [x, y, z] in world units, not %r. %s" % (raw, tail))
    else:
        offset = Vector(finite_floats(list(raw), "offset"))
    m3 = obj.matrix_world.to_3x3()
    if abs(m3.determinant()) < 1e-12:
        raise MifOpError("'%s' has zero scale on an axis, so a world offset has no local reading. %s"
                         % (obj.name, tail))
    local = m3.inverted() @ offset
    me = obj.data
    nv0, ne0, nf0 = len(me.vertices), len(me.edges), len(me.polygons)
    bm = _new_bm(obj)
    try:
        seq = _seq(bm, domain)
        given = _indices(params, "indices", len(seq), domain, obj, tail)
        if domain == "FACE":
            geom = [bm.faces[i] for i in given]
            geom = list({v for f in geom for v in f.verts}) + list({e for f in geom for e in f.edges}) + geom
        elif domain == "EDGE":
            geom = [bm.edges[i] for i in given]
            geom = list({v for e in geom for v in e.verts}) + geom
        else:
            geom = [bm.verts[i] for i in given]
        res = bmesh.ops.duplicate(bm, geom=geom)
        vmap = res["vert_map"]
        new_verts = [v for v in res["geom"] if isinstance(v, bmesh.types.BMVert)]
        fresh = set(new_verts)
        pairs = [(src.co.copy(), dst) for src, dst in vmap.items() if dst in fresh and src not in fresh]
        if local.length > 0.0:
            bmesh.ops.translate(bm, vec=local, verts=new_verts)
        for s in (bm.verts, bm.edges, bm.faces):
            s.index_update()
        twins = [(co, dst.index) for co, dst in pairs]
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    nv1, ne1, nf1 = len(me.vertices), len(me.edges), len(me.polygons)
    mw = obj.matrix_world
    moved = Vector((0.0, 0.0, 0.0))
    for co, j in twins:
        moved += (mw @ me.vertices[j].co) - (mw @ co)
    moved = moved / max(len(twins), 1)
    out = {"object": obj.name, "domain": domain, "copied": len(given),
           "before": {"vertices": nv0, "edges": ne0, "faces": nf0},
           "after": {"vertices": nv1, "edges": ne1, "faces": nf1},
           "newVertices": list(range(nv0, nv1)), "newEdges": list(range(ne0, ne1)),
           "newFaces": list(range(nf0, nf1)),
           "offset": [round(x, 6) for x in offset], "offsetReadBack": [round(x, 6) for x in moved],
           "indexNote": "the copy is appended after the mesh's own elements, so its indices are the ranges above"}
    out.update(shared_data_note(obj))
    return out


# ----------------------------------------------------------------------------------------------------- sort

SORT_MESH_ELEMENTS_PARAMS = ("object", "name", "domain", "by", "axis", "point", "seed", "indices", "reverse",
                             "limit")
_SORT_BY = ("AXIS", "DISTANCE", "MATERIAL", "RANDOM", "REVERSE", "SELECTED")


def op_sort_mesh_elements(params):
    """Reorder a mesh's vertices, edges or faces - along a world axis, by distance from a point, by material, at
    random, reversed, or the given ones first - for a game engine, a build effect or a file that diffs cleanly.

    params:
      object (str)          required, a mesh in object mode
      domain (str)          VERT (default), EDGE or FACE
      by (str)              AXIS | DISTANCE | MATERIAL (faces) | RANDOM | REVERSE | SELECTED, required
      axis (str)            AXIS: X, Y or Z (default Z) in WORLD space, by each element's centre, low to high
      point (list[float])   DISTANCE: [x, y, z] world, default the 3D cursor; nearest first
      seed (int)            RANDOM: default 0
      indices (list[int])   SELECTED: these first, in index order, then the rest in their order
      reverse (bool)        turn the result round, default false (REVERSE is the current order reversed)
      limit (int)           newOrder entries listed, default 1024, 0 for all
    Ties keep the current order. The mesh's UVs, weights, materials and shape keys travel with their elements.
    replies newOrder (the old index now at each position) and orderReadBack: the key measured again on the mesh after
    the write, in its new order.
    """
    reject_unknown(params, SORT_MESH_ELEMENTS_PARAMS, "sort_mesh_elements")
    tail = _WRITE_TAIL
    obj = _write_object(params, "sort the elements of")
    domain = _domain(params, tail)
    by = take(params, "by", kind=str)
    if by is None:
        raise MifOpError("by is required: one of %s. %s" % (", ".join(_SORT_BY), tail))
    by = by.strip().upper()
    if by not in _SORT_BY:
        raise MifOpError("by is one of %s, not %r. %s" % (", ".join(_SORT_BY), by, tail))
    own = {"AXIS": "axis", "DISTANCE": "point", "RANDOM": "seed", "SELECTED": "indices"}
    stray = [k for b, k in own.items() if b != by and params.get(k) is not None]
    if stray:
        raise MifOpError("%s belongs to another sort (%s); by %s does not read it. %s"
                         % (stray[0], next(b for b, k in own.items() if k == stray[0]), by, tail))
    if by == "MATERIAL" and domain != "FACE":
        raise MifOpError("by MATERIAL sorts faces (a face has a material, a %s does not); pass domain FACE. %s"
                         % (domain.lower(), tail))
    axis = take(params, "axis", default="Z", kind=str).strip().upper().lstrip("+")
    if by == "AXIS" and axis not in _AXIS_INDEX:
        raise MifOpError("axis is X, Y or Z (world), not %r - reverse turns the order round. %s"
                         % (params.get("axis"), tail))
    point = None
    if by == "DISTANCE":
        raw = params.get("point")
        if raw is None:
            point = bpy.context.scene.cursor.location.copy()
        elif not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise MifOpError("point is [x, y, z] in world units, not %r. %s" % (raw, tail))
        else:
            point = Vector(finite_floats(list(raw), "point"))
    seed = take_int(params, "seed", default=0)
    reverse = take_bool(params, "reverse", default=False)
    limit = _limit(params, tail)
    me = obj.data
    mw = obj.matrix_world
    bm = _new_bm(obj)
    try:
        seq = _seq(bm, domain)
        n = len(seq)
        chosen = set(_indices(params, "indices", n, domain, obj, tail)) if by == "SELECTED" else None

        def centre(el):
            if domain == "VERT":
                return mw @ el.co
            if domain == "EDGE":
                return mw @ ((el.verts[0].co + el.verts[1].co) * 0.5)
            return mw @ el.calc_center_median()

        before = [centre(el).copy() for el in seq]
        if by == "AXIS":
            keys = [centre(el)[_AXIS_INDEX[axis]] for el in seq]
        elif by == "DISTANCE":
            keys = [(centre(el) - point).length for el in seq]
        elif by == "MATERIAL":
            keys = [el.material_index for el in seq]
        elif by == "RANDOM":
            rng = random.Random(seed)
            keys = [rng.random() for _ in range(n)]
        elif by == "REVERSE":
            keys = [-i for i in range(n)]
        else:
            keys = [0 if i in chosen else 1 for i in range(n)]
        order = sorted(range(n), key=lambda i: (keys[i], i))
        if reverse:
            order.reverse()
        rank = [0] * n
        for pos, old in enumerate(order):
            rank[old] = pos
        seq.sort(key=lambda el: rank[el.index])
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    # READ BACK off the mesh as it now stands: position p must hold what was element order[p] - its centre, where it
    # was - and for AXIS, DISTANCE and MATERIAL the key must run in order
    if domain == "VERT":
        cents = [mw @ v.co for v in me.vertices]
    elif domain == "EDGE":
        cents = [mw @ ((me.vertices[e.vertices[0]].co + me.vertices[e.vertices[1]].co) * 0.5) for e in me.edges]
    else:
        cents = [mw @ p.center for p in me.polygons]
    moved_wrong = [p for p, old in enumerate(order) if (cents[p] - before[old]).length > 1e-5]
    if by == "AXIS":
        now = [c[_AXIS_INDEX[axis]] for c in cents]
    elif by == "DISTANCE":
        now = [(c - point).length for c in cents]
    elif by == "MATERIAL":
        now = [p.material_index for p in me.polygons]
    else:
        now = None
    in_order = None
    if now is not None:
        pairs = list(zip(now, now[1:]))
        in_order = (all(b >= a - 1e-6 for a, b in pairs) if not reverse else all(b <= a + 1e-6 for a, b in pairs))
    ok = not moved_wrong and in_order is not False
    out = {"object": obj.name, "domain": domain, "by": by, "reverse": reverse, "elementCount": n,
           "newOrder": order[:limit] if limit else order, "newOrderOmitted": max(0, n - limit) if limit else 0,
           "axis": axis if by == "AXIS" else None,
           "point": [round(x, 6) for x in point] if point is not None else None,
           "pointFrom": ("given" if params.get("point") is not None else "3D cursor") if by == "DISTANCE" else None,
           "seed": seed if by == "RANDOM" else None, "orderReadBack": ok, "keyInOrder": in_order,
           "positionsNotAsPlanned": moved_wrong[:50]}
    out.update(shared_data_note(obj))
    return out


OPS = {
    "select_random": op_select_random,
    "select_linked": op_select_linked,
    "select_similar": op_select_similar,
    "select_grow_shrink": op_select_grow_shrink,
    "select_boundary_loop": op_select_boundary_loop,
    "select_shortest_path": op_select_shortest_path,
    "select_mirror": op_select_mirror,
    "select_by_vertex_group": op_select_by_vertex_group,
    "hide_mesh_elements": op_hide_mesh_elements,
    "duplicate_mesh_elements": op_duplicate_mesh_elements,
    "sort_mesh_elements": op_sort_mesh_elements,
}
