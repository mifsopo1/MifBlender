"""Mesh operations, second set - vertex bevel, vertex slide, randomize, intersect (knife), island ids, and a mesh diff
(2026-11-29).

WHAT THIS IS FOR. Six of Blender's mesh edits and checks had no typed call. Bevel Vertices (a corner cut off, the
vertex replaced by a face - bevel_edges rounds edges and has no way to name a vertex), Vertex Slide (a vertex moved
along one of its own edges - slide_edges moves a whole chain), Randomize (each vertex moved a seeded random way -
mesh_filter RANDOM moves along the normal only, the whole mesh), Intersect (Knife) (the lines where a mesh's faces
cross cut into both, nothing deleted - boolean_op deletes one side), the connected pieces of a mesh written as an
integer attribute (select_linked lists one seed's piece; geometry nodes and shaders read a per-piece id by name), and
the difference between two meshes (counts, topology, how far each vertex moved).

THE CONTRACT IS ops_topology.py's, as in ops_meshops.py: elements are named by INDEX (select_faces, select_edges or
vertex_info give them) and validated by its _elements before anything is written; the work happens on a scratch
bmesh, or for the intersect on a scratch object, written to the mesh once at the end, so a refusal leaves the mesh as
it was; a mesh with shape keys is refused; every reply carries the counts before and after, read off the mesh.

UNITS. Lengths (bevel offset, randomize amount) are in the mesh's own units, or world units with space WORLD
(ops_topology._length: a uniform scale only). mesh_diff measures in each mesh's own units (space LOCAL) or world
units (WORLD). A slide factor is a share of the edge's length, so it has no unit.

DATA PATH. obj.data -> bmesh (ops_topology._open) -> the edit -> measured on the bmesh -> obj.data
(ops_topology._commit) -> counts read back off obj.data (mesh_counts). mesh_intersect: obj.data copied to a scratch
object, Blender's mesh.intersect run on it in edit mode, the result measured and copied into obj.data through a
bmesh, the scratch object and mesh removed in a finally. island_ids_attribute: obj.data -> bmesh walk ->
mesh.attributes[name] written with foreach_set and read back with foreach_get. mesh_diff reads both meshes (or their
evaluated meshes) and writes nothing.
"""
from __future__ import annotations

import random

import bmesh
import bpy
from mathutils import Vector

from .ops_common import (MifOpError, get_object, mesh_counts, reject_unknown, shared_data_note, take, take_bool,
                         take_float, take_int)
from .ops_common import remove_objects
from .ops_select import _DELIMITS, _uv_split
from .ops_topology import _commit, _direction, _elements, _idx, _length, _open, _space, _target, _vec3

_TAIL = "NOTHING was changed."
_READ_TAIL = "NOTHING was measured."


def _mesh_target(params, op_name):
    """ops_topology's _target, with the object's alias read here too: param_reach maps an op's aliases from its own
    module's take() calls, and _target's live in ops_topology."""
    take(params, "object", "name", required=True, kind=str)
    return _target(params, op_name)


def _v3(v, nd=6):
    return [round(float(c), nd) for c in v]


# ---------------------------------------------------------------------------------------------- bevel vertices

BEVEL_VERTICES_PARAMS = ("object", "name", "vertices", "offset", "offsetType", "segments", "profile", "clamp", "space")
_BEVEL_OFFSET_TYPES = ("OFFSET", "WIDTH", "DEPTH", "PERCENT")


def op_bevel_vertices(params):
    """Bevel vertices: each named vertex is cut off its corner - replaced by a face whose corners sit on the vertex's
    edges - Blender's Bevel with Affect Vertices (Ctrl+Shift+B).

    params:
      object (str)        required, a mesh
      vertices ([int])    required, the corners to cut (vertex_info or select_edges give them); each needs an edge
      offset (float)      required, more than 0: how far along each edge the cut lands with offsetType OFFSET (mesh
                          units; world units with space WORLD)
      offsetType (str)    OFFSET (default: the distance along each edge), DEPTH (the distance from the old corner to
                          the new face), WIDTH or PERCENT (offset is a percentage of each edge's length) - Blender's own
      segments (int)      1-100, default 1 (a flat cut); more round the corner
      profile (float)     0-1, default 0.5 (Blender's: a round corner when segments is over 1)
      clamp (bool)        stop the cut before it passes the next vertex along an edge (Blender's Clamp Overlap),
                          default true
      space (str)         LOCAL (default) or WORLD, for offset; not with PERCENT
    A cube corner of three edges with offset 0.5 becomes a triangle 0.5 along each edge: 8 -> 10 vertices, 12 -> 15
    edges, 6 -> 7 faces. Reply: newVertices and newFaces (indices after the write), cornerDistance (the smallest and
    largest distance of a new vertex from the corner it replaced, mesh units), counts before and after.
    """
    reject_unknown(params, BEVEL_VERTICES_PARAMS, "bevel_vertices")
    obj = _mesh_target(params, "bevel_vertices")
    space = _space(params)
    offset = take_float(params, "offset", required=True)
    if not offset > 0.0:
        raise MifOpError("offset must be more than 0, got %g. %s" % (offset, _TAIL))
    otype = str(take(params, "offsetType", default="OFFSET", kind=str)).upper()
    if otype not in _BEVEL_OFFSET_TYPES:
        raise MifOpError("offsetType must be %s, got %r. %s" % (", ".join(_BEVEL_OFFSET_TYPES), otype, _TAIL))
    if otype == "PERCENT":
        if space == "WORLD":
            raise MifOpError("offsetType PERCENT is a share of each edge's length, which has no space - pass space "
                             "LOCAL or leave it out. %s" % _TAIL)
        if offset > 100.0:
            raise MifOpError("offsetType PERCENT takes 0-100, got %g. %s" % (offset, _TAIL))
    segments = take_int(params, "segments", default=1)
    if not 1 <= segments <= 100:
        raise MifOpError("segments must be 1-100, got %d. %s" % (segments, _TAIL))
    profile = take_float(params, "profile", default=0.5)
    if not 0.0 <= profile <= 1.0:
        raise MifOpError("profile must be 0-1, got %g. %s" % (profile, _TAIL))
    clamp = take_bool(params, "clamp", default=True)
    off_l = offset if otype == "PERCENT" else _length(obj, offset, space, "offset")
    before = mesh_counts(obj)
    bm = _open(obj)
    try:
        verts = _elements(params, "vertices", bm.verts, "vertex", obj)
        bare = [v.index for v in verts if not v.link_edges]
        if bare:
            raise MifOpError("vertices %s have no edge, so there is nothing to cut along. %s" % (bare[:10], _TAIL))
        corners = [v.co.copy() for v in verts]
        r = bmesh.ops.bevel(bm, geom=verts, offset=off_l, offset_type=otype, segments=segments, profile=profile,
                            affect="VERTICES", clamp_overlap=clamp)
        made_v = [v for v in (r.get("verts") or []) if v.is_valid]
        made_f = [f for f in (r.get("faces") or []) if f.is_valid]
        if not made_v:
            raise MifOpError("the bevel made no vertex on those %d vertex(es) - Blender found no corner to cut. %s"
                             % (len(verts), _TAIL))
        dists = [min((v.co - c).length for c in corners) for v in made_v]
        bm.normal_update()
        _commit(bm, obj)
        out = {"object": obj.name, "verticesBevelled": len(corners), "offset": offset, "offsetType": otype,
               "segments": segments, "profile": profile, "clamp": clamp, "space": space,
               "newVertices": _idx(made_v), "newFaces": _idx(made_f),
               "cornerDistance": {"min": round(min(dists), 6), "max": round(max(dists), 6), "units": "mesh"}}
    finally:
        bm.free()
    out["before"] = before
    out["after"] = mesh_counts(obj)
    out.update(shared_data_note(obj))
    return out


# ---------------------------------------------------------------------------------------------- slide vertices

SLIDE_VERTICES_PARAMS = ("object", "name", "vertices", "toward", "targets", "factor", "clamp", "space")


def _slide_pairs(params, bm, obj, space):
    """[(vertex, the neighbour it slides toward)] and the vertices given a direction no edge of theirs leads along."""
    has_t, has_v = params.get("targets") is not None, params.get("vertices") is not None
    if has_t == has_v:
        raise MifOpError("pass vertices with toward (each vertex slides along its edge that leads most that way), or "
                         "targets [[vertex, neighbour], ...] - one of the two. %s" % _TAIL)
    if has_t:
        if params.get("toward") is not None:
            raise MifOpError("targets names each vertex's edge already; toward is for vertices. %s" % _TAIL)
        raw = params["targets"]
        if not isinstance(raw, (list, tuple)) or not raw or any(
                not isinstance(p, (list, tuple)) or len(p) != 2
                or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(bm.verts) for i in p)
                for p in raw):
            raise MifOpError("targets is a non-empty list of [vertex, neighbour] index pairs, each 0-%d. %s"
                             % (len(bm.verts) - 1, _TAIL))
        pairs, seen = [], set()
        for a, b in raw:
            va, vb = bm.verts[a], bm.verts[b]
            if a in seen:
                raise MifOpError("vertex %d is named twice in targets - a vertex slides along one edge. %s"
                                 % (a, _TAIL))
            seen.add(a)
            if not any(e.other_vert(va) is vb for e in va.link_edges):
                raise MifOpError("vertices %d and %d share no edge - a vertex slides along one of its own edges. %s"
                                 % (a, b, _TAIL))
            pairs.append((va, vb))
        return pairs, []
    toward = _vec3(params, "toward")
    if toward is None:
        raise MifOpError("toward [x, y, z] is required with vertices: the direction to slide. %s" % _TAIL)
    d = _direction(obj, toward, space)
    if d.length < 1e-12:
        raise MifOpError("toward has no length. %s" % _TAIL)
    d = d.normalized()
    verts = _elements(params, "vertices", bm.verts, "vertex", obj)
    pairs, stuck = [], []
    for v in verts:
        best, best_cos = None, 0.0
        for e in v.link_edges:
            o = e.other_vert(v)
            rail = o.co - v.co
            if rail.length < 1e-12:
                continue
            c = rail.normalized().dot(d)
            if c > best_cos + 1e-9:
                best, best_cos = o, c
        if best is None:
            stuck.append(v.index)
        else:
            pairs.append((v, best))
    return pairs, stuck


def op_slide_vertices(params):
    """Slide vertices: each vertex moves along one of its own edges toward the vertex at the far end, by a share of that
    edge's length - Blender's Vertex Slide (Shift+V). The surface keeps its shape; only the spacing on it changes.

    params:
      object (str)          required, a mesh
      vertices ([int])      the vertices to slide, with toward
      toward ([x,y,z])      the direction: each vertex slides along its edge that leads most that way (the largest
                            cosine); a vertex with no edge leading that way at all stays and is named in notMoved
      targets ([[v, n]])    instead of vertices and toward: each vertex v and the neighbour n it slides toward
      factor (float)        required, more than 0: the share of the edge's length, 1 puts the vertex on its neighbour
      clamp (bool)          default true: factor at most 1; false lets a vertex slide past the end along the edge's
                            line (factor up to 100)
      space (str)           LOCAL (default) or WORLD, the frame toward is given in
    Each rail is read from the positions before the call, so two neighbours sliding toward each other meet halfway at
    factor 0.5. Counts do not change. Reply: moved (each vertex, the neighbour it slid toward, the rail's length and the
    distance moved, mesh units), notMoved, counts before and after.
    """
    reject_unknown(params, SLIDE_VERTICES_PARAMS, "slide_vertices")
    obj = _mesh_target(params, "slide_vertices")
    space = _space(params)
    factor = take_float(params, "factor", required=True)
    clamp = take_bool(params, "clamp", default=True)
    top = 1.0 if clamp else 100.0
    if not 0.0 < factor <= top:
        raise MifOpError("factor must be more than 0 and at most %g%s, got %g. %s"
                         % (top, " (clamp false slides past the end, up to 100)" if clamp else "", factor, _TAIL))
    before = mesh_counts(obj)
    bm = _open(obj)
    try:
        pairs, stuck = _slide_pairs(params, bm, obj, space)
        if not pairs:
            raise MifOpError("no vertex has an edge leading toward %s, so none can slide. %s"
                             % (_v3(params.get("toward") or (0, 0, 0)), _TAIL))
        start = {v: v.co.copy() for v, _n in pairs}
        start.update({n: n.co.copy() for _v, n in pairs if n not in start})
        moved = []
        for v, n in pairs:
            rail = start[n] - start[v]
            v.co = start[v] + rail * factor
            moved.append((v, n, rail.length, (v.co - start[v]).length))
        bm.normal_update()
        _commit(bm, obj)
        rows = [{"vertex": v.index, "toward": n.index, "railLength": round(rl, 6), "distance": round(dd, 6)}
                for v, n, rl, dd in moved]
        out = {"object": obj.name, "factor": factor, "clamp": clamp, "space": space, "movedCount": len(rows),
               "moved": rows[:200], "notMoved": stuck[:200], "units": "mesh",
               "maxDistance": round(max(r["distance"] for r in rows), 6)}
    finally:
        bm.free()
    out["before"] = before
    out["after"] = mesh_counts(obj)
    out.update(shared_data_note(obj))
    return out


# ------------------------------------------------------------------------------------------- randomize vertices

RANDOMIZE_VERTICES_PARAMS = ("object", "name", "vertices", "amount", "normalFactor", "seed", "space")


def op_randomize_vertices(params):
    """Randomize vertices: each vertex moves a seeded random direction and distance, up to `amount` - Blender's
    Randomize Vertices (Transform menu). The same seed on the same mesh gives the same result.

    params:
      object (str)          required, a mesh
      vertices ([int])      the vertices to move; omitted, every vertex
      amount (float)        required, more than 0: the farthest a vertex moves (mesh units; world units with space
                            WORLD)
      normalFactor (float)  0-1, default 0: 0 moves in any direction, 1 only in or out along the vertex normal
                            (a flat grid's vertices then move straight up or down), between blends the two
      seed (int)            default 0
      space (str)           LOCAL (default) or WORLD, for amount
    THE DRAW, a design choice (not Blender's own generator, so the numbers differ from Blender's operator): Python's
    random.Random(seed), vertices in index order, five draws each - a direction from three normal draws, a sign for the
    normal, a distance amount x uniform(0, 1). mesh_filter RANDOM is the sculpt filter (along the normal, scaled by the
    mean edge length, masked by the sculpt mask). Counts do not change. Reply: verticesMoved, maxDisplacement and
    meanDisplacement (mesh units), counts before and after.
    """
    reject_unknown(params, RANDOMIZE_VERTICES_PARAMS, "randomize_vertices")
    obj = _mesh_target(params, "randomize_vertices")
    space = _space(params)
    amount = take_float(params, "amount", required=True)
    if not amount > 0.0:
        raise MifOpError("amount must be more than 0, got %g. %s" % (amount, _TAIL))
    nf = take_float(params, "normalFactor", default=0.0)
    if not 0.0 <= nf <= 1.0:
        raise MifOpError("normalFactor must be 0-1, got %g. %s" % (nf, _TAIL))
    seed = take_int(params, "seed", default=0)
    amt_l = _length(obj, amount, space, "amount")
    before = mesh_counts(obj)
    bm = _open(obj)
    try:
        verts = _elements(params, "vertices", bm.verts, "vertex", obj, required=False)
        every = verts is None
        if every:
            verts = list(bm.verts)
        if not verts:
            raise MifOpError("'%s' has no vertices. %s" % (obj.name, _TAIL))
        verts = sorted(verts, key=lambda v: v.index)
        rng = random.Random(seed)
        moves = []
        for v in verts:
            r = Vector((rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            dist = amt_l * rng.random()
            r = r.normalized() if r.length > 1e-12 else Vector((0.0, 0.0, 1.0))
            n = v.normal.normalized() if v.normal.length > 1e-12 else None
            d = r if n is None else r.lerp(n * sign, nf)
            if d.length < 1e-12:
                d = n * sign if n is not None else r
            step = d.normalized() * dist
            v.co = v.co + step
            moves.append(step.length)
        bm.normal_update()
        _commit(bm, obj)
        out = {"object": obj.name, "allVertices": every, "verticesMoved": sum(1 for m in moves if m > 0.0),
               "amount": amount, "normalFactor": nf, "seed": seed, "space": space, "units": "mesh",
               "maxDisplacement": round(max(moves), 6), "meanDisplacement": round(sum(moves) / len(moves), 6)}
    finally:
        bm.free()
    out["before"] = before
    out["after"] = mesh_counts(obj)
    out.update(shared_data_note(obj))
    return out


# ---------------------------------------------------------------------------------------------- mesh intersect

MESH_INTERSECT_PARAMS = ("object", "name", "faces", "mode", "separate", "solver", "threshold")
_INTERSECT_MODES = ("SELF", "OTHERS")
_INTERSECT_SEPARATE = ("NONE", "CUT", "ALL")


def _solver_word(asked):
    """This build's spelling of the solver: 3.6 to 4.4 say FAST, 5.x says FLOAT for the same one (measured)."""
    items = [i.identifier for i in bpy.ops.mesh.intersect.get_rna_type().properties["solver"].enum_items]
    if asked in items:
        return asked
    alias = {"FAST": "FLOAT", "FLOAT": "FAST"}.get(asked)
    if alias in items:
        return alias
    raise MifOpError("solver %s is not one this Blender has (%s). %s" % (asked, ", ".join(items), _TAIL))


def _run_intersect(obj, face_idx, mode, separate, solver, threshold):
    """Blender's mesh.intersect on a scratch object holding a copy of the mesh; the scratch mesh is returned (the
    caller frees it). The user's object, its mode and the view layer's selection are not touched."""
    me = obj.data.copy()
    tmp = bpy.data.objects.new("__mif_intersect", me)
    bpy.context.scene.collection.objects.link(tmp)
    vl = bpy.context.view_layer
    prev_active = vl.objects.active
    prev_sel = [o for o in bpy.context.selected_objects]
    ts = bpy.context.tool_settings
    prev_mode = tuple(ts.mesh_select_mode)
    try:
        # THE SELECTION IS SET THROUGH A BMESH, never MeshEdge.select / MeshVertex.select: on 5.0.1 writing
        # MeshEdge.select on a mesh with no .select_edge attribute yet crashes Blender (EXCEPTION_ACCESS_VIOLATION
        # in rna_MeshEdge_select_set, measured headless on a fresh from_pydata mesh)
        want = set(face_idx)
        sbm = bmesh.new()
        try:
            sbm.from_mesh(me)
            for elem in list(sbm.verts) + list(sbm.edges):
                elem.select = False
            for f in sbm.faces:
                f.select = False
            for f in sbm.faces:
                if f.index in want:
                    f.select_set(True)
            sbm.select_flush_mode()
            sbm.to_mesh(me)
        finally:
            sbm.free()
        for o in prev_sel:
            o.select_set(False)
        tmp.select_set(True)
        vl.objects.active = tmp
        bpy.ops.object.mode_set(mode="EDIT")
        ts.mesh_select_mode = (False, False, True)
        kw = {"mode": "SELECT" if mode == "SELF" else "SELECT_UNSELECT", "separate_mode": separate, "solver": solver}
        if threshold is not None:
            kw["threshold"] = threshold
        try:
            res = bpy.ops.mesh.intersect(**kw)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        if "FINISHED" not in res:
            raise MifOpError("Blender's intersect returned %s. %s" % (sorted(res), _TAIL))
        return me
    except Exception:
        bpy.data.meshes.remove(me)
        raise
    finally:
        try:
            ts.mesh_select_mode = prev_mode
        except Exception:  # noqa: BLE001 - restoring a UI preference must not hide the real error
            pass
        remove_objects([tmp])
        for o in prev_sel:
            try:
                o.select_set(True)
            except Exception:  # noqa: BLE001 - an object hidden since cannot be selected; nothing to restore
                pass
        vl.objects.active = prev_active


def op_mesh_intersect(params):
    """Intersect (knife): where a mesh's faces cross each other, the crossing line is cut into both, and nothing is
    deleted - Blender's Intersect (Knife). boolean_op is the one that keeps one side.

    params:
      object (str)      required, a mesh
      faces ([int])     the faces to cut (select_faces gives them); omitted, every face (mode SELF only)
      mode (str)        SELF (default: the faces cut against each other) or OTHERS (the faces against the rest of the
                        mesh - faces required, and not every face)
      separate (str)    NONE (default, a design choice: the cut is welded, so the surface stays one piece of
                        connected faces), CUT (each side's cut vertices kept apart - Blender's default) or ALL (every
                        piece separated at the cut) - Blender's own three
      solver (str)      EXACT (default) or FAST (5.x calls it FLOAT; either word is taken)
      threshold (float) FAST only: how close counts as touching, default Blender's 1e-6
    Run on a scratch copy of the mesh and copied in only when it changed something; the object's mode and the scene's
    selection are untouched, and the mesh's own element selection is cleared (Blender leaves nothing selected). Two
    unit-size quads crossing on a line, separate NONE: 8 -> 10 vertices, 5 -> 13 edges, 2 -> 4 faces. Reply: changed,
    cutPoints (vertices at positions the mesh did not have, up to 50), cutEdges (edges with both ends at such points,
    after the write), counts before and after.
    """
    reject_unknown(params, MESH_INTERSECT_PARAMS, "mesh_intersect")
    obj = _mesh_target(params, "mesh_intersect")
    mode = str(take(params, "mode", default="SELF", kind=str)).upper()
    if mode not in _INTERSECT_MODES:
        raise MifOpError("mode must be SELF or OTHERS, got %r. %s" % (mode, _TAIL))
    separate = str(take(params, "separate", default="NONE", kind=str)).upper()
    if separate not in _INTERSECT_SEPARATE:
        raise MifOpError("separate must be NONE, CUT or ALL, got %r. %s" % (separate, _TAIL))
    asked = str(take(params, "solver", default="EXACT", kind=str)).upper()
    if asked not in ("EXACT", "FAST", "FLOAT"):
        raise MifOpError("solver must be EXACT or FAST, got %r. %s" % (asked, _TAIL))
    threshold = take_float(params, "threshold", default=None)
    if threshold is not None:
        if asked == "EXACT":
            raise MifOpError("threshold is the FAST solver's; EXACT computes crossings exactly. %s" % _TAIL)
        if not 0.0 <= threshold <= 0.01:
            raise MifOpError("threshold must be 0-0.01, got %g. %s" % (threshold, _TAIL))
    solver = _solver_word(asked)
    before = mesh_counts(obj)
    me = obj.data
    if not len(me.polygons):
        raise MifOpError("'%s' has no faces to intersect. %s" % (obj.name, _TAIL))
    bm0 = _open(obj)
    try:
        faces = _elements(params, "faces", bm0.faces, "face", obj, required=False)
        face_idx = [f.index for f in faces] if faces is not None else [f.index for f in bm0.faces]
    finally:
        bm0.free()
    if mode == "OTHERS":
        if faces is None:
            raise MifOpError("mode OTHERS cuts the faces against the REST of the mesh - pass faces. %s" % _TAIL)
        if len(face_idx) == len(me.polygons):
            raise MifOpError("mode OTHERS needs faces outside the list to cut against, and every face is listed - "
                             "use mode SELF. %s" % _TAIL)
    from mathutils.kdtree import KDTree  # noqa: PLC0415 - here, not at the top: the offline mathutils stub has no kdtree
    old = KDTree(len(me.vertices))
    for v in me.vertices:
        old.insert(v.co, v.index)
    old.balance()
    old_n = len(me.vertices)
    try:
        res = _run_intersect(obj, face_idx, mode, separate, solver, threshold)
    except RuntimeError as exc:
        raise MifOpError("Blender would not intersect '%s': %s. %s" % (obj.name, str(exc).strip(), _TAIL))
    try:
        new_pts = set()
        for v in res.vertices:
            if old_n == 0 or old.find(v.co)[2] > 1e-6:
                new_pts.add(v.index)
        changed = bool(new_pts) or (len(res.vertices), len(res.edges), len(res.polygons)) != (
            before["verts"], before["edges"], before["faces"])
        out = {"object": obj.name, "mode": mode, "separate": separate, "solver": solver, "facesCut": len(face_idx),
               "changed": changed}
        if changed:
            bm = bmesh.new()
            try:
                bm.from_mesh(res)
                for elem in list(bm.verts) + list(bm.edges) + list(bm.faces):
                    elem.select = False
                bm.to_mesh(me)
            finally:
                bm.free()
            me.update()
            bpy.context.view_layer.update()
            pts, seen = [], set()
            for i in sorted(new_pts):
                key = tuple(round(c, 6) for c in me.vertices[i].co)
                if key not in seen:
                    seen.add(key)
                    pts.append(list(key))
            cut = [e.index for e in me.edges if e.vertices[0] in new_pts and e.vertices[1] in new_pts]
            out.update(cutPointCount=len(pts), cutPoints=pts[:50], cutEdges=cut[:500], cutEdgeCount=len(cut))
        else:
            out.update(cutPointCount=0, cutPoints=[], cutEdges=[], cutEdgeCount=0,
                       note="no faces cross - the mesh was not written")
    finally:
        bpy.data.meshes.remove(res)
    out["before"] = before
    out["after"] = mesh_counts(obj)
    out.update(shared_data_note(obj))
    return out


# ------------------------------------------------------------------------------------------ island ids attribute

ISLAND_IDS_ATTRIBUTE_PARAMS = ("object", "name", "attribute", "domain", "delimit", "overwrite")


def op_island_ids_attribute(params):
    """Write each connected piece of a mesh's number into an integer attribute - one id per face (or per vertex), the
    per-piece id a geometry-nodes setup or a shader's Attribute node reads by name.

    params:
      object (str)          required, a mesh
      attribute (str)       the attribute's name, default "island_id"
      domain (str)          FACE (default: faces joined through shared edges, as select_linked FACE walks) or POINT
                            (vertices joined through edges; a loose vertex is a piece of its own)
      delimit ([str])       FACE only: SEAM, SHARP, MATERIAL, UV - edges a piece does not cross (UV: the two faces put
                            different UVs on the edge, on the active UV map) - select_linked's own
      overwrite (bool)      write over an INT attribute of that name on that domain; default false refuses
    Ids are 0, 1, 2 ... in the order of each piece's lowest index (a design choice: the same mesh always numbers the
    same). Reply: islandCount, islands (id, faces, vertices, firstIndex - up to 50), the attribute read back (its count
    of each id, which must equal the walk's), counts.
    """
    reject_unknown(params, ISLAND_IDS_ATTRIBUTE_PARAMS, "island_ids_attribute")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    from .ops_common import require_editable
    require_editable(obj, "write an attribute on")
    name = take(params, "attribute", default="island_id", kind=str)
    if not name or name.startswith(".") or name in ("position", "material_index", "sharp_face", "sharp_edge"):
        raise MifOpError("attribute %r is a name Blender keeps for itself - pick another. %s" % (name, _TAIL))
    domain = str(take(params, "domain", default="FACE", kind=str)).upper()
    if domain in ("VERT", "VERTEX", "VERTICES"):
        domain = "POINT"
    if domain not in ("FACE", "POINT"):
        raise MifOpError("domain must be FACE or POINT, got %r. %s" % (domain, _TAIL))
    raw = params.get("delimit")
    delimit = []
    if raw is not None:
        if not isinstance(raw, (list, tuple)) or any(not isinstance(d, str) for d in raw):
            raise MifOpError("delimit is a list of %s, not %r. %s" % (", ".join(_DELIMITS), raw, _TAIL))
        delimit = sorted({d.upper() for d in raw})
        bad = [d for d in delimit if d not in _DELIMITS]
        if bad:
            raise MifOpError("delimit takes %s, not %s. %s" % (", ".join(_DELIMITS), ", ".join(bad), _TAIL))
        if delimit and domain != "FACE":
            raise MifOpError("delimit stops a piece at an edge between faces; a vertex on a seam belongs to the "
                             "faces on both sides, so it has no one id. Pass domain FACE. %s" % _TAIL)
    overwrite = take_bool(params, "overwrite", default=False)
    me = obj.data
    if name in me.uv_layers:
        raise MifOpError("'%s' is a UV map on '%s' - pick another attribute name. %s" % (name, obj.name, _TAIL))
    at = me.attributes.get(name)
    if at is not None:
        if not overwrite:
            raise MifOpError("'%s' already has an attribute '%s' (%s %s) - pass overwrite true, or another name. %s"
                             % (obj.name, name, at.domain, at.data_type, _TAIL))
        if at.domain != domain or at.data_type != "INT":
            raise MifOpError("'%s' is a %s %s attribute, and this writes INT on %s - remove or convert it first "
                             "(set_mesh_attribute). %s" % (name, at.domain, at.data_type, domain, _TAIL))
    if domain == "FACE" and not len(me.polygons):
        raise MifOpError("'%s' has no faces - pass domain POINT for its pieces by edges. %s" % (obj.name, _TAIL))
    if domain == "POINT" and not len(me.vertices):
        raise MifOpError("'%s' has no vertices. %s" % (obj.name, _TAIL))
    before = mesh_counts(obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        uv = bm.loops.layers.uv.active if "UV" in delimit else None
        if "UV" in delimit and uv is None:
            raise MifOpError("delimit UV reads the active UV map, and '%s' has none. %s" % (obj.name, _TAIL))
        seq = bm.faces if domain == "FACE" else bm.verts
        ids = [-1] * len(seq)
        rows = []
        for start in range(len(seq)):
            if ids[start] >= 0:
                continue
            k = len(rows)
            ids[start] = k
            stack, members = [start], []
            while stack:
                i = stack.pop()
                members.append(i)
                if domain == "FACE":
                    f = bm.faces[i]
                    for e in f.edges:
                        for g in e.link_faces:
                            if ids[g.index] >= 0:
                                continue
                            if (("SEAM" in delimit and e.seam) or ("SHARP" in delimit and not e.smooth)
                                    or ("MATERIAL" in delimit and f.material_index != g.material_index)
                                    or (uv is not None and _uv_split(e, f, g, uv))):
                                continue
                            ids[g.index] = k
                            stack.append(g.index)
                else:
                    v = bm.verts[i]
                    for e in v.link_edges:
                        o = e.other_vert(v)
                        if ids[o.index] < 0:
                            ids[o.index] = k
                            stack.append(o.index)
            if domain == "FACE":
                nverts = len({v.index for i in members for v in bm.faces[i].verts})
                rows.append({"id": k, "faces": len(members), "vertices": nverts, "firstIndex": start})
            else:
                nfaces = len({f.index for i in members for f in bm.verts[i].link_faces})
                rows.append({"id": k, "vertices": len(members), "faces": nfaces, "firstIndex": start})
    finally:
        bm.free()
    created = at is None
    if created:
        at = me.attributes.new(name, "INT", domain)
    at.data.foreach_set("value", ids)
    me.update()
    back = [0] * len(ids)
    me.attributes[name].data.foreach_get("value", back)
    per = {}
    for x in back:
        per[x] = per.get(x, 0) + 1
    size_key = "faces" if domain == "FACE" else "vertices"
    walk = {r["id"]: r[size_key] for r in rows}
    if back != ids or per != walk:
        raise MifOpError("the attribute '%s' was written and reads back different ids - Blender reported no error."
                         % name)
    big = max(rows, key=lambda r: (r[size_key], -r["id"]))
    out = {"object": obj.name, "attribute": name, "domain": domain, "dataType": "INT", "created": created,
           "delimit": delimit, "islandCount": len(rows), "islands": rows[:50], "islandsOmitted": max(0, len(rows) - 50),
           "largestIsland": {"id": big["id"], size_key: big[size_key]},
           "readBack": {"elements": len(back), "countPerId": {str(k): v for k, v in sorted(per.items())[:50]},
                        "matchesWalk": True},
           "before": before, "after": mesh_counts(obj)}
    out.update(shared_data_note(obj))
    return out


# ---------------------------------------------------------------------------------------------------- mesh diff

MESH_DIFF_PARAMS = ("object", "name", "other", "space", "evaluated", "tolerance", "limit")


def _mesh_snapshot(obj, evaluated, world):
    """Positions, edges, faces and attribute names of a mesh object (or of its modifier result), copied out so the
    evaluated mesh can be freed at once. Read only."""
    if evaluated:
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
    else:
        ev, me = None, obj.data
    try:
        mw = obj.matrix_world
        co = [(mw @ v.co) if world else v.co.copy() for v in me.vertices]
        edges = {tuple(sorted(e.vertices)) for e in me.edges}
        faces = [tuple(p.vertices) for p in me.polygons]
        attrs = sorted(a.name for a in me.attributes if not a.name.startswith("."))
        uvs = sorted(u.name for u in me.uv_layers)
    finally:
        if ev is not None:
            ev.to_mesh_clear()
    return {"co": co, "edges": edges, "faces": faces, "attrs": attrs, "uvs": uvs}


def _bounds(co):
    if not co:
        return None
    lo = [min(c[k] for c in co) for k in range(3)]
    hi = [max(c[k] for c in co) for k in range(3)]
    return {"min": _v3(lo), "max": _v3(hi), "size": _v3([h - l for h, l in zip(hi, lo)])}


def _nearest_gap(src, dst, tol):
    """For each point of src, the distance to the nearest point of dst: (how many are farther than tol, the largest)."""
    if not src:
        return 0, 0.0
    if not dst:
        return len(src), None
    from mathutils.kdtree import KDTree  # noqa: PLC0415 - here, not at the top: the offline mathutils stub has no kdtree
    tree = KDTree(len(dst))
    for i, c in enumerate(dst):
        tree.insert(c, i)
    tree.balance()
    far, worst = 0, 0.0
    for c in src:
        d = tree.find(c)[2]
        worst = max(worst, d)
        if d > tol:
            far += 1
    return far, worst


def op_mesh_diff(params):
    """Compare two meshes: their counts, whether their topology is the same, how far each vertex moved (matched by
    index when the vertex counts agree) and how far each mesh's vertices lie from the other's (by nearest point,
    always). Read only.

    params:
      object (str)        required, a mesh - the first (A), usually the edited one
      other (str)         required, a mesh - the second (B), usually the copy kept from before
      space (str)         LOCAL (default: each mesh's own coordinates, wherever the objects stand) or WORLD (their
                          transforms applied, so a moved object differs)
      evaluated (bool)    compare the modifier results instead of the meshes as authored (default false)
      tolerance (float)   the distance under which a vertex counts as unmoved, default 1e-6 (a design choice: float32
                          noise on a mesh a few units across); mesh or world units with space
      limit (int)         the most-moved vertices listed, 0-1000, default 20
    Reply: a and b (counts and bounds), identical, sameCounts, sameTopology (the same edges and faces by vertex index -
    null when the vertex counts differ), byIndex (moved, maxDistance, meanDistance of the moved, the largest moves with
    their delta), nearest (aToB and bToA: vertices with no vertex of the other within tolerance, and the largest such
    distance - the larger is the Hausdorff distance between the two vertex sets), attributes and UV maps only on one.
    """
    reject_unknown(params, MESH_DIFF_PARAMS, "mesh_diff")
    a_name = take(params, "object", "name", required=True, kind=str)
    b_name = take(params, "other", required=True, kind=str)
    a = get_object(a_name)
    b = get_object(b_name)
    for o in (a, b):
        if o.type != "MESH":
            raise MifOpError("'%s' is a %s; mesh_diff compares meshes. %s" % (o.name, o.type, _READ_TAIL))
    if a.name == b.name:
        raise MifOpError("object and other are both '%s' - name two objects. %s" % (a.name, _READ_TAIL))
    space = str(take(params, "space", default="LOCAL", kind=str)).upper()
    if space not in ("LOCAL", "WORLD"):
        raise MifOpError("space must be LOCAL or WORLD, got %r. %s" % (space, _READ_TAIL))
    evaluated = take_bool(params, "evaluated", default=False)
    tol = take_float(params, "tolerance", default=1e-6)
    if not tol >= 0.0:
        raise MifOpError("tolerance must be 0 or more. %s" % _READ_TAIL)
    limit = take_int(params, "limit", default=20)
    if not 0 <= limit <= 1000:
        raise MifOpError("limit must be 0-1000, got %d. %s" % (limit, _READ_TAIL))
    edit = [o.name for o in (a, b) if o.mode != "OBJECT"]
    if edit:
        raise MifOpError("%s in edit mode - the mesh data lags the edit until it leaves. %s"
                         % (", ".join("'%s' is" % n for n in edit), _READ_TAIL))
    world = space == "WORLD"
    sa = _mesh_snapshot(a, evaluated, world)
    sb = _mesh_snapshot(b, evaluated, world)
    ca = {"vertices": len(sa["co"]), "edges": len(sa["edges"]), "faces": len(sa["faces"])}
    cb = {"vertices": len(sb["co"]), "edges": len(sb["edges"]), "faces": len(sb["faces"])}
    same_counts = ca == cb
    out = {"a": dict(object=a.name, bounds=_bounds(sa["co"]), **ca),
           "b": dict(object=b.name, bounds=_bounds(sb["co"]), **cb),
           "space": space, "evaluated": evaluated, "tolerance": tol,
           "units": "world" if world else "mesh", "sameCounts": same_counts}
    moved_n = None
    if ca["vertices"] == cb["vertices"]:
        same_topo = sa["edges"] == sb["edges"] and sa["faces"] == sb["faces"]
        fb = set(tuple(sorted(f)) for f in sb["faces"])
        fa = set(tuple(sorted(f)) for f in sa["faces"])
        rows = []
        for i, (pa, pb) in enumerate(zip(sa["co"], sb["co"])):
            d = (pa - pb).length
            if d > tol:
                rows.append((d, i, pa - pb))
        moved_n = len(rows)
        rows.sort(key=lambda r: (-r[0], r[1]))
        out["sameTopology"] = same_topo
        out["topologyByIndex"] = {"edgesOnlyInA": len(sa["edges"] - sb["edges"]),
                                  "edgesOnlyInB": len(sb["edges"] - sa["edges"]),
                                  "facesOnlyInA": len(fa - fb), "facesOnlyInB": len(fb - fa)}
        out["byIndex"] = {"moved": moved_n,
                          "maxDistance": round(rows[0][0], 9) if rows else 0.0,
                          "meanDistance": round(sum(r[0] for r in rows) / len(rows), 9) if rows else 0.0,
                          "largest": [{"vertex": i, "distance": round(d, 9), "delta": _v3(dv, 9)}
                                      for d, i, dv in rows[:limit]]}
    else:
        out["sameTopology"] = None
        out["topologyByIndex"] = None
        out["byIndex"] = None
        out["byIndexNote"] = ("the vertex counts differ (%d and %d), so vertices cannot be matched by index; nearest "
                              "compares the two vertex sets by position" % (ca["vertices"], cb["vertices"]))
    fa_n, wa = _nearest_gap(sa["co"], sb["co"], tol)
    fb_n, wb = _nearest_gap(sb["co"], sa["co"], tol)
    out["nearest"] = {"aToB": {"farther": fa_n, "maxDistance": None if wa is None else round(wa, 9)},
                      "bToA": {"farther": fb_n, "maxDistance": None if wb is None else round(wb, 9)},
                      "hausdorff": None if wa is None or wb is None else round(max(wa, wb), 9)}
    out["attributesOnlyInA"] = sorted(set(sa["attrs"]) - set(sb["attrs"]))
    out["attributesOnlyInB"] = sorted(set(sb["attrs"]) - set(sa["attrs"]))
    out["uvMapsOnlyInA"] = sorted(set(sa["uvs"]) - set(sb["uvs"]))
    out["uvMapsOnlyInB"] = sorted(set(sb["uvs"]) - set(sa["uvs"]))
    out["identical"] = bool(same_counts and out["sameTopology"] and moved_n == 0)
    return out


OPS = {
    "bevel_vertices": op_bevel_vertices,
    "slide_vertices": op_slide_vertices,
    "randomize_vertices": op_randomize_vertices,
    "mesh_intersect": op_mesh_intersect,
    "island_ids_attribute": op_island_ids_attribute,
    "mesh_diff": op_mesh_diff,
}
