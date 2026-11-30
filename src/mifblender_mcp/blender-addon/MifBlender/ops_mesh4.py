"""Mesh geometry, finders and measures: a texture space set or frozen, vertices snapped to a grid or flattened onto
their plane, a per-element measure written as an attribute, elements found by an attribute's value, faces no outside
ray reaches removed, and a closed mesh split into convex collision hulls (2026-11-29).

WHAT THIS IS FOR. Each op is a job that was raw bpy before: Generated coordinates that stretch after an edit (the
texture space follows the bounds), a kit piece's vertices put back on its grid, a warped patch made flat, a valence or
curvature or surface distance as data a geometry-node tree or a material reads, the indices of the elements an
attribute marks, the walls a boolean or a generator leaves sealed inside a solid, and a concave prop's collision.

UNITS AND SPACE. snap_vertices_to_grid works in the space it is given (LOCAL, the mesh's own units, by default).
flatten_vertices, remove_interior_faces' areas, mesh_measure_attribute (WORLD by default) and the hull volumes are in
Blender units of the space named in the reply: lengths in units, areas in units squared, curvature in 1 / units
(mean) and 1 / units squared (Gaussian), dihedral angles in degrees. set_texture_space's location and size are the
data's own local units, as Blender stores them; size is the half-width of the box on each axis.

MESH AS AUTHORED. Every op reads and writes obj.data, the mesh before its modifiers, so the indices in a reply are the
ones the editing ops take. A mesh with shape keys is refused by the ops that move vertices (snap, flatten): the keys
would pull the base back.

DATA PATH. Reads go through obj.data (vertices / edges / polygons / loop_triangles / attributes) or a BMesh made for the
call and freed after it. Writes go to obj.data - vertex coordinates by foreach_set, attributes by attributes.new and
foreach_set, faces deleted through a BMesh written back with to_mesh - and each reply reads the result back off the
mesh, not off the plan. convex_decompose cuts closed copies of the mesh in a BMesh, makes each hull from POINTS ONLY
(ops_mesh._hull_mesh, create_collision_hull's builder) and audits each hull mesh as create_collision_hull does.
"""
import heapq
import math

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .ops_common import (MifOpError, edit_mode_stale, finite_floats, finite_int, get_object, mesh_counts,
                         reject_unknown, remove_objects, require_editable, rnd, shared_data_note, take, take_bool,
                         take_float, take_int)

_WRITE_TAIL = "NOTHING was changed."
_READ_TAIL = "NOTHING was measured."
_MADE_TAIL = "NOTHING was created."
_LIMIT_DEFAULT = 1024
_AXES = ("X", "Y", "Z")


# ----------------------------------------------------------------------------------------------------- shared helpers

def _limit(params, tail):
    limit = take_int(params, "limit", default=_LIMIT_DEFAULT)
    if limit < 0:
        raise MifOpError("limit caps how many indices come back, 0 for all of them; it cannot be negative (%d). The "
                         "count is always exact. %s" % (limit, tail))
    return limit


def _capped(items, limit):
    items = list(items)
    shown = items[:limit] if limit else items
    return shown, len(items) - len(shown)


def _vec3(raw, key, tail):
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("%s is [x, y, z], not %r. %s" % (key, raw, tail))
    return Vector(finite_floats(list(raw), key))


def _vertex_selection(params, obj, tail, weights=False):
    """(indices, weights or None, what chose them) from indices or vertexGroup; every vertex when neither is given."""
    me = obj.data
    n = len(me.vertices)
    raw = params.get("indices")
    gname = take(params, "vertexGroup", kind=str)
    if raw is not None and gname is not None:
        raise MifOpError("give indices or vertexGroup, not both - each chooses the vertices. %s" % tail)
    if raw is not None:
        if not isinstance(raw, (list, tuple)) or not raw:
            raise MifOpError("indices is a list of 1 or more vertex indices, not %r. %s" % (raw, tail))
        out = set()
        for i, v in enumerate(raw):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise MifOpError("indices[%d] is %r, not a vertex index. %s" % (i, v, tail))
            k = finite_int(v, "indices[%d]" % i)
            if not 0 <= k < n:
                raise MifOpError("indices[%d] is %d, out of range: '%s' has %d vertices. %s"
                                 % (i, k, obj.name, n, tail))
            out.add(k)
        return sorted(out), None, "indices"
    if gname is not None:
        g = obj.vertex_groups.get(gname)
        if g is None:
            raise MifOpError("'%s' has no vertex group %r. Its groups: %s. %s"
                             % (obj.name, gname, ", ".join(x.name for x in obj.vertex_groups[:30]) or "<none>", tail))
        w = {}
        for v in me.vertices:
            for ge in v.groups:
                if ge.group == g.index and ge.weight > 0.0:
                    w[v.index] = float(ge.weight)
        if not w:
            raise MifOpError("vertex group %r of '%s' holds no vertex above weight 0, so nothing is chosen. %s"
                             % (g.name, obj.name, tail))
        idx = sorted(w)
        return idx, ([w[i] for i in idx] if weights else None), "vertexGroup %s" % g.name
    return list(range(n)), None, "all"


def _no_shape_keys(obj, tail):
    if getattr(obj.data, "shape_keys", None) is not None:
        raise MifOpError("'%s' has shape keys, and this writes the base mesh only - the keys would pull it back. "
                         "Apply or remove them first. %s" % (obj.name, tail))


def _write_mesh(params, what):
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, what)
    return obj


def _coords(me):
    flat = [0.0] * (len(me.vertices) * 3)
    me.vertices.foreach_get("co", flat)
    return [Vector(flat[i:i + 3]) for i in range(0, len(flat), 3)]


def _world_bmesh(obj):
    """The mesh data as a BMesh in world space, faces flipped back under a mirrored transform, normals updated."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    if obj.matrix_world.determinant() < 0.0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bm.normal_update()
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()
    return bm


# ----------------------------------------------------------------------------------------------------- texture space

SET_TEXTURE_SPACE_PARAMS = ("object", "name", "auto", "location", "size", "copyFrom")


def _texspace_holder(obj):
    data = getattr(obj, "data", None)
    if data is None or not hasattr(data, "use_auto_texspace") or not hasattr(data, "texspace_location"):
        return None
    return data


def _texspace_read(data):
    return {"auto": bool(data.use_auto_texspace), "location": rnd(list(data.texspace_location)),
            "size": rnd(list(data.texspace_size))}


def op_set_texture_space(params):
    """Set or freeze the texture space of a mesh, curve, surface, text or metaball - the box Generated coordinates
    (and so every procedural texture on Generated) are measured in.

    WHY. While `auto` is on (Blender's default) the box follows the data's bounds, so a procedural pattern on
    Generated coordinates slides and stretches whenever the shape changes - a scaled edit, a vertex moved, a door
    opened by a shape. Turning it off FREEZES the box where it is, and a frozen box can be moved and sized by hand or
    copied from another object, so two parts of one prop read one pattern.

    params:
      object (str)          required: a MESH, CURVE, SURFACE, FONT (text) or META object
      auto (bool)           true: the box follows the bounds again; false: freeze it where the automatic one is now
                            (the data is evaluated first, so a stale box is not the one frozen)
      location [x, y, z]    the box's centre, in the data's own local units
      size [x, y, z]        the box's half-width on each axis, local units, each above 0 (a negative size mirrors the
                            pattern and a zero one has no reading; both are refused)
      copyFrom (str)        another object with a texture space: its location and size are copied, local units as
                            stored (so it lines up only where the two objects' transforms do)
    location, size and copyFrom turn auto off (a manual box is what they mean); auto:true with any of them is refused.
    Called with nothing but the object it reads and changes nothing. The data is shared by every object using it.
    Reply: before and after {auto, location, size}, read after the scene is evaluated, autoTurnedOff, and for a mesh
    generatedRange - the min and max Generated coordinate of its vertices on each axis (0 to 1 when the box fits the
    bounds) - with verticesOutside, the vertices outside 0-1 on any axis (a texture repeats or clamps there).
    """
    reject_unknown(params, SET_TEXTURE_SPACE_PARAMS, "set_texture_space")
    tail = _WRITE_TAIL
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    data = _texspace_holder(obj)
    if data is None:
        raise MifOpError("'%s' is a %s, which has no texture space - meshes, curves, surfaces, text and metaballs "
                         "have one. %s" % (obj.name, obj.type, tail))
    raw_auto = params.get("auto")
    auto = None if raw_auto is None else take_bool(params, "auto")
    loc = None if params.get("location") is None else _vec3(params.get("location"), "location", tail)
    size = None if params.get("size") is None else _vec3(params.get("size"), "size", tail)
    src_name = take(params, "copyFrom", kind=str)
    if size is not None and any(s <= 0.0 for s in size):
        raise MifOpError("size is the box's half-width on each axis and must be above 0 on all three, not %s - a "
                         "negative size mirrors the pattern and 0 has no Generated reading. %s"
                         % (rnd(list(size)), tail))
    src = None
    if src_name is not None:
        if loc is not None or size is not None:
            raise MifOpError("copyFrom gives the location and size; pass it alone, or pass location and size "
                             "without it. %s" % tail)
        src = get_object(src_name)
        if src is obj or getattr(src, "data", None) is data:
            raise MifOpError("copyFrom '%s' is this object's own data - there is nothing to copy. %s"
                             % (src.name, tail))
        if _texspace_holder(src) is None:
            raise MifOpError("copyFrom '%s' is a %s, which has no texture space. %s" % (src.name, src.type, tail))
    manual = loc is not None or size is not None or src is not None
    if auto is True and manual:
        raise MifOpError("auto:true makes the box follow the bounds, so a location, size or copyFrom would be "
                         "overwritten at once. Pass auto:false (or leave it out) with them. %s" % tail)
    if getattr(data, "library", None) is not None and getattr(data, "override_library", None) is None:
        raise MifOpError("'%s''s data is linked from another file and cannot be changed here. %s" % (obj.name, tail))
    if auto is not None or manual:
        require_editable(obj, "set the texture space of")
    # EVALUATED FIRST: an automatic box reads what the last evaluation computed, so a mesh edited since reads stale
    # until the depsgraph runs (measured on all five builds: a vertex moved, then me.update(), still read the old box).
    bpy.context.view_layer.update()
    before = _texspace_read(data)
    turned_off = False
    if src is not None:
        sdata = src.data
        bpy.context.view_layer.update()
        loc = Vector(sdata.texspace_location)
        size = Vector(sdata.texspace_size)
    if auto is not None or manual:
        if manual or auto is False:
            turned_off = bool(data.use_auto_texspace)
            data.use_auto_texspace = False
            if loc is not None:
                data.texspace_location = loc
            if size is not None:
                data.texspace_size = size
        else:
            data.use_auto_texspace = True
        bpy.context.view_layer.update()
    after = _texspace_read(data)
    out = {"object": obj.name, "data": data.name, "type": obj.type, "before": before, "after": after,
           "changed": before != after, "autoTurnedOff": turned_off,
           "copiedFrom": src.name if src is not None else None,
           "units": "the data's own local units; size is the half-width on each axis"}
    if obj.type == "MESH" and len(data.vertices):
        lo_box = Vector(data.texspace_location) - Vector(data.texspace_size)
        width = [2.0 * s for s in data.texspace_size]
        gen = [[(c[k] - lo_box[k]) / width[k] if width[k] else 0.0 for k in range(3)] for c in _coords(data)]
        out["generatedRange"] = {"min": rnd([min(g[k] for g in gen) for k in range(3)]),
                                 "max": rnd([max(g[k] for g in gen) for k in range(3)])}
        out["verticesOutside"] = sum(1 for g in gen if any(x < -1e-6 or x > 1.0 + 1e-6 for x in g))
    out.update(shared_data_note(obj))
    return out


# ----------------------------------------------------------------------------------------------------- snap to grid

SNAP_VERTICES_TO_GRID_PARAMS = ("object", "name", "step", "space", "origin", "axes", "indices", "vertexGroup",
                                "dryRun")
# A coordinate counts as on the grid within this share of the step (design choice: float32 holds about 7 digits, so a
# vertex 100 units out on a 0.01 grid can be 1e-5 off after the write).
_GRID_TOL = 1e-4


def op_snap_vertices_to_grid(params):
    """Round a mesh's vertices to a grid - every vertex, those listed, or a vertex group's - per axis, in local or
    world space: a kit piece put back on its module grid, a scan's corners made exact.

    params:
      object (str)          required, a mesh in object mode with no shape keys
      step                  the grid spacing: one number, or [x, y, z] per axis; each above 0
      space (str)           LOCAL (default: the mesh's own coordinates) or WORLD (the object's transform applied,
                            snapped, and taken back - a rotated object's vertices land on the WORLD grid)
      origin [x, y, z]      a point the grid passes through, in that space (default [0, 0, 0])
      axes [str]            which axes snap: any of X, Y, Z (default all three)
      indices [int] | vertexGroup (str)   the vertices (a group's members above weight 0); default every vertex
      dryRun (bool)         measure only
    Reply: verticesConsidered, verticesMoved, maxMove and meanMove (in that space's units), offGridAfter (vertices
    still more than 1e-4 of a step off the grid on a snapped axis, read back off the mesh) and maxResidual, and
    newlyCoincident: vertices that now share a position with another chosen vertex and did not before - snapping can
    land two on one point; clean_mesh mergeDistance or merge_vertices welds them.
    """
    reject_unknown(params, SNAP_VERTICES_TO_GRID_PARAMS, "snap_vertices_to_grid")
    tail = _WRITE_TAIL
    obj = _write_mesh(params, "snap the vertices of")
    raw = params.get("step")
    if raw is None:
        raise MifOpError("step is required: the grid spacing, one number or [x, y, z]. %s" % tail)
    if isinstance(raw, (list, tuple)):
        if len(raw) != 3:
            raise MifOpError("step is one number or [x, y, z], not %r. %s" % (raw, tail))
        step = finite_floats(list(raw), "step")
    else:
        step = [take_float(params, "step")] * 3
    if any(s <= 1e-9 for s in step):
        raise MifOpError("step must be above 0 on every axis (and above 1e-9), not %s. %s" % (rnd(step), tail))
    space = str(take(params, "space", default="LOCAL", kind=str)).upper()
    if space not in ("LOCAL", "WORLD"):
        raise MifOpError("space is LOCAL or WORLD, not %r. %s" % (space, tail))
    origin = Vector((0.0, 0.0, 0.0)) if params.get("origin") is None else _vec3(params.get("origin"), "origin", tail)
    raw_axes = take(params, "axes", default=list(_AXES), kind=list)
    axes = []
    for a in raw_axes:
        word = str(a).strip().upper()
        if word not in _AXES:
            raise MifOpError("axes takes X, Y and Z, not %r. %s" % (a, tail))
        if _AXES.index(word) not in axes:
            axes.append(_AXES.index(word))
    if not axes:
        raise MifOpError("axes is empty, so nothing would snap. %s" % tail)
    dry = take_bool(params, "dryRun", default=False)
    _no_shape_keys(obj, tail)
    idx, _w, chosen_by = _vertex_selection(params, obj, tail)
    mw = obj.matrix_world
    if space == "WORLD" and abs(mw.determinant()) < 1e-12:
        raise MifOpError("'%s' has zero scale on an axis, so a world grid has no local reading. %s" % (obj.name, tail))
    me = obj.data
    co = _coords(me)
    inv = mw.inverted_safe() if space == "WORLD" else None

    def to_space(c):
        return mw @ c if space == "WORLD" else c.copy()

    def snap(p):
        q = p.copy()
        for k in axes:
            q[k] = origin[k] + round((p[k] - origin[k]) / step[k]) * step[k]
        return q

    before_pos = {i: to_space(co[i]) for i in idx}
    planned = {i: snap(p) for i, p in before_pos.items()}
    moves = {i: (planned[i] - before_pos[i]).length for i in idx}
    # A MOVE UNDER A MILLIONTH OF THE STEP IS FLOAT NOISE, not a vertex off the grid (float32 holds 0.98 + 0.02 as
    # 0.99999998), so it is neither counted nor written.
    floor = 1e-6 * min(step[k] for k in axes)
    moved = [i for i in idx if moves[i] > floor]

    def coincident(pos):
        groups = {}
        for i, p in pos.items():
            groups.setdefault(tuple(round(x, 7) for x in p), []).append(i)
        return sum(len(g) - 1 for g in groups.values() if len(g) > 1)
    coin_before = coincident(before_pos)
    if not dry and moved:
        for i in moved:
            co[i] = (inv @ planned[i]) if inv is not None else planned[i]
        me.vertices.foreach_set("co", [x for c in co for x in c])
        me.update()
    after_co = _coords(me)
    after_pos = {i: to_space(after_co[i]) for i in idx} if not dry else planned
    residual = 0.0
    off = 0
    for i, p in after_pos.items():
        worst = max(abs(((p[k] - origin[k]) / step[k]) - round((p[k] - origin[k]) / step[k])) for k in axes)
        residual = max(residual, worst * max(step[k] for k in axes))
        if worst > _GRID_TOL:
            off += 1
    out = {"object": obj.name, "space": space, "step": rnd(step), "origin": rnd(list(origin)),
           "axes": [_AXES[k] for k in axes], "chosenBy": chosen_by, "dryRun": dry,
           "verticesConsidered": len(idx), "verticesMoved": len(moved),
           "maxMove": round(max(moves.values()), 9) if moves else 0.0,
           "meanMove": round(sum(moves[i] for i in moved) / len(moved), 9) if moved else 0.0,
           "offGridAfter": off, "maxResidual": round(residual, 9),
           "newlyCoincident": max(0, coincident(after_pos) - coin_before),
           "changed": bool(moved) and not dry}
    if out["newlyCoincident"]:
        out["coincidentNote"] = ("%d vertices now sit on a point another chosen vertex holds - clean_mesh mergeDistance "
                                 "or merge_vertices welds them" % out["newlyCoincident"])
    out.update(shared_data_note(obj))
    return out


# ----------------------------------------------------------------------------------------------------- flatten

FLATTEN_VERTICES_PARAMS = ("object", "name", "indices", "vertexGroup", "factor", "normal", "dryRun")


def _fit_plane(pts):
    """(centroid, unit normal, second-smallest spread) of the least-squares plane through world points."""
    import numpy as np   # noqa: PLC0415 - Blender ships numpy; only this fit needs it
    arr = np.array([tuple(p) for p in pts], dtype=float)
    c = arr.mean(axis=0)
    w, vecs = np.linalg.eigh(np.cov((arr - c).T, bias=True))
    n = Vector(tuple(float(x) for x in vecs[:, 0])).normalized()
    return Vector(tuple(float(x) for x in c)), n, float(w[1])


def _plane_stats(pts, point, normal):
    d = [abs((p - point).dot(normal)) for p in pts]
    return {"rms": round(math.sqrt(sum(x * x for x in d) / len(d)), 9), "maxDistance": round(max(d), 9)}


def op_flatten_vertices(params):
    """Flatten vertices onto one plane - their least-squares best fit, or a plane through their centre with a given
    normal - by a factor: a warped patch, a wall that drifted, a cap that should be flat (LoopTools' Flatten).

    make_faces_planar flattens each face onto ITS OWN plane; this puts every chosen vertex onto ONE plane.

    params:
      object (str)              required, a mesh in object mode with no shape keys
      indices [int] | vertexGroup (str)   the vertices (at least 3); a group's weight scales each vertex's move.
                                Default every vertex
      factor (float)            0-1 (default 1): how far each vertex moves toward the plane
      normal [x, y, z]          WORLD: use the plane through the vertices' centre with this normal instead of fitting
      dryRun (bool)             measure only
    The plane is fitted in WORLD space (the object's transform applied), so a scaled object is flattened onto the plane
    it shows. Refused: fewer than 3 vertices, points on one line (no plane to fit), a zero normal.
    Reply: plane {point, normal, fitted} in world units, before and after {rms, maxDistance} of the chosen vertices
    from the plane (after is read back off the mesh), verticesMoved, maxMove.
    """
    reject_unknown(params, FLATTEN_VERTICES_PARAMS, "flatten_vertices")
    tail = _WRITE_TAIL
    obj = _write_mesh(params, "flatten the vertices of")
    factor = take_float(params, "factor", default=1.0)
    if not 0.0 < factor <= 1.0:
        raise MifOpError("factor is above 0 and at most 1 (how far toward the plane), not %r. %s" % (factor, tail))
    given_n = None if params.get("normal") is None else _vec3(params.get("normal"), "normal", tail)
    if given_n is not None and given_n.length < 1e-12:
        raise MifOpError("normal [0, 0, 0] has no direction. %s" % tail)
    dry = take_bool(params, "dryRun", default=False)
    _no_shape_keys(obj, tail)
    idx, weights, chosen_by = _vertex_selection(params, obj, tail, weights=True)
    if len(idx) < 3:
        raise MifOpError("%d vertex(es) chosen; a plane needs at least 3. %s" % (len(idx), tail))
    mw = obj.matrix_world
    if abs(mw.determinant()) < 1e-12:
        raise MifOpError("'%s' has zero scale on an axis, so a world plane has no local reading. %s"
                         % (obj.name, tail))
    me = obj.data
    co = _coords(me)
    pts = [mw @ co[i] for i in idx]
    centre, normal, spread = _fit_plane(pts)
    span = max((max(p[k] for p in pts) - min(p[k] for p in pts)) for k in range(3)) or 1.0
    fitted = given_n is None
    if fitted and spread <= (span * 1e-7) ** 2:
        raise MifOpError("the %d chosen vertices lie on one line (or one point), so no plane fits them. Pass normal to "
                         "choose one. %s" % (len(idx), tail))
    if given_n is not None:
        normal = given_n.normalized()
    before = _plane_stats(pts, centre, normal)
    inv = mw.inverted_safe()
    new_world = []
    for k, p in enumerate(pts):
        w = 1.0 if weights is None else weights[k]
        new_world.append(p - normal * ((p - centre).dot(normal) * factor * w))
    moves = [(a - b).length for a, b in zip(new_world, pts)]
    moved = [i for i, m in zip(idx, moves) if m > 1e-12]
    if not dry and moved:
        for i, p in zip(idx, new_world):
            co[i] = inv @ p
        me.vertices.foreach_set("co", [x for c in co for x in c])
        me.update()
    after_pts = [mw @ c for c in (_coords(me) if not dry else co)]
    after_pts = [after_pts[i] for i in idx] if not dry else new_world
    out = {"object": obj.name, "chosenBy": chosen_by, "dryRun": dry, "factor": factor,
           "plane": {"point": rnd(list(centre)), "normal": rnd(list(normal)), "fitted": fitted, "space": "WORLD"},
           "vertices": len(idx), "verticesMoved": len(moved), "maxMove": round(max(moves), 9),
           "before": before, "after": _plane_stats(after_pts, centre, normal), "changed": bool(moved) and not dry}
    out.update(shared_data_note(obj))
    return out


# ----------------------------------------------------------------------------------------------------- measure

MESH_MEASURE_ATTRIBUTE_PARAMS = ("object", "name", "metric", "attribute", "seeds", "space", "replace")
_METRICS = {
    # metric: (domain, data type, unit)
    "VALENCE": ("POINT", "INT", "edges"),
    "SIDES": ("FACE", "INT", "corners"),
    "EDGE_LENGTH": ("EDGE", "FLOAT", "units"),
    "FACE_AREA": ("FACE", "FLOAT", "units^2"),
    "DIHEDRAL": ("EDGE", "FLOAT", "degrees"),
    "MEAN_CURVATURE": ("POINT", "FLOAT", "1/units"),
    "GAUSSIAN_CURVATURE": ("POINT", "FLOAT", "1/units^2"),
    "GEODESIC": ("POINT", "FLOAT", "units"),
}
_RESERVED_ATTRS = ("position", "material_index", "sharp_face", "sharp_edge", "crease", "crease_vert", "crease_edge",
                   "bevel_weight_vert", "bevel_weight_edge", "normal", "id", "radius", "shade_smooth",
                   "custom_normal")


def _attr_name_refusal(me, name, replace, tail):
    """Why `name` cannot be written, or None. A UV map, a colour attribute, a built-in or a dot name is never
    overwritten; an existing generic attribute is overwritten only with replace."""
    if not name or len(name) > 63:
        return "attribute names are 1-63 characters, not %r" % name
    if name.startswith(".") or name in _RESERVED_ATTRS:
        return "%r is a name Blender keeps for its own data" % name
    if name in me.uv_layers.keys():
        return "%r is a UV map of this mesh" % name
    if name in me.color_attributes.keys():
        return "%r is a colour attribute of this mesh (set_vertex_color writes those)" % name
    if me.attributes.get(name) is not None and not replace:
        return "the mesh already has an attribute %r - pass replace:true to overwrite it" % name
    return None


def _cot(a, b):
    c = a.cross(b).length
    return a.dot(b) / c if c > 1e-30 else 0.0


def _measure(bm, metric, seeds):
    """(values per element, extra reply fields) of one metric on a BMesh whose coordinates are already in the space
    asked for."""
    extra = {}
    if metric == "VALENCE":
        vals = [len(v.link_edges) for v in bm.verts]
        hist = {}
        for x in vals:
            hist[x] = hist.get(x, 0) + 1
        interior = [v for v in bm.verts if v.link_faces and not v.is_boundary]
        extra["histogram"] = {str(k): hist[k] for k in sorted(hist)}
        extra["poles"] = sum(1 for v in interior if len(v.link_edges) != 4)
        extra["polesNote"] = "an interior vertex with other than 4 edges (a quad mesh's poles)"
        return vals, extra
    if metric == "SIDES":
        vals = [len(f.verts) for f in bm.faces]
        hist = {}
        for x in vals:
            hist[x] = hist.get(x, 0) + 1
        extra["histogram"] = {str(k): hist[k] for k in sorted(hist)}
        return vals, extra
    if metric == "EDGE_LENGTH":
        return [e.calc_length() for e in bm.edges], extra
    if metric == "FACE_AREA":
        vals = [f.calc_area() for f in bm.faces]
        extra["totalArea"] = round(sum(vals), 9)
        return vals, extra
    if metric == "DIHEDRAL":
        vals, odd = [], 0
        for e in bm.edges:
            if len(e.link_faces) == 2:
                vals.append(math.degrees(e.calc_face_angle_signed(0.0)))
            else:
                vals.append(0.0)
                odd += 1
        extra["edgesNotBetweenTwoFaces"] = odd
        extra["signNote"] = "positive where the surface folds outward (convex), negative inward; 0 on a flat edge"
        return vals, extra
    if metric == "GEODESIC":
        n = len(bm.verts)
        dist = [None] * n
        heap = [(0.0, s) for s in seeds]
        for s in seeds:
            dist[s] = 0.0
        heapq.heapify(heap)
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i]:
                continue
            v = bm.verts[i]
            for e in v.link_edges:
                j = e.other_vert(v).index
                nd = d + e.calc_length()
                if dist[j] is None or nd < dist[j] - 1e-15:
                    dist[j] = nd
                    heapq.heappush(heap, (nd, j))
        reached = [x for x in dist if x is not None]
        far = max(range(n), key=lambda k: -1.0 if dist[k] is None else dist[k])
        extra.update({"seeds": list(seeds), "reached": len(reached), "unreached": n - len(reached),
                      "maxDistance": round(max(reached), 9), "farthestVertex": far,
                      "unreachedNote": "a vertex on a piece no seed is joined to holds -1"})
        return [(-1.0 if x is None else x) for x in dist], extra
    # CURVATURE: cotangent Laplacian (mean) and angle defect (Gaussian), each over the barycentric area - a third of
    # the triangles around the vertex. Boundary vertices hold 0 and are counted.
    tris = bm.calc_loop_triangles()
    n = len(bm.verts)
    area = [0.0] * n
    angle = [0.0] * n
    lap = [Vector((0.0, 0.0, 0.0)) for _ in range(n)]
    nrm = [Vector((0.0, 0.0, 0.0)) for _ in range(n)]
    for t in tris:
        vs = [lp.vert for lp in t]
        p = [v.co for v in vs]
        ids = [v.index for v in vs]
        fn = (p[1] - p[0]).cross(p[2] - p[0])
        a3 = fn.length / 6.0
        for k in range(3):
            i, j = ids[k], ids[(k + 1) % 3]
            pi, pj, pm = p[k], p[(k + 1) % 3], p[(k + 2) % 3]
            area[i] += a3
            nrm[i] += fn
            u, w = pj - pi, pm - pi
            if u.length > 1e-30 and w.length > 1e-30:
                angle[i] += u.angle(w)
            # the angle at m is opposite edge (i, j)
            c = _cot(pi - pm, pj - pm)
            lap[i] += (pj - pi) * c
            lap[j] += (pi - pj) * c
    boundary = [v.is_boundary or not v.link_faces or not all(e.is_manifold for e in v.link_edges) for v in bm.verts]
    vals = []
    for i in range(n):
        if boundary[i] or area[i] <= 1e-30:
            vals.append(0.0)
            continue
        if metric == "GAUSSIAN_CURVATURE":
            vals.append((2.0 * math.pi - angle[i]) / area[i])
        else:
            delta = lap[i] / (2.0 * area[i])
            nn = nrm[i].normalized() if nrm[i].length > 1e-30 else Vector((0.0, 0.0, 0.0))
            vals.append(-delta.dot(nn) / 2.0)
    extra["boundaryVertices"] = sum(1 for b in boundary if b)
    if metric == "GAUSSIAN_CURVATURE":
        total = sum(2.0 * math.pi - angle[i] for i in range(n) if not boundary[i] and area[i] > 1e-30)
        chi = len(bm.verts) - len(bm.edges) + len(bm.faces)
        extra.update({"totalAngleDefect": round(total, 9), "eulerCharacteristic": chi,
                      "twoPiChi": round(2.0 * math.pi * chi, 9),
                      "defectNote": "on a closed mesh the angle defects add up to 2 pi x the Euler characteristic "
                                    "(Descartes), whatever the shape - a check on the mesh, not on the measure"})
    else:
        extra["signNote"] = "positive where the surface bulges outward (a sphere of radius r reads about 1/r)"
    return vals, extra


def op_mesh_measure_attribute(params):
    """Measure every vertex, edge or face of a mesh and write the figure as a named attribute - valence, face sides,
    edge length, face area, dihedral angle, mean or Gaussian curvature, or the distance along the surface from seed
    vertices - the data a geometry-node tree, a material's Attribute node or select_by_attribute reads.

    params:
      object (str)         required, a mesh in object mode
      metric (str)         VALENCE (vertex, INT: edges at it) | SIDES (face, INT: corners) | EDGE_LENGTH (edge) |
                           FACE_AREA (face) | DIHEDRAL (edge, degrees: + convex, - concave, 0 flat or not between two
                           faces) | MEAN_CURVATURE (vertex, 1/units, + convex: the cotangent Laplacian) |
                           GAUSSIAN_CURVATURE (vertex, 1/units^2: the angle defect) | GEODESIC (vertex: the shortest
                           path along edges from the nearest seed; -1 where no seed reaches)
      attribute (str)      the attribute written, default mif_<metric in lower case>
      seeds [int]          GEODESIC: the vertices the distance starts from (required for it, refused otherwise)
      space (str)          WORLD (default: the object's transform applied) or LOCAL - for the lengths, areas, angles
                           and curvatures
      replace (bool)       overwrite an existing generic attribute of that name (default false: refused). A UV map,
                           a colour attribute or one of Blender's own names is never overwritten
    Curvatures are 0 on boundary and non-manifold vertices (boundaryVertices counts them); mean edge length per vertex
    is retopo_density_map's. Reply: the attribute read back off the mesh {name, requestedName, domain, dataType,
    count, min, max, mean}, the metric's unit and space, and per metric: a histogram (VALENCE, SIDES), poles,
    totalArea, edgesNotBetweenTwoFaces, totalAngleDefect with eulerCharacteristic and twoPiChi, or reached,
    unreached, maxDistance and farthestVertex.
    """
    reject_unknown(params, MESH_MEASURE_ATTRIBUTE_PARAMS, "mesh_measure_attribute")
    tail = _WRITE_TAIL
    obj = _write_mesh(params, "write an attribute on")
    metric = str(take(params, "metric", required=True, kind=str)).strip().upper()
    if metric not in _METRICS:
        raise MifOpError("metric is one of %s, not %r. (Mean edge length per vertex is retopo_density_map's.) %s"
                         % (", ".join(_METRICS), metric, tail))
    domain, dtype, unit = _METRICS[metric]
    name = take(params, "attribute", default="mif_" + metric.lower(), kind=str)
    replace = take_bool(params, "replace", default=False)
    space = str(take(params, "space", default="WORLD", kind=str)).upper()
    if space not in ("WORLD", "LOCAL"):
        raise MifOpError("space is WORLD or LOCAL, not %r. %s" % (space, tail))
    me = obj.data
    raw_seeds = params.get("seeds")
    seeds = None
    if metric == "GEODESIC":
        if not isinstance(raw_seeds, (list, tuple)) or not raw_seeds:
            raise MifOpError("GEODESIC needs seeds: a list of 1 or more vertex indices the distance starts from. %s"
                             % tail)
        seeds = []
        for i, v in enumerate(raw_seeds):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise MifOpError("seeds[%d] is %r, not a vertex index. %s" % (i, v, tail))
            k = finite_int(v, "seeds[%d]" % i)
            if not 0 <= k < len(me.vertices):
                raise MifOpError("seeds[%d] is %d, out of range: '%s' has %d vertices. %s"
                                 % (i, k, obj.name, len(me.vertices), tail))
            if k not in seeds:
                seeds.append(k)
    elif raw_seeds is not None:
        raise MifOpError("seeds is read by metric GEODESIC only; %s has no starting point. %s" % (metric, tail))
    why = _attr_name_refusal(me, name, replace, tail)
    if why:
        raise MifOpError("%s. %s" % (why, tail))
    count = {"POINT": len(me.vertices), "EDGE": len(me.edges), "FACE": len(me.polygons)}[domain]
    if not count:
        raise MifOpError("'%s' has no %s to measure. %s" % (obj.name, {"POINT": "vertices", "EDGE": "edges",
                                                                        "FACE": "faces"}[domain], tail))
    if metric in ("MEAN_CURVATURE", "GAUSSIAN_CURVATURE", "DIHEDRAL", "FACE_AREA") and not len(me.polygons):
        raise MifOpError("'%s' has no faces, so %s has nothing to read. %s" % (obj.name, metric, tail))
    if space == "WORLD" and abs(obj.matrix_world.determinant()) < 1e-12:
        raise MifOpError("'%s' has zero scale on an axis, so its world shape is flat. Use space LOCAL. %s"
                         % (obj.name, tail))
    if space == "WORLD":
        bm = _world_bmesh(obj)
    else:
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.normal_update()
        for seq in (bm.verts, bm.edges, bm.faces):
            seq.ensure_lookup_table()
            seq.index_update()
    try:
        vals, extra = _measure(bm, metric, seeds)
    finally:
        bm.free()
    old = me.attributes.get(name)
    replaced = old is not None
    if old is not None:
        me.attributes.remove(old)
    attr = me.attributes.new(name, dtype, domain)
    # _measure answers ints for the INT metrics and floats for the rest - computed here, not taken from the caller
    attr.data.foreach_set("value", list(vals))
    me.update()
    attr = me.attributes.get(attr.name)
    back = [0] * len(attr.data) if dtype == "INT" else [0.0] * len(attr.data)
    attr.data.foreach_get("value", back)
    out = {"object": obj.name, "metric": metric, "space": space, "unit": unit, "replaced": replaced,
           "attribute": {"name": attr.name, "requestedName": name, "domain": attr.domain, "dataType": attr.data_type,
                         "count": len(back), "min": round(min(back), 9), "max": round(max(back), 9),
                         "mean": round(sum(back) / len(back), 9)}}
    out.update(extra)
    out.update(shared_data_note(obj))
    return out


# ----------------------------------------------------------------------------------------------------- find by value

SELECT_BY_ATTRIBUTE_PARAMS = ("object", "name", "attribute", "domain", "equals", "min", "max", "component",
                              "tolerance", "invert", "limit")
# data type: (foreach key, components)
_ATTR_READ = {"FLOAT": ("value", 1), "INT": ("value", 1), "INT8": ("value", 1), "BOOLEAN": ("value", 1),
              "FLOAT_VECTOR": ("vector", 3), "FLOAT2": ("vector", 2), "FLOAT4": ("vector", 4),
              "FLOAT_COLOR": ("color", 4), "BYTE_COLOR": ("color", 4), "INT32_2D": ("value", 2),
              "INT16_2D": ("value", 2), "QUATERNION": ("value", 4)}
_DOMAIN_WORDS = {"VERT": "POINT", "EDGE": "EDGE", "FACE": "FACE", "CORNER": "CORNER"}
_SIZE_OF = {"POINT": "vertices", "EDGE": "edges", "FACE": "polygons", "CORNER": "loops"}


def _attr_values(attr):
    """One value per element: a float for one component, a tuple for several. Read off the attribute's data."""
    key, ncomp = _ATTR_READ[attr.data_type]
    flat = [0.0] * (len(attr.data) * ncomp)
    attr.data.foreach_get(key, flat)
    if ncomp == 1:
        return [float(x) for x in flat], 1
    return [tuple(float(x) for x in flat[i:i + ncomp]) for i in range(0, len(flat), ncomp)], ncomp


def _members(me, src, dst):
    """For each dst element: (rule, list of src element indices that decide it)."""
    if src == dst:
        return "its", None
    if src == "POINT":
        if dst == "EDGE":
            return "every", [list(e.vertices) for e in me.edges]
        if dst == "FACE":
            return "every", [list(p.vertices) for p in me.polygons]
        return "its", [[lp.vertex_index] for lp in me.loops]
    if src == "EDGE":
        if dst == "FACE":
            return "every", [[me.loops[li].edge_index for li in p.loop_indices] for p in me.polygons]
        if dst == "CORNER":
            return "its", [[lp.edge_index] for lp in me.loops]
        out = [[] for _ in me.vertices]
        for e in me.edges:
            for v in e.vertices:
                out[v].append(e.index)
        return "any", out
    if src == "FACE":
        if dst == "CORNER":
            out = [[] for _ in me.loops]
            for p in me.polygons:
                for li in p.loop_indices:
                    out[li].append(p.index)
            return "its", out
        if dst == "EDGE":
            out = [[] for _ in me.edges]
            for p in me.polygons:
                for li in p.loop_indices:
                    out[me.loops[li].edge_index].append(p.index)
            return "any", out
        out = [[] for _ in me.vertices]
        for p in me.polygons:
            for v in p.vertices:
                out[v].append(p.index)
        return "any", out
    # CORNER
    if dst == "FACE":
        return "every", [list(p.loop_indices) for p in me.polygons]
    if dst == "EDGE":
        out = [[] for _ in me.edges]
        for lp in me.loops:
            out[lp.edge_index].append(lp.index)
        return "any", out
    out = [[] for _ in me.vertices]
    for lp in me.loops:
        out[lp.vertex_index].append(lp.index)
    return "any", out


def op_select_by_attribute(params):
    """Find the vertices, edges, faces or face corners whose attribute value equals a value, or lies in a range - the
    elements a geometry-node tree, a bake or mesh_measure_attribute marked. Read-only: indices for the editing ops.

    params:
      object (str)          required, a mesh
      attribute (str)       the attribute's name (any of the mesh's attributes, Blender's own included)
      equals                the value: a number, true/false for a BOOLEAN, or a list of one number per component
      min / max (float)     an inclusive range (either end alone is open on the other); not with equals
      component             which component of a vector, colour or 2D attribute is tested: 0, 1, 2, 3 or LENGTH.
                            Required for those types unless equals is the whole list
      tolerance (float)     how far a FLOAT may be from equals and still match (default 1e-6); integers and booleans
                            match exactly
      domain (str)          VERT, EDGE, FACE or CORNER: the indices answered, default the attribute's own. From
                            vertices an edge or face matches when EVERY vertex does (as select_by_vertex_group); toward
                            vertices (and from faces to edges) an element matches when ANY element touching it does; a
                            corner takes its own vertex's, edge's or face's
      invert (bool)         the elements that do NOT match
      limit (int)           indices listed, default 1024, 0 for all (the count is always exact)
    STRING and matrix attributes are refused by name. Reply: count, indices, indicesOmitted, the attribute {name,
    domain, dataType}, the answer's domain and rule (its / every / any), sourceMatched (elements of the attribute's own
    domain that matched) and matchedRange (the smallest and largest tested value among them).
    """
    reject_unknown(params, SELECT_BY_ATTRIBUTE_PARAMS, "select_by_attribute")
    tail = _READ_TAIL
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "MESH":
        raise MifOpError("'%s' is a %s; select_by_attribute reads a mesh. %s" % (obj.name, obj.type, tail))
    me = obj.data
    name = take(params, "attribute", required=True, kind=str)
    attr = me.attributes.get(name)
    if attr is None:
        raise MifOpError("'%s' has no attribute %r. Its attributes: %s. %s"
                         % (obj.name, name, ", ".join(a.name for a in me.attributes if not a.name.startswith("."))
                            or "<none>", tail))
    if attr.data_type not in _ATTR_READ:
        raise MifOpError("%r is a %s attribute, which this finder does not compare (it reads numbers, booleans, "
                         "vectors and colours). %s" % (attr.name, attr.data_type, tail))
    raw_dom = take(params, "domain", kind=str)
    if raw_dom is None:
        dst = attr.domain
    else:
        word = raw_dom.strip().upper()
        if word not in _DOMAIN_WORDS:
            raise MifOpError("domain is VERT, EDGE, FACE or CORNER (POINT is VERT here), not %r. %s" % (raw_dom, tail))
        dst = _DOMAIN_WORDS[word]
    has_eq = params.get("equals") is not None
    lo = take_float(params, "min")
    hi = take_float(params, "max")
    if has_eq and (lo is not None or hi is not None):
        raise MifOpError("give equals, or a range with min / max - not both. %s" % tail)
    if not has_eq and lo is None and hi is None:
        raise MifOpError("give equals (a value) or min / max (a range) to compare the attribute with. %s" % tail)
    if lo is not None and hi is not None and hi < lo:
        raise MifOpError("max %g is below min %g - nothing can match. %s" % (hi, lo, tail))
    tol = take_float(params, "tolerance", default=1e-6)
    if tol < 0.0:
        raise MifOpError("tolerance cannot be negative (%g). %s" % (tol, tail))
    invert = take_bool(params, "invert", default=False)
    limit = _limit(params, tail)
    _key, ncomp = _ATTR_READ[attr.data_type]
    raw_comp = params.get("component")
    comp = None
    if raw_comp is not None:
        if ncomp == 1:
            raise MifOpError("component picks a part of a vector or colour, and %r is a %s with one value. %s"
                             % (attr.name, attr.data_type, tail))
        if isinstance(raw_comp, str) and raw_comp.strip().upper() == "LENGTH":
            comp = "LENGTH"
        elif isinstance(raw_comp, bool) or not isinstance(raw_comp, (int, float)):
            raise MifOpError("component is 0 to %d or LENGTH, not %r. %s" % (ncomp - 1, raw_comp, tail))
        else:
            comp = finite_int(raw_comp, "component")
            if not 0 <= comp < ncomp:
                raise MifOpError("component is 0 to %d for a %s, not %d. %s" % (ncomp - 1, attr.data_type, comp, tail))
    eq = params.get("equals")
    whole = False
    if has_eq:
        if isinstance(eq, (list, tuple)):
            if comp is not None or ncomp == 1 or len(eq) != ncomp:
                raise MifOpError("a list for equals is the whole value of a %d-component attribute, without component "
                                 "(%r is a %s). %s" % (ncomp, attr.name, attr.data_type, tail))
            eq = finite_floats(list(eq), "equals")
            whole = True
        elif attr.data_type == "BOOLEAN":
            if not isinstance(eq, bool):
                raise MifOpError("%r is a BOOLEAN: equals is true or false, not %r. %s" % (attr.name, eq, tail))
            eq = 1.0 if eq else 0.0
        else:
            if isinstance(eq, bool) or not isinstance(eq, (int, float)):
                raise MifOpError("equals is a number here, not %r. %s" % (eq, tail))
            eq = take_float(params, "equals")
    if ncomp > 1 and comp is None and not whole:
        raise MifOpError("%r is a %s (%d components): pass component (0 to %d or LENGTH), or equals as the whole "
                         "list. %s" % (attr.name, attr.data_type, ncomp, ncomp - 1, tail))
    exact = attr.data_type in ("INT", "INT8", "BOOLEAN", "INT32_2D", "INT16_2D")
    t = 0.0 if exact else tol
    vals, _n = _attr_values(attr)

    def tested(v):
        if ncomp == 1 or whole:
            return v
        if comp == "LENGTH":
            return math.sqrt(sum(x * x for x in v))
        return v[comp]

    def hit(v):
        x = tested(v)
        if whole:
            return all(abs(a - b) <= t for a, b in zip(x, eq))
        if has_eq:
            return abs(x - eq) <= t
        return (lo is None or x >= lo) and (hi is None or x <= hi)
    src_hit = [hit(v) for v in vals]
    matched_vals = [tested(v) for v, h in zip(vals, src_hit) if h and not whole]
    rule, members = _members(me, attr.domain, dst)
    if members is None:
        dst_hit = src_hit
    elif rule == "every":
        dst_hit = [bool(m) and all(src_hit[k] for k in m) for m in members]
    else:
        dst_hit = [any(src_hit[k] for k in m) for m in members]
    if invert:
        dst_hit = [not h for h in dst_hit]
    found = [i for i, h in enumerate(dst_hit) if h]
    shown, omitted = _capped(found, limit)
    out = {"object": obj.name, "attribute": {"name": attr.name, "domain": attr.domain, "dataType": attr.data_type},
           "domain": {"POINT": "VERT"}.get(dst, dst), "rule": rule, "invert": invert,
           "test": {"equals": eq if has_eq else None, "min": lo, "max": hi, "component": comp,
                    "tolerance": t},
           "sourceElements": len(vals), "sourceMatched": sum(1 for h in src_hit if h),
           "matchedRange": ([round(min(matched_vals), 9), round(max(matched_vals), 9)] if matched_vals else None),
           "count": len(found), "indices": shown, "indicesReturned": len(shown), "indicesOmitted": omitted}
    out.update(edit_mode_stale(obj))
    return out


# ----------------------------------------------------------------------------------------------------- interior faces

REMOVE_INTERIOR_FACES_PARAMS = ("object", "name", "rays", "samples", "dryRun", "limit")
# Rays closer than this to a face's own plane are skipped (design choice: a grazing ray starts inside the face's
# neighbours as often as outside them).
_GRAZING = 0.02


def _sphere_dirs(n):
    """n directions spread evenly over the sphere (a Fibonacci lattice) - the same set every call."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    out = []
    for k in range(n):
        z = 1.0 - 2.0 * (k + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        out.append(Vector((r * math.cos(golden * k), r * math.sin(golden * k), z)))
    return out


def _hidden_faces(me, rays, samples):
    """(indices of the faces no ray from outside reaches, rays cast). A face is seen when a ray leaving one of its
    sample points, either side, meets nothing of the mesh."""
    verts = _coords(me)
    polys = [list(p.vertices) for p in me.polygons]
    tree = BVHTree.FromPolygons(verts, polys, all_triangles=False, epsilon=0.0)
    lo = Vector([min(v[k] for v in verts) for k in range(3)])
    hi = Vector([max(v[k] for v in verts) for k in range(3)])
    diag = (hi - lo).length or 1.0
    eps = diag * 1e-5
    reach = diag * 4.0
    dirs = _sphere_dirs(rays)
    hidden, cast = [], 0
    for p in me.polygons:
        n = p.normal
        ctr = Vector(p.center)
        pts = [ctr] + [ctr.lerp(verts[v], 0.5) for v in list(p.vertices)[:max(0, samples - 1)]]
        seen = False
        for q in pts:
            for d in dirs:
                s = d.dot(n)
                if abs(s) < _GRAZING:
                    continue
                origin = q + n * (eps if s > 0 else -eps) + d * eps
                cast += 1
                if tree.ray_cast(origin, d, reach)[0] is None:
                    seen = True
                    break
            if seen:
                break
        if not seen:
            hidden.append(p.index)
    return hidden, cast


def op_remove_interior_faces(params):
    """Delete the faces of a mesh that no ray from outside reaches - walls a boolean, a join or a generator left
    sealed inside the solid - and the edges and vertices only they used; dryRun counts them first.

    select_faces trait ENCLOSED finds a wall by topology (every edge shared by more than two faces); this finds one by
    sight, so a box left whole inside another, touching nothing, is found too.

    params:
      object (str)      required, a mesh in object mode
      rays (int)        directions tried from each sample point, 8-1024 (default 64, spread evenly over the sphere)
      samples (int)     points tried on each face, 1-16 (default 5): its centre, then points halfway to its first
                        corners
      dryRun (bool)     find and count only
      limit (int)       face indices listed, default 1024, 0 for all
    A face is SEEN when some ray from one of its points, on either side, leaves the mesh's bounds meeting nothing of
    it - so an open sheet's faces are all seen, and a face behind a gap no ray threads can read as hidden (more rays
    find narrow gaps). Only this object's own faces block a ray. Reply: facesTested, raysCast, interiorFaces {count,
    indices, area (world units squared)}, removed {faces, edges, vertices} and the counts before and after, read off
    the mesh.
    """
    reject_unknown(params, REMOVE_INTERIOR_FACES_PARAMS, "remove_interior_faces")
    tail = _WRITE_TAIL
    obj = _write_mesh(params, "remove faces of")
    rays = take_int(params, "rays", default=64)
    if not 8 <= rays <= 1024:
        raise MifOpError("rays is 8-1024 directions per sample point, not %d. %s" % (rays, tail))
    samples = take_int(params, "samples", default=5)
    if not 1 <= samples <= 16:
        raise MifOpError("samples is 1-16 points per face, not %d. %s" % (samples, tail))
    dry = take_bool(params, "dryRun", default=False)
    limit = _limit(params, tail)
    me = obj.data
    if not len(me.polygons):
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    hidden, cast = _hidden_faces(me, rays, samples)
    mw = obj.matrix_world
    area = 0.0
    for i in hidden:
        pts = [mw @ me.vertices[v].co for v in me.polygons[i].vertices]
        acc = Vector((0.0, 0.0, 0.0))
        for k in range(1, len(pts) - 1):
            acc += (pts[k] - pts[0]).cross(pts[k + 1] - pts[0])
        area += acc.length / 2.0
    before = mesh_counts(obj)
    if hidden and not dry:
        bm = bmesh.new()
        try:
            bm.from_mesh(me)
            bm.faces.ensure_lookup_table()
            doomed = [bm.faces[i] for i in hidden]
            corner_verts = {v for f in doomed for v in f.verts}
            bmesh.ops.delete(bm, geom=doomed, context="FACES")
            loose = [v for v in corner_verts if v.is_valid and not v.link_edges]
            if loose:
                bmesh.ops.delete(bm, geom=loose, context="VERTS")
            bm.to_mesh(me)
        finally:
            bm.free()
        me.update()
    after = mesh_counts(obj)
    shown, omitted = _capped(hidden, limit)
    out = {"object": obj.name, "dryRun": dry, "rays": rays, "samples": samples, "facesTested": before["faces"],
           "raysCast": cast,
           "interiorFaces": {"count": len(hidden), "indices": shown, "indicesOmitted": omitted,
                             "area": round(area, 9)},
           "before": before, "after": after,
           "removed": {"faces": before["faces"] - after["faces"], "edges": before["edges"] - after["edges"],
                       "vertices": before["verts"] - after["verts"]},
           "changed": before != after}
    if not hidden:
        out["note"] = "every face is reached by a ray from outside - nothing is sealed inside"
    out.update(shared_data_note(obj))
    return out


# ----------------------------------------------------------------------------------------------------- convex pieces

CONVEX_DECOMPOSE_PARAMS = ("object", "name", "maxHulls", "tolerance", "maxVertices", "prefix", "index", "collection",
                           "dryRun")
_DECOMPOSE_FACE_CAP = 20000     # design choice: each cut copies and fills the piece, so cost grows with faces x cuts
_CUTS_PER_AXIS = 7              # design choice: evenly spaced trial planes per axis
_VERTEX_PLANES_UP_TO = 24       # design choice: a piece with this few distinct positions along an axis also tries a
#                                 plane just beside each - where a hard-surface piece's own faces turn
_MIN_PART_SHARE = 0.01          # design choice: a cut leaving a part under 1% of the piece's volume is a sliver


def _hull_volume(pts, span):
    from .ops_mesh import _build_hull    # noqa: PLC0415 - create_collision_hull's points-only hull
    bm = _build_hull(pts, merge_dist=span * 1e-7)
    try:
        return abs(bm.calc_volume(signed=True))
    finally:
        bm.free()


def _half(bm_src, co, no, keep_positive):
    """The closed part of a closed BMesh on one side of a plane, its cut filled, or None."""
    bm = bm_src.copy()
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    res = bmesh.ops.bisect_plane(bm, geom=geom, dist=0.0, plane_co=co, plane_no=no,
                                 clear_inner=keep_positive, clear_outer=not keep_positive)
    cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
    if not bm.faces or not cut:
        bm.free()
        return None
    bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=cut, normal=no)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if any(len(e.link_faces) != 2 for e in bm.edges):
        bm.free()
        return None
    return bm


def _axes_of(pts):
    import numpy as np   # noqa: PLC0415
    arr = [tuple(p) for p in pts]
    out = [Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))]
    if len(arr) >= 4:
        a = np.array(arr, dtype=float)
        _w, vecs = np.linalg.eigh(np.cov((a - a.mean(axis=0)).T, bias=True))
        for k in range(3):
            v = Vector(tuple(float(x) for x in vecs[:, k]))
            if v.length > 1e-12:
                v.normalize()
                if all(abs(v.dot(b)) < 0.999 for b in out):
                    out.append(v)
    return out


def _split_at(piece, ax, t):
    co = ax * t
    a = _half(piece, co, ax, True)
    if a is None:
        return None
    b = _half(piece, co, ax, False)
    if b is None:
        a.free()
        return None
    va, vb = a.calc_volume(signed=True), b.calc_volume(signed=True)
    if min(va, vb) < _MIN_PART_SHARE * (va + vb):
        a.free()
        b.free()
        return None
    return a, b, va, vb


def _quick_gain(piece, hull, span):
    """The smallest sum of hull volumes one cut through the piece's centre gives, or the piece's own hull."""
    pts = [v.co.copy() for v in piece.verts]
    c = sum(pts, Vector()) / len(pts)
    best = hull
    for ax in _axes_of(pts):
        r = _split_at(piece, ax, ax.dot(c))
        if r is not None:
            best = min(best, _hull_volume([v.co for v in r[0].verts], span)
                       + _hull_volume([v.co for v in r[1].verts], span))
            r[0].free()
            r[1].free()
    return best


def _best_split(piece, span):
    """(hull volume, piece volume, best cut or None). A cut is [sum of hulls, part a, part b, axis, offset, balance]."""
    pts = [v.co.copy() for v in piece.verts]
    hv = _hull_volume(pts, span)
    pv = piece.calc_volume(signed=True)
    cands = []
    for ax in _axes_of(pts):
        proj = sorted(set(round(ax.dot(p), 9) for p in pts))
        lo, hi = proj[0], proj[-1]
        ext = hi - lo
        if ext <= span * 1e-6:
            continue
        d = ext * 1e-4
        ts = [lo + ext * k / (_CUTS_PER_AXIS + 1) for k in range(1, _CUTS_PER_AXIS + 1)]
        if len(proj) <= _VERTEX_PLANES_UP_TO:
            ts += [p + d for p in proj[:-1]] + [p - d for p in proj[1:]]
        for t in ts:
            # never through a vertex: a plane on one cuts along existing edges, and the filled cap is then not one loop
            if any(abs(t - p) < d * 0.5 for p in proj):
                t += d
            if not lo < t < hi:
                continue
            r = _split_at(piece, ax, t)
            if r is None:
                continue
            a, b, va, vb = r
            ha = _hull_volume([v.co for v in a.verts], span)
            hb = _hull_volume([v.co for v in b.verts], span)
            cands.append([ha + hb, a, b, ax.copy(), t, min(va, vb) / (va + vb), ha, hb])
    if not cands:
        return hv, pv, None
    cands.sort(key=lambda c: c[0])
    # NO SINGLE CUT HELPS A RING: halving a torus through its hole leaves two hulls as big as the one. When the best cut
    # gains under 5% of the piece's excess, each cut is scored by what one more cut through each part's centre gives.
    if hv - cands[0][0] < 0.05 * max(hv - pv, 0.0):
        for c in cands:
            c.append(_quick_gain(c[1], c[6], span) + _quick_gain(c[2], c[7], span))
        cands.sort(key=lambda c: (round(c[8] / max(pv, 1e-30), 6), -c[5]))
    best = cands[0]
    for c in cands[1:]:
        c[1].free()
        c[2].free()
    return hv, pv, best[:6]


def op_convex_decompose(params):
    """Split a closed mesh into convex pieces and make one collision hull per piece, named UCX_<object>_NN - the
    collision of a concave prop (an L, a U, an arch, a ring) that one hull would fill in.

    create_collision_hull makes one hull, or one per LOOSE part; this cuts one connected solid until its hulls hold
    little more than the solid itself.

    HOW. The piece whose hull holds the most volume the solid does not is cut in two by the plane, among trial planes
    along the local axes and the piece's principal axes, that leaves the smallest total hull volume; both halves are
    closed (the cut is filled) and cut again in turn. The hulls of the pieces never overlap and together hold the
    whole solid, so excessShare = (total hull volume - solid volume) / solid volume says how tight the set is.

    params:
      object (str)          required, a closed mesh (every edge on exactly two faces), at most 20,000 faces
      maxHulls (int)        at most this many pieces, 1-64 (default 8)
      tolerance (float)     stop once excessShare is at most this, above 0 and at most 1 (default 0.05)
      maxVertices (int)     simplify each hull to at most this many vertices, to a hull that still encloses its piece
                            (create_collision_hull's maxVertices); at least 4
      prefix (str)          default UCX_; index (int) the first NN (default 0)
      collection (str)      where the hulls are linked (default the object's own)
      dryRun (bool)         plan and measure only; no object is made
    The hulls are made from the mesh as authored in its local space and take the object's transform. Every name is
    checked before any hull is made; a taken one is refused (Blender's .001 survives an export). Each hull is audited
    as create_collision_hull's are and the whole set removed if one fails.
    Reply: meshVolume, hullVolume, excessShare, reachedTolerance, stoppedBecause, cuts (axis, offset), hullCount and
    hulls [{object, vertices, volume, pieceVolume, excessShare, simplifiedTo, withinEngineLimit}], all volumes in local
    units cubed, read off the hull meshes.
    """
    reject_unknown(params, CONVEX_DECOMPOSE_PARAMS, "convex_decompose")
    tail = _MADE_TAIL
    src = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    max_hulls = take_int(params, "maxHulls", default=8)
    if not 1 <= max_hulls <= 64:
        raise MifOpError("maxHulls is 1-64, not %d. %s" % (max_hulls, tail))
    tol = take_float(params, "tolerance", default=0.05)
    if not 0.0 < tol <= 1.0:
        raise MifOpError("tolerance is the excess volume share to stop at, above 0 and at most 1, not %r. %s"
                         % (tol, tail))
    max_verts = take_int(params, "maxVertices", default=None)
    if max_verts is not None and max_verts < 4:
        raise MifOpError("maxVertices must be at least 4 to enclose a volume, got %d. %s" % (max_verts, tail))
    prefix = take(params, "prefix", default="UCX_", kind=str)
    index = take_int(params, "index", default=0)
    if index < 0:
        raise MifOpError("index is the first hull's number, 0 or more, not %d. %s" % (index, tail))
    coll_name = take(params, "collection", kind=str)
    coll = None
    if coll_name is not None:
        coll = bpy.data.collections.get(coll_name)
        if coll is None:
            raise MifOpError("no collection named '%s'. Present: %s. %s"
                             % (coll_name, ", ".join(sorted(c.name for c in bpy.data.collections)[:25]) or "<none>",
                                tail))
    dry = take_bool(params, "dryRun", default=False)
    me = src.data
    if len(me.polygons) > _DECOMPOSE_FACE_CAP:
        raise MifOpError("'%s' has %d faces, more than the %d this op cuts (each cut copies and fills the piece). "
                         "Decimate a copy first (decimate_mesh) and decompose that. %s"
                         % (src.name, len(me.polygons), _DECOMPOSE_FACE_CAP, tail))
    bm = bmesh.new()
    bm.from_mesh(me)
    pieces = []
    try:
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bad = sum(1 for e in bm.edges if len(e.link_faces) != 2)
        loose = sum(1 for v in bm.verts if not v.link_faces)
        if bad or loose or not bm.faces:
            raise MifOpError("'%s' is not a closed solid (%d edge(s) not on exactly two faces, %d vertices on no "
                             "face), so it has no volume to divide. clean_mesh fillHolesUpTo and removeLoose, or "
                             "create_collision_hull for one hull round it. %s" % (src.name, bad, loose, tail))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        volume = bm.calc_volume(signed=True)
        if volume <= 1e-12:
            raise MifOpError("'%s' encloses no volume (%g). %s" % (src.name, volume, tail))
        span = max((max(v.co[k] for v in bm.verts) - min(v.co[k] for v in bm.verts)) for k in range(3)) or 1.0
        hv, pv, cut = _best_split(bm, span)
        pieces = [[bm, hv, pv, cut]]
        bm = None
        cuts = []
        stopped = "maxHulls"
        while len(pieces) < max_hulls:
            total = sum(p[1] for p in pieces)
            if (total - volume) / volume <= tol:
                stopped = "tolerance"
                break
            worst = max(range(len(pieces)), key=lambda k: (pieces[k][1] - pieces[k][2]) if pieces[k][3] else -1.0)
            p = pieces[worst]
            if p[3] is None or p[1] - p[2] <= volume * 1e-9:
                stopped = "noCutHelps"
                break
            pieces.pop(worst)
            _s, a, b, ax, t, _bal = p[3]
            p[0].free()
            cuts.append({"axis": rnd(list(ax)), "offset": round(t, 9)})
            for part in (a, b):
                h2, v2, c2 = _best_split(part, span)
                pieces.append([part, h2, v2, c2])
        total = sum(p[1] for p in pieces)
        if len(pieces) >= max_hulls and (total - volume) / volume <= tol:
            stopped = "tolerance"
        excess = (total - volume) / volume
        plans = [([v.co.copy() for v in p[0].verts], p[2]) for p in pieces]
    finally:
        if bm is not None:
            bm.free()
        for p in pieces:
            if p[0] is not None and p[0].is_valid:
                p[0].free()
            if p[3] is not None:
                for part in (p[3][1], p[3][2]):
                    if part.is_valid:
                        part.free()
    names = ["%s%s_%02d" % (prefix, src.name, index + k) for k in range(len(plans))]
    taken = [n for n in names if bpy.data.objects.get(n) is not None]
    if taken and not dry:
        raise MifOpError("an object named '%s' already exists. Blender would rename the hull '%s.001', and that suffix "
                         "survives an export - the engine then attaches the hull to nothing. Pass another index or "
                         "prefix, or delete the old hulls. %s" % (taken[0], taken[0], tail))
    out = {"source": src.name, "dryRun": dry, "meshVolume": round(volume, 9), "hullVolume": round(total, 9),
           "excessShare": round(excess, 6), "tolerance": tol, "reachedTolerance": excess <= tol,
           "stoppedBecause": stopped, "cuts": cuts, "hullCount": len(plans), "maxHulls": max_hulls,
           "units": "local units cubed (the hulls take the object's transform)"}
    if dry:
        out["hulls"] = [{"object": n, "pieceVolume": round(pv, 9), "vertices": None} for n, (_p, pv) in
                        zip(names, plans)]
        out["namesTaken"] = taken
        return out
    from .ops_mesh import _UE_HULL_VERT_LIMIT, _hull_audit, _hull_failures, _hull_mesh   # noqa: PLC0415
    target = coll or (src.users_collection[0] if src.users_collection else bpy.context.scene.collection)
    made, rows = [], []
    try:
        for name, (pts, pvol) in zip(names, plans):
            hull_mesh, simplified, _outside = _hull_mesh(name, pts, "convex", max_verts, span)
            hull_obj = bpy.data.objects.new(name, hull_mesh)
            hull_obj.display_type = "WIRE"
            hull_obj.hide_render = True
            target.objects.link(hull_obj)
            hull_obj.matrix_world = src.matrix_world.copy()
            made.append((hull_obj, hull_mesh))
            audit = _hull_audit(hull_mesh)
            failures = _hull_failures(audit)
            if failures:
                raise MifOpError("the hull of piece %d of '%s' failed its audit and every hull was removed: %s. %s"
                                 % (len(rows), src.name, "; ".join(failures), tail))
            rows.append({"object": hull_obj.name, "vertices": audit["vertices"], "volume": audit["volume"],
                         "pieceVolume": round(pvol, 9),
                         "excessShare": round((audit["volume"] - pvol) / pvol, 6) if pvol > 0 else None,
                         "simplifiedTo": simplified, "withinEngineLimit": audit["vertices"] <= _UE_HULL_VERT_LIMIT})
    except Exception:
        for hull_obj, hull_mesh in made:
            remove_objects([hull_obj])
            if hull_mesh.users == 0:
                bpy.data.meshes.remove(hull_mesh)
        raise
    out["hulls"] = rows
    out["hullVolume"] = round(sum(r["volume"] for r in rows), 9)
    out["excessShare"] = round((out["hullVolume"] - volume) / volume, 6)
    out["reachedTolerance"] = out["excessShare"] <= tol
    out["withinEngineLimit"] = all(r["withinEngineLimit"] for r in rows)
    out["collection"] = target.name
    return out


OPS = {
    "set_texture_space": op_set_texture_space,
    "snap_vertices_to_grid": op_snap_vertices_to_grid,
    "flatten_vertices": op_flatten_vertices,
    "mesh_measure_attribute": op_mesh_measure_attribute,
    "select_by_attribute": op_select_by_attribute,
    "remove_interior_faces": op_remove_interior_faces,
    "convex_decompose": op_convex_decompose,
}
