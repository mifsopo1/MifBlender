"""Scene tools - objects selected by rule, aligned, distributed and dropped to a floor, and the scene audits (2026-11-29).

WHAT THIS IS FOR. A scene handed to an exporter or an engine fails in places no single object shows: a mirrored scale
that turns normals inside out, a pivot left at the world origin, a child sheared by a stretched parent, two names that
differ only in case, a modifier that lost its object, a material slot no face uses. Each audit here walks the scene once
and COUNTS one family of those, naming every object it counted, and changes nothing. The three writers place objects by
their measured geometry: selection by rule, alignment and spacing by bounds, and a drop that rests the lowest point on a
floor height or on the top of a target mesh.
PLACEMENT (2026-11-29, second wave): object_array copies one object in a line, a grid or a circle; object_scatter copies
objects over a mesh's surface at a minimum spacing; set_cursor places the 3D cursor and the pivot point; and
set_object_properties writes Object settings by RNA name on many objects at once (all or nothing, through
ops_common.write_rna_property). Copies are obj.copy() with the data shared unless linked is false, placed by matrix_world
and read back.

SCOPE. An audit reads the objects of the CURRENT scene (scene.objects), or one collection's (collection, recursive by
default) - never bpy.data.objects, which holds every scene's. The name report is the exception: names are unique per
FILE and kind, so it reads bpy.data.

GEOMETRY. Bounds and lowest points are read off the EVALUATED geometry in world space (modifiers and shape keys applied,
what renders and what exports), from vertices, never from bound_box (a cache that goes stale after a mesh edit -
ops_common.local_bounds). An object with no geometry (an empty, a light, a camera) is its origin.

UNITS are Blender units unless a key says metres (sizeRangeM: units x scene.unit_settings.scale_length).

THE DATA PATH. Nothing here stores anything: every reply is read from the scene at the call, and every write (selection,
matrix_world) is read back after view_layer.update() and re-measured with the same functions that planned it.
"""
import fnmatch
import math
import re

import bmesh
import bpy
from mathutils import Matrix, Vector

from .ops_common import (MifOpError, _is_identity, drawn_instances, finite_float, finite_floats, get_object, reject_unknown,
                         require_editable, rotation_is_identity, take, take_bool, take_float, take_int)
from .ops_constraint import _target_missing
from .ops_scene import _near_distance, _near_filter

_LIST_DEFAULT = 50                  # design choice: rows listed per finding; the counts always cover everything
_OBJECTS_CAP = 1000                 # design choice: objects one write call takes


# ----------------------------------------------------------------------------------------------------- shared helpers

def _limit(params, tail, default=_LIST_DEFAULT):
    n = take_int(params, "limit", default=default)
    if not 0 <= n <= 10000:
        raise MifOpError("limit is a whole number from 0 to 10000, not %r. %s" % (n, tail))
    return n


def _r(v, places=6):
    return [round(float(x), places) for x in v]


def _scope(params, tail):
    """(objects, scope description): the current scene's objects, or a collection's (recursive by default)."""
    scene = bpy.context.scene
    name = take(params, "collection", kind=str)
    if params.get("recursive") is not None and name is None:
        raise MifOpError("recursive goes with collection - it says whether its child collections count. %s" % tail)
    recursive = take_bool(params, "recursive", default=True)
    in_scene = {o.name for o in scene.objects}
    if name is None:
        return [o for o in scene.objects], {"scene": scene.name}
    coll = bpy.data.collections.get(name)
    if coll is None and name in (scene.collection.name, "Scene Collection"):
        coll = scene.collection
    if coll is None:
        known = sorted(c.name for c in bpy.data.collections)[:25]
        raise MifOpError("no collection named '%s'. Present: %s. %s" % (name, ", ".join(known) or "(none)", tail))
    pool = coll.all_objects if recursive else coll.objects
    return ([o for o in pool if o.name in in_scene],
            {"scene": scene.name, "collection": coll.name, "recursive": recursive})


def _object_list(params, tail, key="objects"):
    """The named objects, each resolved before anything is written, duplicates refused."""
    names = params.get(key)
    if names is None and params.get("object") is not None:
        names = [params.get("object")]
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names):
        raise MifOpError("%s is a non-empty list of object names. %s" % (key, tail))
    if len(names) != len(set(names)):
        raise MifOpError("%s names an object twice. %s" % (key, tail))
    if len(names) > _OBJECTS_CAP:
        raise MifOpError("%s takes up to %d objects a call, not %d. %s" % (key, _OBJECTS_CAP, len(names), tail))
    objs = []
    for n in names:
        try:
            objs.append(get_object(n))
        except MifOpError as exc:
            raise MifOpError("%s %s" % (exc, tail))
    return objs


def _refuse_nested(objs, tail):
    """A parent and its descendant in one move list: moving the parent carries the child, so the child would move twice."""
    names = {o.name for o in objs}
    for o in objs:
        p = o.parent
        while p is not None:
            if p.name in names:
                raise MifOpError("'%s' and its ancestor '%s' are both listed - moving '%s' carries '%s' with it, so it "
                                 "would move twice. List one of them. %s" % (o.name, p.name, p.name, o.name, tail))
            p = p.parent


_GEOMETRY_TYPES = ("MESH", "CURVE", "SURFACE", "FONT", "META")


def world_points(obj, dg=None):
    """(world-space points of the evaluated geometry, 'geometry') - or ([origin], 'origin') for an object that has none."""
    if obj.type in _GEOMETRY_TYPES:
        dg = dg or bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        try:
            me = ev.to_mesh()
        except RuntimeError:
            me = None
        if me is not None:
            try:
                n = len(me.vertices)
                if n:
                    flat = [0.0] * (3 * n)
                    me.vertices.foreach_get("co", flat)
                    mw = ev.matrix_world.copy()
                    return [mw @ Vector(flat[i:i + 3]) for i in range(0, 3 * n, 3)], "geometry"
            finally:
                ev.to_mesh_clear()
    return [obj.matrix_world.translation.copy()], "origin"


def world_bounds(obj, dg=None):
    pts, src = world_points(obj, dg)
    lo = [min(p[k] for p in pts) for k in range(3)]
    hi = [max(p[k] for p in pts) for k in range(3)]
    return lo, hi, src


def _move_world(obj, delta):
    """Translate an object by a world-space vector, whatever its parent, without touching its rotation or scale."""
    obj.matrix_world = Matrix.Translation(delta) @ obj.matrix_world


_AXIS_WORDS = {"X": 0, "Y": 1, "Z": 2}


def _axes(params, tail, default=None):
    raw = params.get("axes", default)
    if isinstance(raw, str):
        raw = list(raw.upper()) if raw.upper().strip("XYZ") == "" and raw else [raw]
    if not isinstance(raw, list) or not raw:
        raise MifOpError("axes is a list of X, Y and Z (or \"XY\"), not %r. %s" % (params.get("axes"), tail))
    out = []
    for a in raw:
        if not isinstance(a, str) or a.strip().upper() not in _AXIS_WORDS:
            raise MifOpError("axes takes X, Y and Z, not %r. %s" % (a, tail))
        i = _AXIS_WORDS[a.strip().upper()]
        if i in out:
            raise MifOpError("axes names %s twice. %s" % ("XYZ"[i], tail))
        out.append(i)
    return out


# ------------------------------------------------------------------------------------------------ select by rule

OBJECT_SELECT_BY_RULE_PARAMS = ("type", "pattern", "collection", "recursive", "material", "modifierType", "parent",
                                "near", "mode", "active", "limit")
_SELECT_MODES = ("SET", "ADD", "REMOVE")


def _enum_ids(struct, prop):
    return [i.identifier for i in struct.bl_rna.properties[prop].enum_items]


def op_object_select_by_rule(params):
    """Select the objects that match every rule given, and read the selection back.

    params:
      type (str | list)     object types (MESH, EMPTY, LIGHT ...)
      pattern (str)         a name: a case-insensitive glob when it holds * ? or [, else a substring (list_objects')
      collection (str)      objects in this collection; recursive (default true) takes its child collections' too
      material (str)        objects with this material in a slot
      modifierType (str)    objects with a modifier of this type (SUBSURF, BOOLEAN ...)
      parent (str)          the direct children of this object
      near {point, radius, by}  list_objects' near filter: within radius of a world point (ORIGIN or BOUNDS)
      mode (str)            SET (default: the match becomes the selection), ADD, REMOVE
      active (str)          make this matched object active; with SET and no active, the first match by name is
      limit (int)           names listed in the reply (default 50; the counts cover all)
    Rules AND together. The current scene's view layer only: an object outside it cannot be selected.
    """
    reject_unknown(params, OBJECT_SELECT_BY_RULE_PARAMS, "object_select_by_rule")
    tail = "NOTHING was changed."
    rules = [k for k in ("type", "pattern", "collection", "material", "modifierType", "parent", "near")
             if params.get(k) is not None]
    if not rules:
        raise MifOpError("give at least one rule (type, pattern, collection, material, modifierType, parent, near) - "
                         "to select everything, pass pattern '*'. %s" % tail)
    limit = _limit(params, tail)
    mode = str(take(params, "mode", default="SET", kind=str)).upper()
    if mode not in _SELECT_MODES:
        raise MifOpError("mode is SET, ADD or REMOVE, not %r. %s" % (params.get("mode"), tail))
    types = params.get("type")
    if types is not None:
        types = [types] if isinstance(types, str) else types
        known = _enum_ids(bpy.types.Object, "type")
        if not isinstance(types, list) or not types or any(not isinstance(t, str) or t.upper() not in known
                                                           for t in types):
            raise MifOpError("type is one of %s (or a list of them), not %r. %s" % (", ".join(known), params["type"],
                                                                                   tail))
        types = {t.upper() for t in types}
    pattern = take(params, "pattern", kind=str)
    pat = pattern.lower() if pattern else None
    glob_mode = bool(pat) and any(ch in pat for ch in "*?[")
    mat_name = take(params, "material", kind=str)
    if mat_name is not None and bpy.data.materials.get(mat_name) is None:
        raise MifOpError("no material named '%s'. %s" % (mat_name, tail))
    mod_type = take(params, "modifierType", kind=str)
    if mod_type is not None:
        mod_type = mod_type.upper()
        known = _enum_ids(bpy.types.Modifier, "type")
        if mod_type not in known:
            raise MifOpError("modifierType is a Blender modifier type (%s ...), not %r. %s"
                             % (", ".join(known[:12]), params["modifierType"], tail))
    parent = None
    if params.get("parent") is not None:
        try:
            parent = get_object(take(params, "parent", kind=str))
        except MifOpError as exc:
            raise MifOpError("parent: %s %s" % (exc, tail))
    try:
        near = _near_filter(params.get("near"))
    except MifOpError as exc:
        raise MifOpError("%s %s" % (exc, tail))
    pool, scope = _scope({k: params[k] for k in ("collection", "recursive") if k in params}, tail)

    matched = []
    for o in pool:
        if types is not None and o.type not in types:
            continue
        if pat:
            low = o.name.lower()
            if not (fnmatch.fnmatchcase(low, pat) if glob_mode else pat in low):
                continue
        if mat_name is not None and not any(s.material is not None and s.material.name == mat_name
                                            for s in o.material_slots):
            continue
        if mod_type is not None and not any(m.type == mod_type for m in o.modifiers):
            continue
        if parent is not None and o.parent != parent:
            continue
        if near is not None and _near_distance(o, near) > near["radius"]:
            continue
        matched.append(o)
    matched.sort(key=lambda o: o.name)
    if not matched:
        raise MifOpError("no object in %s matched %s. %s" % (scope.get("collection") or "the scene",
                                                            " and ".join(rules), tail))
    vl = bpy.context.view_layer
    in_layer = set(vl.objects.keys())
    reachable = [o for o in matched if o.name in in_layer]
    outside = [o.name for o in matched if o.name not in in_layer]
    if not reachable:
        raise MifOpError("all %d matching object(s) are outside the view layer '%s' (an excluded collection?), so none "
                         "can be selected. %s" % (len(matched), vl.name, tail))
    active_name = take(params, "active", kind=str)
    if active_name is not None and active_name not in {o.name for o in reachable}:
        raise MifOpError("active '%s' is not one of the matched objects in the view layer. %s" % (active_name, tail))
    if active_name is not None and mode == "REMOVE":
        raise MifOpError("active goes with SET or ADD - REMOVE deselects the match. %s" % tail)

    before = sorted(o.name for o in vl.objects if o.select_get())
    active_before = vl.objects.active.name if vl.objects.active else None
    want = {o.name for o in reachable}
    if mode == "SET":
        for o in vl.objects:
            o.select_set(o.name in want)
    else:
        for o in reachable:
            o.select_set(mode == "ADD")
    if active_name is not None:
        vl.objects.active = bpy.data.objects[active_name]
    elif mode == "SET" and (vl.objects.active is None or vl.objects.active.name not in want):
        vl.objects.active = reachable[0]
    after = sorted(o.name for o in vl.objects if o.select_get())
    unselectable = sorted(n for n in want if (n in after) != (mode != "REMOVE"))
    out = {"mode": mode, "rules": rules, "scope": scope, "matchedCount": len(matched),
           "matched": [o.name for o in matched][:limit],
           "selectedCount": len(after), "selected": after[:limit], "selectedBeforeCount": len(before),
           "activeBefore": active_before, "active": vl.objects.active.name if vl.objects.active else None,
           "added": sorted(set(after) - set(before))[:limit], "removed": sorted(set(before) - set(after))[:limit]}
    if outside:
        out["outsideViewLayer"] = outside[:limit]
    if unselectable:
        # read back, not assumed: a hidden or unselectable object keeps its flag whatever select_set was asked
        out["unselectable"] = unselectable[:limit]
        out["unselectableNote"] = ("%d matched object(s) did not take the selection (hidden, or hide_select set) - "
                                   "set_object_visibility shows them" % len(unselectable))
    return out


# ------------------------------------------------------------------------------------------------- align, distribute

OBJECT_ALIGN_PARAMS = ("objects", "axes", "align", "reference", "value", "distribute")
_ALIGN_WAYS = ("MIN", "CENTER", "MAX")


def _side(lo, hi, way, k):
    return lo[k] if way == "MIN" else hi[k] if way == "MAX" else 0.5 * (lo[k] + hi[k])


def op_object_align(params):
    """Line objects up by their world bounds along world axes, or space them evenly - measured, moved, re-measured.

    params:
      objects (list[str])   required, the objects moved (2 or more without a reference or value)
      axes (list)           X, Y, Z (or "XY"); required
      align (str)           MIN, CENTER (default) or MAX: which side of each object's bounds lines up
      reference (str)       an object whose bounds give the line (it does not move, listed or not)
      value (float)         a world coordinate for the line on every axis given
      distribute (bool)     instead of aligning: keep the two outermost objects and move the rest so the gaps between
                            neighbours' bounds are equal, in their order along each axis (3 or more objects)
    With neither reference nor value the line is the side of all the objects' combined bounds (CENTER: its middle).
    Bounds are the evaluated geometry's in world space; an empty or a light is its origin. Only location moves.
    """
    reject_unknown(params, OBJECT_ALIGN_PARAMS, "object_align")
    tail = "NOTHING was changed."
    objs = _object_list(params, tail)
    axes = _axes(params, tail)
    distribute = take_bool(params, "distribute", default=False)
    way = str(take(params, "align", default="CENTER", kind=str)).upper()
    if way not in _ALIGN_WAYS:
        raise MifOpError("align is MIN, CENTER or MAX, not %r. %s" % (params.get("align"), tail))
    ref_name = take(params, "reference", kind=str)
    value = take_float(params, "value")
    if ref_name is not None and value is not None:
        raise MifOpError("give reference or value, not both - they are two different lines. %s" % tail)
    if distribute and (ref_name is not None or value is not None or params.get("align") is not None):
        raise MifOpError("distribute spaces the objects between the outermost two; align, reference and value are "
                         "for lining up. %s" % tail)
    ref = None
    if ref_name is not None:
        try:
            ref = get_object(ref_name)
        except MifOpError as exc:
            raise MifOpError("reference: %s %s" % (exc, tail))
    movers = [o for o in objs if o is not ref]
    if distribute and len(movers) < 3:
        raise MifOpError("distribute needs 3 or more objects - two are already evenly spaced. %s" % tail)
    if not distribute and ref is None and value is None and len(movers) < 2:
        raise MifOpError("one object lines up with nothing - give 2 or more, a reference or a value. %s" % tail)
    if not movers:
        raise MifOpError("the only object listed is the reference, which does not move. %s" % tail)
    for o in movers:
        require_editable(o, "move")
    _refuse_nested(movers, tail)

    dg = bpy.context.evaluated_depsgraph_get()
    bounds = {o.name: world_bounds(o, dg) for o in movers}
    deltas = {o.name: [0.0, 0.0, 0.0] for o in movers}
    plan = {}
    for k in axes:
        if distribute:
            order = sorted(movers, key=lambda o: (0.5 * (bounds[o.name][0][k] + bounds[o.name][1][k]), o.name))
            sizes = [bounds[o.name][1][k] - bounds[o.name][0][k] for o in order]
            start, end = bounds[order[0].name][0][k], bounds[order[-1].name][1][k]
            gap = (end - start - sum(sizes)) / (len(order) - 1)
            cur = start
            for o, s in zip(order, sizes):
                deltas[o.name][k] = cur - bounds[o.name][0][k]
                cur += s + gap
            plan["XYZ"[k]] = {"order": [o.name for o in order], "gap": round(gap, 6)}
        else:
            if value is not None:
                line, src = value, "value"
            elif ref is not None:
                rlo, rhi, _s = world_bounds(ref, dg)
                line, src = _side(rlo, rhi, way, k), "reference"
            else:
                lo = [min(bounds[o.name][0][j] for o in movers) for j in range(3)]
                hi = [max(bounds[o.name][1][j] for o in movers) for j in range(3)]
                line, src = _side(lo, hi, way, k), "combined bounds"
            for o in movers:
                b = bounds[o.name]
                deltas[o.name][k] = line - _side(b[0], b[1], way, k)
            plan["XYZ"[k]] = {"line": round(line, 6), "from": src}
    for o in movers:
        _move_world(o, Vector(deltas[o.name]))
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    after = {o.name: world_bounds(o, dg) for o in movers}
    rows, worst = [], 0.0
    for o in movers:
        lo0, hi0, src = bounds[o.name]
        lo1, hi1, _s = after[o.name]
        moved = [lo1[k] - lo0[k] for k in range(3)]
        worst = max(worst, max(abs(moved[k] - deltas[o.name][k]) for k in range(3)))
        rows.append({"object": o.name, "boundsFrom": src, "moved": _r(moved), "minBefore": _r(lo0), "maxBefore": _r(hi0),
                     "min": _r(lo1), "max": _r(hi1)})
    out = {"mode": "distribute" if distribute else "align", "axes": ["XYZ"[k] for k in axes], "plan": plan,
           "objects": rows, "count": len(rows), "residual": round(worst, 9)}
    if not distribute:
        out["align"] = way
        out["aligned"] = all(abs(_side(after[o.name][0], after[o.name][1], way, k) - plan["XYZ"[k]]["line"]) <= 1e-5
                             * max(1.0, abs(plan["XYZ"[k]]["line"])) for o in movers for k in axes)
    else:
        gaps = {}
        for k in axes:
            order = plan["XYZ"[k]]["order"]
            gaps["XYZ"[k]] = [round(after[b][0][k] - after[a][1][k], 6) for a, b in zip(order, order[1:])]
        out["gapsAfter"] = gaps
    if ref is not None:
        out["reference"] = ref.name
    return out


# ------------------------------------------------------------------------------------------------------ drop to floor

OBJECT_DROP_TO_FLOOR_PARAMS = ("objects", "object", "floor", "target", "offset")


def _target_tree(target, dg):
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    bm = bmesh.new()
    try:
        bm.from_object(target, dg)
        bm.transform(target.matrix_world)
        if not bm.faces:
            return None, None
        top = max(v.co.z for v in bm.verts)
        return BVHTree.FromBMesh(bm), top
    finally:
        bm.free()


def _clearance(pts, tree, top):
    """Per point: its height over the TOP of the target straight below it (topmost surface hit), or None (nothing below)."""
    out = []
    down = Vector((0.0, 0.0, -1.0))
    for p in pts:
        start = Vector((p.x, p.y, top + 1.0 + abs(top) * 1e-6))
        loc, _n, _i, _d = tree.ray_cast(start, down)
        out.append(None if loc is None else p.z - loc.z)
    return out


def op_object_drop_to_floor(params):
    """Move objects straight down (or up) until their lowest point rests on a floor height or on a target mesh.

    params:
      objects (list[str])   required (or object for one); each dropped on its own
      floor (float)         the floor's world Z, default 0
      target (str)          rest on this mesh instead: every point of the object is measured to the TOP of the
                            target's evaluated surface straight below it, and the smallest clearance closes
      offset (float)        a gap left above the floor or target, default 0
    A sunken object rises to the floor. Only location moves: a slope under a box is met at its first point, not
    rotated onto. Children move with their parent (childrenMoved names them).
    """
    reject_unknown(params, OBJECT_DROP_TO_FLOOR_PARAMS, "object_drop_to_floor")
    tail = "NOTHING was changed."
    objs = _object_list(params, tail)
    floor = take_float(params, "floor")
    offset = take_float(params, "offset", default=0.0)
    if offset < 0.0:
        raise MifOpError("offset is a gap above the floor, 0 or more, not %r. %s" % (offset, tail))
    target = None
    if params.get("target") is not None:
        if floor is not None:
            raise MifOpError("give floor or target, not both. %s" % tail)
        try:
            target = get_object(take(params, "target", kind=str), want_mesh=True)
        except MifOpError as exc:
            raise MifOpError("target: %s %s" % (exc, tail))
        if target in objs:
            raise MifOpError("'%s' is the target and is listed to drop - it cannot rest on itself. %s"
                             % (target.name, tail))
    if floor is None:
        floor = 0.0
    for o in objs:
        require_editable(o, "move")
    _refuse_nested(objs, tail)
    dg = bpy.context.evaluated_depsgraph_get()
    tree = top = None
    if target is not None:
        tree, top = _target_tree(target, dg)
        if tree is None:
            raise MifOpError("target '%s' has no faces to rest on. %s" % (target.name, tail))
    plans = []
    for o in objs:
        pts, src = world_points(o, dg)
        if target is None:
            low = min(p.z for p in pts)
            delta = floor + offset - low
            plans.append((o, src, delta, {"lowestBefore": round(low, 6)}))
        else:
            cl = _clearance(pts, tree, top)
            hits = [c for c in cl if c is not None]
            if not hits:
                raise MifOpError("'%s' has no part above '%s' - nothing of the target is straight below it. %s"
                                 % (o.name, target.name, tail))
            plans.append((o, src, offset - min(hits), {"clearanceBefore": round(min(hits), 6),
                                                       "pointsOverTarget": len(hits), "pointsOffTarget": len(cl) - len(hits)}))
    for o, _src, delta, _info in plans:
        _move_world(o, Vector((0.0, 0.0, delta)))
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    rows, resting = [], True
    moved_names = {o.name for o in objs}
    for o, src, delta, info in plans:
        pts, _s = world_points(o, dg)
        row = dict(info, object=o.name, measuredFrom=src, moved=round(delta, 6),
                   direction="down" if delta < 0 else "up" if delta > 0 else "none")
        if target is None:
            low = min(p.z for p in pts)
            row["lowest"] = round(low, 6)
            ok = abs(low - (floor + offset)) <= 1e-5 * max(1.0, abs(floor))
        else:
            hits = [c for c in _clearance(pts, tree, top) if c is not None]
            row["clearance"] = round(min(hits), 6) if hits else None
            ok = bool(hits) and abs(min(hits) - offset) <= 1e-5 * max(1.0, abs(top))
        row["resting"] = ok
        resting = resting and ok
        kids = [c.name for c in o.children_recursive] if hasattr(o, "children_recursive") else [c.name for c in o.children]
        kids = [k for k in kids if k not in moved_names]
        if kids:
            row["childrenMoved"] = sorted(kids)[:50]
        rows.append(row)
    out = {"objects": rows, "count": len(rows), "allResting": resting, "offset": offset}
    if target is None:
        out["floor"] = floor
    else:
        out["target"] = target.name
    return out


# ---------------------------------------------------------------------------------------------------------- stats

SCENE_STATS_PARAMS = ("collection", "recursive", "top", "byCollection")


def _tri_count(me):
    n = len(me.polygons)
    if not n:
        return 0
    buf = [0] * n
    me.polygons.foreach_get("loop_total", buf)
    return sum(buf) - 2 * n                 # an n-gon is n - 2 triangles, as every triangulation of it


def op_scene_stats(params):
    """Totals for the scene or one collection: objects by type, vertices, faces and triangles as drawn and as stored,
    instances, materials and images.

    params:
      collection (str)      one collection (recursive, default true) instead of the whole scene
      top (int)             the heaviest objects by drawn triangles, default 10
      byCollection (bool)   a row per collection in the scene tree, default true
    DRAWN counts are the evaluated meshes, one per object (modifiers applied; a linked duplicate counts each time it
    draws). STORED counts each mesh datablock once, as authored. Instances (Geometry Nodes, particles, instancing) are
    counted, not added to the triangles: they are not part of any evaluated mesh.
    """
    reject_unknown(params, SCENE_STATS_PARAMS, "scene_stats")
    tail = "NOTHING was measured."
    top = take_int(params, "top", default=10)
    if not 0 <= top <= 200:
        raise MifOpError("top is a whole number from 0 to 200, not %r. %s" % (top, tail))
    by_coll = take_bool(params, "byCollection", default=True)
    objs, scope = _scope(params, tail)
    dg = bpy.context.evaluated_depsgraph_get()
    by_type, rows = {}, {}
    drawn = {"vertices": 0, "faces": 0, "triangles": 0}
    stored = {"vertices": 0, "faces": 0, "triangles": 0}
    meshes, mats, images = set(), set(), {}
    instances = 0
    for o in objs:
        by_type[o.type] = by_type.get(o.type, 0) + 1
        instances += drawn_instances(o, dg)
        for s in o.material_slots:
            if s.material is not None:
                mats.add(s.material.name)
        if o.type in _GEOMETRY_TYPES:
            ev = o.evaluated_get(dg)
            try:
                me = ev.to_mesh()
            except RuntimeError:
                me = None
            if me is not None:
                try:
                    r = {"object": o.name, "type": o.type, "vertices": len(me.vertices), "faces": len(me.polygons),
                         "triangles": _tri_count(me)}
                finally:
                    ev.to_mesh_clear()
                rows[o.name] = r
                for k in drawn:
                    drawn[k] += r[k]
        if o.type == "MESH" and o.data is not None and o.data.name not in meshes:
            meshes.add(o.data.name)
            stored["vertices"] += len(o.data.vertices)
            stored["faces"] += len(o.data.polygons)
            stored["triangles"] += _tri_count(o.data)
    for mn in sorted(mats):
        m = bpy.data.materials.get(mn)
        if m is None or not m.use_nodes or m.node_tree is None:
            continue
        for n in m.node_tree.nodes:
            img = getattr(n, "image", None) if n.type == "TEX_IMAGE" else None
            if img is not None:
                images[img.name] = (int(img.size[0]), int(img.size[1]))
    out = {"scope": scope, "objectCount": len(objs), "objectsByType": dict(sorted(by_type.items())),
           "drawn": drawn, "stored": stored, "meshDatablocks": len(meshes), "instances": instances,
           "materials": len(mats), "images": len(images),
           "imagePixels": sum(w * h for w, h in images.values()),
           "heaviest": sorted(rows.values(), key=lambda r: (-r["triangles"], r["object"]))[:top]}
    if instances:
        out["instancesNote"] = ("%d instance(s) are drawn but are not in the triangle totals - they are not part of any "
                                "evaluated mesh" % instances)
    if by_coll:
        scene = bpy.context.scene
        in_scope = {o.name for o in objs}
        crow = []

        def walk(c, depth):
            names = [o.name for o in c.all_objects if o.name in in_scope]
            crow.append({"collection": c.name, "depth": depth, "objects": len(names),
                         "triangles": sum(rows[n]["triangles"] for n in names if n in rows)})
            for ch in c.children:
                walk(ch, depth + 1)
        for ch in scene.collection.children:
            walk(ch, 0)
        out["collections"] = crow[:500]
        out["collectionsNote"] = ("each row counts its child collections' objects too, and an object in two "
                                  "collections counts in both rows - the totals above count each object once")
    return out


# -------------------------------------------------------------------------------------------- dependency report

SCENE_DEPENDENCY_REPORT_PARAMS = ("object", "collection", "recursive", "limit")

# A MODIFIER THAT DOES NOTHING WITHOUT ITS OBJECT: type -> the pointer it needs (Blender keeps these modifiers and
# evaluates them as a pass-through, so a lost target changes the result with no error)
_MOD_NEEDS = {"ARMATURE": "object", "CURVE": "object", "LATTICE": "object", "SHRINKWRAP": "target",
              "SURFACE_DEFORM": "target", "MESH_DEFORM": "object", "HOOK": "object", "DATA_TRANSFER": "object",
              "BOOLEAN": "object", "MIRROR": None}


def _pointer_props(holder):
    """(identifier, value) of every Object or Collection pointer on an RNA struct."""
    out = []
    for p in holder.bl_rna.properties:
        if p.type != "POINTER" or p.identifier in ("rna_type", "id_data"):
            continue
        ft = getattr(p, "fixed_type", None)
        if ft is None or ft.identifier not in ("Object", "Collection"):
            continue
        out.append((p.identifier, getattr(holder, p.identifier, None)))
    return out


def _driver_edges(owner, idb, add, dangle):
    ad = getattr(idb, "animation_data", None)
    if ad is None:
        return
    for fc in ad.drivers:
        drv = fc.driver
        path = "%s[%d]" % (fc.data_path, fc.array_index)
        if not drv.is_valid:
            dangle(owner, "driver", path, "the driver is invalid (Blender's is_valid is false: a bad expression or a "
                                          "variable with no target)")
        for var in drv.variables:
            for t in var.targets:
                tid = getattr(t, "id", None)
                if tid is not None and isinstance(tid, bpy.types.Object):
                    add(owner, tid.name, "driver", path)
                elif tid is None and var.type in ("SINGLE_PROP", "TRANSFORMS", "LOC_DIFF", "ROTATION_DIFF"):
                    dangle(owner, "driver", "%s variable %s" % (path, var.name), "a driver variable with no target")


def _dependency_cycles(edges):
    """Loops among the objects' dependency edges (parent, constraint, modifier, driver), each a strongly connected set
    of two or more objects or one object that depends on itself. objectLevel false is a loop that passes through a
    bone - a bone parent or a bone constraint - which Blender's dependency graph resolves bone by bone: measured on
    3.6.23-5.2.1, an IK target parented to one bone of the rig its other bone's IK constraint aims at is no cycle,
    while an Empty parented to another whose Copy Location targets it prints "Dependency cycle detected"."""
    graph = {}
    for e in edges:
        if e["kind"] == "object":
            graph.setdefault(e["from"], set()).add(e["to"])
            graph.setdefault(e["to"], set())
    index, low, stack, on, comps, counter = {}, {}, [], set(), [], [0]

    def visit(root):
        # Tarjan's strongly connected components, iterative (a long parent chain would pass Python's recursion limit)
        work = [(root, iter(sorted(graph[root])))]
        index[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on.add(root)
        while work:
            node, it = work[-1]
            nxt = next(it, None)
            if nxt is None:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on.discard(w)
                        comp.append(w)
                        if w == node:
                            break
                    comps.append(sorted(comp))
            elif nxt not in index:
                index[nxt] = low[nxt] = counter[0]
                counter[0] += 1
                stack.append(nxt)
                on.add(nxt)
                work.append((nxt, iter(sorted(graph[nxt]))))
            elif nxt in on:
                low[node] = min(low[node], index[nxt])
    for n in sorted(graph):
        if n not in index:
            visit(n)
    out = []
    for comp in comps:
        members = set(comp)
        loop = [e for e in edges if e["kind"] == "object" and e["from"] in members and e["to"] in members]
        if len(comp) < 2 and not any(e["from"] == e["to"] for e in loop):
            continue
        bone = any((e["via"] == "parent" and str(e["detail"]).startswith("BONE"))
                   or "boneConstraint:" in str(e["detail"]) for e in loop)
        out.append({"objects": comp, "edges": loop, "objectLevel": not bone})
    return sorted(out, key=lambda c: c["objects"])


def op_scene_dependency_report(params):
    """What each object depends on - parent, constraint targets, modifier objects, driver targets, instanced
    collections - and every reference that is dangling or points outside the scene. Read-only.

    params:
      object (str)          also answer for this object: what it depends on and what uses it (what breaks if it goes)
      collection (str)      only the objects in this collection (recursive, default true)
      limit (int)           rows listed per list, default 50
    A dangling reference is one Blender keeps without complaint: a constraint that needs a target and has none, a
    modifier with no object to deform by, an invalid driver or one with an empty variable.
    cycles [{objects, edges, objectLevel}] are loops among those edges (2026-11-29): objectLevel true is a dependency
    cycle Blender evaluates in an arbitrary order (and is not clean); false passes through a bone, which Blender's graph
    usually resolves bone by bone (an IK target parented to another bone of the same rig) - listed, still clean.
    """
    reject_unknown(params, SCENE_DEPENDENCY_REPORT_PARAMS, "scene_dependency_report")
    tail = "NOTHING was measured."
    limit = _limit(params, tail)
    focus = None
    if params.get("object") is not None:
        try:
            focus = get_object(take(params, "object", kind=str))
        except MifOpError as exc:
            raise MifOpError("%s %s" % (exc, tail))
    objs, scope = _scope(params, tail)
    in_scene = {o.name for o in bpy.context.scene.objects}
    edges, dangling, outside = [], [], []

    def add(owner, to, via, detail, kind="object"):
        edges.append({"from": owner, "to": to, "kind": kind, "via": via, "detail": detail})
        if kind == "object" and to not in in_scene:
            outside.append({"from": owner, "to": to, "via": via, "detail": detail})

    def dangle(owner, via, detail, why):
        dangling.append({"object": owner, "via": via, "detail": detail, "why": why})

    for o in objs:
        if o.parent is not None:
            add(o.name, o.parent.name, "parent", o.parent_type + (":" + o.parent_bone if o.parent_bone else ""))
        holders = [(c, "constraint") for c in o.constraints]
        if o.pose is not None:
            holders += [(c, "boneConstraint:" + pb.name) for pb in o.pose.bones for c in pb.constraints]
        for c, via in holders:
            label = "%s %s (%s)" % (via, c.name, c.type)
            if _target_missing(c):
                dangle(o.name, via, "%s (%s)" % (c.name, c.type), "the constraint needs a target and has none")
            for ident, val in _pointer_props(c):
                if val is not None:
                    add(o.name, val.name, "constraint", "%s.%s" % (label, ident),
                        "object" if isinstance(val, bpy.types.Object) else "collection")
            for t in getattr(c, "targets", ()) or ():            # the Armature constraint's list
                if getattr(t, "target", None) is not None:
                    add(o.name, t.target.name, "constraint", "%s.targets" % label)
        for m in o.modifiers:
            need = _MOD_NEEDS.get(m.type)
            if need and getattr(m, need, "absent") is None and not (m.type == "BOOLEAN"
                                                                     and getattr(m, "operand_type", "OBJECT") != "OBJECT"):
                dangle(o.name, "modifier", "%s (%s).%s" % (m.name, m.type, need),
                       "the modifier needs an object and has none - it evaluates as if it were not there")
            for ident, val in _pointer_props(m):
                if val is not None:
                    add(o.name, val.name, "modifier", "%s (%s).%s" % (m.name, m.type, ident),
                        "object" if isinstance(val, bpy.types.Object) else "collection")
        _driver_edges(o.name, o, add, dangle)
        if o.data is not None:
            _driver_edges(o.name, o.data, add, dangle)
        if o.instance_type == "COLLECTION" and o.instance_collection is not None:
            add(o.name, o.instance_collection.name, "instance", "instance_collection", "collection")
    by_via = {}
    for e in edges:
        by_via[e["via"]] = by_via.get(e["via"], 0) + 1
    cycles = _dependency_cycles(edges)
    out = {"scope": scope, "objectsRead": len(objs), "edgeCount": len(edges), "byVia": dict(sorted(by_via.items())),
           "edges": edges[:limit], "danglingCount": len(dangling), "dangling": dangling[:limit],
           "outsideSceneCount": len(outside), "outsideScene": outside[:limit],
           "cycles": cycles[:limit], "cycleCount": len(cycles),
           "clean": not dangling and not outside and not any(c["objectLevel"] for c in cycles)}
    if focus is not None:
        out["focus"] = {"object": focus.name,
                        "dependsOn": [e for e in edges if e["from"] == focus.name][:limit],
                        "usedBy": [e for e in edges if e["to"] == focus.name and e["kind"] == "object"][:limit]}
        if focus.name not in {o.name for o in objs}:
            out["focus"]["note"] = "'%s' is outside the scope read, so dependsOn is empty" % focus.name
    return out


# --------------------------------------------------------------------------------------------- name collisions

SCENE_NAME_COLLISION_REPORT_PARAMS = ("kinds", "limit")
_NAME_KINDS = {"OBJECT": "objects", "MESH": "meshes", "MATERIAL": "materials", "IMAGE": "images",
               "COLLECTION": "collections", "ACTION": "actions", "NODE_GROUP": "node_groups", "CAMERA": "cameras",
               "LIGHT": "lights", "ARMATURE": "armatures", "CURVE": "curves", "TEXTURE": "textures"}
_NAME_DEFAULT = ("OBJECT", "MESH", "MATERIAL", "IMAGE", "COLLECTION", "ACTION")
_CROSS_KINDS = ("OBJECT", "MATERIAL", "IMAGE")      # what an exporter makes assets of: a mesh, a material, a texture
_SUFFIX = re.compile(r"^(.*)\.(\d{3,})$")
_SAFE = re.compile(r"^[A-Za-z0-9_\-]+$")            # design choice: the set every engine and file system takes


def name_byte_limit():
    """The longest datablock name this Blender stores, in UTF-8 bytes: 63 before 5.0, 255 from 5.0."""
    return 255 if bpy.app.version >= (5, 0, 0) else 63


def op_scene_name_collision_report(params):
    """Names that collide or will: equal but for case, Blender's .001 suffixes beside the name they dodged, the same
    name on an object, a material and an image, characters outside letters, digits, _ and -, names cut at the length
    limit, and objects whose data has another name. Read-only.

    params:
      kinds (list)          OBJECT, MESH, MATERIAL, IMAGE, COLLECTION, ACTION (the default), NODE_GROUP, CAMERA, LIGHT,
                            ARMATURE, CURVE, TEXTURE
      limit (int)           rows listed per finding, default 50
    Names are unique per FILE and kind, so this reads the whole file; linked datablocks are skipped (another file
    owns their names).
    """
    reject_unknown(params, SCENE_NAME_COLLISION_REPORT_PARAMS, "scene_name_collision_report")
    tail = "NOTHING was measured."
    limit = _limit(params, tail)
    kinds = params.get("kinds", list(_NAME_DEFAULT))
    if not isinstance(kinds, list) or not kinds or any(not isinstance(k, str) or k.upper() not in _NAME_KINDS
                                                       for k in kinds):
        raise MifOpError("kinds is a list of %s, not %r. %s" % (", ".join(sorted(_NAME_KINDS)), params.get("kinds"),
                                                               tail))
    kinds = list(dict.fromkeys(k.upper() for k in kinds))
    cap = name_byte_limit()
    names, skipped = {}, 0
    for k in kinds:
        pool = getattr(bpy.data, _NAME_KINDS[k], None)
        if pool is None:
            continue
        local = []
        for d in pool:
            if getattr(d, "library", None) is not None:
                skipped += 1
                continue
            local.append(d.name)
        names[k] = local
    case_groups, suffixed, unsafe, at_limit = [], [], [], []
    for k, ns in names.items():
        fold = {}
        for n in ns:
            fold.setdefault(n.casefold(), []).append(n)
        for g in fold.values():
            if len(g) > 1:
                case_groups.append({"kind": k, "names": sorted(g)})
        present = set(ns)
        for n in ns:
            m = _SUFFIX.match(n)
            if m and m.group(1) in present:
                suffixed.append({"kind": k, "name": n, "base": m.group(1)})
            if not _SAFE.match(n):
                bad = sorted(set(ch for ch in n if not re.match(r"[A-Za-z0-9_\-]", ch)))
                unsafe.append({"kind": k, "name": n, "characters": bad})
            if len(n.encode("utf-8")) >= cap:
                at_limit.append({"kind": k, "name": n, "bytes": len(n.encode("utf-8"))})
    cross = []
    seen = {}
    for k in _CROSS_KINDS:
        for n in names.get(k, ()):
            seen.setdefault(n.casefold(), set()).add(k)
    for key, ks in sorted(seen.items()):
        if len(ks) > 1:
            cross.append({"name": key, "kinds": sorted(ks)})
    mismatch = []
    if "OBJECT" in names:
        for o in bpy.data.objects:
            if o.library is not None or o.data is None or getattr(o.data, "users", 1) > 1:
                continue
            if o.data.name != o.name:
                mismatch.append({"object": o.name, "data": o.data.name, "type": o.type})
    counts = {"caseCollisions": len(case_groups), "suffixed": len(suffixed), "crossKind": len(cross),
              "unsafeCharacters": len(unsafe), "atLengthLimit": len(at_limit), "dataNameMismatch": len(mismatch)}
    return {"kinds": kinds, "namesRead": sum(len(v) for v in names.values()), "linkedSkipped": skipped,
            "nameByteLimit": cap, "counts": counts, "total": sum(counts.values()),
            "caseCollisions": case_groups[:limit], "suffixed": suffixed[:limit], "crossKind": cross[:limit],
            "unsafeCharacters": unsafe[:limit], "atLengthLimit": at_limit[:limit], "dataNameMismatch": mismatch[:limit],
            "notes": {"caseCollisions": "names equal but for case - one file or asset on a case-insensitive file system",
                      "crossKind": "the same name (ignoring case) on an object, a material or an image, which an "
                                   "exporter turns into assets side by side",
                      "unsafeCharacters": "design choice: letters, digits, _ and - are the characters every engine "
                                          "and file system takes",
                      "atLengthLimit": "%d bytes is the longest name this Blender stores; a longer one was cut" % cap,
                      "dataNameMismatch": "single-user data named apart from its object (shared data is left out)"}}


# ---------------------------------------------------------------------------------------------------- unused report

SCENE_UNUSED_REPORT_PARAMS = ("collection", "recursive", "limit")
_FAKE_KINDS = ("materials", "images", "meshes", "node_groups", "actions", "textures", "worlds", "collections")


def op_scene_unused_report(params):
    """What is held but does nothing: material slots no face uses, empty slots, vertex groups with no weight,
    modifiers off in both viewport and render, collections with no objects, and datablocks kept only by a fake user.
    Read-only.

    params:
      collection (str)      only the objects in this collection (recursive, default true)
      limit (int)           rows listed per finding, default 50
    Datablocks with NO users at all are file_info's orphans (a save deletes them; purge_orphans takes them now), not
    repeated here.
    """
    reject_unknown(params, SCENE_UNUSED_REPORT_PARAMS, "scene_unused_report")
    tail = "NOTHING was measured."
    limit = _limit(params, tail)
    objs, scope = _scope(params, tail)
    unused_slots, empty_slots, empty_groups, off_mods = [], [], [], []
    for o in objs:
        if o.type == "MESH" and o.data is not None:
            me = o.data
            n = len(me.polygons)
            used = set()
            if n:
                buf = [0] * n
                me.polygons.foreach_get("material_index", buf)
                used = set(buf)
            for i, s in enumerate(o.material_slots):
                if s.material is None:
                    empty_slots.append({"object": o.name, "slot": i})
                elif i not in used:
                    unused_slots.append({"object": o.name, "slot": i, "material": s.material.name})
            if o.vertex_groups:
                weighted = set()
                for v in me.vertices:
                    for g in v.groups:
                        if g.weight > 0.0:
                            weighted.add(g.group)
                for vg in o.vertex_groups:
                    if vg.index not in weighted:
                        empty_groups.append({"object": o.name, "group": vg.name})
        elif o.type in ("CURVE", "FONT", "SURFACE", "META"):
            for i, s in enumerate(o.material_slots):
                if s.material is None:
                    empty_slots.append({"object": o.name, "slot": i})
        for m in o.modifiers:
            if not m.show_viewport and not m.show_render:
                off_mods.append({"object": o.name, "modifier": m.name, "type": m.type})
    scene = bpy.context.scene
    empty_colls = []

    def walk(c):
        for ch in c.children:
            if len(ch.all_objects) == 0:
                empty_colls.append({"collection": ch.name, "children": len(ch.children)})
            walk(ch)
    if scope.get("collection") is None:
        walk(scene.collection)
    else:
        c = bpy.data.collections.get(scope["collection"]) or scene.collection
        walk(c)
    fake = []
    for attr in _FAKE_KINDS:
        for d in getattr(bpy.data, attr, ()):
            if getattr(d, "library", None) is None and d.use_fake_user and d.users == 1:
                fake.append({"kind": attr, "name": d.name})
    counts = {"unusedMaterialSlots": len(unused_slots), "emptyMaterialSlots": len(empty_slots),
              "emptyVertexGroups": len(empty_groups), "disabledModifiers": len(off_mods),
              "emptyCollections": len(empty_colls), "fakeUserOnly": len(fake)}
    return {"scope": scope, "objectsRead": len(objs), "counts": counts, "total": sum(counts.values()),
            "unusedMaterialSlots": unused_slots[:limit], "emptyMaterialSlots": empty_slots[:limit],
            "emptyVertexGroups": empty_groups[:limit], "disabledModifiers": off_mods[:limit],
            "emptyCollections": empty_colls[:limit], "fakeUserOnly": fake[:limit],
            "notes": {"fakeUserOnly": "file-wide: kept by its fake user alone, used by nothing",
                      "emptyCollections": "no object in it or under it; a nested empty collection is its own row"}}


# ------------------------------------------------------------------------------------------------------ scale audit

SCENE_SCALE_AUDIT_PARAMS = ("collection", "recursive", "tolerance", "sizeRangeM", "limit")


def _shear(m3):
    """The largest |cos| between two of a 3x3 matrix's columns - 0 for rotation and scale, above 0 for a shear."""
    cols = [m3.col[i].copy() for i in range(3)]
    worst = 0.0
    for a, b in ((0, 1), (0, 2), (1, 2)):
        la, lb = cols[a].length, cols[b].length
        if la > 1e-12 and lb > 1e-12:
            worst = max(worst, abs(cols[a].dot(cols[b])) / (la * lb))
    return worst


def op_scene_scale_audit(params):
    """Scales that break an export or a child: negative (mirrored, normals inside out), non-uniform, zero, unapplied on
    a mesh, a shear inherited from a stretched parent, a world size outside a range in metres, and the scene's unit
    scale. Read-only.

    params:
      collection (str)      only the objects in this collection (recursive, default true)
      tolerance (float)     relative difference counted, default 0.0001 (design choice: float32 noise is ~1e-7)
      sizeRangeM [min, max] report objects whose largest world dimension in metres is outside it
      limit (int)           rows listed per finding, default 50
    """
    reject_unknown(params, SCENE_SCALE_AUDIT_PARAMS, "scene_scale_audit")
    tail = "NOTHING was measured."
    limit = _limit(params, tail)
    tol = take_float(params, "tolerance", default=1e-4)
    if not 0.0 < tol < 1.0:
        raise MifOpError("tolerance is a relative difference above 0 and under 1, not %r. %s" % (tol, tail))
    rng = params.get("sizeRangeM")
    if rng is not None:
        if not isinstance(rng, list) or len(rng) != 2:
            raise MifOpError("sizeRangeM is [min, max] in metres, not %r. %s" % (rng, tail))
        rng = [finite_float(v, "sizeRangeM") for v in rng]
        if not 0.0 <= rng[0] < rng[1]:
            raise MifOpError("sizeRangeM is [min, max] with 0 <= min < max, not %r. %s" % (rng, tail))
    objs, scope = _scope(params, tail)
    unit = float(bpy.context.scene.unit_settings.scale_length or 1.0)
    neg, nonu, zero, unapplied, shear, size = [], [], [], [], [], []
    dg = bpy.context.evaluated_depsgraph_get() if rng is not None else None
    for o in objs:
        s = list(o.scale)              # Blender's own floats
        mw = o.matrix_world
        det = mw.to_3x3().determinant()
        if any(abs(v) < 1e-6 for v in s):
            zero.append({"object": o.name, "scale": _r(s)})
        elif det < 0.0:
            own = sum(1 for v in s if v < 0) % 2 == 1
            neg.append({"object": o.name, "scale": _r(s), "from": "own scale" if own else "a parent"})
        a = [abs(v) for v in s]
        if max(a) > 1e-6 and (max(a) - min(a)) > tol * max(a):
            nonu.append({"object": o.name, "scale": _r(s)})
        if o.type == "MESH" and any(abs(v - 1.0) > tol for v in s):
            unapplied.append({"object": o.name, "scale": _r(s)})
        if abs(det) > 1e-18:
            sh = _shear(mw.to_3x3())
            if sh > tol:
                shear.append({"object": o.name, "cosine": round(sh, 6),
                              "parent": o.parent.name if o.parent is not None else None})
        if rng is not None and o.type in _GEOMETRY_TYPES:
            lo, hi, src = world_bounds(o, dg)
            big = max(hi[k] - lo[k] for k in range(3)) * unit
            if not rng[0] <= big <= rng[1]:
                size.append({"object": o.name, "largestM": round(big, 6)})
    counts = {"negativeScale": len(neg), "nonUniformScale": len(nonu), "zeroScale": len(zero),
              "unappliedMeshScale": len(unapplied), "inheritedShear": len(shear)}
    if rng is not None:
        counts["outsideSizeRange"] = len(size)
    out = {"scope": scope, "objectsRead": len(objs), "tolerance": tol, "unitScale": unit, "counts": counts,
           "total": sum(counts.values()), "negativeScale": neg[:limit], "nonUniformScale": nonu[:limit],
           "zeroScale": zero[:limit], "unappliedMeshScale": unapplied[:limit], "inheritedShear": shear[:limit]}
    if rng is not None:
        out["outsideSizeRange"] = size[:limit]
        out["sizeRangeM"] = rng
    if abs(unit - 1.0) > 1e-9:
        out["unitScaleNote"] = ("the scene's unit scale is %g, not 1: every exported length is multiplied by it "
                                "(scene_info says more)" % unit)
    return out


# -------------------------------------------------------------------------------------------------- transform audit

SCENE_TRANSFORM_AUDIT_PARAMS = ("collection", "recursive", "farDistance", "pivotMargin", "limit")


def _float32_step(d):
    """The spacing of float32 values at magnitude d - the precision a position that far out keeps on a GPU."""
    if d <= 0.0:
        return 0.0
    return 2.0 ** (math.floor(math.log2(d)) - 23)


def op_scene_transform_audit(params):
    """Transforms that surprise an exporter or a level: unapplied rotation on a mesh, objects far from the origin, a
    pivot outside its own geometry, delta transforms, a parent inverse that is not identity, and non-finite matrices.
    Read-only.

    params:
      collection (str)      only the objects in this collection (recursive, default true)
      farDistance (float)   an origin farther than this from the world origin is reported, default 10000 units
                            (design choice; the reply gives float32's step at each distance found)
      pivotMargin (float)   an origin more than this outside its own evaluated geometry's bounds, default 0
      limit (int)           rows listed per finding, default 50
    """
    reject_unknown(params, SCENE_TRANSFORM_AUDIT_PARAMS, "scene_transform_audit")
    tail = "NOTHING was measured."
    limit = _limit(params, tail)
    far = take_float(params, "farDistance", default=10000.0)
    if far <= 0.0:
        raise MifOpError("farDistance is above 0, not %r. %s" % (far, tail))
    margin = take_float(params, "pivotMargin", default=0.0)
    if margin < 0.0:
        raise MifOpError("pivotMargin is 0 or more, not %r. %s" % (margin, tail))
    objs, scope = _scope(params, tail)
    dg = bpy.context.evaluated_depsgraph_get()
    rot, far_rows, pivot, delta, inverse, bad = [], [], [], [], [], []
    for o in objs:
        mw = o.matrix_world
        if not all(math.isfinite(mw[i][j]) for i in range(4) for j in range(4)):
            bad.append({"object": o.name})
            continue
        if o.type == "MESH" and not rotation_is_identity(o):
            rot.append({"object": o.name, "rotationMode": o.rotation_mode,
                        "rotationEulerDeg": _r([math.degrees(a) for a in o.rotation_euler], 4)})
        d = mw.translation.length
        if d > far:
            far_rows.append({"object": o.name, "distance": round(d, 4), "float32Step": _float32_step(d)})
        if o.type in _GEOMETRY_TYPES:
            pts, src = world_points(o, dg)
            if src == "geometry":
                lo = [min(p[k] for p in pts) for k in range(3)]
                hi = [max(p[k] for p in pts) for k in range(3)]
                t = mw.translation
                gap = math.sqrt(sum(max(lo[k] - t[k], 0.0, t[k] - hi[k]) ** 2 for k in range(3)))
                if gap > margin + 1e-9 * max(1.0, d):
                    pivot.append({"object": o.name, "outsideBy": round(gap, 6), "origin": _r(t),
                                  "boundsMin": _r(lo), "boundsMax": _r(hi)})
        dl = [float(v) for v in o.delta_location]
        dr = [float(v) for v in o.delta_rotation_euler]
        dq = o.delta_rotation_quaternion
        ds = [float(v) for v in o.delta_scale]
        if (any(abs(v) > 1e-9 for v in dl) or any(abs(v) > 1e-9 for v in dr) or any(abs(v - 1.0) > 1e-9 for v in ds)
                or abs(abs(dq[0]) - 1.0) > 1e-9):
            delta.append({"object": o.name, "deltaLocation": _r(dl), "deltaRotationEulerDeg":
                          _r([math.degrees(a) for a in dr], 4), "deltaScale": _r(ds)})
        if o.parent is not None and not _is_identity(o.matrix_parent_inverse):
            inverse.append({"object": o.name, "parent": o.parent.name,
                            "inverseTranslation": _r(o.matrix_parent_inverse.to_translation())})
    counts = {"unappliedMeshRotation": len(rot), "farFromOrigin": len(far_rows), "pivotOutsideGeometry": len(pivot),
              "deltaTransforms": len(delta), "parentInverseNotIdentity": len(inverse), "nonFinite": len(bad)}
    return {"scope": scope, "objectsRead": len(objs), "farDistance": far, "pivotMargin": margin, "counts": counts,
            "total": sum(counts.values()), "unappliedMeshRotation": rot[:limit], "farFromOrigin": far_rows[:limit],
            "pivotOutsideGeometry": pivot[:limit], "deltaTransforms": delta[:limit],
            "parentInverseNotIdentity": inverse[:limit], "nonFinite": bad[:limit],
            "notes": {"parentInverseNotIdentity": "the local transform is not the offset from the parent - what an "
                                                  "exporter writes; set_parent leaves the inverse identity",
                      "deltaTransforms": "an offset on top of location, rotation and scale that the transform fields "
                                         "do not show",
                      "farFromOrigin": "float32Step is the spacing of float32 positions at that distance (2^(e-23))"}}


# -------------------------------------------------------------------------------------------- arrays and scatters

def _copy_into(src, linked, colls, name):
    """One copy of `src` (its own data unless linked), linked into `colls`."""
    dup = src.copy()
    if src.data is not None and not linked:
        dup.data = src.data.copy()
    if name:
        dup.name = name
    for c in colls:
        c.objects.link(dup)
    return dup


def _target_collections(params, src, tail):
    name = take(params, "collection", kind=str)
    if name is None:
        colls = [c for c in src.users_collection]
        return colls or [bpy.context.scene.collection]
    coll = bpy.data.collections.get(name)
    if coll is None and name in (bpy.context.scene.collection.name, "Scene Collection"):
        coll = bpy.context.scene.collection
    if coll is None:
        raise MifOpError("no collection named '%s'. %s" % (name, tail))
    return [coll]


def _vec3(params, key, tail, default=None):
    v = params.get(key, default)
    if v is None:
        return None
    if (not isinstance(v, (list, tuple)) or len(v) != 3
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)):
        raise MifOpError("%s is three finite numbers [x, y, z], not %r. %s" % (key, v, tail))
    return Vector(finite_floats(v, key))


OBJECT_ARRAY_PARAMS = ("object", "pattern", "count", "counts", "offset", "radius", "axis", "faceCenter", "linked",
                       "collection", "name", "limit")
_ARRAY_PATTERNS = ("LINE", "GRID", "CIRCLE")


def op_object_array(params):
    """Copies of one object placed in a line, a grid or a circle - fence posts, a shelf of jars, a ring of chairs -
    each its own object, every copy's world position read back.

    params:
      object (str)          required, the object copied (it stays where it is: the array's first place)
      pattern (str)         LINE (default), GRID or CIRCLE
      count (int)           LINE and CIRCLE: how many objects the array holds, the original included (2-1001), as
                            Blender's Array modifier counts
      counts [nx, ny, nz]   GRID: places per axis, the original at [0, 0, 0] (each 1 or more, 2-1001 in all)
      offset [x, y, z]      LINE: the world step from one place to the next; GRID: the spacing along X, Y and Z
      radius (float)        CIRCLE: the circle's radius; the original sits on it at angle 0, the centre radius away
                            along the axis after `axis` (X for Z, Y for X, Z for Y)
      axis (str)            CIRCLE: X, Y or Z (default Z), the axis the circle turns about
      faceCenter (bool)     CIRCLE: turn each copy with its angle, as a ring of chairs (default true)
      linked (bool)         share the original's data (default true, as Alt+D); false gives each copy its own
      collection (str)      where the copies go (default the original's collections)
      name (str)            the copies' name (default the original's; Blender suffixes .001)
      limit (int)           copies listed in the reply (default 50; the count covers all)
    Copies carry the original's parent, modifiers and materials; its children are not copied.
    """
    reject_unknown(params, OBJECT_ARRAY_PARAMS, "object_array")
    tail = "NOTHING was created."
    src = get_object(take(params, "object", required=True, kind=str))
    limit = _limit(params, tail)
    pattern = str(take(params, "pattern", default="LINE", kind=str)).upper()
    if pattern not in _ARRAY_PATTERNS:
        raise MifOpError("pattern is LINE, GRID or CIRCLE, not %r. %s" % (params.get("pattern"), tail))
    owners = {"count": ("LINE", "CIRCLE"), "counts": ("GRID",), "offset": ("LINE", "GRID"), "radius": ("CIRCLE",),
              "axis": ("CIRCLE",), "faceCenter": ("CIRCLE",)}
    wrong = sorted(k for k, pats in owners.items() if params.get(k) is not None and pattern not in pats)
    if wrong:
        raise MifOpError("%s %s not used by pattern %s. %s" % (", ".join(wrong), "is" if len(wrong) == 1 else "are",
                                                              pattern, tail))
    linked = take_bool(params, "linked", default=True)
    name = take(params, "name", kind=str)
    colls = _target_collections(params, src, tail)
    base = src.matrix_world.copy()
    mats = []
    if pattern == "LINE":
        n = take_int(params, "count", required=True)
        step = _vec3(params, "offset", tail)
        if step is None:
            raise MifOpError("LINE needs offset [x, y, z], the step between places. %s" % tail)
        if not 2 <= n <= _OBJECTS_CAP + 1:
            raise MifOpError("count is 2-%d, not %d. %s" % (_OBJECTS_CAP + 1, n, tail))
        if step.length == 0:
            raise MifOpError("offset is zero - every copy would sit on the original. %s" % tail)
        mats = [Matrix.Translation(step * i) @ base for i in range(1, n)]
    elif pattern == "GRID":
        counts = params.get("counts")
        if (not isinstance(counts, list) or len(counts) != 3
                or not all(isinstance(c, int) and not isinstance(c, bool) and c >= 1 for c in counts)):
            raise MifOpError("GRID needs counts [nx, ny, nz], whole numbers 1 or more, not %r. %s" % (counts, tail))
        total = counts[0] * counts[1] * counts[2]
        if not 2 <= total <= _OBJECTS_CAP + 1:
            raise MifOpError("counts make %d places; a grid is 2-%d. %s" % (total, _OBJECTS_CAP + 1, tail))
        step = _vec3(params, "offset", tail)
        if step is None:
            raise MifOpError("GRID needs offset [x, y, z], the spacing along each axis. %s" % tail)
        for k, c in enumerate(counts):
            if c > 1 and step[k] == 0:
                raise MifOpError("offset along %s is 0 with %d places there - they would coincide. %s"
                                 % ("XYZ"[k], c, tail))
        for i in range(counts[0]):
            for j in range(counts[1]):
                for k in range(counts[2]):
                    if i or j or k:
                        mats.append(Matrix.Translation(Vector((i * step[0], j * step[1], k * step[2]))) @ base)
    else:
        n = take_int(params, "count", required=True)
        if not 2 <= n <= _OBJECTS_CAP + 1:
            raise MifOpError("count is 2-%d, not %d. %s" % (_OBJECTS_CAP + 1, n, tail))
        radius = take_float(params, "radius", required=True)
        if not (math.isfinite(radius) and radius > 0):
            raise MifOpError("radius is a number above 0, not %r. %s" % (radius, tail))
        axis = str(take(params, "axis", default="Z", kind=str)).upper()
        if axis not in _AXIS_WORDS:
            raise MifOpError("axis is X, Y or Z, not %r. %s" % (params.get("axis"), tail))
        face = take_bool(params, "faceCenter", default=True)
        out_axis = Vector([0.0, 0.0, 0.0])
        out_axis[(_AXIS_WORDS[axis] + 1) % 3] = 1.0
        centre = base.translation - out_axis * radius
        for i in range(1, n):
            rot = Matrix.Rotation(2.0 * math.pi * i / n, 4, axis)
            pivot = Matrix.Translation(centre) @ rot @ Matrix.Translation(-centre)
            if face:
                mats.append(pivot @ base)
            else:
                mats.append(Matrix.Translation((pivot @ base).translation - base.translation) @ base)
    made = []
    for m in mats:
        dup = _copy_into(src, linked, colls, name)
        dup.matrix_world = m
        made.append((dup, m))
    bpy.context.view_layer.update()
    err = max((dup.matrix_world.translation - m.translation).length for dup, m in made)
    locs = [dup.matrix_world.translation for dup, _m in made] + [base.translation]
    return {"object": src.name, "pattern": pattern, "created": len(made), "linked": linked,
            "collections": [c.name for c in colls],
            "copies": [{"name": d.name, "location": _r(d.matrix_world.translation)} for d, _m in made[:limit]],
            "copiesTruncated": len(made) > limit, "maxPlacementError": round(err, 9),
            "extent": {"min": _r([min(p[k] for p in locs) for k in range(3)]),
                       "max": _r([max(p[k] for p in locs) for k in range(3)])},
            "note": "origins are placed; children of the original are not copied"}


OBJECT_SCATTER_PARAMS = ("objects", "target", "count", "seed", "minDistance", "alignToNormal", "rotationRandom",
                         "scaleRange", "maxSlopeDeg", "linked", "collection", "maxAttempts", "limit")


def op_object_scatter(params):
    """Scatter copies of objects over a mesh's surface - rocks on a slope, props on a floor - each its own object with
    its origin on the surface, spaced at least minDistance apart, every placement read back.

    params:
      objects [str]         required, the objects copied (each place picks one at random)
      target (str)          required, the mesh scattered over (its evaluated surface in world space)
      count (int)           copies wanted, 1-1000
      seed (int)            the random draw (default 0); the same seed and scene give the same places
      minDistance (float)   no two copies' origins closer than this, world units (default 0)
      alignToNormal (bool)  turn each copy's local Z to the surface normal (default false: the source's rotation)
      rotationRandom (float) radians: a random turn of 0 to this about the copy's Z (default 0)
      scaleRange [min, max] a random uniform scale factor in this range (default [1, 1])
      maxSlopeDeg (float)   only faces whose normal is within this many degrees of world +Z (default no limit)
      linked (bool)         share each source's data (default true)
      collection (str)      where the copies go (default the target's collections)
      maxAttempts (int)     random points tried before giving up (default 30 x count)
      limit (int)           copies listed (default 50)
    Points are drawn uniformly by area. A source whose origin is not at its base sits into or above the surface -
    set_origin bottom first. Fewer than count are placed when minDistance leaves no room: placed says so.
    """
    import bisect
    import random
    reject_unknown(params, OBJECT_SCATTER_PARAMS, "object_scatter")
    tail = "NOTHING was created."
    srcs = _object_list(params, tail)
    try:
        target = get_object(take(params, "target", required=True, kind=str), want_mesh=True)
    except MifOpError as exc:
        raise MifOpError("target: %s %s" % (exc, tail))
    if target in srcs:
        raise MifOpError("'%s' is both a source and the target. %s" % (target.name, tail))
    count = take_int(params, "count", required=True)
    if not 1 <= count <= _OBJECTS_CAP:
        raise MifOpError("count is 1-%d, not %d. %s" % (_OBJECTS_CAP, count, tail))
    seed = take_int(params, "seed", default=0)
    min_d = take_float(params, "minDistance", default=0.0)
    if not (math.isfinite(min_d) and min_d >= 0):
        raise MifOpError("minDistance is 0 or more, not %r. %s" % (min_d, tail))
    align = take_bool(params, "alignToNormal", default=False)
    spin = take_float(params, "rotationRandom", default=0.0)
    if not (math.isfinite(spin) and 0 <= spin <= 2 * math.pi + 1e-9):
        raise MifOpError("rotationRandom is radians, 0 to 2 pi, not %r. %s" % (spin, tail))
    sr = params.get("scaleRange", [1.0, 1.0])
    if (not isinstance(sr, list) or len(sr) != 2
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
                       for x in sr) or sr[0] > sr[1]):
        raise MifOpError("scaleRange is [min, max], two numbers above 0 with min <= max, not %r. %s" % (sr, tail))
    slope = take_float(params, "maxSlopeDeg", default=None)
    if slope is not None and not (math.isfinite(slope) and 0 <= slope <= 180):
        raise MifOpError("maxSlopeDeg is 0-180, not %r. %s" % (slope, tail))
    attempts = take_int(params, "maxAttempts", default=30 * count)
    if not 1 <= attempts <= 1000000:
        raise MifOpError("maxAttempts is 1-1000000, not %d. %s" % (attempts, tail))
    linked = take_bool(params, "linked", default=True)
    limit = _limit(params, tail)
    colls = _target_collections(params, target, tail)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = target.evaluated_get(dg)
    me = ev.to_mesh()
    tris = []
    try:
        mw = target.matrix_world
        me.calc_loop_triangles()
        cos_lim = math.cos(math.radians(slope)) if slope is not None else None
        for t in me.loop_triangles:
            a, b, c = (mw @ me.vertices[i].co for i in t.vertices)
            n = (b - a).cross(c - a)
            area = n.length / 2.0
            if area <= 0:
                continue
            n.normalize()
            if cos_lim is not None and n.z < cos_lim - 1e-9:
                continue
            tris.append((a, b, c, n, area))
    finally:
        ev.to_mesh_clear()
    if not tris:
        raise MifOpError("'%s' has no face to scatter on%s. %s"
                         % (target.name, " within maxSlopeDeg %g" % slope if slope is not None else "", tail))
    total = sum(t[4] for t in tris)
    cum, acc = [], 0.0
    for t in tris:
        acc += t[4]
        cum.append(acc)
    rng = random.Random(seed)
    placed, tried, rejected = [], 0, 0
    buckets = {}
    while len(placed) < count and tried < attempts:
        tried += 1
        k = min(bisect.bisect_left(cum, rng.random() * total), len(tris) - 1)
        a, b, c, n, _area = tris[k]
        u, v = rng.random(), rng.random()
        if u + v > 1.0:
            u, v = 1.0 - u, 1.0 - v
        p = a + (b - a) * u + (c - a) * v
        src = srcs[rng.randrange(len(srcs))]
        turn = rng.random() * spin
        scale = sr[0] + (sr[1] - sr[0]) * rng.random()
        if min_d > 0:
            key = tuple(int(math.floor(p[i] / min_d)) for i in range(3))
            near = [q for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                    for q in buckets.get((key[0] + dx, key[1] + dy, key[2] + dz), ())]
            if any((q - p).length < min_d for q in near):
                rejected += 1
                continue
            buckets.setdefault(key, []).append(p)
        placed.append((src, p, n, turn, scale))
    made = []
    for src, p, n, turn, scale in placed:
        dup = _copy_into(src, linked, colls, None)
        _loc, rot, scl = src.matrix_world.decompose()
        if align:
            rot = Vector((0.0, 0.0, 1.0)).rotation_difference(n)
        if turn:
            rot = rot @ Matrix.Rotation(turn, 3, "Z").to_quaternion()
        dup.matrix_world = Matrix.LocRotScale(p, rot, scl * scale)
        made.append((dup, src, p, n))
    bpy.context.view_layer.update()
    locs = [d.matrix_world.translation.copy() for d, _s, _p, _n in made]
    gap = None
    if len(locs) > 1:
        gap = min((locs[i] - locs[j]).length for i in range(len(locs)) for j in range(i + 1, len(locs)))
    err = max(((d.matrix_world.translation - p).length for d, _s, p, _n in made), default=0.0)
    out = {"target": target.name, "requested": count, "placed": len(made), "attempts": tried,
           "rejectedByDistance": rejected, "surfaceArea": round(total, 6), "seed": seed, "linked": linked,
           "measuredMinDistance": round(gap, 6) if gap is not None else None,
           "maxPlacementError": round(err, 9), "collections": [c.name for c in colls],
           "copies": [{"name": d.name, "source": s.name, "location": _r(p), "normal": _r(n)}
                      for d, s, p, n in made[:limit]], "copiesTruncated": len(made) > limit}
    if len(made) < count:
        out["shortNote"] = ("%d of %d placed: minDistance %g left no room within %d attempts - lower it or raise "
                            "maxAttempts" % (len(made), count, min_d, attempts))
    return out


# -------------------------------------------------------------------------------------------------------- set_cursor

SET_CURSOR_PARAMS = ("location", "rotation", "toObject", "toBounds", "pivotPoint")


def _cursor_state(sc):
    c = sc.cursor
    return {"location": _r(c.location), "rotation": _r(c.matrix.to_euler("XYZ")), "rotationMode": c.rotation_mode,
            "pivotPoint": sc.tool_settings.transform_pivot_point}


def op_set_cursor(params):
    """Place Blender's 3D cursor and choose the transform pivot point - where the editor's own add-object, snap and
    origin-to-cursor tools work from - or read both with no parameters.

    params:
      location [x, y, z]    world position
      rotation [x, y, z]    radians, Euler XYZ (written through the cursor's matrix, whatever its rotation mode)
      toObject (str)        the cursor to an object's origin (and its rotation unless rotation is given)
      toBounds (str)        the cursor to the centre of an object's evaluated world bounds
      pivotPoint (str)      the scene's transform pivot: BOUNDING_BOX_CENTER, CURSOR, INDIVIDUAL_ORIGINS,
                            MEDIAN_POINT or ACTIVE_ELEMENT (this build's list)
    One of location, toObject and toBounds at most. Every typed op here takes its position itself; this is for
    the editor's own tools and for someone at the screen.
    Reply: before and after {location, rotation, rotationMode, pivotPoint}, changed.
    """
    reject_unknown(params, SET_CURSOR_PARAMS, "set_cursor")
    tail = "NOTHING was changed."
    sc = bpy.context.scene
    given = [k for k in ("location", "toObject", "toBounds") if params.get(k) is not None]
    if len(given) > 1:
        raise MifOpError("pass one of location, toObject and toBounds, not %s. %s" % (" and ".join(given), tail))
    loc = _vec3(params, "location", tail)
    rot = _vec3(params, "rotation", tail)
    obj_rot = None
    for key in ("toObject", "toBounds"):
        if params.get(key) is not None:
            try:
                o = get_object(take(params, key, kind=str))
            except MifOpError as exc:
                raise MifOpError("%s: %s %s" % (key, exc, tail))
            if key == "toObject":
                loc = o.matrix_world.translation.copy()
                obj_rot = o.matrix_world.to_euler("XYZ")
            else:
                lo, hi, _src = world_bounds(o)
                loc = Vector([(lo[k] + hi[k]) / 2.0 for k in range(3)])
    pivot = take(params, "pivotPoint", kind=str)
    if pivot is not None:
        valid = _enum_ids(bpy.types.ToolSettings, "transform_pivot_point")
        if pivot.upper() not in valid:
            raise MifOpError("pivotPoint is one of %s, not %r. %s" % (", ".join(valid), pivot, tail))
        pivot = pivot.upper()
    from mathutils import Euler                    # here: the offline gate's mathutils stub has no Euler
    before = _cursor_state(sc)
    if loc is not None or rot is not None or obj_rot is not None:
        c = sc.cursor
        cur = c.matrix
        euler = rot if rot is not None else (obj_rot if obj_rot is not None else cur.to_euler("XYZ"))
        c.matrix = (Matrix.Translation(loc if loc is not None else cur.translation)
                    @ Euler(euler, "XYZ").to_matrix().to_4x4())
    if pivot is not None:
        sc.tool_settings.transform_pivot_point = pivot
    after = _cursor_state(sc)
    return {"before": before, "after": after, "changed": before != after}


# ------------------------------------------------------------------------------------------- set_object_properties

SET_OBJECT_PROPERTIES_PARAMS = ("object", "objects", "pattern", "collection", "recursive", "settings", "limit")
# THE ONES ANOTHER OP OWNS, refused naming it: a write here would skip what that op checks and reads back.
_OBJ_PROP_OWNERS = {
    "name": "rename_object or batch_rename", "parent": "set_parent", "parent_type": "set_parent",
    "parent_bone": "set_parent", "matrix_world": "transform_object", "matrix_basis": "transform_object",
    "matrix_local": "transform_object", "matrix_parent_inverse": "set_parent", "location": "transform_object",
    "rotation_euler": "transform_object", "rotation_quaternion": "transform_object",
    "rotation_axis_angle": "transform_object", "scale": "transform_object", "data": "remap_datablock",
    "hide_viewport": "set_object_visibility", "hide_render": "set_object_visibility",
    "hide_select": "set_object_visibility", "display_type": "set_object_visibility",
    "show_wire": "set_object_visibility", "show_in_front": "set_object_visibility",
    "show_bounds": "set_object_visibility", "is_holdout": "set_object_visibility",
    "is_shadow_catcher": "set_object_visibility", "visible_camera": "set_object_visibility",
    "visible_diffuse": "set_object_visibility", "visible_glossy": "set_object_visibility",
    "visible_transmission": "set_object_visibility", "visible_volume_scatter": "set_object_visibility",
    "visible_shadow": "set_object_visibility", "field": "set_force_field", "rigid_body": "add_rigid_body",
    "active_material": "set_material_slots", "animation_data": "assign_action",
}


def _plain(v):
    if hasattr(v, "bl_rna") and hasattr(v, "name") and not isinstance(v, str):
        return v.name
    if hasattr(v, "__len__") and not isinstance(v, str):
        return [round(float(x), 6) if isinstance(x, float) else x for x in v]
    return round(float(v), 6) if isinstance(v, float) else v


def op_set_object_properties(params):
    """Write Object settings by their RNA names on one object or many at once - pass_index, color, empty_display_size,
    show_name, track_axis, instance_type, delta_location ... - checked on every object before the first write and read
    back from each.

    params:
      object (str) | objects [str] | pattern (str) | collection (str)   one selector: a name, names, a name glob (or
                            substring) over the scene's objects, or a collection's objects (recursive, default true)
      settings {identifier: value}   required: Object properties by RNA identifier, each validated by its own type
                            (enum items, finite numbers, strict booleans, a datablock pointer by name)
      limit (int)           object rows listed (default 50; the counts cover all)
    A property another op owns - a transform, the parent, the name, visibility and ray flags, the force field, the
    rigid body - is refused naming that op. ALL OR NOTHING: every value is snapshotted first and put back on any
    refusal. At most 1000 objects a call.
    Reply: objects, changed (values that differ from before), written {object: {identifier: value read back}},
    before.
    """
    from .ops_common import write_rna_property
    reject_unknown(params, SET_OBJECT_PROPERTIES_PARAMS, "set_object_properties")
    tail = "NOTHING was changed."
    sel = [k for k in ("object", "objects", "pattern", "collection") if params.get(k) is not None]
    if len(sel) != 1:
        raise MifOpError("give one selector - object, objects, pattern or collection - not %s. %s"
                         % (", ".join(sel) or "none", tail))
    if sel[0] == "object":
        objs = [get_object(take(params, "object", kind=str))]
    elif sel[0] == "objects":
        objs = _object_list(params, tail)
    elif sel[0] == "pattern":
        pat = str(take(params, "pattern", kind=str)).lower()
        glob_mode = any(ch in pat for ch in "*?[")
        objs = [o for o in bpy.context.scene.objects
                if (fnmatch.fnmatchcase(o.name.lower(), pat) if glob_mode else pat in o.name.lower())]
        if not objs:
            raise MifOpError("pattern '%s' matches no object in the scene. %s" % (pat, tail))
    else:
        objs, _scope_desc = _scope(params, tail)
        if not objs:
            raise MifOpError("collection '%s' holds no object in the scene. %s" % (params.get("collection"), tail))
    if len(objs) > _OBJECTS_CAP:
        raise MifOpError("%d objects match; one call takes up to %d. %s" % (len(objs), _OBJECTS_CAP, tail))
    settings = params.get("settings")
    if not isinstance(settings, dict) or not settings:
        raise MifOpError("settings is a non-empty object of {identifier: value}, e.g. {\"pass_index\": 3}. %s" % tail)
    limit = _limit(params, tail)
    owned = sorted(k for k in settings if k in _OBJ_PROP_OWNERS)
    if owned:
        raise MifOpError("refused: %s - that op writes it, checks it and reads it back. %s"
                         % ("; ".join("%s belongs to %s" % (k, _OBJ_PROP_OWNERS[k]) for k in owned), tail))
    for o in objs:
        require_editable(o)
        for key in settings:
            rna = o.bl_rna.properties.get(key)
            if rna is None or key.startswith("bl_") or key == "rna_type":
                raise MifOpError("object '%s' (%s) has no property '%s'. %s" % (o.name, o.type, key, tail))
            if rna.is_readonly:
                raise MifOpError("'%s' is read-only on an object - it reports state. %s" % (key, tail))
    before, written, undo = {}, {}, []
    try:
        for o in objs:
            row_b = {}
            for key, value in settings.items():
                old = getattr(o, key)
                undo.append((o, key, old if not hasattr(old, "__len__") or isinstance(old, str) else list(old)))
                row_b[key] = _plain(old)
                write_rna_property(o, key, value, tail, "object '%s'" % o.name, "object", tuple(_OBJ_PROP_OWNERS))
            before[o.name] = row_b
            written[o.name] = {k: _plain(getattr(o, k)) for k in settings}
    except MifOpError:
        for o, key, old in reversed(undo):
            try:
                setattr(o, key, old)
            except (TypeError, ValueError, AttributeError):
                pass
        raise
    changed = sum(1 for n in written for k in written[n] if written[n][k] != before[n][k])
    names = [o.name for o in objs]
    return {"objects": len(objs), "changed": changed,
            "written": {n: written[n] for n in names[:limit]}, "before": {n: before[n] for n in names[:limit]},
            "rowsTruncated": len(objs) > limit}


OPS = {
    "object_select_by_rule": op_object_select_by_rule,
    "object_align": op_object_align,
    "object_drop_to_floor": op_object_drop_to_floor,
    "scene_stats": op_scene_stats,
    "scene_dependency_report": op_scene_dependency_report,
    "scene_name_collision_report": op_scene_name_collision_report,
    "scene_unused_report": op_scene_unused_report,
    "scene_scale_audit": op_scene_scale_audit,
    "scene_transform_audit": op_scene_transform_audit,
    "object_array": op_object_array,
    "object_scatter": op_object_scatter,
    "set_cursor": op_set_cursor,
    "set_object_properties": op_set_object_properties,
}
