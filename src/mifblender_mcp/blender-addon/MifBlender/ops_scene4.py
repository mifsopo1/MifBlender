"""Scene, objects and settings, fourth batch: the editor's tool settings, a visual transform kept, objects mirrored
across a plane, a whole scene rescaled, objects snapped to a grid and stood on a surface, collections linked, moved and
ordered, and an exposure solved from a render (2026-11-29).

WHAT THIS IS FOR. Each of these was raw bpy before:
  - set_tool_settings: snapping, proportional editing, the mesh select mode, auto-keying and the transform orientation
    are the scene's ToolSettings, which the editor's own tools read; set_cursor wrote only the cursor and the pivot.
  - apply_visual_transform: what the constraints and the parent put an object (or a pose bone) at, written into its
    own location, rotation and scale - Blender's Apply Visual Transform - optionally with the constraints taken off, so
    the result holds without them. apply_transform bakes into the mesh; bake_to_keyframes writes keys.
  - mirror_object: objects reflected across a world plane - in place or as copies - with NO negative scale: each one's
    transform is the reflection composed with a flip of one LOCAL axis, and its mesh (or curve) data is flipped along
    that axis with every face's winding reversed, so it is not inside out. mirror_side mirrors one kit part across its
    own local X; symmetrize_mesh mirrors half a mesh onto the other.
  - rescale_scene: every root object of the scene scaled about a pivot (children follow their parents), its location
    and scale keys too, camera clip and orthographic scale and focus distance, and light power by the square of the
    factor - with the settings it does NOT scale listed by object. scene_scale_audit reads scales; set_scene_units is
    the unit display.
  - snap_objects_to_grid: origins (or their bounds' corner or centre) rounded onto a grid, rotations onto an angle step.
  - orient_to_surface: objects stood on a mesh: the surface point on the line through each origin, its normal, and the
    smallest rotation that turns the object's chosen axis onto it. object_drop_to_floor moves only.
  - link_collection: an EXISTING collection linked under another collection or a scene's root, unlinked, moved, or its
    siblings put in order. create_collection makes new ones; link_objects links objects.
  - solve_exposure: a small render of the scene camera, its scene-linear mean (or a box's) measured, and the exposure
    that puts it on a target written. light_exposure_meter predicts the light at a point by formula; this measures what
    the camera sees, materials and bounces included.

UNITS. World units (Blender units) unless a key says otherwise; angles in degrees where the key ends in Deg. A mirror's
plane is a world axis through a world point. The render in solve_exposure is the Combined pass written as a 32-bit
OpenEXR, which holds scene-linear values before the view transform and before exposure - so the measured mean does not
depend on the exposure in force, and exposure = log2(target / mean) exactly (Blender multiplies the linear image by
2^exposure before the view transform).

THE DATA PATH. Objects are moved through matrix_world, parents first and one depth level at a time with a
view_layer.update() between levels (a child's world matrix is read through its parent's evaluated one), then re-read
after a last update and compared with what was planned; every reply's "after" is that read. Pose bones go through
PoseBone.matrix the same way. Mesh data is flipped with Mesh.transform (shape keys included) and its faces reversed
with bmesh, in OBJECT mode. A collection's per-view-layer flags (exclude, hide in viewport, holdout, indirect only) are
saved before a link change and put back after, because Blender makes new layer collections for a relinked one.
"""
import math
import os
import tempfile

import bmesh
import bpy
from mathutils import Matrix, Vector

from .ops_common import (MifOpError, check_output_path, finite_floats, get_object, refuse_override_data,
                         reject_unknown, require_editable, rnd, take, take_bool, take_float, take_int)
from .ops_sceneaudit import _axes, _move_world, _object_list, world_bounds

SET_TOOL_SETTINGS_PARAMS = ("snap", "snapElements", "snapTarget", "snapAlignRotation", "proportional",
                            "proportionalObjects", "proportionalFalloff", "proportionalSize", "selectMode", "autoKey",
                            "keyType", "orientation")
APPLY_VISUAL_TRANSFORM_PARAMS = ("objects", "object", "bones", "removeConstraints")
MIRROR_OBJECT_PARAMS = ("objects", "object", "axis", "origin", "about", "copy", "newNames")
RESCALE_SCENE_PARAMS = ("factor", "pivot", "cameras", "lightPower", "dryRun", "lightRadius")
SNAP_OBJECTS_TO_GRID_PARAMS = ("objects", "object", "step", "offset", "by", "axes", "rotationStepDeg", "dryRun")
ORIENT_TO_SURFACE_PARAMS = ("objects", "object", "target", "axis", "direction", "place", "offset", "maxDistance")
LINK_COLLECTION_PARAMS = ("collection", "mode", "parent", "scene", "order", "before", "after")
SOLVE_EXPOSURE_PARAMS = ("target", "region", "resolution", "samples", "apply")

_CHANGED = "NOTHING was changed."
_CREATED = "NOTHING was created."
_EPS = 1e-6
_LUM = (0.2126, 0.7152, 0.0722)            # Rec. 709 luminance weights, scene-linear
_SELECT_MODES = ("VERTEX", "EDGE", "FACE")
_TRANSFORM_PATHS = ("location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale",
                    "delta_location", "delta_rotation_euler", "delta_rotation_quaternion", "delta_scale")


# ----------------------------------------------------------------------------------------------------- shared helpers
def _vec3(params, key, tail, default=None):
    raw = take(params, key, default=None)
    if raw is None:
        return default
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("%s is [x, y, z], not %r. %s" % (key, raw, tail))
    return Vector(finite_floats(raw, key))


def _depth(obj):
    d, p = 0, obj.parent
    while p is not None:
        d, p = d + 1, p.parent
    return d


def _write_worlds(plan):
    """Set each object's matrix_world, parents before children, one depth level at a time with an update between."""
    levels = {}
    for obj, mat in plan:
        levels.setdefault(_depth(obj), []).append((obj, mat))
    for d in sorted(levels):
        for obj, mat in levels[d]:
            obj.matrix_world = mat
        bpy.context.view_layer.update()


def _matrix_error(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(4) for j in range(4))


def _transform_fcurves(obj):
    from .ops_anim import _fcurves                                   # noqa: PLC0415 - the one version-aware reader
    return [fc for fc in _fcurves(obj) if fc.data_path in _TRANSFORM_PATHS]


# -------------------------------------------------------------------------------------------------- set_tool_settings
def _ids(holder, prop):
    return [i.identifier for i in holder.bl_rna.properties[prop].enum_items]


def _tool_state(sc):
    ts = sc.tool_settings
    sm = tuple(ts.mesh_select_mode)
    return {"snap": bool(ts.use_snap), "snapElements": sorted(ts.snap_elements), "snapTarget": ts.snap_target,
            "snapAlignRotation": bool(ts.use_snap_align_rotation), "proportional": bool(ts.use_proportional_edit),
            "proportionalObjects": bool(ts.use_proportional_edit_objects),
            "proportionalFalloff": ts.proportional_edit_falloff, "proportionalSize": round(float(ts.proportional_size), 6),
            "selectMode": [m for m, on in zip(_SELECT_MODES, sm) if on], "autoKey": bool(ts.use_keyframe_insert_auto),
            "keyType": ts.keyframe_type, "orientation": sc.transform_orientation_slots[0].type}


def op_set_tool_settings(params):
    """The scene's tool settings the editor's own tools read: snapping (on, the elements, the target, align rotation),
    proportional editing (in edit mode, for objects, the falloff and the size), the mesh select mode, auto-keying and
    its key type, and the transform orientation. Called with nothing, it reads them (readOnly true).

    params:
      snap (bool), snapElements (list)   e.g. [VERTEX, EDGE] - this build's list (5.0 adds GRID)
      snapTarget (str)                   CLOSEST, CENTER, MEDIAN or ACTIVE
      snapAlignRotation (bool)
      proportional (bool)                edit mode; proportionalObjects (bool) object mode
      proportionalFalloff (str)          SMOOTH, SPHERE, ROOT, INVERSE_SQUARE, SHARP, LINEAR, CONSTANT, RANDOM
      proportionalSize (float)           the falloff radius, above 0
      selectMode (list)                  VERTEX, EDGE, FACE - one or more
      autoKey (bool), keyType (str)      KEYFRAME, BREAKDOWN, MOVING_HOLD, EXTREME, JITTER (4.2+ GENERATED)
      orientation (str)                  GLOBAL, LOCAL, NORMAL, GIMBAL, VIEW, CURSOR, PARENT or a custom one's name
    The pivot point is set_cursor's. Every value is checked before any is written; the reply's after is read back.
    No typed op here reads these: they are for the editor's tools and someone at the screen.
    """
    reject_unknown(params, SET_TOOL_SETTINGS_PARAMS, "set_tool_settings")
    tail = _CHANGED
    sc = bpy.context.scene
    ts = sc.tool_settings
    slot = sc.transform_orientation_slots[0]
    want = {}
    for key in ("snap", "snapAlignRotation", "proportional", "proportionalObjects", "autoKey"):
        if params.get(key) is not None:
            want[key] = take_bool(params, key)
    for key, holder, prop in (("snapTarget", ts, "snap_target"), ("proportionalFalloff", ts, "proportional_edit_falloff"),
                              ("keyType", ts, "keyframe_type"), ("orientation", slot, "type")):
        raw = take(params, key, kind=str)
        if raw is None:
            continue
        valid = _ids(holder, prop)
        got = raw if raw in valid else raw.upper()
        if got not in valid:
            raise MifOpError("%s is one of %s on this build, not %r. %s" % (key, ", ".join(valid), raw, tail))
        want[key] = got
    raw = take(params, "snapElements", kind=list)
    if raw is not None:
        valid = _ids(ts, "snap_elements")
        if not raw or any(not isinstance(e, str) or e.upper() not in valid for e in raw):
            raise MifOpError("snapElements is a non-empty list of %s, not %r. %s" % (", ".join(valid), raw, tail))
        if len({e.upper() for e in raw}) != len(raw):
            raise MifOpError("snapElements names an element twice. %s" % tail)
        want["snapElements"] = sorted(e.upper() for e in raw)
    raw = take(params, "selectMode", kind=list)
    if raw is not None:
        if not raw or any(not isinstance(e, str) or e.upper() not in _SELECT_MODES for e in raw):
            raise MifOpError("selectMode is a non-empty list of VERTEX, EDGE and FACE, not %r. %s" % (raw, tail))
        if len({e.upper() for e in raw}) != len(raw):
            raise MifOpError("selectMode names a mode twice. %s" % tail)
        want["selectMode"] = [m for m in _SELECT_MODES if m in {e.upper() for e in raw}]
    size = take_float(params, "proportionalSize")
    if size is not None:
        prop = ts.bl_rna.properties["proportional_size"]
        if not prop.hard_min <= size <= prop.hard_max or size <= 0.0:
            raise MifOpError("proportionalSize is above 0 and at most %g, not %r. %s" % (prop.hard_max, size, tail))
        want["proportionalSize"] = size
    before = _tool_state(sc)
    if not want:
        return {"readOnly": True, "scene": sc.name, "settings": before, "changed": []}
    setters = {"snap": lambda v: setattr(ts, "use_snap", v),
               "snapElements": lambda v: setattr(ts, "snap_elements", set(v)),
               "snapTarget": lambda v: setattr(ts, "snap_target", v),
               "snapAlignRotation": lambda v: setattr(ts, "use_snap_align_rotation", v),
               "proportional": lambda v: setattr(ts, "use_proportional_edit", v),
               "proportionalObjects": lambda v: setattr(ts, "use_proportional_edit_objects", v),
               "proportionalFalloff": lambda v: setattr(ts, "proportional_edit_falloff", v),
               "proportionalSize": lambda v: setattr(ts, "proportional_size", v),
               "selectMode": lambda v: setattr(ts, "mesh_select_mode", tuple(m in v for m in _SELECT_MODES)),
               "autoKey": lambda v: setattr(ts, "use_keyframe_insert_auto", v),
               "keyType": lambda v: setattr(ts, "keyframe_type", v),
               "orientation": lambda v: setattr(slot, "type", v)}
    for key, value in want.items():
        setters[key](value)
    after = _tool_state(sc)
    not_held = [k for k, v in want.items()
                if (abs(after[k] - v) > 1e-6 if k == "proportionalSize" else after[k] != v)]
    out = {"readOnly": False, "scene": sc.name, "before": before, "after": after,
           "changed": sorted(k for k in after if after[k] != before[k]), "notHeld": not_held}
    if not_held:
        out["warning"] = "these were written and read back different: %s" % ", ".join(not_held)
    return out


# ---------------------------------------------------------------------------------------------- apply_visual_transform
def op_apply_visual_transform(params):
    """Write what the constraints and the parent put an object - or a pose bone - at into its own location, rotation
    and scale (Blender's Apply Visual Transform), and optionally take its constraints off so the result holds alone.

    params:
      objects (list[str]) / object (str)   the objects; with bones, one ARMATURE
      bones (list[str])                    pose bones of that armature instead of the object
      removeConstraints (bool)             also remove every constraint of each object (or bone), default false
    The world (pose-space) matrices are read first, the constraints removed if asked, then each transform written,
    parents first. Kept constraints act again on the new transform, so a relative one (Child Of, a Limit) can move it on
    - read worldDrift. A sheared matrix (a rotated child of a stretched parent) has no exact location, rotation and
    scale: worldDrift says how far the nearest one is.
    Reply: rows {name, constraintsRemoved, constraintsKept, locationBefore / After, rotationAfter (Euler XYZ),
    scaleAfter, worldDrift}, maxWorldDrift.
    """
    reject_unknown(params, APPLY_VISUAL_TRANSFORM_PARAMS, "apply_visual_transform")
    tail = _CHANGED
    take(params, "object", default=None, kind=str)
    objs = _object_list(params, tail, key="objects")
    remove = take_bool(params, "removeConstraints", default=False)
    bones = take(params, "bones", kind=list)
    for o in objs:
        require_editable(o, "apply a visual transform to")
    if bones is not None:
        if len(objs) != 1 or objs[0].type != "ARMATURE":
            raise MifOpError("bones needs exactly one ARMATURE object. %s" % tail)
        arm = objs[0]
        if arm.mode == "EDIT":
            raise MifOpError("'%s' is in EDIT mode, where pose bones are not evaluated - leave it first. %s"
                             % (arm.name, tail))
        if not bones or any(not isinstance(b, str) or not b for b in bones) or len(set(bones)) != len(bones):
            raise MifOpError("bones is a non-empty list of distinct bone names. %s" % tail)
        missing = [b for b in bones if arm.pose.bones.get(b) is None]
        if missing:
            raise MifOpError("'%s' has no bone %s. %s" % (arm.name, ", ".join(missing), tail))
        holders = [arm.pose.bones[b] for b in bones]
    else:
        holders = objs
    if remove:
        owner = objs[0] if bones is not None else None
        for h in holders:
            for c in h.constraints:
                refuse_override_data(c, owner or h, "constraint", "changed")
    bpy.context.view_layer.update()
    if bones is not None:
        arm = objs[0]
        target = {pb.name: pb.matrix.copy() for pb in holders}
        loc0 = {pb.name: rnd(pb.location) for pb in holders}
    else:
        target = {o.name: o.matrix_world.copy() for o in holders}
        loc0 = {o.name: rnd(o.location) for o in holders}
    removed = {}
    if remove:
        for h in holders:
            removed[h.name] = [c.name for c in h.constraints]
            for c in list(h.constraints):
                h.constraints.remove(c)
    if bones is not None:
        levels = {}
        for pb in holders:
            levels.setdefault(len(pb.parent_recursive), []).append(pb)
        for d in sorted(levels):
            for pb in levels[d]:
                pb.matrix = target[pb.name]
            bpy.context.view_layer.update()
    else:
        _write_worlds([(o, target[o.name]) for o in holders])
    bpy.context.view_layer.update()
    rows = []
    for h in holders:
        now = h.matrix if bones is not None else h.matrix_world
        rot = h.matrix_basis.to_euler("XYZ")
        rows.append({"name": h.name, "constraintsRemoved": removed.get(h.name, []), "constraintsKept": len(h.constraints),
                     "locationBefore": loc0[h.name], "locationAfter": rnd(h.location), "rotationAfter": rnd(rot),
                     "scaleAfter": rnd(h.scale), "worldDrift": round(_matrix_error(now, target[h.name]), 6)})
    drift = max(r["worldDrift"] for r in rows)
    out = {"armature": objs[0].name if bones is not None else None, "space": "POSE" if bones is not None else "WORLD",
           "rows": rows, "count": len(rows), "maxWorldDrift": drift}
    if drift > 1e-4:
        out["driftNote"] = ("a row's world (pose) matrix is not the one read before the write: a kept constraint acts "
                            "again on the new transform, or the matrix is sheared, which no location, rotation and "
                            "scale can hold")
    return out


# ------------------------------------------------------------------------------------------------------ mirror_object
_DIRECTED = ("LIGHT", "CAMERA", "SPEAKER")
_MIRRORABLE = ("MESH", "CURVE", "EMPTY", "LIGHT", "CAMERA", "SPEAKER", "LIGHT_PROBE", "LIGHTPROBE")


def _swap_side(name):
    for a, b in (("_L", "_R"), ("_R", "_L"), (".L", ".R"), (".R", ".L"), ("_l", "_r"), ("_r", "_l")):
        if name.endswith(a):
            return name[:-len(a)] + b
    return name + "_mirror"


def _reflection(n, p):
    """The 4x4 reflection across the plane through p with unit normal n."""
    m = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            m[i][j] = (1.0 if i == j else 0.0) - 2.0 * n[i] * n[j]
    return Matrix.Translation(p) @ m @ Matrix.Translation(-p)


def _flip(k):
    m = Matrix.Identity(4)
    m[k][k] = -1.0
    return m


def _world_verts(obj):
    mw = obj.matrix_world
    return [mw @ v.co for v in obj.data.vertices]


def _signed_volume(me, det):
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        return round(float(bm.calc_volume(signed=True)) * det, 6)
    finally:
        bm.free()


def op_mirror_object(params):
    """Mirror objects across a world plane - in place or as copies - with no negative scale: each transform is the
    reflection times a flip of one local axis, and a mesh's or curve's data is flipped along that axis with every face's
    winding reversed, so nothing is inside out.

    params:
      objects (list[str]) / object (str)   MESH, CURVE, EMPTY, LIGHT, CAMERA, SPEAKER or LIGHT_PROBE objects
      axis (str)                           X, Y or Z: the plane's normal, a world axis (default X)
      origin [x, y, z]                     a point on the plane (default the world origin); or
      about (str)                          an object whose world origin is on the plane
      copy (bool)                          make mirrored copies beside the sources (default false: in place)
      newNames (list[str])                 the copies' names, one per object; default _L / _R (.L / .R) swapped, else
                                           the name + "_mirror"
    In place, an object's children are mirrored with it (listed in alsoMirrored); a copy is refused for an object with
    children. The local axis flipped is the one most along the plane's normal (X for a light, camera or speaker, so
    their -Z still points where the reflection does). A mesh shared with another object is given its own copy first.
    Refused: an animated transform (the next frame would write it back), constraints (they act again: apply them first
    with apply_visual_transform), custom split normals (reversed faces would point them inward), a FONT or other type.
    Reply: rows {name, source, requestedName, nameWasSuffixed, flippedLocalAxis, locationBefore, locationAfter,
    maxVertexError (a mesh's world vertices against the reflection of the source's), signedVolumeBefore / After,
    madeSingleUser}, maxVertexError, negativeScaleCount (0).
    """
    reject_unknown(params, MIRROR_OBJECT_PARAMS, "mirror_object")
    copy = take_bool(params, "copy", default=False)
    tail = _CREATED if copy else _CHANGED
    take(params, "object", default=None, kind=str)
    objs = _object_list(params, tail, key="objects")
    axis_name = str(take(params, "axis", default="X", kind=str)).upper()
    if axis_name not in ("X", "Y", "Z"):
        raise MifOpError("axis is X, Y or Z, not %r. %s" % (params.get("axis"), tail))
    n = Vector([1.0 if "XYZ"[i] == axis_name else 0.0 for i in range(3)])
    about = take(params, "about", kind=str)
    origin = _vec3(params, "origin", tail)
    if about is not None and origin is not None:
        raise MifOpError("pass origin or about, not both - they are two planes. %s" % tail)
    if about is not None:
        try:
            p = get_object(about).matrix_world.translation.copy()
        except MifOpError as exc:
            raise MifOpError("about: %s %s" % (exc, tail))
    else:
        p = origin if origin is not None else Vector((0.0, 0.0, 0.0))
    names = take(params, "newNames", kind=list)
    if names is not None:
        if not copy:
            raise MifOpError("newNames names copies: pass copy true, or leave it out. %s" % tail)
        if len(names) != len(objs) or any(not isinstance(s, str) or not s.strip() for s in names):
            raise MifOpError("newNames is one non-empty name per object (%d), not %r. %s" % (len(objs), names, tail))
    work = list(objs)
    also = []
    if not copy:
        listed = {o.name for o in objs}
        for o in objs:
            for c in o.children_recursive:
                if c.name not in listed:
                    listed.add(c.name)
                    work.append(c)
                    also.append(c.name)
    for o in work:
        if o.type not in _MIRRORABLE:
            raise MifOpError("'%s' is a %s; mirror_object mirrors MESH, CURVE, EMPTY, LIGHT, CAMERA, SPEAKER and "
                             "LIGHT_PROBE objects. %s" % (o.name, o.type, tail))
        require_editable(o, "mirror")
        if copy and o.children:
            raise MifOpError("'%s' has children; a copy mirrors one object - mirror the hierarchy in place (on a "
                             "duplicate_object copy). %s" % (o.name, tail))
        if _transform_fcurves(o):
            raise MifOpError("'%s' has an animated transform: the next frame change writes the keys back over the "
                             "mirror. %s" % (o.name, tail))
        if len(o.constraints):
            raise MifOpError("'%s' has %d constraint(s), which act again on a mirrored transform - apply them first "
                             "(apply_visual_transform removeConstraints). %s" % (o.name, len(o.constraints), tail))
        if o.type == "MESH":
            if o.mode != "OBJECT":
                raise MifOpError("'%s' is in %s mode; leave it first. %s" % (o.name, o.mode, tail))
            if getattr(o.data, "has_custom_normals", False):
                raise MifOpError("'%s' has custom split normals: reversed faces would point them inward - clear them "
                                 "(remove_mesh_attributes CUSTOM_NORMALS) first. %s" % (o.name, tail))
    bpy.context.view_layer.update()
    refl = _reflection(n, p)
    plan = []
    for i, o in enumerate(work):
        w = o.matrix_world.copy()
        if o.type in _DIRECTED:
            k = 0
        else:
            m3 = w.to_3x3()
            k = max(range(3), key=lambda j: abs(m3.col[j].normalized().dot(n)) if m3.col[j].length > 1e-12 else -1.0)
        src_verts = _world_verts(o) if o.type == "MESH" else None
        vol0 = _signed_volume(o.data, w.to_3x3().determinant()) if o.type == "MESH" else None
        plan.append({"src": o, "w": w, "k": k, "target": refl @ w @ _flip(k), "verts": src_verts, "vol": vol0,
                     "name": (names[i] if names else _swap_side(o.name)) if copy else o.name})
    rows = []
    writes = []
    for item in plan:
        o, k = item["src"], item["k"]
        single = False
        if copy:
            ob = o.copy()
            if o.data is not None and o.type in ("MESH", "CURVE"):
                ob.data = o.data.copy()
            ob.name = item["name"]
            for c in (o.users_collection or [bpy.context.scene.collection]):
                c.objects.link(ob)
        else:
            ob = o
            if o.type in ("MESH", "CURVE") and o.data.users > 1:
                ob.data = o.data.copy()
                single = True
        if ob.type in ("MESH", "CURVE"):
            fm = _flip(k)
            if ob.type == "MESH":
                ob.data.transform(fm, shape_keys=True)
                bm = bmesh.new()
                try:
                    bm.from_mesh(ob.data)
                    bmesh.ops.reverse_faces(bm, faces=list(bm.faces), flip_multires=True)
                    bm.to_mesh(ob.data)
                finally:
                    bm.free()
                ob.data.update()
            else:
                ob.data.transform(fm)
        item["obj"] = ob
        item["single"] = single
        writes.append((ob, item["target"]))
    _write_worlds(writes)
    bpy.context.view_layer.update()
    worst = 0.0
    for item in plan:
        ob = item["obj"]
        row = {"name": ob.name, "source": item["src"].name, "type": ob.type, "flippedLocalAxis": "XYZ"[item["k"]],
               "locationBefore": rnd(item["w"].translation), "locationAfter": rnd(ob.matrix_world.translation),
               "transformError": round(_matrix_error(ob.matrix_world, item["target"]), 6),
               "determinant": round(ob.matrix_world.to_3x3().determinant(), 6), "madeSingleUser": item["single"]}
        if copy:
            row["requestedName"] = item["name"]
            row["nameWasSuffixed"] = ob.name != item["name"]
        if item["verts"] is not None:
            now = _world_verts(ob)
            err = max(((refl @ a) - b).length for a, b in zip(item["verts"], now)) if now else 0.0
            row["maxVertexError"] = round(err, 6)
            worst = max(worst, err)
            row["signedVolumeBefore"] = item["vol"]
            row["signedVolumeAfter"] = _signed_volume(ob.data, ob.matrix_world.to_3x3().determinant())
        rows.append(row)
    return {"axis": axis_name, "origin": rnd(p), "copy": copy, "rows": rows, "count": len(rows), "alsoMirrored": also,
            "maxVertexError": round(worst, 6),
            "negativeScaleCount": sum(1 for r in rows if r["determinant"] < 0)}


# ------------------------------------------------------------------------------------------------------ rescale_scene
_SIM_MODIFIERS = ("CLOTH", "SOFT_BODY", "FLUID", "DYNAMIC_PAINT", "OCEAN", "COLLISION")
_DISTANCE_CONSTRAINTS = {"LIMIT_DISTANCE": "distance", "STRETCH_TO": "rest_length", "LIMIT_LOCATION": "min / max",
                         "FLOOR": "offset", "SHRINKWRAP": "distance", "TRANSFORM": "from / to ranges"}


def op_rescale_scene(params):
    """Rescale the whole scene about a pivot by one factor: every root object's location and scale (children follow),
    their location and scale keys, cameras' clip, orthographic scale and focus distance, light power by the factor
    squared - and a list of what it does not scale.

    params:
      factor (float, required)   above 0, not 1 (1e-6 to 1e6)
      pivot [x, y, z]            the point that stays put, default the world origin
      cameras (bool)             scale clip start / end, ortho_scale and the focus distance, default true
      lightPower (bool)          POINT, SPOT and AREA power x factor^2, so the light on a surface at the scaled distance
                                 is what it was (inverse square), default true; a Sun is irradiance and is kept
      lightRadius (bool)         POINT and SPOT radius (shadow_soft_size) x factor, default true - an object's scale
                                 does not reach it in Cycles or EEVEE (measured 2026-12-02, 3.6-5.3), so without this
                                 the scaled scene's shadows change softness; an area light's size follows its scale
      dryRun (bool)              plan and report, write nothing
    A root is an object of this scene with no parent; a parentless object's location, delta location and scale are
    written directly (loc' = pivot + factor x (loc + delta - pivot) - delta x factor), and so are its fcurves' keys and
    handles. Refused: a root's action shared with an object that is not a root, a linked root.
    notScaled lists, by object: point and spot light radius (only with lightRadius false), simulation modifiers and
    particle systems (their
    settings are in metres and seconds), rigid bodies and the scene's gravity, and constraints holding a distance.
    Reply: factor, pivot, roots, objectsMoved, keysScaled, cameras, lights, notScaled, maxPlacementError (every scene
    object's world matrix against the pivot scale of the one before), boundsBefore / After.
    """
    reject_unknown(params, RESCALE_SCENE_PARAMS, "rescale_scene")
    dry = take_bool(params, "dryRun", default=False)
    tail = "NOTHING was changed." if not dry else "NOTHING was planned."
    f = take_float(params, "factor", required=True)
    if not (1e-6 <= f <= 1e6) or abs(f - 1.0) < 1e-12:
        raise MifOpError("factor is 1e-6 to 1e6 and not 1, not %r. %s" % (f, tail))
    piv = _vec3(params, "pivot", tail, Vector((0.0, 0.0, 0.0)))
    do_cams = take_bool(params, "cameras", default=True)
    do_power = take_bool(params, "lightPower", default=True)
    do_radius = take_bool(params, "lightRadius", default=True)
    sc = bpy.context.scene
    objs = list(sc.objects)
    if not objs:
        raise MifOpError("the scene has no objects. %s" % tail)
    roots = [o for o in objs if o.parent is None]
    for o in roots:
        require_editable(o, "rescale")
    actions = {}
    for o in objs:
        ad = o.animation_data
        if ad is not None and ad.action is not None:
            actions.setdefault(ad.action.name, []).append(o)
    root_names = {o.name for o in roots}
    for o in roots:
        if _transform_fcurves(o):
            users = actions.get(o.animation_data.action.name, [])
            others = [u.name for u in users if u.name not in root_names]
            if others:
                raise MifOpError("'%s''s action '%s' is also used by %s, which is not a root - scaling its location "
                                 "keys would move that object too. %s"
                                 % (o.name, o.animation_data.action.name, ", ".join(others), tail))
    bpy.context.view_layer.update()
    s_mat = Matrix.Translation(piv) @ Matrix.Diagonal((f, f, f, 1.0)) @ Matrix.Translation(-piv)
    predicted = {o.name: s_mat @ o.matrix_world for o in objs}

    def bounds():
        lo, hi = [math.inf] * 3, [-math.inf] * 3
        for o in objs:
            if o.type not in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
                continue
            a, b, _src = world_bounds(o)
            lo = [min(lo[i], a[i]) for i in range(3)]
            hi = [max(hi[i], b[i]) for i in range(3)]
        return (rnd(lo), rnd(hi)) if lo[0] != math.inf else (None, None)

    b_lo, b_hi = bounds()
    not_scaled = []
    # POINT AND SPOT RADIUS (MEASURED 2026-12-02): an object's scale does not reach shadow_soft_size - a pole's shadow
    # rendered identical with the light object scaled x3 and moved 0.0 in every pixel, while radius x3 moved it 0.15 to
    # 0.27, in Cycles and EEVEE on 3.6.23, 4.2.17, 5.0.1, 5.2.1 and 5.3.0 - so the radius is written x factor here, or
    # the scaled scene's shadows sharpen (factor > 1) or blur (< 1). An area light's size is scaled by its object's
    # scale (light_exposure_meter reads size x scale), which this op already writes on a root.
    radius = [o.name for o in objs if o.type == "LIGHT" and o.data.type in ("POINT", "SPOT")]
    if radius and not do_radius:
        not_scaled.append({"what": "point and spot light radius (shadow_soft_size) - lightRadius false", "objects": radius})
    sims = [o.name for o in objs if any(m.type in _SIM_MODIFIERS for m in o.modifiers)
            or len(getattr(o, "particle_systems", ()))]
    if sims:
        not_scaled.append({"what": "simulation modifiers and particle systems (settings in metres and seconds)",
                           "objects": sims})
    rigid = [o.name for o in objs if o.rigid_body is not None]
    if rigid or sc.rigidbody_world is not None:
        not_scaled.append({"what": "rigid bodies and the scene's gravity", "objects": rigid})
    cons = sorted({"%s (%s %s)" % (o.name, c.type, _DISTANCE_CONSTRAINTS[c.type]) for o in objs
                   for c in o.constraints if c.type in _DISTANCE_CONSTRAINTS})
    if cons:
        not_scaled.append({"what": "constraints holding a distance", "objects": cons})
    cam_rows, light_rows, keys, seen_lights = [], [], 0, {}
    seen_actions = set()
    if not dry:
        for o in roots:
            dl = Vector(o.delta_location)
            o.location = piv * (1.0 - f) + Vector(o.location) * f
            o.delta_location = dl * f
            o.scale = Vector(o.scale) * f
            ad = o.animation_data
            if ad is not None and ad.action is not None and ad.action.name not in seen_actions:
                seen_actions.add(ad.action.name)
                for fc in _transform_fcurves(o):
                    if fc.data_path == "location":
                        a, b = f, piv[fc.array_index] * (1.0 - f)
                    elif fc.data_path in ("scale", "delta_location"):
                        a, b = f, 0.0
                    else:
                        continue
                    for kp in fc.keyframe_points:
                        for attr in ("co", "handle_left", "handle_right"):
                            v = getattr(kp, attr)
                            setattr(kp, attr, (v[0], v[1] * a + b))
                        keys += 1
                    fc.update()
    for o in objs:
        if o.type == "CAMERA" and do_cams:
            cam = o.data
            row = {"name": o.name, "clipStartBefore": round(cam.clip_start, 6), "clipEndBefore": round(cam.clip_end, 6)}
            if not dry:
                cam.clip_start, cam.clip_end = cam.clip_start * f, cam.clip_end * f
                cam.ortho_scale = cam.ortho_scale * f
                cam.dof.focus_distance = cam.dof.focus_distance * f
            row.update({"clipStart": round(cam.clip_start, 6), "clipEnd": round(cam.clip_end, 6),
                        "orthoScale": round(cam.ortho_scale, 6), "focusDistance": round(cam.dof.focus_distance, 6)})
            cam_rows.append(row)
        elif o.type == "LIGHT" and o.data.type in ("POINT", "SPOT", "AREA") and (do_power or do_radius):
            # ONE WRITE PER LIGHT DATABLOCK (2026-12-02): two objects sharing a light's data had its power x f^4
            ld = o.data
            row = {"name": o.name, "type": ld.type, "light": ld.name}
            if ld.name in seen_lights:
                row["sharedWith"] = seen_lights[ld.name]
                light_rows.append(row)
                continue
            seen_lights[ld.name] = o.name
            if do_power:
                row["energyBefore"] = round(ld.energy, 6)
                if not dry:
                    ld.energy = ld.energy * f * f
                row["energy"] = round(ld.energy, 6)
            if do_radius and ld.type in ("POINT", "SPOT"):
                row["radiusBefore"] = round(ld.shadow_soft_size, 6)
                if not dry:
                    ld.shadow_soft_size = ld.shadow_soft_size * f
                row["radius"] = round(ld.shadow_soft_size, 6)
            light_rows.append(row)
    if not dry:
        sc.frame_set(sc.frame_current)
    bpy.context.view_layer.update()
    err = max(_matrix_error(o.matrix_world, predicted[o.name]) for o in objs) if not dry else None
    a_lo, a_hi = bounds() if not dry else (None, None)
    return {"dryRun": dry, "factor": f, "pivot": rnd(piv), "roots": sorted(root_names), "objectsMoved": len(objs),
            "keysScaled": keys, "cameras": cam_rows, "lights": light_rows, "notScaled": not_scaled,
            "maxPlacementError": round(err, 6) if err is not None else None,
            "boundsBefore": {"min": b_lo, "max": b_hi}, "boundsAfter": {"min": a_lo, "max": a_hi}}


# ------------------------------------------------------------------------------------------------ snap_objects_to_grid
_SNAP_BY = ("ORIGIN", "BOUNDS_MIN", "BOUNDS_CENTER")


def _ref_point(obj, by):
    if by == "ORIGIN":
        return obj.matrix_world.translation.copy()
    lo, hi, _src = world_bounds(obj)
    if by == "BOUNDS_MIN":
        return Vector(lo)
    return Vector([(lo[i] + hi[i]) / 2.0 for i in range(3)])


def op_snap_objects_to_grid(params):
    """Round objects onto a grid: each origin - or its evaluated bounds' minimum corner or centre - to the nearest grid
    point on the axes given, and optionally each Euler rotation to an angle step.

    params:
      objects (list[str]) / object (str)
      step (float, required)      the grid spacing, above 0
      offset [x, y, z]            a grid point, default the world origin
      by (str)                    ORIGIN (default), BOUNDS_MIN or BOUNDS_CENTER
      axes (list)                 X, Y, Z (default all three)
      rotationStepDeg (float)     round each object's own Euler rotation to this step first (0-180); an object in
                                  QUATERNION or AXIS_ANGLE mode is listed in rotationSkipped
      dryRun (bool)               report the moves, write nothing
    Parents are snapped before their children, and a child is measured where its parent left it.
    Reply: rows {name, before, after, moved, rotationBefore / After}, movedCount, alreadyOnGrid, maxOffGridAfter
    (re-measured).
    """
    reject_unknown(params, SNAP_OBJECTS_TO_GRID_PARAMS, "snap_objects_to_grid")
    dry = take_bool(params, "dryRun", default=False)
    tail = _CHANGED
    take(params, "object", default=None, kind=str)
    objs = _object_list(params, tail, key="objects")
    step = take_float(params, "step", required=True)
    if not step > 1e-9:
        raise MifOpError("step is above 0, not %r. %s" % (step, tail))
    off = _vec3(params, "offset", tail, Vector((0.0, 0.0, 0.0)))
    by = str(take(params, "by", default="ORIGIN", kind=str)).upper()
    if by not in _SNAP_BY:
        raise MifOpError("by is ORIGIN, BOUNDS_MIN or BOUNDS_CENTER, not %r. %s" % (params.get("by"), tail))
    axes = _axes(params, tail, default=["X", "Y", "Z"])
    rstep = take_float(params, "rotationStepDeg")
    if rstep is not None and not 0.0 < rstep <= 180.0:
        raise MifOpError("rotationStepDeg is above 0 and at most 180, not %r. %s" % (rstep, tail))
    for o in objs:
        require_editable(o, "snap")
        if _transform_fcurves(o):
            raise MifOpError("'%s' has an animated transform: the next frame change writes the keys back over the "
                             "snap. %s" % (o.name, tail))
    bpy.context.view_layer.update()

    def snapped(pt):
        q = pt.copy()
        for i in axes:
            q[i] = off[i] + round((pt[i] - off[i]) / step) * step
        return q

    rows, skipped = [], []
    levels = {}
    for o in objs:
        levels.setdefault(_depth(o), []).append(o)
    for d in sorted(levels):
        for o in levels[d]:
            row = {"name": o.name}
            if rstep is not None:
                if o.rotation_mode in ("QUATERNION", "AXIS_ANGLE"):
                    skipped.append(o.name)
                else:
                    r0 = [math.degrees(a) for a in o.rotation_euler]
                    r1 = [round(a / rstep) * rstep for a in r0]
                    row["rotationBeforeDeg"] = rnd(r0, 4)
                    row["rotationAfterDeg"] = rnd(r1, 4)
                    if not dry:
                        o.rotation_euler = [math.radians(a) for a in r1]
                        bpy.context.view_layer.update()
            pt = _ref_point(o, by)
            goal = snapped(pt)
            row["before"] = rnd(pt)
            row["moved"] = rnd(goal - pt)
            if not dry and (goal - pt).length > 0.0:
                _move_world(o, goal - pt)
            rows.append((o, row, goal))
        if not dry:
            bpy.context.view_layer.update()
    worst = 0.0
    for o, row, goal in rows:
        now = _ref_point(o, by) if not dry else goal
        row["after"] = rnd(now)
        worst = max(worst, (snapped(now) - now).length)
    out_rows = [r for _o, r, _g in rows]
    moved = sum(1 for r in out_rows if any(abs(v) > 1e-9 for v in r["moved"]))
    return {"dryRun": dry, "step": step, "offset": rnd(off), "by": by, "axes": ["XYZ"[i] for i in axes],
            "rows": out_rows, "count": len(out_rows), "movedCount": moved, "alreadyOnGrid": len(out_rows) - moved,
            "rotationSkipped": skipped, "maxOffGridAfter": round(worst, 9)}


# -------------------------------------------------------------------------------------------------- orient_to_surface
def _axis_vec(raw, tail):
    word = str(raw).upper().strip()
    sign = -1.0 if word.startswith("-") else 1.0
    letter = word.lstrip("+-")
    if letter not in ("X", "Y", "Z"):
        raise MifOpError("axis is X, Y or Z with an optional sign (-Z), not %r. %s" % (raw, tail))
    v = Vector((0.0, 0.0, 0.0))
    v["XYZ".index(letter)] = sign
    return v


def op_orient_to_surface(params):
    """Stand objects on a mesh: find the surface on the line through each origin, turn the object by the smallest
    rotation that puts its chosen axis along the surface normal there, and optionally move its origin onto it.

    params:
      objects (list[str]) / object (str)
      target (str, required)      the MESH whose evaluated surface (modifiers applied) is read, in world space
      axis (str)                  the object's local axis turned onto the normal, default Z (-Z, X ... with a sign)
      direction [x, y, z]         the line through each origin, default [0, 0, -1]: the hit nearest the origin either
                                  way along it is used
      place (bool)                move the origin onto the hit (plus offset along the normal), default true
      offset (float)              the distance above the surface along the normal, default 0
      maxDistance (float)         how far along the line to look each way, default 1000
    A face seen from its back (its normal away from the origin's side) is used with its normal turned round, and
    counted in backfaceHits. Rotation keeps the object's heading as near as the smallest turn allows; scale is kept.
    Objects whose line misses are listed in missed and not moved.
    Reply: rows {name, hit, normal, angleBeforeDeg, angleAfterDeg (re-measured), moved}, missed, backfaceHits.
    """
    reject_unknown(params, ORIENT_TO_SURFACE_PARAMS, "orient_to_surface")
    tail = _CHANGED
    take(params, "object", default=None, kind=str)
    objs = _object_list(params, tail, key="objects")
    tname = take(params, "target", required=True, kind=str)
    try:
        tgt = get_object(tname)
    except MifOpError as exc:
        raise MifOpError("target: %s %s" % (exc, tail))
    if tgt.type != "MESH":
        raise MifOpError("target '%s' is a %s, not a MESH. %s" % (tgt.name, tgt.type, tail))
    if any(o.name == tgt.name for o in objs):
        raise MifOpError("'%s' is both the target and an object to move. %s" % (tgt.name, tail))
    axis = _axis_vec(take(params, "axis", default="Z", kind=str), tail)
    dvec = _vec3(params, "direction", tail, Vector((0.0, 0.0, -1.0)))
    if dvec.length < 1e-9:
        raise MifOpError("direction [0, 0, 0] has no direction. %s" % tail)
    dvec = dvec.normalized()
    place = take_bool(params, "place", default=True)
    offset = take_float(params, "offset", default=0.0)
    if params.get("offset") is not None and not place:
        raise MifOpError("offset is the height above the surface the origin is put at: it needs place true. %s" % tail)
    max_d = take_float(params, "maxDistance", default=1000.0)
    if not max_d > 0.0:
        raise MifOpError("maxDistance is above 0, not %r. %s" % (max_d, tail))
    for o in objs:
        require_editable(o, "orient")
        if _transform_fcurves(o):
            raise MifOpError("'%s' has an animated transform: the next frame change writes the keys back. %s"
                             % (o.name, tail))
    from .ops_topology import _surface_tree                          # noqa: PLC0415 - the snapping ops' world BVH
    bpy.context.view_layer.update()
    tree = _surface_tree(tgt)
    plan, missed, back = [], [], 0
    for o in objs:
        w = o.matrix_world.copy()
        p = w.translation.copy()
        best = None
        for s in (1.0, -1.0):
            loc, nrm, _i, dist = tree.ray_cast(p, dvec * s, max_d)
            if loc is not None and (best is None or dist < best[2]):
                best = (loc, nrm, dist)
        if best is None:
            missed.append(o.name)
            continue
        loc, nrm, _d = best
        nrm = nrm.normalized()
        flipped = (p - loc).dot(nrm) < -1e-9
        if flipped:
            nrm = -nrm
            back += 1
        m3 = w.to_3x3()
        cur = (m3 @ axis).normalized()
        q = cur.rotation_difference(nrm)
        m3n = q.to_matrix() @ m3
        new_loc = loc + nrm * offset if place else p
        tgt_m = Matrix.Translation(new_loc) @ m3n.to_4x4()
        plan.append((o, tgt_m, loc, nrm, math.degrees(cur.angle(nrm)), p))
    _write_worlds([(o, m) for o, m, *_rest in plan])
    bpy.context.view_layer.update()
    rows = []
    for o, _m, loc, nrm, ang0, p0 in plan:
        cur = (o.matrix_world.to_3x3() @ axis).normalized()
        rows.append({"name": o.name, "hit": rnd(loc), "normal": rnd(nrm), "angleBeforeDeg": round(ang0, 4),
                     "angleAfterDeg": round(math.degrees(cur.angle(nrm)), 4),
                     "moved": round((o.matrix_world.translation - p0).length, 6)})
    return {"target": tgt.name, "axis": rnd(axis), "direction": rnd(dvec), "place": place, "rows": rows,
            "count": len(rows), "missed": missed, "backfaceHits": back}


# --------------------------------------------------------------------------------------------------- link_collection
_LINK_MODES = ("LINK", "UNLINK", "MOVE", "ORDER")
_LC_FLAGS = ("exclude", "hide_viewport", "holdout", "indirect_only")


def _parents(coll):
    out = [c for c in bpy.data.collections if c.children.get(coll.name) is not None]
    out += [s.collection for s in bpy.data.scenes if s.collection.children.get(coll.name) is not None]
    return out


def _parent_label(c):
    for s in bpy.data.scenes:
        if s.collection == c:
            return "scene:" + s.name
    return c.name


def _descendants(coll):
    seen = set()
    stack = [coll]
    while stack:
        c = stack.pop()
        for ch in c.children:
            if ch.name not in seen:
                seen.add(ch.name)
                stack.append(ch)
    return seen


def _layer_flags():
    out = {}
    for s in bpy.data.scenes:
        for vl in s.view_layers:
            stack = [vl.layer_collection]
            while stack:
                lc = stack.pop()
                key = (s.name, vl.name, lc.collection.name)
                if key not in out:
                    out[key] = tuple(bool(getattr(lc, f)) for f in _LC_FLAGS)
                stack.extend(lc.children)
    return out


def _restore_flags(saved):
    """Put back each view layer's flags on the layer collections a relink made new; returns how many it changed."""
    changed = 0
    for s in bpy.data.scenes:
        for vl in s.view_layers:
            stack = [vl.layer_collection]
            done = set()
            while stack:
                lc = stack.pop()
                key = (s.name, vl.name, lc.collection.name)
                stack.extend(lc.children)
                if key in done or key not in saved:
                    continue
                done.add(key)
                for f, want in zip(_LC_FLAGS, saved[key]):
                    if bool(getattr(lc, f)) != want:
                        setattr(lc, f, want)
                        changed += 1
    return changed


def _in_scenes(coll):
    return sorted(s.name for s in bpy.data.scenes
                  if coll.name in _descendants(s.collection))


def op_link_collection(params):
    """Link an existing collection under another collection or a scene's root, unlink it from one, move it, or put a
    parent's child collections in order.

    params:
      collection (str)        the collection (for ORDER with order, not needed)
      mode (str, required)    LINK (in addition to its parents), UNLINK (from the parent given), MOVE (from every
                              parent to the one given) or ORDER
      parent (str) / scene (str)   the parent: a collection, or a scene's root collection (default this scene's)
      order (list[str])       ORDER: the parent's children listed first in this order, the rest after as they were
      before / after (str)    ORDER: put collection just before or after this sibling
    Refused: a link that would make a cycle (the parent is the collection or inside it), a link already there, an
    UNLINK that would leave the collection in no parent (delete_collection removes one). Each view layer's exclude,
    hide in viewport, holdout and indirect-only flags are kept through the relink (viewLayerFlagsRestored counts what
    had to be put back). A collection is linked by reference: every parent shows the same collection.
    Reply: collection, mode, parentsBefore / After ("scene:<name>" for a scene's root), childrenBefore / After (the
    parent's order), inScenes, viewLayerFlagsRestored.
    """
    reject_unknown(params, LINK_COLLECTION_PARAMS, "link_collection")
    tail = _CHANGED
    mode = str(take(params, "mode", required=True, kind=str)).upper()
    if mode not in _LINK_MODES:
        raise MifOpError("mode is LINK, UNLINK, MOVE or ORDER, not %r. %s" % (params.get("mode"), tail))
    pname = take(params, "parent", kind=str)
    sname = take(params, "scene", kind=str)
    if pname is not None and sname is not None:
        raise MifOpError("pass parent or scene, not both - they are two parents. %s" % tail)
    if pname is not None:
        parent = bpy.data.collections.get(pname)
        if parent is None:
            raise MifOpError("no collection named '%s'. %s" % (pname, tail))
    elif sname is not None:
        sc = bpy.data.scenes.get(sname)
        if sc is None:
            raise MifOpError("no scene named '%s'. Present: %s. %s"
                             % (sname, ", ".join(s.name for s in bpy.data.scenes), tail))
        parent = sc.collection
    else:
        parent = bpy.context.scene.collection
    cname = take(params, "collection", kind=str)
    coll = None
    if cname is not None:
        coll = bpy.data.collections.get(cname)
        if coll is None:
            raise MifOpError("no collection named '%s'. %s" % (cname, tail))
    elif not (mode == "ORDER" and params.get("order") is not None):
        raise MifOpError("collection is required for %s. %s" % (mode, tail))
    for key in ("order", "before", "after"):
        if params.get(key) is not None and mode != "ORDER":
            raise MifOpError("%s is for mode ORDER. %s" % (key, tail))
    kids0 = [c.name for c in parent.children]
    if coll is not None:
        if getattr(coll, "library", None) is not None or getattr(parent, "library", None) is not None:
            raise MifOpError("a linked collection's children belong to its library file. %s" % tail)
    parents0 = [_parent_label(c) for c in _parents(coll)] if coll is not None else None
    if mode in ("LINK", "MOVE"):
        roots = [s.collection for s in bpy.data.scenes]
        if parent == coll or (parent not in roots and parent.name in _descendants(coll)):
            raise MifOpError("'%s' is '%s' or inside it - the link would make a cycle. %s"
                             % (_parent_label(parent), coll.name, tail))
        here = parent.children.get(coll.name) is not None
        if mode == "LINK" and here:
            raise MifOpError("'%s' is already a child of %s. %s" % (coll.name, _parent_label(parent), tail))
        if mode == "MOVE" and here and len(_parents(coll)) == 1:
            raise MifOpError("'%s' is already only in %s. %s" % (coll.name, _parent_label(parent), tail))
    elif mode == "UNLINK":
        if parent.children.get(coll.name) is None:
            raise MifOpError("'%s' is not a child of %s. Its parents: %s. %s"
                             % (coll.name, _parent_label(parent), ", ".join(parents0) or "<none>", tail))
        if len(_parents(coll)) == 1:
            raise MifOpError("%s is '%s''s only parent: unlinked, it would be in no scene and unreachable - link it "
                             "elsewhere first, or delete_collection. %s" % (_parent_label(parent), coll.name, tail))
    else:
        order = take(params, "order", kind=list)
        before = take(params, "before", kind=str)
        after = take(params, "after", kind=str)
        given = [k for k, v in (("order", order), ("before", before), ("after", after)) if v is not None]
        if len(given) != 1:
            raise MifOpError("ORDER takes one of order, before and after, not %s. %s"
                             % (" and ".join(given) or "none", tail))
        if order is not None:
            if not order or any(not isinstance(s, str) for s in order) or len(set(order)) != len(order):
                raise MifOpError("order is a non-empty list of distinct collection names. %s" % tail)
            stray = [s for s in order if s not in kids0]
            if stray:
                raise MifOpError("%s not children of %s (its children: %s). %s"
                                 % (", ".join(stray), _parent_label(parent), ", ".join(kids0) or "<none>", tail))
            want = list(order) + [k for k in kids0 if k not in order]
        else:
            sib = before or after
            if coll.name not in kids0:
                raise MifOpError("'%s' is not a child of %s. %s" % (coll.name, _parent_label(parent), tail))
            if sib not in kids0 or sib == coll.name:
                raise MifOpError("'%s' is not another child of %s (its children: %s). %s"
                                 % (sib, _parent_label(parent), ", ".join(kids0), tail))
            want = [k for k in kids0 if k != coll.name]
            i = want.index(sib) + (1 if after else 0)
            want.insert(i, coll.name)
        if want == kids0:
            raise MifOpError("%s's children are already in that order: %s. %s"
                             % (_parent_label(parent), ", ".join(kids0), tail))
    saved = _layer_flags()
    moved_from = []
    if mode == "LINK":
        parent.children.link(coll)
    elif mode == "UNLINK":
        parent.children.unlink(coll)
    elif mode == "MOVE":
        for c in _parents(coll):
            if c != parent:
                c.children.unlink(coll)
                moved_from.append(_parent_label(c))
        if parent.children.get(coll.name) is None:
            parent.children.link(coll)
    else:
        kids = [parent.children[k] for k in want]
        for c in kids:
            parent.children.unlink(c)
        for c in kids:
            parent.children.link(c)
    restored = _restore_flags(saved)
    bpy.context.view_layer.update()
    kids1 = [c.name for c in parent.children]
    out = {"mode": mode, "parent": _parent_label(parent), "childrenBefore": kids0, "childrenAfter": kids1,
           "viewLayerFlagsRestored": restored}
    if coll is not None:
        out.update({"collection": coll.name, "parentsBefore": parents0,
                    "parentsAfter": [_parent_label(c) for c in _parents(coll)], "inScenes": _in_scenes(coll)})
    if mode == "MOVE":
        out["movedFrom"] = moved_from
    if mode == "ORDER" and kids1 != want:
        out["warning"] = "the children read back in another order than asked: %s" % ", ".join(kids1)
    return out


# ---------------------------------------------------------------------------------------------------- solve_exposure
def op_solve_exposure(params):
    """Render the scene camera small, measure the scene-linear mean luminance of the frame (or of a box in it), and set
    the exposure that puts that mean on a target.

    params:
      target (float)        the linear value wanted, default 0.18 (a mid-grey card; a design choice)
      region [x0, y0, x1, y1]   the box measured, 0-1 of the frame from its bottom left, default the whole frame
      resolution (int)      the render's width in pixels, 16-512 (default 64); the height keeps the scene's aspect
      samples (int)         Cycles or EEVEE samples for the probe, 1-4096 (default 16)
      apply (bool)          write view_settings.exposure, default true (false: report only)
    exposure = log2(target / mean): the render is read as a 32-bit OpenEXR, which holds the Combined pass linear,
    before exposure and the view transform, so the result does not depend on the exposure in force. Every render
    setting it touches (resolution, percentage, border, file format, path, samples) is put back after, and the probe
    file is removed. The view transform is not changed: under AgX or Filmic a linear 0.18 shows as their mid grey.
    Reply: engine, resolution, region, pixels, measuredMean, measuredMeanRgb, target, exposureBefore, exposure,
    applied, exposureAfter (read back), predictedMean (measuredMean x 2^exposure).
    """
    reject_unknown(params, SOLVE_EXPOSURE_PARAMS, "solve_exposure")
    tail = _CHANGED
    sc = bpy.context.scene
    if sc.camera is None:
        raise MifOpError("the scene has no camera, so there is nothing to measure. %s" % tail)
    target = take_float(params, "target", default=0.18)
    if not target > 0.0:
        raise MifOpError("target is above 0, not %r. %s" % (target, tail))
    region = take(params, "region", kind=list)
    if region is not None:
        if len(region) != 4:
            raise MifOpError("region is [x0, y0, x1, y1], not %r. %s" % (region, tail))
        region = finite_floats(region, "region")
        if not (0.0 <= region[0] < region[2] <= 1.0 and 0.0 <= region[1] < region[3] <= 1.0):
            raise MifOpError("region is 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, not %r. %s" % (region, tail))
    width = take_int(params, "resolution", default=64)
    if not 16 <= width <= 512:
        raise MifOpError("resolution is 16-512, not %r. %s" % (width, tail))
    samples = take_int(params, "samples", default=16)
    if not 1 <= samples <= 4096:
        raise MifOpError("samples is 1-4096, not %r. %s" % (samples, tail))
    apply = take_bool(params, "apply", default=True)
    vs = sc.view_settings
    prop = vs.bl_rna.properties["exposure"]
    r = sc.render
    engine = r.engine
    aspect = (r.resolution_y * r.pixel_aspect_y) / max(r.resolution_x * r.pixel_aspect_x, 1e-9)
    height = max(int(round(width * aspect)), 4)
    path = os.path.join(tempfile.gettempdir(), "mif_exposure_probe_%d.exr" % os.getpid())
    # The probe is the op's own file, absolute under the temp folder - never a caller's path and never relative to the
    # working directory. It still goes through check_output_path, as every render with write_still does, so a temp
    # folder outside the write roots or a path Blender cannot write is refused BEFORE the render spends the time.
    check_output_path(path, path, "measured")
    im = r.image_settings
    saved = {"resolution_x": r.resolution_x, "resolution_y": r.resolution_y,
             "resolution_percentage": r.resolution_percentage, "use_border": r.use_border, "filepath": r.filepath}
    saved_im = {"file_format": im.file_format, "color_depth": im.color_depth}
    cyc = getattr(sc, "cycles", None) if engine == "CYCLES" else None
    eev = getattr(sc, "eevee", None) if engine.startswith("BLENDER_EEVEE") else None
    s_saved = cyc.samples if cyc is not None else (eev.taa_render_samples if eev is not None else None)
    import numpy as np                                               # noqa: PLC0415
    img = None
    try:
        r.resolution_x, r.resolution_y, r.resolution_percentage, r.use_border = width, height, 100, False
        im.file_format = "OPEN_EXR"
        im.color_depth = "32"
        r.filepath = path
        if cyc is not None:
            cyc.samples = samples
        elif eev is not None:
            eev.taa_render_samples = samples
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError as exc:
            raise MifOpError("the %s render failed: %s. %s" % (engine, str(exc).strip(), tail))
        if not os.path.isfile(path):
            raise MifOpError("the render wrote no file at %s. %s" % (path, tail))
        img = bpy.data.images.load(path, check_existing=False)
        w, h = img.size
        buf = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(buf)
        px = buf.reshape(h, w, img.channels)[..., :3].astype(np.float64)
    finally:
        for k, v in saved.items():
            setattr(r, k, v)
        for k, v in saved_im.items():
            try:
                setattr(im, k, v)
            except TypeError:
                pass
        if cyc is not None:
            cyc.samples = s_saved
        elif eev is not None:
            eev.taa_render_samples = s_saved
        if img is not None:
            bpy.data.images.remove(img)
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass
    box = region or [0.0, 0.0, 1.0, 1.0]
    x0, x1 = int(math.floor(box[0] * w)), max(int(math.ceil(box[2] * w)), int(math.floor(box[0] * w)) + 1)
    y0, y1 = int(math.floor(box[1] * h)), max(int(math.ceil(box[3] * h)), int(math.floor(box[1] * h)) + 1)
    sub = px[y0:y1, x0:x1].reshape(-1, 3)
    rgb = sub.mean(axis=0)
    mean = float(rgb @ np.array(_LUM))
    if not mean > 1e-12:
        raise MifOpError("the measured box rendered black (mean %g): there is no light to expose. %s" % (mean, tail))
    exposure = math.log2(target / mean)
    if not prop.hard_min <= exposure <= prop.hard_max:
        raise MifOpError("the exposure solved is %.4f, outside Blender's %g to %g: the frame is too bright or too dark "
                         "for exposure alone. %s" % (exposure, prop.hard_min, prop.hard_max, tail))
    before = float(vs.exposure)
    if apply:
        vs.exposure = exposure
    return {"engine": engine, "resolution": [w, h], "region": box, "pixels": int(sub.shape[0]),
            "measuredMean": round(mean, 6), "measuredMeanRgb": rnd(rgb.tolist()), "target": target,
            "exposureBefore": round(before, 6), "exposure": round(exposure, 6), "applied": apply,
            "exposureAfter": round(float(vs.exposure), 6), "predictedMean": round(mean * 2.0 ** exposure, 6)}


OPS = {
    "set_tool_settings": op_set_tool_settings,
    "apply_visual_transform": op_apply_visual_transform,
    "mirror_object": op_mirror_object,
    "rescale_scene": op_rescale_scene,
    "snap_objects_to_grid": op_snap_objects_to_grid,
    "orient_to_surface": op_orient_to_surface,
    "link_collection": op_link_collection,
    "solve_exposure": op_solve_exposure,
}
