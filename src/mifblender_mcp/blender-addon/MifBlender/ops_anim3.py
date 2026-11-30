"""Cycles staggered across objects, face slider controls, Grease Pencil vertex colour, functions for drivers, a shape key
split by face sets, LODs switched by camera distance, a camera matched to a picture's vanishing points, and a whole scene
retimed (2026-11-29).

WHAT THIS IS FOR. A crowd or a field of plants playing one walk or sway cycle moves in lockstep; a face's shape keys are
sliders in a panel nobody can key from the viewport; a drawn Grease Pencil shot is coloured per point, which nothing
wrote; a driver that needs a function beyond arithmetic calls one Blender's driver namespace must hold; a full-face
expression key is wanted per region (brows, eyes, mouth) as the sculptor marked them with face sets; a LOD chain
switches on distance in an engine and showed every level at once in Blender; a camera has to match a photo's
perspective from its lines; and "make the whole shot 20% slower" meant every object, strip and marker by hand.

DATA PATH AND UNITS. Action curves are read on every build through ops_drivers._bags (Action.fcurves up to 4.4, the
layers / strips / channelbags of a slotted action from 4.4). Frames are scene frames. Positions are world space, Blender
units, Z up; picture coordinates are pixels from the picture's top-left corner, x right, y down. A shape key's driver
lives on its Key datablock; an object's visibility driver on the object. Grease Pencil is read and written in its three
generations (ops_gpencil header): a legacy point's vertex_color and a stroke's vertex_color_fill on 3.6 / 4.2, a v3
point's vertex_color and a stroke's fill_color from 4.3 - the colour's alpha is Blender's vertex-colour mix factor on
both. Every write is read back from the datablock it went to.
"""
import builtins
import keyword
import math
import re

import bpy
from mathutils import Matrix, Vector

from .ops_common import (MifOpError, assign_id_name, finite_float, finite_floats, get_object, reject_unknown,
                         require_editable, rnd, selection_restore, selection_snapshot, take, take_bool, take_float,
                         take_int)

_TAIL = "NOTHING was changed."
_LIST_DEFAULT = 20      # design choice: rows listed per finding; counts are always the whole number
_LIST_CAP = 1000
_EPS = 1e-6


def _limit(params, tail=_TAIL):
    n = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if n < 0 or n > _LIST_CAP:
        raise MifOpError("listLimit must be 0 to %d, got %d. %s" % (_LIST_CAP, n, tail))
    return n


def _r(v, places=6):
    return round(float(v), places)


def _names_list(raw, key, tail, minimum=1):
    if not isinstance(raw, list) or len(raw) < minimum or any(not isinstance(n, str) or not n for n in raw):
        raise MifOpError("%s is a list of at least %d name(s). %s" % (key, minimum, tail))
    if len(set(raw)) != len(raw):
        raise MifOpError("%s names something twice. %s" % (key, tail))
    return raw


def _bags(act):
    from .ops_drivers import _bags as bags   # noqa: PLC0415 - one walker for legacy and slotted actions
    return bags(act)


def _color3(raw, key, tail):
    if not isinstance(raw, (list, tuple)) or len(raw) not in (3, 4):
        raise MifOpError("%s is [r, g, b] (0-1, linear). %s" % (key, tail))
    col = finite_floats(list(raw)[:3], key)
    if any(c < 0.0 or c > 1.0 for c in col):
        raise MifOpError("%s takes channels 0-1, got %s. %s" % (key, list(raw), tail))
    return col


def _vec3_param(raw, key, tail):
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("%s is [x, y, z]. %s" % (key, tail))
    return Vector(finite_floats(list(raw), key))


# ---------------------------------------------------------------------------------------------------- cycle offset

ANIM_CYCLE_OFFSET_PARAMS = ("objects", "offsets", "step", "start", "copyShared", "addCycles", "listLimit")


def _object_slot_curves(obj, act):
    """The action's curves this object plays: its slot's on a slotted action, every curve before 4.4."""
    slot = getattr(obj.animation_data, "action_slot", None)
    out = []
    for _owner, fc, s in _bags(act):
        if s is None or slot is None or s.identifier == slot.identifier:
            out.append(fc)
    return out


def _real_users(act):
    return int(act.users) - (1 if act.use_fake_user else 0)


def op_anim_cycle_offset(params):
    """Stagger a cycle across objects: each object's action keys shifted by its own offset (a shared action copied per
    object first), a CYCLES modifier on every curve so the shifted clip still repeats both ways, and each object's
    motion compared with its source played offset frames earlier."""
    tail = _TAIL
    reject_unknown(params, ANIM_CYCLE_OFFSET_PARAMS, "anim_cycle_offset")
    names = _names_list(params.get("objects"), "objects", tail)
    offsets_raw = params.get("offsets")
    step = take_float(params, "step", default=None)
    start = take_float(params, "start", default=0.0)
    if (offsets_raw is None) == (step is None):
        raise MifOpError("pass offsets {object: frames} or step (frames between one object and the next, in the "
                         "order of objects). %s" % tail)
    if offsets_raw is not None and params.get("start") is not None:
        raise MifOpError("start goes with step; offsets gives every object its own frames. %s" % tail)
    copy_shared = take_bool(params, "copyShared", default=True)
    add_cycles = take_bool(params, "addCycles", default=True)
    limit = _limit(params, tail)
    if offsets_raw is not None:
        if not isinstance(offsets_raw, dict) or set(offsets_raw) != set(names):
            raise MifOpError("offsets is {object: frames} with exactly the objects listed (%s). %s"
                             % (", ".join(names), tail))
        offsets = {n: finite_float(offsets_raw[n], "offsets.%s" % n) for n in names}
    else:
        offsets = {n: start + i * step for i, n in enumerate(names)}
    objs = [get_object(n) for n in names]
    plan = []
    for obj in objs:
        ad = obj.animation_data
        act = ad.action if ad is not None else None
        if act is None:
            raise MifOpError("'%s' plays no action - there is no cycle to offset. %s" % (obj.name, tail))
        require_editable(obj, "retime")
        if getattr(act, "library", None) is not None:
            raise MifOpError("action '%s' is linked from another file. %s" % (act.name, tail))
        if getattr(ad, "use_tweak_mode", False):
            raise MifOpError("'%s' is in NLA tweak mode - leave it first. %s" % (obj.name, tail))
        curves = [fc for fc in _object_slot_curves(obj, act) if len(fc.keyframe_points)]
        if not curves:
            raise MifOpError("'%s' plays '%s', which has no keyed curve. %s" % (obj.name, act.name, tail))
        if act.use_frame_range:
            lo, hi = float(act.frame_start), float(act.frame_end)
        else:
            frames = [kp.co[0] for fc in curves for kp in fc.keyframe_points]
            lo, hi = min(frames), max(frames)
        period = hi - lo
        if period <= _EPS:
            raise MifOpError("'%s''s action '%s' spans one frame (%g) - a cycle needs a length. %s"
                             % (obj.name, act.name, lo, tail))
        no_cycle = [fc for fc in curves if not any(m.type == "CYCLES" for m in fc.modifiers)]
        if no_cycle and not add_cycles:
            raise MifOpError("%d curve(s) of '%s' have no CYCLES modifier (first %s[%d]) and addCycles is false - "
                             "shifted, the clip would hold its first value for the offset's frames instead of "
                             "repeating. %s" % (len(no_cycle), act.name, no_cycle[0].data_path,
                                                 no_cycle[0].array_index, tail))
        shared = _real_users(act) > 1
        if shared and not copy_shared:
            raise MifOpError("action '%s' is played by %d users; shifting it moves every one of them. Pass "
                             "copyShared true to give '%s' its own copy. %s" % (act.name, _real_users(act), obj.name,
                                                                                 tail))
        plan.append((obj, act, curves, lo, hi, period, shared))
    # EXPECTED MOTION, read before any write: the source curve played offset frames earlier, wrapped into its cycle
    samples = 8   # design choice: frames checked per period, plus two beyond the keys on each side
    expect = []
    for obj, act, curves, lo, hi, period, _shared in plan:
        d = offsets[obj.name]
        frames = [lo + period * k / samples for k in range(samples)] + [lo - 0.5 * period, hi + 1.5 * period]
        rows = []
        for fc in curves:
            vals = []
            for f in frames:
                src = lo + math.fmod(f - d - lo, period)
                if src < lo:
                    src += period
                vals.append(float(fc.evaluate(src)))
            rows.append(((fc.data_path, fc.array_index), vals))
        seam = max(abs(float(fc.evaluate(lo)) - float(fc.evaluate(hi))) for fc in curves)
        expect.append((frames, dict(rows), seam))
    # THE FIRST OF A SHARED ACTION'S USERS KEEPS IT when every user is in this call - the rest get copies, so the
    # original is not left with no user (lost on save)
    in_call = {}
    for obj, act, *_rest in plan:
        in_call[act.as_pointer()] = in_call.get(act.as_pointer(), 0) + 1
    kept, rows_plan = set(), []
    for (obj, act, curves, lo, hi, period, shared), ex in zip(plan, expect):
        if shared and act.as_pointer() not in kept and in_call[act.as_pointer()] >= _real_users(act):
            kept.add(act.as_pointer())
            shared = False
        rows_plan.append(((obj, act, curves, lo, hi, period, shared), ex))
    # COPIES FIRST: a copy is taken from the action as it was, before its keeper shifts it in place
    order = sorted(range(len(rows_plan)), key=lambda i: 0 if rows_plan[i][0][6] else 1)
    out_rows, copies, cycles_added = [None] * len(rows_plan), [], 0
    for i in order:
        (obj, act, curves, lo, hi, period, shared), (frames, want, seam) = rows_plan[i]
        d = offsets[obj.name]
        ad = obj.animation_data
        use = act
        if shared:
            slot = getattr(ad, "action_slot", None)
            ident = slot.identifier if slot is not None else None
            use = act.copy()
            got = assign_id_name(use, "%s_%s" % (act.name, obj.name), bpy.data.actions)
            ad.action = use
            if ident is not None and hasattr(ad, "action_slot"):
                mine = next((s for s in use.slots if s.identifier == ident), None)
                if mine is not None:
                    ad.action_slot = mine
            copies.append({"object": obj.name, "from": act.name, "action": got})
            curves = [fc for fc in _object_slot_curves(obj, use) if len(fc.keyframe_points)]
        for fc in curves:
            for kp in fc.keyframe_points:
                kp.co[0] += d
                kp.handle_left[0] += d
                kp.handle_right[0] += d
            if not any(m.type == "CYCLES" for m in fc.modifiers):
                fc.modifiers.new("CYCLES")
                cycles_added += 1
            fc.update()
        if use.use_frame_range:
            if d >= 0:
                use.frame_end = use.frame_end + d
                use.frame_start = use.frame_start + d
            else:
                use.frame_start = use.frame_start + d
                use.frame_end = use.frame_end + d
        # READ BACK: the curves the object plays now, against the source played d frames earlier
        now = {(fc.data_path, fc.array_index): fc for fc in _object_slot_curves(obj, use)}
        err, worst = 0.0, None
        for key, vals in want.items():
            fc = now.get(key)
            if fc is None:
                err, worst = float("inf"), "%s[%d] missing" % key
                break
            for f, v in zip(frames, vals):
                e = abs(float(fc.evaluate(f)) - v)
                if e > err:
                    err, worst = e, "%s[%d] at %g" % (key[0], key[1], f)
        out_rows[i] = {"object": obj.name, "action": use.name, "offset": _r(d, 4), "copied": shared,
                         "cycleStart": _r(lo, 4), "cycleLength": _r(period, 4), "curves": len(now),
                         "keysNowFrom": _r(min(kp.co[0] for fc in now.values() for kp in fc.keyframe_points), 4),
                         "seamPop": _r(seam), "maxPhaseError": _r(err) if math.isfinite(err) else None,
                         "worstAt": worst}
    pops = [r["object"] for r in out_rows if r["seamPop"] > 1e-4]
    return {"objects": out_rows[:limit] if limit else [], "objectCount": len(out_rows), "copies": copies,
            "cyclesAdded": cycles_added,
            "maxPhaseError": max((r["maxPhaseError"] for r in out_rows if r["maxPhaseError"] is not None),
                                 default=None),
            "seamPops": pops,
            "seamNote": ("%d clip(s) end on a different value than they start (seamPop, the property's own units): "
                         "repeated, they pop at every wrap - anim_loop_cycle matches the ends." % len(pops))
            if pops else "every clip ends where it starts, so the repeats join."}


# ---------------------------------------------------------------------------------------------------- face sliders

RIG_FACE_SLIDERS_PARAMS = ("object", "name", "keys", "pairs", "armature", "travel", "location", "columns", "spacing")
_TRAVEL = 0.1   # design choice: a slider's travel in Blender units, the distance that drives its key from 0 to 1


def _key_driven(key, kname):
    ad = key.animation_data
    path = 'key_blocks["%s"].value' % kname
    return ad is not None and any(fc.data_path == path for fc in ad.drivers)


def op_rig_face_sliders(params):
    """Build a slider panel for a mesh's shape keys: one bone per key (or per pair of opposite keys) in a new armature,
    held by a Limit Location to its travel, with a driver on the key's value from the bone's local Z - then every
    slider moved to its stops and the key read back at each."""
    tail = _TAIL
    reject_unknown(params, RIG_FACE_SLIDERS_PARAMS, "rig_face_sliders")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "drive the shape keys of")
    if obj.mode == "EDIT":
        raise MifOpError("'%s' is in Edit Mode - leave it first. %s" % (obj.name, tail))
    key = obj.data.shape_keys
    if key is None or len(key.key_blocks) < 2:
        raise MifOpError("'%s' has no shape key besides a basis - nothing to slide. %s" % (obj.name, tail))
    basis = key.reference_key.name
    travel = take_float(params, "travel", default=_TRAVEL)
    if not travel > 0:
        raise MifOpError("travel must be above 0 (Blender units), got %g. %s" % (travel, tail))
    pairs_raw = params.get("pairs") or []
    if not isinstance(pairs_raw, list):
        raise MifOpError("pairs is a list of {positive, negative} key names. %s" % tail)
    pairs = []
    for i, p in enumerate(pairs_raw):
        if not isinstance(p, dict) or set(p) != {"positive", "negative"} \
                or any(not isinstance(v, str) or not v for v in p.values()) or p["positive"] == p["negative"]:
            raise MifOpError("pairs[%d] is {positive, negative}, two different key names. %s" % (i, tail))
        pairs.append((p["positive"], p["negative"]))
    in_pairs = [k for pr in pairs for k in pr]
    keys_raw = params.get("keys")
    if keys_raw is None:
        singles = [kb.name for kb in key.key_blocks if kb.name != basis and kb.name not in in_pairs]
    else:
        singles = _names_list(keys_raw, "keys", tail)
    every = singles + in_pairs
    if len(set(every)) != len(every):
        raise MifOpError("a key is named twice across keys and pairs. %s" % tail)
    if not every:
        raise MifOpError("no key to make a slider for. %s" % tail)
    for k in every:
        kb = key.key_blocks.get(k)
        if kb is None:
            raise MifOpError("'%s' has no shape key '%s' (it has %s). %s"
                             % (obj.name, k, [b.name for b in key.key_blocks], tail))
        if k == basis:
            raise MifOpError("'%s' is the basis - it is the rest shape, not a key to slide. %s" % (k, tail))
        if _key_driven(key, k):
            raise MifOpError("shape key '%s' already has a driver - remove it first (bl_remove_driver). %s" % (k, tail))
    arm_name = take(params, "armature", default=obj.name + "_FaceSliders", kind=str)
    if not arm_name:
        raise MifOpError("armature is the new armature's name. %s" % tail)
    if bpy.data.objects.get(arm_name) is not None:
        raise MifOpError("an object '%s' exists already - pass another armature name. %s" % (arm_name, tail))
    cols = take_int(params, "columns", default=4)
    if cols < 1 or cols > 64:
        raise MifOpError("columns must be 1 to 64, got %d. %s" % (cols, tail))
    spacing = take_float(params, "spacing", default=travel * 1.5)
    if not spacing > 0:
        raise MifOpError("spacing must be above 0, got %g. %s" % (spacing, tail))
    if params.get("location") is not None:
        origin = _vec3_param(params["location"], "location", tail)
    else:
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        origin = Vector((max(c.x for c in corners) + 2 * spacing, sum(c.y for c in corners) / 8.0,
                         max(c.z for c in corners)))
    sliders = [(k, None) for k in singles] + list(pairs)
    row_step = (2.0 if pairs else 1.0) * travel + spacing
    # ---- writes
    snap = selection_snapshot()
    arm_data = bpy.data.armatures.new(arm_name)
    arm = bpy.data.objects.new(arm_name, arm_data)
    got_name = assign_id_name(arm, arm_name, bpy.data.objects)
    (obj.users_collection[0] if obj.users_collection else bpy.context.scene.collection).objects.link(arm)
    arm.location = origin
    bone_names = []
    try:
        bpy.context.view_layer.objects.active = arm
        arm.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        for i, (pos, neg) in enumerate(sliders):
            col, row = i % cols, i // cols
            eb = arm_data.edit_bones.new("SL_" + (pos if neg is None else "%s_%s" % (pos, neg)))
            eb.head = (col * spacing, 0.0, -row * row_step)
            eb.tail = (col * spacing, travel * 0.5, -row * row_step)
            eb.roll = 0.0
            eb.use_deform = False
            bone_names.append(eb.name)
        bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        if arm.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        selection_restore(snap)
    for bname, (pos, neg) in zip(bone_names, sliders):
        pb = arm.pose.bones[bname]
        pb.lock_location = (True, True, False)
        c = pb.constraints.new("LIMIT_LOCATION")
        c.owner_space = "LOCAL"
        c.use_transform_limit = True
        for ax in ("x", "y", "z"):
            setattr(c, "use_min_" + ax, True)
            setattr(c, "use_max_" + ax, True)
        c.min_z = -travel if neg is not None else 0.0
        c.max_z = travel
        for kname, expr in ((pos, ("max(v, 0) / %r" if neg is not None else "v / %r") % travel),
                            (neg, "max(-v, 0) / %r" % travel)):
            if kname is None:
                continue
            fc = key.driver_add('key_blocks["%s"].value' % kname)
            drv = fc.driver
            drv.type = "SCRIPTED"
            var = drv.variables.new()
            var.name = "v"
            var.type = "TRANSFORMS"
            t = var.targets[0]
            t.id = arm
            t.bone_target = bname
            t.transform_type = "LOC_Z"
            t.transform_space = "LOCAL_SPACE"
            drv.expression = expr
    # ---- read back: every slider at its stops, then home
    rows, worst = [], 0.0
    vl = bpy.context.view_layer
    for bname, (pos, neg) in zip(bone_names, sliders):
        pb = arm.pose.bones[bname]
        stops = [(0.5 * travel, {pos: 0.5}), (travel, {pos: 1.0}), (2 * travel, {pos: 1.0})]
        if neg is not None:
            stops += [(-travel, {pos: 0.0, neg: 1.0}), (-2 * travel, {pos: 0.0, neg: 1.0}), (0.5 * travel, {neg: 0.0})]
        got = []
        for z, want in stops:
            pb.location = (0.0, 0.0, z)
            vl.update()
            for kname, w in want.items():
                v = float(key.key_blocks[kname].value)
                worst = max(worst, abs(v - w))
                got.append({"slide": _r(z, 6), "key": kname, "value": _r(v), "expected": w})
        pb.location = (0.0, 0.0, 0.0)
        vl.update()
        bone = arm.data.bones[bname]
        rows.append({"bone": bname, "positive": pos, "negative": neg,
                     "range": [_r(-travel if neg is not None else 0.0), _r(travel)],
                     "upAxisWorld": rnd(list(arm.matrix_world.to_3x3() @ bone.z_axis), 4),
                     "simpleExpression": all(fc.driver.is_simple_expression for fc in key.animation_data.drivers
                                             if fc.data_path in ('key_blocks["%s"].value' % pos,
                                                                 'key_blocks["%s"].value' % neg)),
                     "stops": got})
    at_home = {k: _r(key.key_blocks[k].value) for k in every}
    return {"object": obj.name, "armature": got_name, "requestedName": arm_name, "nameWasSuffixed": got_name != arm_name,
            "travel": _r(travel), "sliders": rows, "sliderCount": len(rows), "keysDriven": len(every),
            "maxStopError": _r(worst), "keysAtRest": at_home,
            "note": "the keys follow the sliders now: a value set on a driven key is overwritten at the next update - "
                    "key the slider bones (bl_key_pose) to animate the face."}


# ---------------------------------------------------------------------------------------------------- GP vertex paint

GP_VERTEX_PAINT_PARAMS = ("object", "layers", "frames", "strokes", "target", "mode", "color", "colorEnd", "fromPoint",
                          "toPoint",
                          "center", "radius", "factor", "listLimit")
_GP_MODES = ("SET", "ALONG", "LINEAR", "RADIAL", "CLEAR")
_GP_TARGETS = ("STROKE", "FILL", "BOTH")
_GP_MAX_POINTS = 500_000   # design choice: points one call paints - each is a Python write on the v3 wrappers


def _gp_strokes(obj, fr):
    return list(fr.drawing.strokes) if obj.type == "GREASEPENCIL" else list(fr.strokes)


def _gp_pos(obj, pt):
    return obj.matrix_world @ Vector(pt.position if obj.type == "GREASEPENCIL" else pt.co)


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def op_gp_vertex_paint(params):
    """Paint Grease Pencil vertex colour: a colour set on every point (or fill), a gradient along each stroke, a
    linear gradient between two world points, a radial falloff, or cleared - on chosen layers, keyframes and strokes,
    the alpha written as Blender's mix factor, and every point read back."""
    from .ops_gpencil import _find_layer, _frames_by_number, _gp_object, _layers   # noqa: PLC0415
    tail = _TAIL
    reject_unknown(params, GP_VERTEX_PAINT_PARAMS, "gp_vertex_paint")
    obj = _gp_object(take(params, "object", required=True, kind=str), tail)
    require_editable(obj, "paint")
    v3 = obj.type == "GREASEPENCIL"
    mode = str(take(params, "mode", default="SET", kind=str)).upper()
    if mode not in _GP_MODES:
        raise MifOpError("mode is one of %s, got %r. %s" % (", ".join(_GP_MODES), mode, tail))
    target = str(take(params, "target", default="STROKE", kind=str)).upper()
    if target not in _GP_TARGETS:
        raise MifOpError("target is one of %s, got %r. %s" % (", ".join(_GP_TARGETS), target, tail))
    factor = take_float(params, "factor", default=1.0)
    if not 0.0 <= factor <= 1.0:
        raise MifOpError("factor is the mix 0-1, got %g. %s" % (factor, tail))
    color = _color3(params["color"], "color", tail) if params.get("color") is not None else None
    color_end = _color3(params["colorEnd"], "colorEnd", tail) if params.get("colorEnd") is not None else None
    need = {"SET": ("color",), "ALONG": ("color", "colorEnd"), "LINEAR": ("color", "colorEnd", "fromPoint", "toPoint"),
            "RADIAL": ("color", "center", "radius"), "CLEAR": ()}[mode]
    allowed = set(need) | ({"factor"} if mode != "CLEAR" else set())
    for k in ("color", "colorEnd", "fromPoint", "toPoint", "center", "radius", "factor"):
        if params.get(k) is not None and k not in allowed:
            raise MifOpError("%s does not take %s (it takes %s). %s" % (mode, k, ", ".join(sorted(allowed)) or "nothing",
                                                                         tail))
        if k in need and params.get(k) is None:
            raise MifOpError("%s needs %s. %s" % (mode, k, tail))
    if mode == "ALONG" and target == "FILL":
        raise MifOpError("ALONG grades along a stroke's points; a fill has one colour - use SET, LINEAR or RADIAL. %s"
                         % tail)
    p_from = _vec3_param(params["fromPoint"], "fromPoint", tail) if mode == "LINEAR" else None
    p_to = _vec3_param(params["toPoint"], "toPoint", tail) if mode == "LINEAR" else None
    if mode == "LINEAR" and (p_to - p_from).length < _EPS:
        raise MifOpError("fromPoint and toPoint are the same point - a gradient needs a direction. %s" % tail)
    center = _vec3_param(params["center"], "center", tail) if mode == "RADIAL" else None
    radius = take_float(params, "radius", default=None)
    if mode == "RADIAL" and not radius > 0:
        raise MifOpError("radius must be above 0, got %g. %s" % (radius, tail))
    limit = _limit(params, tail)
    lay_names = params.get("layers")
    if lay_names is None:
        layers = _layers(obj)
    else:
        layers = [_find_layer(obj, n, tail)[0] for n in _names_list(lay_names, "layers", tail)]
    frames_raw = params.get("frames")
    now = int(bpy.context.scene.frame_current)
    picked = []
    for layer in layers:
        have = _frames_by_number(layer)
        lname = layer.name if v3 else layer.info
        if frames_raw is None:
            shown = [n for n in have if n <= now]
            if shown:
                picked.append((lname, max(shown), have[max(shown)]))
        elif frames_raw == "ALL":
            picked.extend((lname, n, have[n]) for n in sorted(have))
        else:
            if not isinstance(frames_raw, list) or not frames_raw:
                raise MifOpError("frames is a list of keyframe numbers or 'ALL'. %s" % tail)
            for n in frames_raw:
                nn = take_int({"frames": n}, "frames")
                if nn not in have:
                    raise MifOpError("layer '%s' has no keyframe at %d (it has %s). %s" % (lname, nn, sorted(have),
                                                                                          tail))
                picked.append((lname, nn, have[nn]))
    if not picked:
        raise MifOpError("no keyframe to paint on '%s' (none at or before frame %d). %s" % (obj.name, now, tail))
    sidx = params.get("strokes")
    if sidx is not None and (not isinstance(sidx, list) or not sidx):
        raise MifOpError("strokes is a list of stroke indices. %s" % tail)
    idx = [take_int({"strokes": i}, "strokes") for i in sidx] if sidx is not None else None
    jobs, total = [], 0
    for lname, n, fr in picked:
        st = _gp_strokes(obj, fr)
        use = range(len(st)) if idx is None else idx
        for i in use:
            if i < 0 or i >= len(st):
                raise MifOpError("layer '%s' frame %d has %d stroke(s); index %d is not one. %s"
                                 % (lname, n, len(st), i, tail))
            jobs.append((lname, n, i, st[i]))
            total += len(st[i].points)
    if not jobs:
        raise MifOpError("the keyframes chosen hold no stroke. %s" % tail)
    if total > _GP_MAX_POINTS:
        raise MifOpError("%d points is more than one call paints (%d). %s" % (total, _GP_MAX_POINTS, tail))

    def at(pos, t_along):
        """(rgb, mix) for one place."""
        if mode == "CLEAR":
            return (0.0, 0.0, 0.0), 0.0
        if mode == "SET":
            return tuple(color), factor
        if mode == "ALONG":
            t = t_along
        elif mode == "LINEAR":
            axis = p_to - p_from
            t = min(1.0, max(0.0, (pos - p_from).dot(axis) / axis.length_squared))
        else:
            fall = 1.0 - _smooth((pos - center).length / radius)
            return tuple(color), factor * fall
        return tuple(a + (b - a) * t for a, b in zip(color, color_end)), factor

    # ---- the plan (nothing written yet), then the writes
    plan = []
    for lname, n, i, st in jobs:
        pts = list(st.points)
        world = [_gp_pos(obj, p) for p in pts]
        cum = [0.0]
        for a, b in zip(world, world[1:]):
            cum.append(cum[-1] + (b - a).length)
        length = cum[-1]
        pcols = [at(w, (c / length) if length > _EPS else 0.0) for w, c in zip(world, cum)] \
            if target in ("STROKE", "BOTH") else None
        fcol = None
        if target in ("FILL", "BOTH"):
            centre = sum(world, Vector()) / len(world) if world else Vector()
            fcol = at(centre, 0.0)
        plan.append((lname, n, i, st, pcols, fcol))
    worst, painted, rows = 0.0, 0, []
    for lname, n, i, st, pcols, fcol in plan:
        if pcols is not None:
            for p, (rgb, mix) in zip(st.points, pcols):
                p.vertex_color = list(rgb) + [mix]
            painted += len(pcols)
        if fcol is not None:
            rgb, mix = fcol
            if v3:
                st.fill_color = list(rgb) + [mix]
            else:
                st.vertex_color_fill = list(rgb) + [mix]
    for lname, n, i, st, pcols, fcol in plan:
        # READ BACK through a fresh walk of the frame, not the wrappers written through
        layer = _find_layer(obj, lname, tail)[0]
        fresh = _gp_strokes(obj, _frames_by_number(layer)[n])[i]
        row = {"layer": lname, "frame": n, "stroke": i, "points": len(fresh.points)}
        if pcols is not None:
            got = [list(p.vertex_color) for p in fresh.points]
            for g, (rgb, mix) in zip(got, pcols):
                worst = max(worst, max(abs(a - b) for a, b in zip(g, list(rgb) + [mix])))
            row["first"] = rnd(got[0], 4) if got else None
            row["last"] = rnd(got[-1], 4) if got else None
        if fcol is not None:
            g = list(fresh.fill_color if v3 else fresh.vertex_color_fill)
            worst = max(worst, max(abs(a - b) for a, b in zip(g, list(fcol[0]) + [fcol[1]])))
            row["fill"] = rnd(g, 4)
        rows.append(row)
    return {"object": obj.name, "generation": obj.type, "mode": mode, "target": target,
            "keyframes": len({(ln, n) for ln, n, _i, _s, _p, _f in plan}), "strokes": len(rows),
            "pointsPainted": painted, "fillsPainted": sum(1 for r in rows if "fill" in r),
            "maxReadbackError": _r(worst), "rows": rows[:limit] if limit else [],
            "mixNote": "the 4th channel is Blender's vertex-colour mix factor: 0 shows the material's colour, 1 the "
                       "painted one."}


# ---------------------------------------------------------------------------------------------------- driver namespace

DRIVER_NAMESPACE_PARAMS = ("action", "name", "source", "callWith", "persist", "replace")
_NS_ACTIONS = ("LIST", "SET", "REMOVE")
_OURS = {}          # name -> source, the entries this op put into bpy.app.driver_namespace this session
_TEXT_PREFIX = "mif_driver_"


def _drivers_using(name):
    from .ops_drivers import _expr_names, _holders   # noqa: PLC0415
    out = []
    for label, idb in _holders():
        ad = getattr(idb, "animation_data", None)
        for fc in (ad.drivers if ad is not None else ()):
            names, _err = _expr_names(fc.driver.expression or "")
            if fc.driver.type == "SCRIPTED" and name in names:
                out.append((label, idb, fc))
    return out


def _driver_rows(name):
    from .ops_drivers import _value_of   # noqa: PLC0415
    rows = []
    for label, idb, fc in _drivers_using(name):
        try:
            v = _value_of(idb, fc.data_path, fc.array_index)
        except Exception:   # noqa: BLE001 - a path the driver names may not resolve; reported, not raised
            v = None
        rows.append({"owner": idb.name, "kind": label, "dataPath": fc.data_path, "index": fc.array_index,
                     "expression": fc.driver.expression, "valid": bool(fc.driver.is_valid),
                     "value": _r(v) if isinstance(v, (int, float)) and math.isfinite(v) else v})
    return rows


def _kind(v):
    if callable(v):
        return "function"
    if isinstance(v, (int, float)):
        return "number"
    return type(v).__name__


def op_driver_namespace(params):
    """List, set or remove the functions Blender's driver expressions can call (bpy.app.driver_namespace). SET runs the
    source given, so it is gated by the same Allow run_python preference as run_python; the drivers calling the name
    are re-checked and their values read back."""
    tail = "NOTHING was registered."
    reject_unknown(params, DRIVER_NAMESPACE_PARAMS, "driver_namespace")
    action = str(take(params, "action", default="LIST", kind=str)).upper()
    if action not in _NS_ACTIONS:
        raise MifOpError("action is LIST, SET or REMOVE, got %r. %s" % (action, tail))
    ns = bpy.app.driver_namespace
    prefs = bpy.context.preferences.filepaths
    autoexec = bool(getattr(prefs, "use_scripts_auto_execute", False))
    gate = {"autoRunPythonScripts": autoexec, "autoexecBlocked": bool(getattr(bpy.app, "autoexec_fail", False))}
    name = take(params, "name", default=None, kind=str)
    if action == "LIST":
        for k in ("source", "callWith", "persist", "replace"):
            if params.get(k) is not None:
                raise MifOpError("LIST takes only name (to list one entry), not %s. %s" % (k, tail))
        keys = sorted(k for k in ns.keys() if not k.startswith("__"))
        if name is not None and name not in ns:
            raise MifOpError("the driver namespace holds no '%s'. %s" % (name, tail))
        rows = [{"name": k, "kind": _kind(ns[k]), "setHere": k in _OURS,
                 "text": (_TEXT_PREFIX + k + ".py") if bpy.data.texts.get(_TEXT_PREFIX + k + ".py") else None}
                for k in keys if name is None or k == name]
        out = {"action": "LIST", "entries": rows, "count": len(rows)}
        if name is not None:
            out["driversUsing"] = _driver_rows(name)
        out.update(gate)
        return out
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_"):
        raise MifOpError("name must be a Python identifier, not a keyword and not starting with '_', got %r. %s"
                         % (name, tail))
    text_name = _TEXT_PREFIX + name + ".py"
    if action == "REMOVE":
        for k in ("source", "callWith", "persist", "replace"):
            if params.get(k) is not None:
                raise MifOpError("REMOVE takes only name, not %s. %s" % (k, tail))
        txt = bpy.data.texts.get(text_name)
        if name not in _OURS and txt is None:
            raise MifOpError("'%s' was not set by driver_namespace (no %s text either) - this op removes only its own "
                             "entries, so a name Blender or another add-on put there stays. %s" % (name, text_name,
                                                                                                    tail))
        had = name in ns
        if had:
            del ns[name]
        _OURS.pop(name, None)
        if txt is not None:
            bpy.data.texts.remove(txt)
        bpy.context.view_layer.update()
        out = {"action": "REMOVE", "name": name, "removed": had and name not in ns, "textRemoved": txt is not None
               and bpy.data.texts.get(text_name) is None, "driversUsing": _driver_rows(name)}
        out["note"] = ("%d driver(s) still call '%s' and now fail to evaluate." % (len(out["driversUsing"]), name)
                       if out["driversUsing"] else "no driver calls it.")
        out.update(gate)
        return out
    # ---- SET: gated before anything is compiled or run
    from .ops_scene import _require_run_python_gate   # noqa: PLC0415
    _require_run_python_gate("driver_namespace SET")
    source = take(params, "source", required=True, kind=str)
    replace = take_bool(params, "replace", default=False)
    persist = take_bool(params, "persist", default=False)
    if name in ns and name not in _OURS and not replace:
        raise MifOpError("the driver namespace already holds '%s' (a %s Blender or an add-on put there) - pass replace "
                         "true to overwrite it. %s" % (name, _kind(ns[name]), tail))
    call_with = params.get("callWith")
    if call_with is not None:
        if not isinstance(call_with, list):
            raise MifOpError("callWith is a list of numbers the function is called with once, as a check. %s" % tail)
        call_with = finite_floats(call_with, "callWith")
    try:
        code = compile(source, "<driver_namespace %s>" % name, "exec")
    except SyntaxError as exc:
        raise MifOpError("source does not compile: %s (line %s). %s" % (exc.msg, exc.lineno, tail))
    scope = {"__builtins__": builtins, "math": math, "__name__": "mif_driver_" + name}
    try:
        exec(code, scope)   # noqa: S102 - gated by Allow run_python above, the same switch as run_python
    except Exception as exc:   # noqa: BLE001 - the caller's code; its error is the refusal
        raise MifOpError("source raised %s: %s while it ran. %s" % (type(exc).__name__, exc, tail))
    if name not in scope:
        raise MifOpError("source ran but defined no '%s' - define it (def %s(x): ...). %s" % (name, name, tail))
    value = scope[name]
    result = None
    if call_with is not None:
        if not callable(value):
            raise MifOpError("'%s' is a %s, not a function, so callWith cannot call it. %s" % (name, _kind(value), tail))
        try:
            result = value(*call_with)
        except Exception as exc:   # noqa: BLE001
            raise MifOpError("%s(%s) raised %s: %s. %s" % (name, ", ".join("%g" % a for a in call_with),
                                                           type(exc).__name__, exc, tail))
        if not isinstance(result, (int, float)) or isinstance(result, bool) or not math.isfinite(result):
            raise MifOpError("%s(%s) returned %r - a driver needs a finite number. %s"
                             % (name, ", ".join("%g" % a for a in call_with), result, tail))
    # ---- writes
    replaced = name in ns
    ns[name] = value
    _OURS[name] = source
    text_row = None
    if persist:
        txt = bpy.data.texts.get(text_name) or bpy.data.texts.new(text_name)
        txt.clear()
        txt.write("# Registered by MifBlender driver_namespace: puts %s into Blender's driver namespace when this\n"
                  "# file's scripts are allowed to run (Auto Run Python Scripts, or Trust on opening).\n"
                  "import bpy\nimport math\n\n%s\n\nbpy.app.driver_namespace[%r] = %s\n" % (name, source, name, name))
        txt.use_module = True
        text_row = {"text": txt.name, "registerOnLoad": bool(txt.use_module), "lines": len(txt.lines)}
    for _label, _idb, fc in _drivers_using(name):
        fc.driver.is_valid = True
    bpy.context.view_layer.update()
    back = ns.get(name)
    out = {"action": "SET", "name": name, "kind": _kind(back), "registered": back is value, "replaced": replaced,
           "calledWith": call_with, "result": _r(result) if result is not None else None,
           "persisted": text_row, "driversUsing": _driver_rows(name),
           "lifetime": "this Blender session" + (" and every load of the file whose scripts may run" if persist
                                                 else " - pass persist true to keep it in the file")}
    out.update(gate)
    return out


# ---------------------------------------------------------------------------------------------------- face-set keys

SHAPE_KEY_SPLIT_FACE_SETS_PARAMS = ("object", "name", "key", "faceSets", "names", "overwrite", "removeOriginal",
                                    "listLimit")
_FACE_SET_ATTR = ".sculpt_face_set"


def op_shape_key_split_face_sets(params):
    """Split a shape key into one key per face set: each vertex's offset shared out by the share of its faces in each
    set, so a vertex on a border is split between the sets it touches and the keys together move exactly what the one
    did. Names default to <key>_FS<id>."""
    tail = _TAIL
    reject_unknown(params, SHAPE_KEY_SPLIT_FACE_SETS_PARAMS, "shape_key_split_face_sets")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "add shape keys to")
    if obj.mode == "EDIT":
        raise MifOpError("'%s' is in Edit Mode, where shape key coordinates are not stored - leave it first. %s"
                         % (obj.name, tail))
    me = obj.data
    kname = take(params, "key", required=True, kind=str)
    keys = me.shape_keys
    kb = keys.key_blocks.get(kname) if keys is not None else None
    if kb is None:
        raise MifOpError("'%s' has no shape key '%s' (it has %s). %s"
                         % (obj.name, kname, [k.name for k in keys.key_blocks] if keys else [], tail))
    if kb == keys.reference_key:
        raise MifOpError("'%s' is the basis - it holds the rest shape, not an offset to split. %s" % (kname, tail))
    attr = me.attributes.get(_FACE_SET_ATTR)
    if attr is None or attr.domain != "FACE":
        raise MifOpError("'%s' has no face sets (%s) - bl_set_face_sets makes them. %s" % (obj.name, _FACE_SET_ATTR,
                                                                                         tail))
    fs = [0] * len(me.polygons)
    attr.data.foreach_get("value", fs)
    present = sorted(set(fs))
    raw_sets = params.get("faceSets")
    if raw_sets is None:
        sets = present
    else:
        if not isinstance(raw_sets, list) or not raw_sets:
            raise MifOpError("faceSets is a list of face set ids. %s" % tail)
        sets = [take_int({"faceSets": s}, "faceSets") for s in raw_sets]
        if len(set(sets)) != len(sets):
            raise MifOpError("faceSets names an id twice. %s" % tail)
        missing = [s for s in sets if s not in present]
        if missing:
            raise MifOpError("face set(s) %s are not on '%s' (it has %s). %s" % (missing, obj.name, present, tail))
    if len(sets) < 1:
        raise MifOpError("no face set to split by. %s" % tail)
    names_raw = params.get("names")
    if names_raw is None:
        names = {s: "%s_FS%d" % (kname, s) for s in sets}
    else:
        if not isinstance(names_raw, dict) or set(names_raw) != {str(s) for s in sets} \
                or any(not isinstance(v, str) or not v for v in names_raw.values()):
            raise MifOpError("names is {face set id: key name} for exactly the sets split (%s). %s" % (sets, tail))
        names = {s: names_raw[str(s)] for s in sets}
    if len(set(names.values())) != len(names) or kname in names.values():
        raise MifOpError("the new key names must differ from each other and from '%s'. %s" % (kname, tail))
    overwrite = take_bool(params, "overwrite", default=False)
    remove = take_bool(params, "removeOriginal", default=False)
    limit = _limit(params, tail)
    for s, n in names.items():
        if keys.key_blocks.get(n) is not None and not overwrite:
            raise MifOpError("'%s' already has a key '%s' - pass overwrite true. %s" % (obj.name, n, tail))
        if keys.key_blocks.get(n) == keys.reference_key:
            raise MifOpError("'%s' is the basis and cannot be overwritten. %s" % (n, tail))
    nv = len(me.vertices)
    rel = kb.relative_key
    base = [0.0] * (3 * nv)
    cur = [0.0] * (3 * nv)
    rel.data.foreach_get("co", base)
    kb.data.foreach_get("co", cur)
    delta = [c - b for c, b in zip(cur, base)]
    # each vertex's faces counted per set
    counts = [dict() for _ in range(nv)]
    for p, sid in zip(me.polygons, fs):
        for vi in p.vertices:
            counts[vi][sid] = counts[vi].get(sid, 0) + 1
    moved = [math.sqrt(delta[3 * i] ** 2 + delta[3 * i + 1] ** 2 + delta[3 * i + 2] ** 2) > 1e-7 for i in range(nv)]
    weights = {s: [0.0] * nv for s in sets}
    for i, c in enumerate(counts):
        tot = sum(c.values())
        for s in sets:
            if tot and s in c:
                weights[s][i] = c[s] / tot
    uncovered = [i for i in range(nv) if moved[i] and sum(weights[s][i] for s in sets) < 1.0 - 1e-9]
    # ---- writes
    made = []
    for s in sets:
        n = names[s]
        nb = keys.key_blocks.get(n)
        fresh = nb is None
        if fresh:
            nb = obj.shape_key_add(name=n, from_mix=False)
        w = weights[s]
        co = [base[j] + delta[j] * w[j // 3] for j in range(3 * nv)]
        nb.data.foreach_set("co", co)
        nb.relative_key = rel
        nb.slider_min, nb.slider_max = kb.slider_min, kb.slider_max
        nb.vertex_group = kb.vertex_group
        made.append((s, nb.name, fresh))
    me.update()
    # ---- read back: the keys' offsets summed against the original's
    sums = [0.0] * (3 * nv)
    rows = []
    for s, n, fresh in made:
        got = [0.0] * (3 * nv)
        keys.key_blocks[n].data.foreach_get("co", got)
        d = [g - b for g, b in zip(got, base)]
        for j in range(3 * nv):
            sums[j] += d[j]
        mv = [math.sqrt(d[3 * i] ** 2 + d[3 * i + 1] ** 2 + d[3 * i + 2] ** 2) for i in range(nv)]
        rows.append({"faceSet": s, "key": n, "made": fresh, "verticesMoved": sum(1 for m in mv if m > 1e-7),
                     "maxOffset": _r(max(mv) if mv else 0.0), "faces": sum(1 for x in fs if x == s)})
    covered = [i for i in range(nv) if i not in set(uncovered)]
    err = max((abs(sums[3 * i + a] - delta[3 * i + a]) for i in covered for a in range(3)), default=0.0)
    border = sum(1 for i in range(nv) if moved[i] and sum(1 for s in sets if weights[s][i] > 0) > 1)
    removed = None
    if remove:
        if uncovered:
            removed = False
        else:
            obj.shape_key_remove(kb)
            removed = keys.key_blocks.get(kname) is None
    return {"object": obj.name, "key": kname, "faceSets": sets, "keys": rows[:limit] if limit else [],
            "keyCount": len(rows), "verticesMovedByKey": sum(moved), "borderVerticesShared": border,
            "verticesNotCovered": len(uncovered), "firstNotCovered": uncovered[:limit] if limit else [],
            "maxSumError": _r(err), "originalRemoved": removed,
            "coverNote": ("%d moved vertex(es) touch face sets not split, so the new keys carry only part of their "
                          "offset or none - the original was kept." % len(uncovered)) if uncovered else
                         "the new keys together move exactly what '%s' moved." % kname}


# ---------------------------------------------------------------------------------------------------- LOD switch

OBJECT_LOD_SWITCH_PARAMS = ("lods", "group", "distances", "camera", "properties", "replace", "listLimit")
_LOD_SUFFIX = re.compile(r"_LOD(\d+)$")


def _lods_from_group(gname, tail):
    grp = get_object(gname)
    kids = list(grp.children)
    numbered = sorted(((int(_LOD_SUFFIX.search(c.name).group(1)), c) for c in kids if _LOD_SUFFIX.search(c.name)),
                      key=lambda t: t[0])
    base = [c for c in kids if not _LOD_SUFFIX.search(c.name) and c.type == "MESH"]
    if len(base) != 1 or not numbered:
        raise MifOpError("group '%s' should hold one mesh without a _LOD<n> suffix (LOD0) and its _LOD1, _LOD2 ... "
                         "(bl_build_lod_chain's layout); it holds %s. Pass lods instead. %s"
                         % (grp.name, [c.name for c in kids], tail))
    return [base[0]] + [c for _n, c in numbered]


def op_object_lod_switch(params):
    """Switch a chain of LODs by camera distance in Blender: a driver on each level's viewport and render visibility
    reading its distance from the camera (a LOC_DIFF variable, a simple expression), so exactly one level shows at any
    distance - then which one shows now read back against the bands."""
    tail = _TAIL
    reject_unknown(params, OBJECT_LOD_SWITCH_PARAMS, "object_lod_switch")
    lods_raw, group = params.get("lods"), take(params, "group", default=None, kind=str)
    if (lods_raw is None) == (group is None):
        raise MifOpError("pass lods (LOD0 first) or group (a LOD group from bl_build_lod_chain). %s" % tail)
    lods = [get_object(n) for n in _names_list(lods_raw, "lods", tail, 2)] if lods_raw is not None \
        else _lods_from_group(group, tail)
    raw_d = params.get("distances")
    if not isinstance(raw_d, list) or len(raw_d) != len(lods) - 1:
        raise MifOpError("distances lists %d switch distance(s) for %d LODs - where LOD0 gives way to LOD1, and on. %s"
                         % (len(lods) - 1, len(lods), tail))
    dist = finite_floats(raw_d, "distances")
    if any(d <= 0 for d in dist) or any(b <= a for a, b in zip(dist, dist[1:])):
        raise MifOpError("distances must be above 0 and rise, got %s. %s" % (dist, tail))
    cam_name = take(params, "camera", default=None, kind=str)
    cam = get_object(cam_name) if cam_name is not None else bpy.context.scene.camera
    if cam is None:
        raise MifOpError("the scene has no camera - pass camera. %s" % tail)
    if cam in lods:
        raise MifOpError("'%s' is the camera and one of the LODs. %s" % (cam.name, tail))
    which = str(take(params, "properties", default="BOTH", kind=str)).upper()
    if which not in ("VIEWPORT", "RENDER", "BOTH"):
        raise MifOpError("properties is VIEWPORT, RENDER or BOTH, got %r. %s" % (which, tail))
    props = {"VIEWPORT": ["hide_viewport"], "RENDER": ["hide_render"], "BOTH": ["hide_viewport", "hide_render"]}[which]
    replace = take_bool(params, "replace", default=False)
    limit = _limit(params, tail)
    for o in lods:
        require_editable(o, "drive the visibility of")
        ad = o.animation_data
        for p in props:
            if ad is not None and ad.drivers.find(p) is not None and not replace:
                raise MifOpError("'%s' already has a driver on %s - pass replace true. %s" % (o.name, p, tail))
            act = ad.action if ad is not None else None
            if act is not None and any(fc.data_path == p for _ow, fc, _s in _bags(act)):
                raise MifOpError("'%s' has %s keyed in '%s'; a driver would hide the keys. Delete them first. %s"
                                 % (o.name, p, act.name, tail))
    ref = lods[0]
    exprs = []
    for i in range(len(lods)):
        lo = dist[i - 1] if i > 0 else None
        hi = dist[i] if i < len(dist) else None
        parts = (["d < %r" % lo] if lo is not None else []) + (["d >= %r" % hi] if hi is not None else [])
        exprs.append(" or ".join(parts))
    # ---- writes
    for o, expr in zip(lods, exprs):
        for p in props:
            if o.animation_data is not None and o.animation_data.drivers.find(p) is not None:
                o.driver_remove(p)
            fc = o.driver_add(p)
            drv = fc.driver
            drv.type = "SCRIPTED"
            var = drv.variables.new()
            var.name = "d"
            var.type = "LOC_DIFF"
            var.targets[0].id = ref
            var.targets[1].id = cam
            drv.expression = expr
    bpy.context.view_layer.update()
    d_now = (ref.matrix_world.translation - cam.matrix_world.translation).length
    want = sum(1 for d in dist if d_now >= d)
    rows = []
    for i, (o, expr) in enumerate(zip(lods, exprs)):
        ad = o.animation_data
        row = {"lod": i, "object": o.name, "hideWhen": expr,
               "band": [_r(dist[i - 1]) if i > 0 else 0.0, _r(dist[i]) if i < len(dist) else None],
               "simpleExpression": all(ad.drivers.find(p).driver.is_simple_expression for p in props),
               "valid": all(ad.drivers.find(p).driver.is_valid for p in props)}
        for p in props:
            row[p] = bool(getattr(o, p))
        rows.append(row)
    shown = [r["lod"] for r in rows if not r[props[0]]]
    return {"lods": rows[:limit] if limit else [], "lodCount": len(rows), "camera": cam.name, "measuredFrom": ref.name,
            "properties": props, "distanceNow": _r(d_now, 4), "expectedLod": want, "shownNow": shown,
            "switchesNow": shown == [want],
            "note": "drivers switch the levels inside Blender only - an exporter writes every level; an engine "
                    "switches its own LODs by screen size."}


# ---------------------------------------------------------------------------------------------------- vanishing camera

CAMERA_MATCH_VANISHING_PARAMS = ("camera", "lines", "imageSize", "origin", "distance", "scaleReference", "apply",
                                 "setResolution")
_AXES = ("x", "y", "z")
_SCALE_KEYS = {"pixel", "axis", "length"}


def _vanishing_point(segs):
    """The least-squares meeting point of the segments' lines, homogeneous (x, y, w)."""
    import numpy as np   # noqa: PLC0415
    acc = np.zeros((3, 3))
    for x1, y1, x2, y2 in segs:
        ln = np.cross([x1, y1, 1.0], [x2, y2, 1.0])
        n = math.hypot(ln[0], ln[1])
        ln = ln / n
        acc += np.outer(ln, ln)
    w, vecs = np.linalg.eigh(acc)
    return vecs[:, 0], float(w[0])


def op_camera_match_vanishing(params):
    """Match a camera to a picture from lines that run along the world axes: two axes' vanishing points give the focal
    length and the rotation, the origin's pixel and a distance (or a known length) the position. Reports the lens,
    rotation and position; with apply, sets the camera and reprojects the vanishing points through it."""
    import numpy as np   # noqa: PLC0415
    tail = _TAIL
    reject_unknown(params, CAMERA_MATCH_VANISHING_PARAMS, "camera_match_vanishing")
    apply = take_bool(params, "apply", default=False)
    set_res = take_bool(params, "setResolution", default=False)
    cam_name = take(params, "camera", default=None, kind=str)
    cam_obj = bpy.data.objects.get(cam_name) if cam_name is not None else None
    if cam_obj is not None and cam_obj.type != "CAMERA":
        raise MifOpError("'%s' is a %s, not a camera. %s" % (cam_obj.name, cam_obj.type, tail))
    if cam_name is not None and cam_obj is None and not apply:
        raise MifOpError("no camera '%s' (apply true makes one). %s" % (cam_name, tail))
    sc = bpy.context.scene
    size = params.get("imageSize")
    if size is None:
        w, h = float(sc.render.resolution_x), float(sc.render.resolution_y)
    else:
        if not isinstance(size, list) or len(size) != 2:
            raise MifOpError("imageSize is [width, height] in pixels. %s" % tail)
        w, h = finite_floats(size, "imageSize")
        if w < 2 or h < 2:
            raise MifOpError("imageSize must be at least 2 x 2 pixels, got %s. %s" % (size, tail))
    lines = params.get("lines")
    if not isinstance(lines, dict) or set(lines) - set(_AXES):
        raise MifOpError("lines is {x, y, z}: per axis a list of [x1, y1, x2, y2] picture segments running along "
                         "that world axis, first point to second toward its + end. %s" % tail)
    segs = {}
    for ax in _AXES:
        raw = lines.get(ax)
        if raw is None:
            continue
        if not isinstance(raw, list) or len(raw) < 2:
            raise MifOpError("lines.%s needs at least 2 segments - one line has no vanishing point. %s" % (ax, tail))
        rows = []
        for i, s in enumerate(raw):
            if not isinstance(s, list) or len(s) != 4:
                raise MifOpError("lines.%s[%d] is [x1, y1, x2, y2]. %s" % (ax, i, tail))
            x1, y1, x2, y2 = finite_floats(s, "lines.%s[%d]" % (ax, i))
            if math.hypot(x2 - x1, y2 - y1) < 1.0:
                raise MifOpError("lines.%s[%d] is shorter than a pixel. %s" % (ax, i, tail))
            rows.append((x1, y1, x2, y2))
        segs[ax] = rows
    if len(segs) < 2:
        raise MifOpError("lines needs two axes at least (it has %s). %s" % (sorted(segs) or "none", tail))
    origin = params.get("origin")
    if origin is None:
        ox, oy = w / 2.0, h / 2.0
    else:
        if not isinstance(origin, list) or len(origin) != 2:
            raise MifOpError("origin is [x, y], the world origin's pixel. %s" % tail)
        ox, oy = finite_floats(origin, "origin")
    dist = take_float(params, "distance", default=None)
    scale_ref = params.get("scaleReference")
    if dist is not None and scale_ref is not None:
        raise MifOpError("pass distance or scaleReference, not both. %s" % tail)
    if dist is not None and not dist > 0:
        raise MifOpError("distance must be above 0, got %g. %s" % (dist, tail))
    if scale_ref is not None:
        if not isinstance(scale_ref, dict) or set(scale_ref) != _SCALE_KEYS:
            raise MifOpError("scaleReference is {pixel [x, y], axis X|Y|Z, length}: the pixel of the point length "
                             "units along that axis from the origin. %s" % tail)
        if str(scale_ref["axis"]).lower() not in _AXES:
            raise MifOpError("scaleReference.axis is X, Y or Z. %s" % tail)
        if not isinstance(scale_ref["pixel"], list) or len(scale_ref["pixel"]) != 2:
            raise MifOpError("scaleReference.pixel is [x, y]. %s" % tail)
        ref_px = finite_floats(scale_ref["pixel"], "scaleReference.pixel")
        ref_len = finite_float(scale_ref["length"], "scaleReference.length")
        if not ref_len > 0:
            raise MifOpError("scaleReference.length must be above 0. %s" % tail)
    if dist is None and scale_ref is None:
        dist = 10.0   # design choice: the origin 10 units in front of the camera when nothing gives the scale
    # ---- the solve (nothing written)
    px, py = w / 2.0, h / 2.0
    vps = {}
    for ax, rows in segs.items():
        v, resid = _vanishing_point(rows)
        if abs(v[2]) < 1e-9 * max(w, h) or max(abs(v[0] / v[2]), abs(v[1] / v[2])) > 1e5 * max(w, h):
            raise MifOpError("the %s lines are parallel in the picture - their vanishing point is at infinity, which "
                             "gives no focal length. Use two axes that both recede. %s" % (ax, tail))
        vx, vy = float(v[0] / v[2]), float(v[1] / v[2])
        votes = 0
        for x1, y1, x2, y2 in rows:
            votes += 1 if math.hypot(x2 - vx, y2 - vy) < math.hypot(x1 - vx, y1 - vy) else -1
        vps[ax] = (vx, vy, 1.0 if votes >= 0 else -1.0, resid)
    a1, a2 = [ax for ax in _AXES if ax in vps][:2]
    (v1x, v1y, s1, _), (v2x, v2y, s2, _) = vps[a1], vps[a2]
    f2 = -((v1x - px) * (v2x - px) + (v1y - py) * (v2y - py))
    if f2 <= 0:
        raise MifOpError("the %s and %s vanishing points (%s, %s) are on the same side of the picture's centre, so no "
                         "focal length puts their axes at a right angle - check that each list follows its axis. %s"
                         % (a1, a2, [round(v1x, 1), round(v1y, 1)], [round(v2x, 1), round(v2y, 1)], tail))
    f = math.sqrt(f2)

    def ray(x, y):
        return np.array([x - px, -(y - py), -f]) / np.linalg.norm([x - px, -(y - py), -f])

    d = {a1: s1 * ray(v1x, v1y), a2: s2 * ray(v2x, v2y)}
    d[a2] = d[a2] - d[a1] * float(np.dot(d[a1], d[a2]))
    d[a2] = d[a2] / np.linalg.norm(d[a2])
    third = next(ax for ax in _AXES if ax not in (a1, a2))
    pair = tuple(sorted((a1, a2)))
    if pair == ("x", "y"):
        d["z"] = np.cross(d["x"], d["y"])
    elif pair == ("y", "z"):
        d["x"] = np.cross(d["y"], d["z"])
    else:
        d["y"] = np.cross(d["z"], d["x"])
    third_err = None
    if third in vps:
        tx, ty, ts, _rr = vps[third]
        meas = ts * ray(tx, ty)
        third_err = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(meas, d[third]))))))
    M = np.column_stack([d["x"], d["y"], d["z"]])       # world direction -> camera direction
    r0 = ray(ox, oy)
    if scale_ref is not None:
        r1 = ray(*ref_px)
        da = d[str(scale_ref["axis"]).lower()]
        A = np.column_stack([r0, -r1])
        sol, *_ = np.linalg.lstsq(A, -ref_len * da, rcond=None)
        s0 = float(sol[0])
        if not s0 > 0:
            raise MifOpError("the scaleReference pixel puts the origin behind the camera - check the pixel and the "
                             "axis. %s" % tail)
        dist = s0
    t = r0 * dist
    C = -M.T @ t
    R = M.T                                              # camera axes in world space
    rot = Matrix([list(R[0]), list(R[1]), list(R[2])])
    euler = rot.to_euler("XYZ")
    sensor = float(cam_obj.data.sensor_width) if cam_obj is not None else 36.0
    fit = cam_obj.data.sensor_fit if cam_obj is not None else "AUTO"
    horiz = fit == "HORIZONTAL" or (fit == "AUTO" and w >= h)
    if fit == "VERTICAL":
        sensor = float(cam_obj.data.sensor_height)
    lens = f * sensor / (w if horiz else h)
    fov_h = math.degrees(2 * math.atan(w / (2 * f)))
    out = {"focalPixels": _r(f, 4), "lens": _r(lens, 4), "sensor": _r(sensor, 4), "sensorFit": fit,
           "fovHorizontal": _r(fov_h, 4), "location": rnd(list(C), 6),
           "rotationEuler": rnd([math.degrees(a) for a in euler], 4), "distanceToOrigin": _r(dist, 6),
           "vanishingPoints": {ax: [_r(v[0], 3), _r(v[1], 3)] for ax, v in vps.items()},
           "axesSolved": [a1, a2], "thirdAxisError": _r(third_err, 4) if third_err is not None else None,
           "imageSize": [w, h], "applied": False}
    if not apply:
        out["note"] = "report only - pass apply true to set the camera."
        return out
    rx, ry = int(sc.render.resolution_x), int(sc.render.resolution_y)
    if abs(w / h - rx / ry) > 1e-3 and not set_res:
        raise MifOpError("the picture is %g x %g and the render %d x %d - their shapes differ, so the matched camera "
                         "would frame something else. Pass setResolution true. %s" % (w, h, rx, ry, tail))
    if set_res and (abs(w - round(w)) > 1e-9 or abs(h - round(h)) > 1e-9):
        raise MifOpError("setResolution needs whole-pixel imageSize, got %s. %s" % ([w, h], tail))
    # ---- writes
    made = cam_obj is None
    want_name = cam_name or "MatchedCamera"
    if made:
        cdata = bpy.data.cameras.new(want_name)
        cam_obj = bpy.data.objects.new(want_name, cdata)
        got = assign_id_name(cam_obj, want_name, bpy.data.objects)
        sc.collection.objects.link(cam_obj)
    else:
        require_editable(cam_obj, "move")
        got = cam_obj.name
    if set_res:
        sc.render.resolution_x, sc.render.resolution_y = int(round(w)), int(round(h))
    cd = cam_obj.data
    cd.type = "PERSP"
    cd.lens_unit = "MILLIMETERS"
    cd.lens = lens
    cd.shift_x = cd.shift_y = 0.0
    cam_obj.matrix_world = Matrix.Translation(Vector(list(C))) @ rot.to_4x4()
    bpy.context.view_layer.update()
    # ---- read back through Blender's own projection of the camera just set
    from bpy_extras.object_utils import world_to_camera_view   # noqa: PLC0415
    pos = cam_obj.matrix_world.translation

    def to_px(p):
        q = world_to_camera_view(sc, cam_obj, p)
        return q.x * w, (1.0 - q.y) * h

    err = 0.0
    back = {}
    for ax, v in vps.items():
        dirw = Vector([1.0 if ax == "x" else 0.0, 1.0 if ax == "y" else 0.0, 1.0 if ax == "z" else 0.0]) * v[2]
        bx, by = to_px(pos + dirw * 1e6)
        back[ax] = [_r(bx, 3), _r(by, 3)]
        if ax in (a1, a2):
            err = max(err, math.hypot(bx - v[0], by - v[1]))
    obx, oby = to_px(Vector((0.0, 0.0, 0.0)))
    out.update({"applied": True, "camera": got, "requestedName": want_name, "nameWasSuffixed": got != want_name,
                "cameraMade": made, "lensSet": _r(cd.lens, 4), "resolution": [sc.render.resolution_x,
                                                                              sc.render.resolution_y],
                "reprojectedVanishingPoints": back, "maxVanishingError": _r(err, 4),
                "originReprojected": [_r(obx, 3), _r(oby, 3)],
                "originError": _r(math.hypot(obx - ox, oby - oy), 4)})
    return out


# ---------------------------------------------------------------------------------------------------- scene retime
# move_keyframes scene true lands here (ops_anim.op_move_keyframes reads the flag and hands the call over).

MOVE_KEYFRAMES_SCENE_KEYS = ("scene", "offset", "scale", "pivot", "frameStart", "frameEnd")


def _id_holders():
    seen, out = set(), []
    for coll in ("objects", "meshes", "curves", "armatures", "lights", "cameras", "materials", "worlds", "node_groups",
                 "shape_keys", "scenes", "grease_pencils", "textures", "speakers", "lattices"):
        for idb in getattr(bpy.data, coll, ()):
            if idb.as_pointer() in seen or getattr(idb, "animation_data", None) is None:
                continue
            seen.add(idb.as_pointer())
            out.append(idb)
    # node trees embedded in materials and worlds carry their own animation data
    for coll in ("materials", "worlds"):
        for idb in getattr(bpy.data, coll, ()):
            nt = getattr(idb, "node_tree", None)
            if nt is not None and nt.animation_data is not None and nt.as_pointer() not in seen:
                seen.add(nt.as_pointer())
                out.append(nt)
    return out


def retime_scene(params):
    """move_keyframes scene true: every action any datablock plays or holds in an NLA strip retimed once (keys and
    their handles, by offset or by scale about pivot), the strips moved to match, the markers and the scene range with
    them. Keys inside frameStart / frameEnd only, when given."""
    tail = "NOTHING was moved."
    # move_keyframes' own reject_unknown has run; the per-object keys are refused here
    alone = [k for k in params if k not in MOVE_KEYFRAMES_SCENE_KEYS and params.get(k) is not None]
    if alone:
        raise MifOpError("scene true retimes every action in the file; %s belong(s) to one object's retime. %s"
                         % (", ".join(sorted(alone)), tail))
    offset = take_float(params, "offset", default=None)
    scale = take_float(params, "scale", default=None)
    if (offset is None) == (scale is None):
        raise MifOpError("pass offset (frames to shift) or scale (a timing multiplier), one of them. %s" % tail)
    if scale is not None and scale <= 0:
        raise MifOpError("scale must be positive, got %g. %s" % (scale, tail))
    lo = take_float(params, "frameStart", default=None)
    hi = take_float(params, "frameEnd", default=None)
    if lo is not None and hi is not None and hi < lo:
        raise MifOpError("frameEnd (%g) is before frameStart (%g). %s" % (hi, lo, tail))
    do_markers = do_range = do_nla = True   # a scene retime moves the strips, markers and range with the keys
    sc = bpy.context.scene
    holders = _id_holders()
    acts, strips = {}, []
    for idb in holders:
        ad = idb.animation_data
        if getattr(ad, "use_tweak_mode", False):
            raise MifOpError("'%s' is in NLA tweak mode - leave it first. %s" % (idb.name, tail))
        if ad.action is not None:
            acts[ad.action.as_pointer()] = ad.action
        for tr in ad.nla_tracks:
            for st in tr.strips:
                if st.action is not None:
                    strips.append((idb, tr, st))
                    acts[st.action.as_pointer()] = st.action
    if strips and do_nla and (lo is not None or hi is not None):
        raise MifOpError("frameStart / frameEnd with %d NLA strip(s) in the file: a strip's action runs on its own "
                         "clock, so a scene range cannot pick its keys. Retime the whole scene. %s"
                         % (len(strips), tail))
    linked = [a.name for a in acts.values() if getattr(a, "library", None) is not None]
    if linked:
        raise MifOpError("action(s) %s are linked from another file. %s" % (linked[:5], tail))
    pivot = take_float(params, "pivot", default=None)
    if pivot is None:
        pivot = float(sc.frame_start)

    def nf(f):
        return f + offset if offset is not None else pivot + (f - pivot) * scale

    def inside(f):
        return (lo is None or f >= lo) and (hi is None or f <= hi)

    plan = []
    for act in acts.values():
        for _o, fc, _s in _bags(act):
            for kp in fc.keyframe_points:
                if inside(kp.co[0]):
                    plan.append((fc, kp, kp.co[0], kp.handle_left[0], kp.handle_right[0]))
    if not plan and not strips and not any(inside(m.frame) for m in sc.timeline_markers):
        raise MifOpError("no keyframe, NLA strip or marker in the file%s - nothing to retime. %s"
                         % ("" if lo is None and hi is None else " falls inside the range", tail))
    forwards = (offset is not None and offset > 0) or (scale is not None and scale > 1.0)
    # THE EXPECTED FRAMES PER CURVE, kept as sorted lists: fcurve.update() re-sorts the keys in memory, so a keyframe
    # wrapper held across it reads whichever key now sits at its address (measured on 4.2 / 4.4 / 5.0)
    want = {}
    for act in acts.values():
        for _o, fc, _s in _bags(act):
            want[fc.as_pointer()] = (fc, sorted(nf(kp.co[0]) if inside(kp.co[0]) else kp.co[0]
                                                for kp in fc.keyframe_points))
    # ---- writes: keys in the direction of travel (Blender keeps them sorted), handles mapped with them
    for fc, kp, f0, hl, hr in sorted(plan, key=lambda t: t[2], reverse=forwards):
        kp.co[0] = nf(f0)
        kp.handle_left[0] = nf(hl)
        kp.handle_right[0] = nf(hr)
    for act in acts.values():
        for _o, fc, _s in _bags(act):
            fc.update()
        if act.use_frame_range:
            a0, a1 = nf(act.frame_start), nf(act.frame_end)
            if a0 > act.frame_end:
                act.frame_end, act.frame_start = a1, a0
            else:
                act.frame_start, act.frame_end = a0, a1
    strip_rows = []
    if do_nla:
        for idb, tr, st in sorted(strips, key=lambda t: t[2].frame_start, reverse=forwards):
            s0, s1, a0, a1 = st.frame_start, st.frame_end, st.action_frame_start, st.action_frame_end
            goal = (nf(s0), nf(s1))
            st.action_frame_start, st.action_frame_end = nf(a0), nf(a1)
            if goal[0] > st.frame_end:
                st.frame_end = goal[1]
                st.frame_start = goal[0]
            else:
                st.frame_start = goal[0]
                st.frame_end = goal[1]
            strip_rows.append({"owner": idb.name, "track": tr.name, "strip": st.name,
                               "before": [_r(s0, 4), _r(s1, 4)], "after": [_r(st.frame_start, 4), _r(st.frame_end, 4)],
                               "asked": [_r(goal[0], 4), _r(goal[1], 4)],
                               "landed": abs(st.frame_start - goal[0]) < 1e-3 and abs(st.frame_end - goal[1]) < 1e-3})
    marker_rows = []
    if do_markers:
        for m in sc.timeline_markers:
            if inside(m.frame):
                b = m.frame
                exact = nf(b)
                m.frame = int(round(exact))
                marker_rows.append({"marker": m.name, "before": b, "after": m.frame,
                                    "rounded": abs(exact - m.frame) > 1e-6})
    range_row = None
    if do_range:
        b = (sc.frame_start, sc.frame_end)
        e0, e1 = int(round(nf(b[0]))), int(round(nf(b[1])))
        if e0 > sc.frame_end:
            sc.frame_end, sc.frame_start = e1, e0
        else:
            sc.frame_start, sc.frame_end = e0, e1
        range_row = {"before": list(b), "after": [sc.frame_start, sc.frame_end]}
    # ---- read back: every key moved where it was sent
    err = 0.0
    for fc, frames in want.values():
        got = sorted(kp.co[0] for kp in fc.keyframe_points)
        err = max([err] + [abs(a - b) for a, b in zip(got, frames)] + ([float("inf")] if len(got) != len(frames)
                                                                       else []))
    return {"scene": sc.name, "offset": offset, "scale": scale, "pivot": _r(pivot, 4) if scale is not None else None,
            "actions": sorted(a.name for a in acts.values()), "actionCount": len(acts), "keyframesMoved": len(plan),
            "maxKeyError": _r(err) if math.isfinite(err) else None, "strips": strip_rows, "stripsNotLanded": [r["strip"] for r in strip_rows
                                                                             if not r["landed"]],
            "markers": marker_rows, "frameRange": range_row,
            "handleNote": "each key's handles are mapped with it, so a scaled Bezier keeps its shape in the new time."}


OPS = {
    "anim_cycle_offset": op_anim_cycle_offset,
    "rig_face_sliders": op_rig_face_sliders,
    "gp_vertex_paint": op_gp_vertex_paint,
    "driver_namespace": op_driver_namespace,
    "shape_key_split_face_sets": op_shape_key_split_face_sets,
    "object_lod_switch": op_object_lod_switch,
    "camera_match_vanishing": op_camera_match_vanishing,
}
