"""Clips made loop, sampled, renamed, merged and cut at markers; feet that slide and two poses compared; drivers copied
and baked to keys; a shape key split into its two sides (2026-11-29).

WHAT THIS IS FOR. A clip that should loop pops where it wraps, or turns a corner there; a curve shaped by a modifier
is not keys a game engine reads; a clip keyed on one rig's bone names animates nothing on a rig with other names; two
clips for one object (a body and a face) are two actions an exporter writes as two takes; one long take holds every
clip between timeline markers; a planted foot drifts across the floor; a corrective driver made on one object is
needed on another, and an exporter carries no driver at all; a symmetric expression key is wanted as two, one a side.
Each op here reads or writes one of those and reports what it measured, read back.

DATA PATH. Action curves are read on every build through ops_drivers._bags (Action.fcurves up to 4.4, the layers /
strips / channelbags of a slotted action from 4.4 - 5.0 removed Action.fcurves). Frames are scene frames; values are
the property's own units; positions are world space, Blender units, Z up. A driver lives on the animation data of the
ID that owns the driven property - the object, its data or its shape-key Key - and is read and written there.
"""
import math

import bpy

from .ops_common import (fast_key, MifOpError, get_object, reject_unknown, require_editable, simulation_guard, take, take_bool,
                         take_float, take_int)

_EPS = 1e-4             # design choice: frames closer than this are one frame (keys sit on whole or tenth frames)
_LIST_DEFAULT = 20      # design choice: rows listed per finding; counts are always the whole number
_LIST_CAP = 1000
_KEY_CAP = 100_000      # design choice, ops_drivers' bulk-key cap: beyond it one call's Python loop runs past a minute
_FRAME_CAP = 10_000     # design choice: frames one call steps through (each is a depsgraph evaluation)


def _limit(params, tail):
    n = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if n < 0 or n > _LIST_CAP:
        raise MifOpError("listLimit must be 0 to %d, got %d. %s" % (_LIST_CAP, n, tail))
    return n


def _r(v, places=6):
    return round(float(v), places)


def _label(fc):
    return "%s[%d]" % (fc.data_path, fc.array_index)


def _action_pick(params, tail):
    """action (a name) or object (its active action) - exactly one."""
    aname = take(params, "action", default=None, kind=str)
    oname = take(params, "object", "name", default=None, kind=str)
    if (aname is None) == (oname is None):
        raise MifOpError("pass action (a name) or object (its active action). %s" % tail)
    if aname is not None:
        act = bpy.data.actions.get(aname)
        if act is None:
            raise MifOpError("no action '%s' - bl_list_actions lists them. %s" % (aname, tail))
        return act
    obj = get_object(oname)
    ad = obj.animation_data
    if ad is None or ad.action is None:
        raise MifOpError("'%s' plays no action. %s" % (obj.name, tail))
    return ad.action


def _editable_action(act, tail):
    if getattr(act, "library", None) is not None:
        raise MifOpError("action '%s' is linked from another file and cannot be saved here. %s" % (act.name, tail))


def _bags(act):
    from .ops_drivers import _bags as bags   # noqa: PLC0415 - one walker for legacy and slotted actions
    return bags(act)


def _key_range(curves):
    frames = [kp.co[0] for _o, fc, _s in curves for kp in fc.keyframe_points]
    return (min(frames), max(frames)) if frames else None


def _shift_keys(fc, offset):
    for kp in fc.keyframe_points:
        kp.co[0] += offset
        kp.handle_left[0] += offset
        kp.handle_right[0] += offset


def _paths_filter(params, tail):
    """dataPaths [..] - each a path ('location'), one element ('location[1]') or a path's start
    ('pose.bones["arm.L"]'); None means every curve."""
    paths = params.get("dataPaths")
    if paths is None:
        return None
    if not isinstance(paths, list) or not paths or any(not isinstance(p, str) or not p for p in paths):
        raise MifOpError("dataPaths is a non-empty list of data paths ('location', 'location[1]', "
                         "'pose.bones[\"arm.L\"]'). %s" % tail)
    return paths


def _path_matches(fc, paths):
    if paths is None:
        return True
    lab = _label(fc)
    return any(lab == p or fc.data_path == p or fc.data_path.startswith(p) for p in paths)


# ---------------------------------------------------------------------------------------------------- loop cycle

ANIM_LOOP_CYCLE_PARAMS = ("action", "object", "name", "frameStart", "frameEnd", "match", "offsetChannels", "cycles",
                          "smoothSeam", "setCyclic", "listLimit")
_H = 1e-3   # design choice: the one-sided step a slope is read over, in frames


def _slope(fc, f, side):
    return (fc.evaluate(f) - fc.evaluate(f - _H)) / _H if side < 0 else (fc.evaluate(f + _H) - fc.evaluate(f)) / _H


def _cycles_mod(fc):
    return next((m for m in fc.modifiers if m.type == "CYCLES"), None)


def op_anim_loop_cycle(params):
    """Make an action loop over a frame range: every curve given a key at both ends, the end key set to the start's
    value (match START, or the start to the end's: END), a CYCLES modifier that repeats it (REPEAT_OFFSET on the
    offsetChannels, which travel or turn on each cycle), the end keys' handles set to auto so Blender smooths them
    across the wrap, and the action marked cyclic over the range. The pop and the slope break where the loop wraps
    are measured on every curve before and after."""
    tail = "NOTHING was changed."
    reject_unknown(params, ANIM_LOOP_CYCLE_PARAMS, "anim_loop_cycle")
    act = _action_pick(params, tail)
    _editable_action(act, tail)
    curves = [t for t in _bags(act) if len(t[1].keyframe_points)]
    if not curves:
        raise MifOpError("action '%s' has no keyed curve to loop. %s" % (act.name, tail))
    if act.use_frame_range:
        lo0, hi0 = float(act.frame_start), float(act.frame_end)
    else:
        lo0, hi0 = _key_range(curves)
    lo = take_float(params, "frameStart", default=lo0)
    hi = take_float(params, "frameEnd", default=hi0)
    if not hi > lo:
        raise MifOpError("the loop's frameEnd (%g) must be after its frameStart (%g). %s" % (hi, lo, tail))
    match = str(take(params, "match", default="START", kind=str)).upper()
    if match not in ("START", "END"):
        raise MifOpError("match must be START (the end key takes the start's value) or END, got %r. %s"
                         % (match, tail))
    offs = params.get("offsetChannels") or []
    if not isinstance(offs, list) or any(not isinstance(p, str) or not p for p in offs):
        raise MifOpError("offsetChannels is a list of data paths ('location', 'rotation_euler[2]'). %s" % tail)
    cycles = take_bool(params, "cycles", default=True)
    smooth = take_bool(params, "smoothSeam", default=True)
    set_cyclic = take_bool(params, "setCyclic", default=True)
    limit = _limit(params, tail)
    unknown = [p for p in offs if not any(_path_matches(fc, [p]) for _o, fc, _s in curves)]
    if unknown:
        raise MifOpError("offsetChannels %s match no curve of '%s'. %s" % (unknown, act.name, tail))
    outside = [(_label(fc), _r(kp.co[0], 4)) for _o, fc, _s in curves for kp in fc.keyframe_points
               if kp.co[0] < lo - _EPS or kp.co[0] > hi + _EPS]
    if outside:
        raise MifOpError("%d key(s) lie outside the loop %g-%g (first %s) - a CYCLES modifier repeats a curve's whole "
                         "key range, so they would play inside the loop. bl_anim_action_trim cuts them first. %s"
                         % (len(outside), lo, hi, outside[:3], tail))

    rows, keys_added, cycles_added = [], 0, 0
    for _owner, fc, _slot in curves:
        lab = _label(fc)
        offset = any(_path_matches(fc, [p]) for p in offs)
        pop0 = None if offset else abs(fc.evaluate(hi) - fc.evaluate(lo))
        brk0 = abs(_slope(fc, hi, -1) - _slope(fc, lo, +1))
        added = 0
        for b in (lo, hi):
            if not any(abs(kp.co[0] - b) <= _EPS for kp in fc.keyframe_points):
                fast_key(fc.keyframe_points, b, fc.evaluate(b))
                added += 1
        fc.update()
        k_lo = next(kp for kp in fc.keyframe_points if abs(kp.co[0] - lo) <= _EPS)
        k_hi = next(kp for kp in fc.keyframe_points if abs(kp.co[0] - hi) <= _EPS)
        changed = None
        if not offset:
            src, dst = (k_lo, k_hi) if match == "START" else (k_hi, k_lo)
            d = src.co[1] - dst.co[1]
            if d:
                dst.co[1] += d
                dst.handle_left[1] += d
                dst.handle_right[1] += d
                changed = {"frame": _r(dst.co[0], 4), "by": _r(d)}
        mode = "REPEAT_OFFSET" if offset else "REPEAT"
        made = False
        if cycles:
            m = _cycles_mod(fc)
            if m is None:
                m = fc.modifiers.new("CYCLES")
                made = True
                cycles_added += 1
            m.mode_before = m.mode_after = mode
        if smooth:
            # BLENDER SMOOTHS ACROSS THE WRAP ITSELF when the curve is cyclic (CYCLES first in the stack, repeating, no
            # restricted range) and both end keys carry auto handles: its handle pass treats the key before the end as
            # the start key's left neighbour (fcurve.cc, the cycle case of the handle recalculation).
            for kp in (k_lo, k_hi):
                kp.handle_left_type = kp.handle_right_type = "AUTO_CLAMPED"
        fc.update()
        keys_added += added
        first_is_cycles = bool(len(fc.modifiers)) and fc.modifiers[0].type == "CYCLES"
        pop1 = None if offset else abs(fc.evaluate(hi) - fc.evaluate(lo))
        if first_is_cycles:
            brk1 = abs(_slope(fc, hi, -1) - _slope(fc, hi, +1))     # the cycle plays across the seam now
        else:
            brk1 = abs(_slope(fc, hi, -1) - _slope(fc, lo, +1))
        rows.append({"curve": lab, "mode": mode if cycles else None, "keysAdded": added, "valueSet": changed,
                     "cyclesAdded": made, "cyclesFirst": first_is_cycles,
                     "seamPopBefore": None if pop0 is None else _r(pop0), "seamPopAfter": None if pop1 is None else _r(pop1),
                     "slopeBreakBefore": _r(brk0, 4), "slopeBreakAfter": _r(brk1, 4)})
    if set_cyclic:
        act.use_frame_range = True
        act.frame_start, act.frame_end = lo, hi
        act.use_cyclic = True

    def worst(key):
        vals = [(r[key], r["curve"]) for r in rows if r[key] is not None]
        return max(vals) if vals else (None, None)
    pb, pbn = worst("seamPopBefore")
    pa, pan = worst("seamPopAfter")
    sb, sbn = worst("slopeBreakBefore")
    sa, san = worst("slopeBreakAfter")
    return {"action": act.name, "range": [lo, hi], "match": match, "curvesLooped": len(rows), "keysAdded": keys_added,
            "cyclesAdded": cycles_added, "maxSeamPopBefore": pb, "maxSeamPopBeforeOn": pbn, "maxSeamPopAfter": pa,
            "maxSeamPopAfterOn": pan, "maxSlopeBreakBefore": sb, "maxSlopeBreakBeforeOn": sbn,
            "maxSlopeBreakAfter": sa, "maxSlopeBreakAfterOn": san,
            "curvesNotCyclesFirst": [r["curve"] for r in rows if cycles and not r["cyclesFirst"]][:limit] or None,
            "cyclic": bool(getattr(act, "use_cyclic", False)), "manualRange": bool(act.use_frame_range),
            "frameRange": [_r(act.frame_range[0], 4), _r(act.frame_range[1], 4)],
            "curves": sorted(rows, key=lambda r: -(r["seamPopBefore"] or 0.0) - r["slopeBreakBefore"])[:max(limit, 1)]}


# -------------------------------------------------------------------------------------------------------- sample

ANIM_SAMPLE_PARAMS = ("action", "object", "name", "dataPaths", "frameStart", "frameEnd", "step", "interpolation",
                      "removeModifiers", "listLimit")


def op_anim_sample(params):
    """Re-key an action's curves (or dataPaths) every step frames over a range from what each curve evaluates to -
    its keys and its modifiers (NOISE, CYCLES, GENERATOR...) - so the motion is plain keys an exporter or engine
    reads; the modifiers removed by default. Keys outside the range are kept. The curve is re-sampled at every whole
    frame of the range and compared with what it played before."""
    tail = "NOTHING was changed."
    reject_unknown(params, ANIM_SAMPLE_PARAMS, "anim_sample")
    act = _action_pick(params, tail)
    _editable_action(act, tail)
    paths = _paths_filter(params, tail)
    curves = [t for t in _bags(act) if _path_matches(t[1], paths)]
    if not curves:
        raise MifOpError("no curve of '%s' matches %s. %s" % (act.name, paths, tail))
    lo0, hi0 = (float(act.frame_range[0]), float(act.frame_range[1]))
    lo = take_float(params, "frameStart", default=lo0)
    hi = take_float(params, "frameEnd", default=hi0)
    if not hi > lo:
        raise MifOpError("frameEnd (%g) must be after frameStart (%g). %s" % (hi, lo, tail))
    step = take_float(params, "step", default=1.0)
    if not step > 0:
        raise MifOpError("step must be above 0 frames, got %g. %s" % (step, tail))
    from .ops_pose import _interp_ids   # noqa: PLC0415
    interps = _interp_ids()
    interp = str(take(params, "interpolation", default="LINEAR", kind=str)).upper()
    if interp not in interps:
        raise MifOpError("interpolation must be one of %s, got %r. %s" % (", ".join(interps), interp, tail))
    remove = take_bool(params, "removeModifiers", default=True)
    limit = _limit(params, tail)
    n = int(math.floor((hi - lo) / step + 1e-9)) + 1
    frames = [lo + k * step for k in range(n)]
    if frames[-1] < hi - _EPS:
        frames.append(hi)
    if n * len(curves) > _KEY_CAP:
        raise MifOpError("%d curves x %d frames is %d keys, over the %d one call writes - raise step or narrow "
                         "dataPaths. %s" % (len(curves), len(frames), n * len(curves), _KEY_CAP, tail))
    if not remove:
        acting = [_label(fc) for _o, fc, _s in curves if any(m.type != "CYCLES" for m in fc.modifiers)]
        if acting:
            raise MifOpError("removeModifiers false, and %s carry modifiers other than CYCLES - those would act again on "
                             "the sampled keys, which already hold them. %s" % (acting[:5], tail))
    whole = [float(f) for f in range(int(math.ceil(lo)), int(math.floor(hi)) + 1)]
    check_frames = sorted(set(whole) | set(frames))
    rows, written = [], 0
    for _owner, fc, _slot in curves:
        vals = [fc.evaluate(f) for f in frames]
        ref = [fc.evaluate(f) for f in check_frames]
        before = len(fc.keyframe_points)
        mods = []
        if remove:
            for m in list(fc.modifiers):
                mods.append(m.type)
                fc.modifiers.remove(m)
        for kp in sorted(fc.keyframe_points, key=lambda k: -k.co[0]):
            if lo - _EPS <= kp.co[0] <= hi + _EPS:
                fc.keyframe_points.remove(kp, fast=True)
        for f, v in zip(frames, vals):
            kp = fast_key(fc.keyframe_points, f, v)
            kp.interpolation = interp
        fc.update()
        written += len(frames)
        dev = max(abs(fc.evaluate(f) - r) for f, r in zip(check_frames, ref))
        rows.append({"curve": _label(fc), "keysBefore": before, "keysAfter": len(fc.keyframe_points),
                     "modifiersRemoved": mods or None, "maxDeviation": _r(dev)})
    worst = max(rows, key=lambda r: r["maxDeviation"])
    return {"action": act.name, "range": [lo, hi], "step": step, "interpolation": interp, "curvesSampled": len(rows),
            "keysWritten": written, "framesChecked": len(check_frames),
            # THE MOTION, re-read at every whole frame of the range (and each sample) against the curve before
            "maxDeviation": worst["maxDeviation"], "maxDeviationOn": worst["curve"],
            "modifiersRemoved": sum(len(r["modifiersRemoved"] or ()) for r in rows), "curves": rows[:max(limit, 1)]}


# ----------------------------------------------------------------------------------------------- rename channels

ANIM_RENAME_CHANNELS_PARAMS = ("action", "object", "name", "bones", "prefix", "paths", "checkOn", "listLimit")


def _bone_path(path):
    head = 'pose.bones["'
    if not path.startswith(head):
        return None
    end = path.find('"]', len(head))
    return path[len(head):end] if end > 0 else None


def _resolves(idb, fc):
    from .ops_drivers import _channel_problem   # noqa: PLC0415 - anim_audit's own resolve rule
    return _channel_problem(idb, fc) is None


def op_anim_rename_channels(params):
    """Rename an action's channels in place: bone names inside pose.bones["..."] paths through bones {old: new} or a
    prefix {from, to} (a rig's 'mixamorig:' dropped), whole paths through paths {old: new}, the bone's channel group
    renamed with it. Every new name is checked for a collision before the first write; checkOn counts the curves
    that resolve on an object before and after."""
    tail = "NOTHING was changed."
    reject_unknown(params, ANIM_RENAME_CHANNELS_PARAMS, "anim_rename_channels")
    act = _action_pick(params, tail)
    _editable_action(act, tail)
    check_name = take(params, "checkOn", default=None, kind=str)
    check_obj = get_object(check_name) if check_name is not None else None
    bones = params.get("bones") or {}
    paths = params.get("paths") or {}
    prefix = params.get("prefix")
    limit = _limit(params, tail)
    for key, m in (("bones", bones), ("paths", paths)):
        if not isinstance(m, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not k or not v
                                          for k, v in m.items()):
            raise MifOpError("%s is {old: new}, both non-empty names. %s" % (key, tail))
    if any('"' in v for v in bones.values()):
        raise MifOpError("a bone name cannot hold a double quote - the path pose.bones[\"...\"] would not parse. %s"
                         % tail)
    if prefix is not None:
        if not isinstance(prefix, dict) or set(prefix) - {"from", "to"} or not isinstance(prefix.get("from"), str) \
                or not prefix["from"] or not isinstance(prefix.get("to", ""), str):
            raise MifOpError("prefix is {from, to}: bone names starting with from get to in its place (to may be "
                             "empty); got %r. %s" % (prefix, tail))
    if not bones and not paths and prefix is None:
        raise MifOpError("nothing to rename: pass bones {old: new}, prefix {from, to} or paths {old: new}. %s" % tail)
    curves = _bags(act)
    if not curves:
        raise MifOpError("action '%s' has no curves. %s" % (act.name, tail))

    def new_bone(b):
        if b in bones:
            return bones[b]
        if prefix is not None and b.startswith(prefix["from"]):
            return prefix.get("to", "") + b[len(prefix["from"]):]
        return None

    plan, used_bones, used_paths = [], set(), set()
    for owner, fc, slot in curves:
        p = fc.data_path
        np_ = None
        if p in paths:
            np_ = paths[p]
            used_paths.add(p)
        else:
            b = _bone_path(p)
            nb = new_bone(b) if b is not None else None
            if nb is not None and nb != b:
                if not nb:
                    raise MifOpError("prefix %r would leave bone '%s' with no name. %s" % (prefix, b, tail))
                np_ = p.replace('pose.bones["%s"]' % b, 'pose.bones["%s"]' % nb, 1)
                used_bones.add(b)
        plan.append((owner, fc, slot, np_))
    if not any(np_ for *_x, np_ in plan):
        raise MifOpError("no curve of '%s' names a bone or path in the map - its bones: %s. %s"
                         % (act.name, sorted({_bone_path(fc.data_path) for _o, fc, _s in curves} - {None})[:20], tail))
    finals = {}
    for owner, fc, slot, np_ in plan:
        k = (owner.as_pointer(), np_ or fc.data_path, fc.array_index)
        finals.setdefault(k, []).append(_label(fc))
    clash = [v for v in finals.values() if len(v) > 1]
    if clash:
        raise MifOpError("%d renamed curve(s) would land on a curve that already exists (%s) - one property cannot "
                         "hold two curves. %s" % (len(clash), clash[:3], tail))
    before_ok = sum(1 for _o, fc, _s in curves if _resolves(check_obj, fc)) if check_obj is not None else None

    rows, groups_done, groups_kept = [], set(), []
    for owner, fc, _slot, np_ in plan:
        if not np_:
            continue
        old = fc.data_path
        fc.data_path = np_
        rows.append({"from": "%s[%d]" % (old, fc.array_index), "to": _label(fc)})
        grp = fc.group
        ob, nb = _bone_path(old), _bone_path(np_)
        if grp is not None and ob is not None and nb is not None and grp.name == ob \
                and grp.as_pointer() not in groups_done:
            groups_done.add(grp.as_pointer())
            have = getattr(owner, "groups", None)
            if have is not None and have.get(nb) is not None:
                groups_kept.append(grp.name)     # a group of that name is there already: the curve keeps its group
            else:
                grp.name = nb
    for _o, fc, _s in curves:
        fc.update()
    out = {"action": act.name, "renamed": len(rows), "curves": len(curves), "rows": rows[:max(limit, 1)],
           "groupsRenamed": len(groups_done) - len(groups_kept), "groupsKept": groups_kept[:limit] or None,
           "unmatched": {"bones": sorted(set(bones) - used_bones) or None,
                         "paths": sorted(set(paths) - used_paths) or None}}
    if check_obj is not None:
        live = _bags(act)
        broken = [_label(fc) for _o, fc, _s in live if not _resolves(check_obj, fc)]
        out["checkOn"] = {"object": check_obj.name, "resolvingBefore": before_ok,
                          "resolvingAfter": len(live) - len(broken), "stillUnresolved": broken[:max(limit, 1)]}
    return out


# --------------------------------------------------------------------------------------------------- action merge

ANIM_ACTION_MERGE_PARAMS = ("action", "fromActions", "conflict", "frameOffset", "slot")


def _target_bag(act, ref, tail):
    """(the collection new curves go in, the slot or None): the slot's channelbag on a slotted action, the action
    itself before 4.4 (and on a 4.4 action that has no slot yet but still takes Action.fcurves)."""
    slots = list(getattr(act, "slots", ()))
    if not slots and hasattr(act, "fcurves") and not len(getattr(act, "layers", ())):
        if ref is not None:
            raise MifOpError("action '%s' has no slots (Blender %s), so slot does not apply. %s"
                             % (act.name, bpy.app.version_string, tail))
        return act, None
    if not slots:
        raise MifOpError("action '%s' has no slot yet - assign it to an object once (bl_assign_action) so its curves "
                         "have one to live in. %s" % (act.name, tail))
    if ref is None:
        if len(slots) > 1:
            raise MifOpError("action '%s' has %d slots (%s) - pass slot. %s"
                             % (act.name, len(slots), ", ".join(s.identifier for s in slots), tail))
        slot = slots[0]
    else:
        slot = next((s for s in slots if ref in (s.identifier, s.name_display)), None)
        if slot is None:
            raise MifOpError("action '%s' has no slot '%s' (it has %s). %s"
                             % (act.name, ref, ", ".join(s.identifier for s in slots), tail))
    from .ops_motion import _ensure_bag   # noqa: PLC0415
    return _ensure_bag(act, slot), slot


def _group_like(bag, src, dst):
    """dst into a channel group named as src's, made when missing. A group is how the UI files a bone's curves."""
    grp = getattr(src, "group", None)
    groups = getattr(bag, "groups", None)
    if grp is None or groups is None:
        return
    g = groups.get(grp.name) or groups.new(grp.name)
    try:
        dst.group = g
    except (AttributeError, TypeError, RuntimeError):
        pass


def op_anim_action_merge(params):
    """Merge other actions' curves into one action - a body clip and a face clip, or an upper and a lower half,
    played by one object as one take - with conflict SKIP, REPLACE or REFUSE (default) on a channel both hold, an
    optional frameOffset, and on 4.4+ the slot they go in. Every copied curve is compared with its source."""
    tail = "NOTHING was changed."
    reject_unknown(params, ANIM_ACTION_MERGE_PARAMS, "anim_action_merge")
    aname = take(params, "action", required=True, kind=str)
    act = bpy.data.actions.get(aname)
    if act is None:
        raise MifOpError("no action '%s' - bl_list_actions lists them. %s" % (aname, tail))
    _editable_action(act, tail)
    names = params.get("fromActions")
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names):
        raise MifOpError("fromActions is a non-empty list of action names. %s" % tail)
    sources = []
    for n in dict.fromkeys(names):
        src = bpy.data.actions.get(n)
        if src is None:
            raise MifOpError("fromActions: no action '%s'. %s" % (n, tail))
        if src == act:
            raise MifOpError("fromActions holds '%s', the action merged into. %s" % (n, tail))
        sources.append(src)
    conflict = str(take(params, "conflict", default="REFUSE", kind=str)).upper()
    if conflict not in ("REFUSE", "SKIP", "REPLACE"):
        raise MifOpError("conflict must be REFUSE, SKIP or REPLACE, got %r. %s" % (conflict, tail))
    offset = take_float(params, "frameOffset", default=0.0)
    bag, slot = _target_bag(act, take(params, "slot", default=None, kind=str), tail)
    plans = []
    for src in sources:
        curves = _bags(src)
        if not curves:
            raise MifOpError("action '%s' has no curves to merge. %s" % (src.name, tail))
        kinds = {s.as_pointer() for _o, _f, s in curves if s is not None}
        if len(kinds) > 1:
            raise MifOpError("action '%s' holds curves for %d slots - merge one slot at a time (bl_edit_action_slots "
                             "SEPARATE splits it). %s" % (src.name, len(kinds), tail))
        plans.append((src, [fc for _o, fc, _s in curves]))
    have = {(fc.data_path, fc.array_index) for fc in bag.fcurves}
    seen = set(have)
    clashes = []
    for src, fcs in plans:
        for fc in fcs:
            k = (fc.data_path, fc.array_index)
            if k in seen:
                clashes.append("%s (%s)" % (_label(fc), src.name))
            seen.add(k)
    if clashes and conflict == "REFUSE":
        raise MifOpError("%d channel(s) are keyed in more than one of the actions: %s - pass conflict SKIP (keep what "
                         "is there) or REPLACE (the merged curve wins). %s" % (len(clashes), clashes[:5], tail))
    curves_before = len(bag.fcurves)
    from .ops_motion import _copy_curve   # noqa: PLC0415 - 5.x copies natively, 4.4 and before by RNA
    merged, worst, worst_on = [], 0.0, None
    for src, fcs in plans:
        copied, skipped, replaced = 0, [], []
        for fc in fcs:
            k = (fc.data_path, fc.array_index)
            old = next((c for c in bag.fcurves if (c.data_path, c.array_index) == k), None)
            if old is not None:
                if conflict == "SKIP":
                    skipped.append(_label(fc))
                    continue
                bag.fcurves.remove(old)
                replaced.append(_label(fc))
            dst = _copy_curve(fc, bag)
            _group_like(bag, fc, dst)
            if offset:
                _shift_keys(dst, offset)
                dst.update()
            frames = sorted({kp.co[0] for kp in fc.keyframe_points})
            probe = frames + [(a + b) / 2.0 for a, b in zip(frames, frames[1:])]
            d = max((abs(dst.evaluate(f + offset) - fc.evaluate(f)) for f in probe), default=0.0)
            if d > worst:
                worst, worst_on = d, _label(fc)
            copied += 1
        merged.append({"from": src.name, "copied": copied, "skipped": skipped[:50] or None,
                       "replaced": replaced[:50] or None})
    return {"action": act.name, "slot": slot.identifier if slot is not None else None, "conflict": conflict,
            "frameOffset": offset, "curvesBefore": curves_before, "curvesAfter": len(bag.fcurves), "merged": merged,
            # EACH COPY AGAINST ITS SOURCE at its keys and between them, the offset taken off
            "maxDifference": _r(worst), "maxDifferenceOn": worst_on,
            "frameRange": [_r(act.frame_range[0], 4), _r(act.frame_range[1], 4)]}


# ------------------------------------------------------------------------------------------------ clips by markers

ANIM_CLIPS_BY_MARKERS_PARAMS = ("action", "object", "name", "markers", "markerSource", "namePattern", "lastEnd",
                                "endGap", "shiftTo")


def op_anim_clips_by_markers(params):
    """Cut one long take into one action per marker: each clip runs from its marker to the next marker (less
    endGap frames; the last to lastEnd or the take's last key), copied from the take, trimmed with a key split at
    each end so the motion inside is kept, optionally shifted to start at shiftTo, given that manual range and a
    fake user. markerSource SCENE (timeline markers, default) or ACTION (the action's pose markers)."""
    tail = "NOTHING was changed."
    reject_unknown(params, ANIM_CLIPS_BY_MARKERS_PARAMS, "anim_clips_by_markers")
    act = _action_pick(params, tail)
    source = str(take(params, "markerSource", default="SCENE", kind=str)).upper()
    if source not in ("SCENE", "ACTION"):
        raise MifOpError("markerSource must be SCENE (timeline markers) or ACTION (the action's pose markers), got "
                         "%r. %s" % (source, tail))
    pool = bpy.context.scene.timeline_markers if source == "SCENE" else act.pose_markers
    marks = sorted(((float(m.frame), m.name) for m in pool), key=lambda t: t[0])
    if not marks:
        raise MifOpError("there are no %s markers to cut at - bl_set_marker makes one. %s"
                         % ("timeline" if source == "SCENE" else "pose", tail))
    pick = params.get("markers")
    if pick is not None:
        if not isinstance(pick, list) or not pick or any(not isinstance(n, str) for n in pick):
            raise MifOpError("markers is a non-empty list of marker names. %s" % tail)
        missing = [n for n in pick if n not in {m[1] for m in marks}]
        if missing:
            raise MifOpError("no %s marker named %s (there are %s). %s"
                             % (source.lower(), missing, [m[1] for m in marks][:20], tail))
    curves = _bags(act)
    rng = _key_range(curves)
    if rng is None:
        raise MifOpError("action '%s' has no keys to cut. %s" % (act.name, tail))
    last_end = take_float(params, "lastEnd", default=rng[1])
    gap = take_float(params, "endGap", default=0.0)
    if gap < 0:
        raise MifOpError("endGap must be 0 or more frames, got %g. %s" % (gap, tail))
    shift_to = take_float(params, "shiftTo", default=None)
    pattern = take(params, "namePattern", default="{marker}", kind=str)
    if "{marker}" not in pattern:
        raise MifOpError("namePattern must hold {marker} (and may hold {action}), or every clip would share a name. %s"
                         % tail)
    clips = []
    for i, (f, mname) in enumerate(marks):
        if pick is not None and mname not in pick:
            continue
        if i + 1 < len(marks):
            end = marks[i + 1][0] - gap
        else:
            end = last_end
        if not end > f:
            raise MifOpError("the clip at marker '%s' (frame %g) would end at %g - no frames to hold. %s"
                             % (mname, f, end, tail))
        clips.append((mname, f, end, pattern.replace("{marker}", mname).replace("{action}", act.name)))
    names = [c[3] for c in clips]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise MifOpError("two markers share the clip name(s) %s - rename a marker or change namePattern. %s"
                         % (dup, tail))
    taken = [n for n in names if bpy.data.actions.get(n) is not None]
    if taken:
        raise MifOpError("action(s) %s already exist - rename or remove them, or change namePattern. %s"
                         % (taken, tail))
    if any(len(n) > 63 for n in names):
        raise MifOpError("a clip name is over Blender's 63 characters. %s" % tail)

    from .ops_drivers import op_anim_action_trim   # noqa: PLC0415 - the exact Bezier split at both ends
    made, rows = [], []
    try:
        for mname, lo, hi, cname in clips:
            new = act.copy()
            new.name = cname
            made.append(new)
            new.use_fake_user = True
            inside = all(lo - _EPS <= kp.co[0] <= hi + _EPS for _o, fc, _s in _bags(new) for kp in fc.keyframe_points)
            if inside and shift_to is None:
                new.use_frame_range = True
                new.frame_start, new.frame_end = lo, hi
                dev, shifted = 0.0, 0.0
            else:
                t = op_anim_action_trim({"action": new.name, "frameStart": lo, "frameEnd": hi, "shiftTo": shift_to,
                                         "setRange": True})
                dev, shifted = t["maxDeviation"], t["shiftedBy"]
            live = _bags(new)
            rows.append({"clip": new.name, "marker": mname, "takeRange": [lo, hi],
                         "frameRange": [_r(new.frame_range[0], 4), _r(new.frame_range[1], 4)], "shiftedBy": shifted,
                         "curves": len(live), "keys": sum(len(fc.keyframe_points) for _o, fc, _s in live),
                         "maxDeviation": dev, "fakeUser": bool(new.use_fake_user)})
    except Exception:
        for a in made:
            bpy.data.actions.remove(a)
        raise
    return {"action": act.name, "markerSource": source, "clipsMade": len(rows), "clips": rows,
            "maxDeviation": max(r["maxDeviation"] for r in rows)}


# ------------------------------------------------------------------------------------------------ frame sampling

def _frames_param(params, tail, lo_key="frameStart", hi_key="frameEnd"):
    sc = bpy.context.scene
    lo = take_int(params, lo_key, default=sc.frame_start)
    hi = take_int(params, hi_key, default=sc.frame_end)
    if hi < lo:
        raise MifOpError("%s (%d) is before %s (%d). %s" % (hi_key, hi, lo_key, lo, tail))
    if hi - lo + 1 > _FRAME_CAP:
        raise MifOpError("%d frames is over the %d one call steps through. %s" % (hi - lo + 1, _FRAME_CAP, tail))
    return lo, hi


def _armature_obj(name, tail):
    obj = get_object(name)
    if obj.type != "ARMATURE" or obj.pose is None:
        raise MifOpError("'%s' is a %s, not an armature with a pose. %s" % (obj.name, obj.type, tail))
    return obj


# ------------------------------------------------------------------------------------------------ foot slide

ANIM_FOOT_SLIDE_REPORT_PARAMS = ("object", "name", "feet", "point", "frameStart", "frameEnd", "contactHeight",
                                 "groundHeight", "tolerance", "allowSimulation", "listLimit")


def op_anim_foot_slide_report(params):
    """Find where a planted foot slides: each foot bone's world position read every frame through the depsgraph,
    contact where it is within contactHeight of the ground (its own lowest point over the range, or groundHeight),
    and each contact span's horizontal travel - a span that travels more than tolerance is sliding. The frame is put
    back. Read-only."""
    tail = "NOTHING was measured."
    reject_unknown(params, ANIM_FOOT_SLIDE_REPORT_PARAMS, "anim_foot_slide_report")
    obj = _armature_obj(take(params, "object", "name", required=True, kind=str), tail)
    feet = params.get("feet")
    bones = obj.pose.bones
    if feet is None:
        import re   # noqa: PLC0415
        feet = [b.name for b in bones if re.search(r"foot|ankle|toe|ball", b.name, re.I)][:6]
        if not feet:
            raise MifOpError("'%s' has no bone named foot, ankle, toe or ball - pass feet. %s" % (obj.name, tail))
    elif not isinstance(feet, list) or not feet or any(not isinstance(f, str) or bones.get(f) is None for f in feet):
        raise MifOpError("feet is a non-empty list of bones of '%s' (got %r). %s" % (obj.name, feet, tail))
    point = str(take(params, "point", default="HEAD", kind=str)).upper()
    if point not in ("HEAD", "TAIL"):
        raise MifOpError("point must be HEAD (the bone's root - an ankle) or TAIL (its tip - a toe), got %r. %s"
                         % (point, tail))
    lo, hi = _frames_param(params, tail)
    contact = take_float(params, "contactHeight", default=0.02)
    if contact < 0:
        raise MifOpError("contactHeight must be 0 or more units, got %g. %s" % (contact, tail))
    ground = take_float(params, "groundHeight", default=None)
    tol = take_float(params, "tolerance", default=0.01)
    if not tol > 0:
        raise MifOpError("tolerance must be above 0 units, got %g. %s" % (tol, tail))
    limit = _limit(params, tail)
    sc = bpy.context.scene
    frames = list(range(lo, hi + 1))
    sim = simulation_guard(params, frames + [sc.frame_current], "anim_foot_slide_report",
                           "NOTHING was measured, and the frame did not move.")
    was = sc.frame_current
    track = {f: [] for f in feet}
    try:
        for fr in frames:
            sc.frame_set(fr)
            ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mw = ev.matrix_world
            for f in feet:
                pb = ev.pose.bones[f]
                track[f].append(mw @ (pb.head if point == "HEAD" else pb.tail))
    finally:
        sc.frame_set(was)
    rows, sliding = [], []
    for f in feet:
        pts = track[f]
        g = ground if ground is not None else min(p.z for p in pts)
        on = [p.z - g <= contact + 1e-9 for p in pts]
        spans, i = [], 0
        while i < len(pts):
            if not on[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(pts) and on[j + 1]:
                j += 1
            steps = [math.hypot(pts[k + 1].x - pts[k].x, pts[k + 1].y - pts[k].y) for k in range(i, j)]
            slide = sum(steps)
            span = {"frameStart": frames[i], "frameEnd": frames[j], "frames": j - i + 1, "slide": _r(slide),
                    "drift": _r(math.hypot(pts[j].x - pts[i].x, pts[j].y - pts[i].y)),
                    "maxStepPerFrame": _r(max(steps) if steps else 0.0)}
            spans.append(span)
            if slide > tol:
                sliding.append(dict(span, foot=f))
            i = j + 1
        rows.append({"foot": f, "ground": _r(g), "contactFrames": sum(on), "contactSpans": len(spans),
                     "spans": spans[:max(limit, 1)], "worstSlide": max((s["slide"] for s in spans), default=0.0)})
    if not any(r["contactFrames"] for r in rows):
        raise MifOpError("no foot comes within %g of the ground over frames %d-%d - set groundHeight or contactHeight. "
                         "%s" % (contact, lo, hi, tail))
    issues = []
    if sliding:
        sliding.sort(key=lambda s: -s["slide"])
        issues.append({"issue": "footSliding", "count": len(sliding), "first": sliding[:limit],
                       "fix": "bl_set_bone_pose ik target 'rest' per frame plants it, or key the root's travel "
                              "(bl_extract_root_motion)"})
    out = {"object": obj.name, "frames": [lo, hi], "point": point, "contactHeight": contact, "tolerance": tol,
           "feet": rows, "clean": not issues, "issues": issues, "frameRestored": sc.frame_current == was}
    out.update(sim)
    return out


# ------------------------------------------------------------------------------------------------------ pose diff

ANIM_POSE_DIFF_PARAMS = ("object", "name", "frame", "action", "other", "otherFrame", "otherAction", "space",
                         "tolerance", "angleTolerance", "allowSimulation", "listLimit", "rest")


def _pose_read(obj, frame, act, space):
    """{bone: (matrix)} of obj's pose at frame, act played for the read (and put back)."""
    from .ops_motion import _assign_action   # noqa: PLC0415 - binds the slot on 4.4+
    sc = bpy.context.scene
    ad = obj.animation_data
    prev = ad.action if ad is not None else None
    prev_slot = getattr(ad, "action_slot", None) if ad is not None else None
    try:
        if act is not None:
            _assign_action(obj, act)
        sc.frame_set(int(frame))
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        out = {}
        for pb in ev.pose.bones:
            m = pb.matrix_basis if space == "LOCAL" else pb.matrix
            out[pb.name] = (ev.matrix_world @ m) if space == "WORLD" else m.copy()
        return out
    finally:
        if act is not None:
            ad = obj.animation_data
            ad.action = prev
            if prev is not None and prev_slot is not None and hasattr(ad, "action_slot"):
                ad.action_slot = prev_slot


def _rest_diff(a, b, names, tol, limit):
    """rest true (2026-12-02): the two skeletons themselves, bone by bone over the names both have - the parent
    (parentChanged), the rest length (lengthDiff past tolerance) and the deform flag (deformChanged). The pose rows
    compare where each bone IS; these compare what it is, which a pose cannot show: a bone re-parented or
    stretched at rest can still sit in the same place."""
    ba, bb = a.data.bones, b.data.bones
    parent, length, deform = [], [], []
    for n in names:
        x, y = ba[n], bb[n]
        px, py = (x.parent.name if x.parent else None), (y.parent.name if y.parent else None)
        if px != py:
            parent.append({"bone": n, "a": px, "b": py})
        d = x.length - y.length
        if abs(d) > tol:
            length.append({"bone": n, "a": _r(x.length), "b": _r(y.length), "diff": _r(d)})
        if bool(x.use_deform) != bool(y.use_deform):
            deform.append({"bone": n, "a": bool(x.use_deform), "b": bool(y.use_deform)})
    length.sort(key=lambda r: -abs(r["diff"]))
    return {"bonesCompared": len(names), "parentChanged": parent[:limit], "parentChangedCount": len(parent),
            "lengthDiff": length[:limit], "lengthDiffCount": len(length), "deformChanged": deform[:limit],
            "deformChangedCount": len(deform), "same": not (parent or length or deform)}


def op_anim_pose_diff(params):
    """Compare two poses bone by bone - one armature at two frames, two actions, or two armatures - in LOCAL (the
    channels), ARMATURE (default) or WORLD space: each bone's location, rotation (degrees) and scale difference, the
    bones that differ past tolerance and the bones only one side has. The frame and the actions are put back.
    rest true (two armatures) adds the skeletons' own comparison - parentChanged, lengthDiff, deformChanged
    (_rest_diff). Read-only."""
    tail = "NOTHING was measured."
    reject_unknown(params, ANIM_POSE_DIFF_PARAMS, "anim_pose_diff")
    a = _armature_obj(take(params, "object", "name", required=True, kind=str), tail)
    oname = take(params, "other", default=None, kind=str)
    b = _armature_obj(oname, tail) if oname is not None else a
    sc = bpy.context.scene
    fa = take_int(params, "frame", default=sc.frame_current)
    fb = take_int(params, "otherFrame", default=fa)
    acts = []
    for key in ("action", "otherAction"):
        n = take(params, key, default=None, kind=str)
        if n is not None and bpy.data.actions.get(n) is None:
            raise MifOpError("%s: no action '%s'. %s" % (key, n, tail))
        acts.append(bpy.data.actions.get(n) if n is not None else None)
    space = str(take(params, "space", default="ARMATURE", kind=str)).upper()
    if space not in ("LOCAL", "ARMATURE", "WORLD"):
        raise MifOpError("space must be LOCAL (the pose channels), ARMATURE or WORLD, got %r. %s" % (space, tail))
    tol = take_float(params, "tolerance", default=1e-4)
    atol = take_float(params, "angleTolerance", default=0.01)
    if tol < 0 or atol < 0:
        raise MifOpError("tolerance and angleTolerance must be 0 or more. %s" % tail)
    limit = _limit(params, tail)
    rest = take_bool(params, "rest", default=False)
    if rest and a.data == b.data:
        raise MifOpError("rest compares two skeletons, and '%s' and '%s' share armature '%s' - pass other, an armature "
                         "with its own data. %s" % (a.name, b.name, a.data.name, tail))
    if a == b and fa == fb and acts[0] == acts[1]:
        raise MifOpError("both sides are '%s' at frame %d with the same action - pass otherFrame, other or "
                         "otherAction. %s" % (a.name, fa, tail))
    for obj, act in ((a, acts[0]), (b, acts[1])):
        if act is not None:
            require_editable(obj, "play an action on")
    sim = simulation_guard(params, [fa, fb, sc.frame_current], "anim_pose_diff",
                           "NOTHING was measured, and the frame did not move.")
    was = sc.frame_current
    try:
        pa = _pose_read(a, fa, acts[0], space)
        pb = _pose_read(b, fb, acts[1], space)
    finally:
        sc.frame_set(was)
    common = [n for n in pa if n in pb]
    if not common:
        raise MifOpError("'%s' and '%s' share no bone name. %s" % (a.name, b.name, tail))
    rows = []
    for n in common:
        ma, mb = pa[n], pb[n]
        la, ra, sa = ma.decompose()
        lb, rb, sb = mb.decompose()
        ang = math.degrees(ra.rotation_difference(rb).angle)
        ang = min(ang, 360.0 - ang)
        rows.append({"bone": n, "location": _r((la - lb).length), "rotationDeg": _r(ang, 4),
                     "scale": _r(max(abs(sa[i] - sb[i]) for i in range(3)))})
    differ = [r for r in rows if r["location"] > tol or r["rotationDeg"] > atol or r["scale"] > tol]
    differ.sort(key=lambda r: (-r["rotationDeg"], -r["location"]))
    big_l = max(rows, key=lambda r: r["location"])
    big_r = max(rows, key=lambda r: r["rotationDeg"])
    out = {"a": {"object": a.name, "frame": fa, "action": acts[0].name if acts[0] else None},
           "b": {"object": b.name, "frame": fb, "action": acts[1].name if acts[1] else None},
           "space": space, "bonesCompared": len(rows), "bonesDiffering": len(differ),
           "maxLocation": big_l["location"], "maxLocationBone": big_l["bone"],
           "maxRotationDeg": big_r["rotationDeg"], "maxRotationBone": big_r["bone"],
           "maxScale": max(r["scale"] for r in rows), "same": not differ, "bones": differ[:max(limit, 1)],
           "onlyInA": sorted(set(pa) - set(pb))[:limit] or None, "onlyInB": sorted(set(pb) - set(pa))[:limit] or None,
           "frameRestored": sc.frame_current == was}
    if rest:
        out["rest"] = _rest_diff(a, b, common, tol, limit)
    out.update(sim)
    return out


# -------------------------------------------------------------------------------------------------- driver helpers

def _driver_sources(obj, params, tail, verb):
    """[(label, owner id, fcurve)] picked by dataPath (+ index) or all true, over the object, its data and its Key."""
    from .ops_anim import _anim_holders, _driver_owner   # noqa: PLC0415 - add_driver's own path rule
    path = take(params, "dataPath", "path", default=None, kind=str)
    index = take_int(params, "index", default=None)
    every = take_bool(params, "all", default=False)
    if bool(path) == every:
        raise MifOpError("pass dataPath (one driven property) or all true (every driver on '%s', its data and its "
                         "shape keys). %s" % (obj.name, tail))
    holders = _anim_holders(obj)
    if every:
        if index is not None:
            raise MifOpError("index goes with dataPath, not all. %s" % tail)
        out = [(lab, h, fc) for lab, h in holders for fc in (h.animation_data.drivers if h.animation_data else ())]
        if not out:
            raise MifOpError("'%s', its data and its shape keys carry no driver to %s. %s" % (obj.name, verb, tail))
        return out
    owner, dpath, _where = _driver_owner(obj, path, tail)
    lab = next((lab for lab, h in holders if h == owner), "object")
    ad = owner.animation_data
    out = [(lab, owner, fc) for fc in (ad.drivers if ad else ())
           if fc.data_path == dpath and (index is None or fc.array_index == index)]
    if not out:
        raise MifOpError("no driver on '%s' for '%s'%s - bl_driver_diagnose lists them. %s"
                         % (obj.name, path, "" if index is None else "[%d]" % index, tail))
    return out


def _copy_curve_body(src, dst):
    """src's response curve onto dst: keys with handles, modifiers with their settings, extrapolation."""
    for m in list(dst.modifiers):
        dst.modifiers.remove(m)
    while len(dst.keyframe_points):
        dst.keyframe_points.remove(dst.keyframe_points[0])
    kps = list(src.keyframe_points)
    if kps:
        dst.keyframe_points.add(len(kps))
        for a, b in zip(kps, dst.keyframe_points):
            for prop in ("interpolation", "easing", "handle_left_type", "handle_right_type", "type", "back",
                         "amplitude", "period", "co", "handle_left", "handle_right"):
                if hasattr(a, prop):
                    setattr(b, prop, getattr(a, prop))
    for m in src.modifiers:
        n = dst.modifiers.new(m.type)
        for p in m.bl_rna.properties:
            if not p.is_readonly and p.type not in ("POINTER", "COLLECTION") and p.identifier != "rna_type":
                try:
                    setattr(n, p.identifier, getattr(m, p.identifier))
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    pass
        if m.type == "GENERATOR" and hasattr(m, "coefficients"):
            n.poly_order = m.poly_order
            for i, c in enumerate(m.coefficients):
                if i < len(n.coefficients):
                    n.coefficients[i] = c
    dst.extrapolation = src.extrapolation
    dst.update()


def _swap_bone(path, bmap):
    b = _bone_path(path or "")
    if b is not None and b in bmap:
        return path.replace('pose.bones["%s"]' % b, 'pose.bones["%s"]' % bmap[b], 1)
    return path


# ----------------------------------------------------------------------------------------------------- driver copy

DRIVER_COPY_PARAMS = ("object", "name", "dataPath", "path", "index", "all", "toObject", "toDataPath", "toIndex",
                      "remap", "boneMap", "replace")


def op_driver_copy(params):
    """Copy drivers - one (dataPath, index) or all on an object, its data and its shape keys - onto another object
    or another property: expression, type, variables and the response curve with its modifiers. A variable reading
    the source object reads the destination (remap {old: new} names other moves), boneMap {old: new} renames bones
    in the driven path and the variables. Checked before the first write; each copy re-evaluated and read back."""
    tail = "NOTHING was changed."
    reject_unknown(params, DRIVER_COPY_PARAMS, "driver_copy")
    src_obj = get_object(take(params, "object", "name", required=True, kind=str))
    dst_name = take(params, "toObject", default=None, kind=str)
    dst_obj = get_object(dst_name) if dst_name is not None else src_obj
    require_editable(dst_obj, "drive")
    sources = _driver_sources(src_obj, params, tail, "copy")
    to_path = take(params, "toDataPath", default=None, kind=str)
    to_index = take_int(params, "toIndex", default=None)
    if (to_path is not None or to_index is not None) and len(sources) != 1:
        raise MifOpError("toDataPath / toIndex name one destination, and %d drivers were picked. %s"
                         % (len(sources), tail))
    remap = params.get("remap") or {}
    bmap = params.get("boneMap") or {}
    for key, m in (("remap", remap), ("boneMap", bmap)):
        if not isinstance(m, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not k or not v
                                          for k, v in m.items()):
            raise MifOpError("%s is {old: new}, both non-empty names. %s" % (key, tail))
    for old, new in remap.items():
        if bpy.data.objects.get(new) is None:
            raise MifOpError("remap['%s']: no object '%s' - a variable reading nothing evaluates to zero. %s"
                             % (old, new, tail))
    replace = take_bool(params, "replace", default=False)
    from .ops_anim import _anim_holders, _driver_owner   # noqa: PLC0415
    from .ops_drivers import _python_allowed   # noqa: PLC0415
    dst_holders = dict(_anim_holders(dst_obj))
    plan = []
    for lab, owner, fc in sources:
        if to_path is not None:
            downer, dpath, where = _driver_owner(dst_obj, to_path, tail)
        else:
            downer = dst_holders.get(lab)
            if downer is None:
                raise MifOpError("'%s' has no %s to hold a copy of the driver on %s. %s"
                                 % (dst_obj.name, lab.replace("_", " "), _label(fc), tail))
            dpath, where = _swap_bone(fc.data_path, bmap), lab
            try:
                downer.path_resolve(dpath)
            except (ValueError, AttributeError, TypeError):
                raise MifOpError("'%s' does not resolve on %s '%s' - the copy would drive nothing. %s"
                                 % (dpath, lab, downer.name, tail))
        didx = to_index if to_index is not None else fc.array_index
        if (downer, dpath, didx) == (owner, fc.data_path, fc.array_index):
            raise MifOpError("the copy of %s would land on the driver itself - pass toObject, toDataPath or boneMap. %s"
                             % (_label(fc), tail))
        ad = downer.animation_data
        if ad is not None and any(d.data_path == dpath and d.array_index == didx for d in ad.drivers) and not replace:
            raise MifOpError("'%s' already has a driver on %s[%d] - pass replace true. %s"
                             % (downer.name, dpath, didx, tail))
        drv = fc.driver
        if drv.type == "SCRIPTED" and getattr(drv, "is_simple_expression", True) is False and not _python_allowed():
            from .ops_scene import RUN_PYTHON_HELP   # noqa: PLC0415
            raise MifOpError("the driver on %s runs its expression %r as Python, and Allow run_python is off. %s %s"
                             % (_label(fc), drv.expression, RUN_PYTHON_HELP, tail))
        vars_ = []
        for v in drv.variables:
            tgts = []
            for t in v.targets:
                tid = t.id
                if tid is not None and tid.name in remap and isinstance(tid, bpy.types.Object):
                    tid = bpy.data.objects[remap[tid.name]]
                elif tid is not None and tid == src_obj and dst_obj != src_obj:
                    tid = dst_obj
                bone = bmap.get(t.bone_target, t.bone_target) if t.bone_target else ""
                if bone and v.type != "SINGLE_PROP":
                    bones = getattr(getattr(tid, "data", None), "bones", None)
                    if bones is None or bones.get(bone) is None:
                        raise MifOpError("variable '%s' reads bone '%s', which '%s' does not have. %s"
                                         % (v.name, bone, getattr(tid, "name", None), tail))
                tgts.append({"id_type": t.id_type, "id": tid, "data_path": _swap_bone(t.data_path, bmap),
                             "bone_target": bone, "transform_type": t.transform_type,
                             "transform_space": t.transform_space, "rotation_mode": t.rotation_mode})
            vars_.append((v.name, v.type, tgts))
        plan.append((lab, owner, fc, downer, dpath, didx, where, vars_))
    keys = [(p[3].as_pointer(), p[4], p[5]) for p in plan]
    if len(set(keys)) != len(keys):
        raise MifOpError("two drivers would be copied onto one property. %s" % tail)

    rows = []
    for lab, owner, fc, downer, dpath, didx, where, vars_ in plan:
        ad = downer.animation_data
        if ad is not None and any(d.data_path == dpath and d.array_index == didx for d in ad.drivers):
            downer.driver_remove(dpath, didx)
        try:
            new = downer.driver_add(dpath, didx)
        except TypeError:
            new = downer.driver_add(dpath)
        if isinstance(new, list):
            new = new[0]
        d = new.driver
        for v in list(d.variables):
            d.variables.remove(v)
        d.type = fc.driver.type
        if hasattr(d, "use_self"):
            d.use_self = fc.driver.use_self
        for vname, vtype, tgts in vars_:
            var = d.variables.new()
            var.name, var.type = vname, vtype
            for t, st in zip(var.targets, tgts):
                if vtype == "SINGLE_PROP":
                    try:
                        t.id_type = st["id_type"]
                    except (TypeError, AttributeError):
                        pass
                t.id = st["id"]
                for k in ("data_path", "bone_target", "transform_type", "transform_space", "rotation_mode"):
                    try:
                        setattr(t, k, st[k])
                    except (TypeError, AttributeError, ValueError):
                        pass
        if d.type == "SCRIPTED":
            d.expression = fc.driver.expression
        _copy_curve_body(fc, new)
        rows.append((lab, owner, fc, downer, dpath, didx, where, new))
    for _l, _o, _f, downer, _p, _i, _w, new in rows:
        for v in new.driver.variables:
            for t in v.targets:
                if t.id is not None:
                    t.id.update_tag()
        downer.update_tag()
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    from .ops_drivers import _value_of, _var_row   # noqa: PLC0415
    out_rows = []
    for lab, owner, fc, downer, dpath, didx, where, new in rows:
        new.driver.is_valid = True
        val = _value_of(downer, dpath, didx, dg)
        out_rows.append({"from": "%s %s" % (owner.name, _label(fc)), "to": "%s %s[%d]" % (downer.name, dpath, didx),
                         "drivenOn": where, "driverType": new.driver.type, "expression": new.driver.expression,
                         "variables": [_var_row(v) for v in new.driver.variables],
                         "curveKeys": len(new.keyframe_points), "curveModifiers": [m.type for m in new.modifiers],
                         "isValid": bool(new.driver.is_valid), "valueAfterEvaluated": val,
                         "sourceValue": _value_of(owner, fc.data_path, fc.array_index, dg)})
    return {"object": src_obj.name, "toObject": dst_obj.name, "copied": len(out_rows), "drivers": out_rows,
            "evaluates": all(r["isValid"] and r["valueAfterEvaluated"] is not None for r in out_rows)}


# ----------------------------------------------------------------------------------------------------- driver bake

DRIVER_BAKE_PARAMS = ("object", "name", "dataPath", "path", "index", "all", "frameStart", "frameEnd", "step",
                      "interpolation", "allowSimulation")


def op_driver_bake(params):
    """Bake drivers into keyframes an exporter carries: each chosen driver's driven value read through the depsgraph
    at every step frames of the range, the driver removed, the values keyed on the property's own datablock (a shape
    key's on its Key), and the property re-read at every frame against what the driver gave. The frame is put back."""
    tail = "NOTHING was changed."
    reject_unknown(params, DRIVER_BAKE_PARAMS, "driver_bake")
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "bake the drivers of")
    sources = _driver_sources(obj, params, tail, "bake")
    lo, hi = _frames_param(params, tail)
    step = take_int(params, "step", default=1)
    if step < 1:
        raise MifOpError("step must be 1 or more frames, got %d. %s" % (step, tail))
    from .ops_pose import _interp_ids   # noqa: PLC0415
    interps = _interp_ids()
    interp = str(take(params, "interpolation", default="LINEAR", kind=str)).upper()
    if interp not in interps:
        raise MifOpError("interpolation must be one of %s, got %r. %s" % (", ".join(interps), interp, tail))
    frames = list(range(lo, hi + 1, step))
    if frames[-1] != hi:
        frames.append(hi)
    every = list(range(lo, hi + 1))
    sc = bpy.context.scene
    was = sc.frame_current
    sim = simulation_guard(params, every + [was], "driver_bake")
    from .ops_anim import _ensure_curve, _bone_of_path   # noqa: PLC0415
    from .ops_drivers import _value_of   # noqa: PLC0415
    plan = [(lab, owner, fc.data_path, fc.array_index) for lab, owner, fc in sources]
    samples = {i: {} for i in range(len(plan))}
    try:
        for f in every:
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            for i, (_lab, owner, path, idx) in enumerate(plan):
                v = _value_of(owner, path, idx, dg)
                if isinstance(v, list) or v is None:
                    raise MifOpError("%s %s[%d] did not read as one number at frame %d (%r). %s"
                                     % (owner.name, path, idx, f, v, tail))
                samples[i][f] = float(v)
    finally:
        sc.frame_set(was)
    rows = []
    for i, (lab, owner, path, idx) in enumerate(plan):
        owner.driver_remove(path, idx)
        fc, made = _ensure_curve(owner, path, idx, _bone_of_path(path) or "")
        for kp in sorted(fc.keyframe_points, key=lambda k: -k.co[0]):
            if lo - _EPS <= kp.co[0] <= hi + _EPS:
                fc.keyframe_points.remove(kp, fast=True)
        for f in frames:
            kp = fast_key(fc.keyframe_points, f, samples[i][f])
            kp.interpolation = interp
        fc.update()
        still = owner.animation_data is not None and any(d.data_path == path and d.array_index == idx
                                                         for d in owner.animation_data.drivers)
        rows.append({"owner": owner.name, "drivenOn": lab, "dataPath": path, "index": idx, "keys": len(frames),
                     "curveCreated": bool(made), "driverRemoved": not still,
                     "valueRange": [_r(min(samples[i].values())), _r(max(samples[i].values()))]})
    worst = [0.0] * len(plan)
    try:
        for f in every:
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            for i, (_lab, owner, path, idx) in enumerate(plan):
                v = _value_of(owner, path, idx, dg)
                worst[i] = max(worst[i], abs(float(v) - samples[i][f]) if v is not None else float("inf"))
    finally:
        sc.frame_set(was)
    for r, w in zip(rows, worst):
        r["maxError"] = _r(w)
    out = {"object": obj.name, "frames": [lo, hi], "step": step, "interpolation": interp, "baked": len(rows),
           "drivers": rows, "maxError": max(worst), "frameRestored": sc.frame_current == was}
    out.update(sim)
    return out


# ------------------------------------------------------------------------------------------- shape key split sides

SHAPE_KEY_SPLIT_SIDES_PARAMS = ("object", "name", "key", "axis", "blend", "names", "removeOriginal", "overwrite")


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def op_shape_key_split_sides(params):
    """Split a shape key into one key per side of a mirror plane: each vertex's offset weighted by which side it is
    on, eased across a band blend units wide at the plane (0: a hard split, a vertex on the plane half to each), so
    the two keys together move exactly what the one did. Names default to <key>_L for +X and <key>_R for -X."""
    tail = "NOTHING was changed."
    reject_unknown(params, SHAPE_KEY_SPLIT_SIDES_PARAMS, "shape_key_split_sides")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "add shape keys to")
    if obj.mode == "EDIT":
        raise MifOpError("'%s' is in Edit Mode, where shape key coordinates are not stored - leave it first. %s"
                         % (obj.name, tail))
    kname = take(params, "key", required=True, kind=str)
    keys = obj.data.shape_keys
    kb = keys.key_blocks.get(kname) if keys is not None else None
    if kb is None:
        raise MifOpError("'%s' has no shape key '%s' (it has %s). %s"
                         % (obj.name, kname, [k.name for k in keys.key_blocks] if keys else [], tail))
    if kb == keys.reference_key:
        raise MifOpError("'%s' is the basis - it holds the rest shape, not an offset to split. %s" % (kname, tail))
    axis = str(take(params, "axis", default="X", kind=str)).upper()
    if axis not in ("X", "Y", "Z"):
        raise MifOpError("axis must be X, Y or Z, got %r. %s" % (axis, tail))
    blend = take_float(params, "blend", default=0.0)
    if blend < 0:
        raise MifOpError("blend must be 0 or more units, got %g. %s" % (blend, tail))
    names = params.get("names")
    if names is None:
        if axis != "X":
            raise MifOpError("pass names {positive, negative} - _L and _R are the X sides only. %s" % tail)
        names = {"positive": kname + "_L", "negative": kname + "_R"}
    if not isinstance(names, dict) or set(names) != {"positive", "negative"} \
            or any(not isinstance(v, str) or not v for v in names.values()) or names["positive"] == names["negative"]:
        raise MifOpError("names is {positive, negative}, two different key names. %s" % tail)
    overwrite = take_bool(params, "overwrite", default=False)
    remove = take_bool(params, "removeOriginal", default=False)
    for side in ("positive", "negative"):
        n = names[side]
        if n == kname:
            raise MifOpError("names.%s is the key being split. %s" % (side, tail))
        if keys.key_blocks.get(n) is not None and not overwrite:
            raise MifOpError("'%s' already has a key '%s' - pass overwrite true. %s" % (obj.name, n, tail))
        dependants = [k.name for k in keys.key_blocks if k.relative_key == keys.key_blocks.get(n) and k.name != n]
        if keys.key_blocks.get(n) is not None and dependants:
            raise MifOpError("key '%s' is the relative key of %s - it cannot be replaced. %s" % (n, dependants, tail))
    if remove:
        deps = [k.name for k in keys.key_blocks if k.relative_key == kb and k != kb]
        if deps:
            raise MifOpError("removeOriginal: %s are relative to '%s'. %s" % (deps, kname, tail))
    n = len(obj.data.vertices)
    ai = "XYZ".index(axis)
    rel = kb.relative_key if kb.relative_key is not None else keys.reference_key
    flat = [0.0] * (3 * n)
    kb.data.foreach_get("co", flat)
    rflat = [0.0] * (3 * n)
    rel.data.foreach_get("co", rflat)
    bflat = [0.0] * (3 * n)
    keys.reference_key.data.foreach_get("co", bflat)
    delta = [flat[i] - rflat[i] for i in range(3 * n)]
    wpos = []
    for v in range(n):
        c = bflat[3 * v + ai]
        if blend > 0:
            wpos.append(_smooth((c + blend / 2.0) / blend))
        else:
            wpos.append(1.0 if c > 1e-6 else (0.0 if c < -1e-6 else 0.5))
    settings = {"value": 0.0, "slider_min": kb.slider_min, "slider_max": kb.slider_max,
                "vertex_group": kb.vertex_group, "interpolation": kb.interpolation}
    made = {}
    for side, w in (("positive", wpos), ("negative", [1.0 - x for x in wpos])):
        old = keys.key_blocks.get(names[side])
        if old is not None:
            obj.shape_key_remove(old)
        new = obj.shape_key_add(name=names[side], from_mix=False)
        out = [rflat[i] + delta[i] * w[i // 3] for i in range(3 * n)]
        new.data.foreach_set("co", out)
        new.relative_key = rel
        for k, val in settings.items():
            try:
                setattr(new, k, val)
            except (TypeError, AttributeError, ValueError):
                pass
        made[side] = new
    obj.data.update()
    # READ BACK: each new key's offsets from the same relative key, and the two together against the original
    res = {}
    total = [0.0] * (3 * n)
    for side, new in made.items():
        got = [0.0] * (3 * n)
        new.data.foreach_get("co", got)
        d = [got[i] - rflat[i] for i in range(3 * n)]
        for i in range(3 * n):
            total[i] += d[i]
        mags = [math.sqrt(d[3 * v] ** 2 + d[3 * v + 1] ** 2 + d[3 * v + 2] ** 2) for v in range(n)]
        moved = [v for v in range(n) if mags[v] > 1e-6]
        other = [v for v in moved if (bflat[3 * v + ai] < -blend / 2.0 - 1e-6 if side == "positive"
                                      else bflat[3 * v + ai] > blend / 2.0 + 1e-6)]
        res[side] = {"name": new.name, "verticesMoved": len(moved), "maxOffset": _r(max(mags) if mags else 0.0),
                     "movedOnTheOtherSide": len(other), "relativeTo": new.relative_key.name}
    sum_err = max((abs(total[i] - delta[i]) for i in range(3 * n)), default=0.0)
    band = sum(1 for v in range(n) if 0.0 < wpos[v] < 1.0)
    removed = None
    if remove:
        removed = kb.name
        obj.shape_key_remove(kb)
        obj.data.update()
    return {"object": obj.name, "key": kname, "axis": axis, "blend": blend, "positive": res["positive"],
            "negative": res["negative"], "verticesInBlend": band,
            # THE TWO TOGETHER AGAINST THE ONE: 0 when the split moves exactly what the key moved
            "maxSumError": _r(sum_err), "removedOriginal": removed}


OPS = {
    "anim_loop_cycle": op_anim_loop_cycle,
    "anim_sample": op_anim_sample,
    "anim_rename_channels": op_anim_rename_channels,
    "anim_action_merge": op_anim_action_merge,
    "anim_clips_by_markers": op_anim_clips_by_markers,
    "anim_foot_slide_report": op_anim_foot_slide_report,
    "anim_pose_diff": op_anim_pose_diff,
    "driver_copy": op_driver_copy,
    "driver_bake": op_driver_bake,
    "shape_key_split_sides": op_shape_key_split_sides,
}
