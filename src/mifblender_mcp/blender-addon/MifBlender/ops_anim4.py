"""Key types and snapping, an action played backwards, channel groups and channel removal, NLA tweak mode and
transitions, F-modifiers edited after they exist, a rotation mode converted with its keys, a scene's keys counted per
frame, a motion path written as a curve, and markers made from keys (2026-11-29).

WHAT THIS IS FOR. An animator marks breakdowns and extremes so a pose-to-pose pass reads in the timeline; a mocap or
retimed clip has keys between frames that an engine samples differently; a clip is wanted playing backwards (a door
closing from its opening) without re-keying; a rig's curves are filed by group, and a clip carries channels an export
must not (scale on every bone, a stray custom property); a strip's action is edited in place in the NLA; two clips need
a blend between them; a CYCLES or NOISE modifier needs its influence, range or settings changed after it was added; a
gimbal-locked Euler bone is wanted as a quaternion (or back) with its motion kept; a shot's keys are judged by where
they bunch and where nothing moves; an arc is wanted as geometry; and keys are wanted as timeline markers.

DATA PATH AND UNITS. Action curves are read on every build through ops_drivers._bags (Action.fcurves up to 4.4, the
layers / strips / channelbags of a slotted action from 4.4 - 5.0 removed Action.fcurves); an object's own curves through
ops_anim._fcurves on the object, its data and its shape-key Key (ops_anim._anim_holders), which reads the holder's slot.
A channel group lives on the action before 4.4 and on each channelbag from 4.4, so a group name can be on several bags.
Frames are scene frames; a key's value is in its property's units (radians for a rotation); positions are world space,
Blender units, Z up. Every write is read back from the curve, strip, marker or datablock it went to.
"""
import math

import bpy
from mathutils import Vector

from .ops_common import (MifOpError, fast_key, assign_id_name, finite_floats, get_object, reject_unknown, require_editable,
                         take, take_bool, take_float, take_int)

_TAIL = "NOTHING was changed."
_LIST_DEFAULT = 20      # design choice: rows listed per finding; counts are always the whole number
_LIST_CAP = 1000
_EPS = 1e-4             # design choice: frames closer than this are one frame (ops_anim2's figure)
_FRAME_CAP = 10_000     # design choice: frames one call samples (each is an evaluation)
_MARKER_CAP = 5_000     # design choice: markers one call makes


def _limit(params, tail=_TAIL):
    n = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if n < 0 or n > _LIST_CAP:
        raise MifOpError("listLimit must be 0 to %d, got %d. %s" % (_LIST_CAP, n, tail))
    return n


def _r(v, places=6):
    return round(float(v), places)


def _label(fc):
    return "%s[%d]" % (fc.data_path, fc.array_index)


def _bags(act):
    from .ops_drivers import _bags as bags   # noqa: PLC0415 - one walker for legacy and slotted actions
    return bags(act)


def _half_up(x):
    """Round half up (design choice: a key at 2.5 goes to 3, as a playhead past the half does) - Python's round() is
    banker's rounding and would send 2.5 to 2 and 3.5 to 4."""
    return math.floor(x + 0.5)


def _object_curves(obj, params, verb):
    """ops_anim's dataPaths [..] | bones [..] | all true picker over the object, its data and its shape keys."""
    from .ops_anim import _pick_source_curves   # noqa: PLC0415
    return _pick_source_curves(obj, params, verb)


def _window(params, tail=_TAIL):
    lo = take_float(params, "frameStart", default=None)
    hi = take_float(params, "frameEnd", default=None)
    if lo is not None and hi is not None and hi < lo:
        raise MifOpError("frameEnd (%g) is before frameStart (%g). %s" % (hi, lo, tail))
    return lo, hi


def _inside(f, lo, hi):
    return (lo is None or f >= lo - _EPS) and (hi is None or f <= hi + _EPS)


def _sorted_keys(fc):
    return sorted(fc.keyframe_points, key=lambda k: k.co[0])


def _extreme_frames(fc):
    """Frames of the keys that are a strict local extreme of the curve's key values - above both neighbours or below
    both. The first and last keys have one neighbour and are never one (design choice); a flat top is not either."""
    ks = [(k.co[0], k.co[1]) for k in _sorted_keys(fc)]
    out = []
    for i in range(1, len(ks) - 1):
        a, b, c = ks[i - 1][1], ks[i][1], ks[i + 1][1]
        if (b > a and b > c) or (b < a and b < c):
            out.append(ks[i][0])
    return out


# ---------------------------------------------------------------------------------------------------- key type

SET_KEYFRAME_TYPE_PARAMS = ("object", "name", "dataPaths", "bones", "all", "index", "keyType", "frames",
                            "frameStart", "frameEnd", "markExtremes", "listLimit")


def op_set_keyframe_type(params):
    """Set the key type (KEYFRAME, BREAKDOWN, MOVING_HOLD, EXTREME, JITTER, and GENERATED from 4.2) of chosen keys on an
    object's curves - by frame, by a frame window, or the curves' local extremes (markExtremes) - each read back.

    A key's type is how the timeline and graph editor draw it; it does not change the motion. Keys are picked by
    dataPaths | bones | all (ops_anim's picker, with index), then frames [..] or frameStart / frameEnd, or markExtremes
    true: the keys above both neighbours or below both on their curve (ends and flat tops are not extremes), given
    keyType (default EXTREME). Reply: curves [{curve, target, keysSet, typesBefore}], keysSet, keysNowOfType.
    """
    tail = _TAIL
    reject_unknown(params, SET_KEYFRAME_TYPE_PARAMS, "set_keyframe_type")
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "changed")
    limit = _limit(params, tail)
    mark = take_bool(params, "markExtremes", default=False)
    kind = take(params, "keyType", default=None, kind=str)
    if kind is None and not mark:
        raise MifOpError("pass keyType (KEYFRAME, BREAKDOWN, MOVING_HOLD, EXTREME, JITTER) or markExtremes true. %s"
                         % tail)
    types = sorted(i.identifier for i in bpy.types.Keyframe.bl_rna.properties["type"].enum_items)
    kind = str(kind or "EXTREME").upper()
    if kind not in types:
        raise MifOpError("keyType must be one of this Blender's %s, got %r. %s" % (", ".join(types), kind, tail))
    frames = params.get("frames")
    lo, hi = _window(params, tail)
    if frames is not None:
        if not isinstance(frames, list) or not frames:
            raise MifOpError("frames is a non-empty list of frame numbers. %s" % tail)
        if lo is not None or hi is not None:
            raise MifOpError("frames names the keys; frameStart / frameEnd is a window - pass one of them. %s" % tail)
        frames = finite_floats(frames, "frames")
    curves = _object_curves(obj, params, "changed")
    plan, matched = [], set()
    for label, _holder, fc in curves:
        ext = set(round(f, 4) for f in _extreme_frames(fc)) if mark else None
        keys = []
        for kp in fc.keyframe_points:
            f = kp.co[0]
            if frames is not None:
                hit = [w for w in frames if abs(w - f) <= _EPS]
                if not hit:
                    continue
                matched.update(hit)
            elif not _inside(f, lo, hi):
                continue
            if ext is not None and round(f, 4) not in ext:
                continue
            keys.append(kp)
        if keys:
            plan.append((label, fc, keys))
    if frames is not None:
        missing = [w for w in frames if w not in matched]
        if missing:
            raise MifOpError("no chosen curve has a key at frame(s) %s. %s" % (", ".join("%g" % w for w in missing), tail))
    if not plan:
        raise MifOpError("no key on '%s' matches%s. %s" % (obj.name, " (no curve has a local extreme there)" if mark
                                                           else "", tail))
    rows, total, want = [], 0, []
    for label, fc, keys in plan:
        before = {}
        for kp in keys:
            before[kp.type] = before.get(kp.type, 0) + 1
        frs = [kp.co[0] for kp in keys]
        for kp in keys:
            kp.type = kind
        want.append((fc, frs))
        total += len(keys)
        rows.append({"curve": _label(fc), "target": label, "keysSet": len(keys), "frames": [_r(f, 4) for f in frs][:50],
                     "typesBefore": before})
    # READ BACK off the curves: a key at each planned frame now of the type
    now = sum(1 for fc, frs in want for kp in fc.keyframe_points
              if any(abs(kp.co[0] - f) <= _EPS for f in frs) and kp.type == kind)
    return {"object": obj.name, "keyType": kind, "markExtremes": mark, "curves": rows[:limit], "curveCount": len(rows),
            "keysSet": total, "keysNowOfType": now, "allSet": now == total,
            "note": "a key's type is drawn in the timeline and graph editor; it does not change the motion."}


# ---------------------------------------------------------------------------------------------------- snap

SNAP_KEYFRAMES_PARAMS = ("object", "name", "dataPaths", "bones", "all", "index", "mode", "step", "offset", "valueStep",
                         "frameStart", "frameEnd", "merge", "listLimit")


def op_snap_keyframes(params):
    """Snap an object's keys to whole frames, to multiples of a step (from an offset), or their values to a value step;
    handles move with each key, two keys landing on one frame are refused or merged (merge true keeps the nearer).

    object; dataPaths | bones | all (+ index); frameStart / frameEnd (the keys inside are snapped); mode FRAME (default:
    nearest whole frame) | STEP (step frames, counted from offset, default 0) | VALUE (valueStep). A half goes up (2.5 ->
    3). Reply: curves [{curve, keysMoved, merged, maxShift}], keysMoved, keysMerged, offGridAfter (read back).
    """
    tail = _TAIL
    reject_unknown(params, SNAP_KEYFRAMES_PARAMS, "snap_keyframes")
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "changed")
    limit = _limit(params, tail)
    mode = str(take(params, "mode", default="FRAME", kind=str)).upper()
    if mode not in ("FRAME", "STEP", "VALUE"):
        raise MifOpError("mode is FRAME, STEP or VALUE, got %r. %s" % (mode, tail))
    step = take_float(params, "step", default=None)
    offset = take_float(params, "offset", default=None)
    vstep = take_float(params, "valueStep", default=None)
    merge = take_bool(params, "merge", default=False)
    if mode == "STEP":
        if step is None or not step > 0:
            raise MifOpError("mode STEP needs step, a positive number of frames. %s" % tail)
    elif step is not None or offset is not None:
        raise MifOpError("step and offset belong to mode STEP. %s" % tail)
    if mode == "VALUE":
        if vstep is None or not vstep > 0:
            raise MifOpError("mode VALUE needs valueStep, a positive number in the property's units. %s" % tail)
        if merge:
            raise MifOpError("merge is for keys meeting on a frame; mode VALUE moves no key in time. %s" % tail)
    elif vstep is not None:
        raise MifOpError("valueStep belongs to mode VALUE. %s" % tail)
    if mode == "FRAME":
        step, offset = 1.0, 0.0
    offset = offset or 0.0
    lo, hi = _window(params, tail)
    curves = _object_curves(obj, params, "changed")

    def grid(f):
        return offset + _half_up((f - offset) / step) * step

    plans, clashes = [], []
    for label, _holder, fc in curves:
        ks = _sorted_keys(fc)
        idx = {k.as_pointer(): i for i, k in enumerate(fc.keyframe_points)}
        moves, drop = [], set()
        if mode == "VALUE":
            for k in ks:
                if _inside(k.co[0], lo, hi):
                    nv = _half_up(k.co[1] / vstep) * vstep
                    if abs(nv - k.co[1]) > 1e-9:
                        moves.append((idx[k.as_pointer()], k.co[0], nv - k.co[1]))
        else:
            land = {}
            for k in ks:
                f = k.co[0]
                t = grid(f) if _inside(f, lo, hi) else f
                land.setdefault(round(t, 4), []).append((abs(t - f), f, idx[k.as_pointer()], t))
            for t4, group in sorted(land.items()):
                if len(group) > 1:
                    if not merge:
                        clashes.append("%s at %g (keys %s)" % (_label(fc), t4, ", ".join("%g" % g[1] for g in group)))
                        continue
                    group.sort()                            # the nearest original frame is kept, ties the earlier
                    drop.update(g[2] for g in group[1:])
                keep = group[0]
                if abs(keep[3] - keep[1]) > 1e-9:
                    moves.append((keep[2], keep[1], keep[3] - keep[1]))
        if moves or drop:
            plans.append((label, fc, moves, drop))
    if clashes:
        raise MifOpError("%d key pair(s) would land on one frame: %s - pass merge true to keep the nearer key of each. %s"
                         % (len(clashes), "; ".join(clashes[:5]), tail))
    if not plans:
        raise MifOpError("every chosen key on '%s' is on the grid already. %s" % (obj.name, tail))
    rows, moved_total, merged_total = [], 0, 0
    for label, fc, moves, drop in plans:
        for i in sorted(drop, reverse=True):
            fc.keyframe_points.remove(fc.keyframe_points[i], fast=True)
        shift = {i - sum(1 for d in drop if d < i): delta for i, _f, delta in moves}
        for i, delta in shift.items():
            kp = fc.keyframe_points[i]
            if mode == "VALUE":
                kp.co[1] += delta
                kp.handle_left[1] += delta
                kp.handle_right[1] += delta
            else:
                kp.co[0] += delta
                kp.handle_left[0] += delta
                kp.handle_right[0] += delta
        fc.update()
        moved_total += len(moves)
        merged_total += len(drop)
        rows.append({"curve": _label(fc), "target": label, "keysMoved": len(moves), "merged": len(drop),
                     "maxShift": _r(max((abs(d) for _i, _f, d in moves), default=0.0))})
    # READ BACK: every chosen key of every snapped curve, re-read sorted, on the grid now
    off = 0
    for _label_, fc, _m, _d in plans:
        for kp in fc.keyframe_points:
            if mode == "VALUE":
                if _inside(kp.co[0], lo, hi) and abs(kp.co[1] / vstep - round(kp.co[1] / vstep)) > 1e-6:
                    off += 1
            elif _inside(kp.co[0], lo, hi) and abs(kp.co[0] - grid(kp.co[0])) > 1e-4:
                off += 1
    return {"object": obj.name, "mode": mode, "step": step if mode != "VALUE" else None, "offset": offset if mode !=
            "VALUE" else None, "valueStep": vstep, "curves": rows[:limit], "curveCount": len(rows),
            "keysMoved": moved_total, "keysMerged": merged_total, "offGridAfter": off}


# ---------------------------------------------------------------------------------------------------- reverse

REVERSE_ACTION_PARAMS = ("action", "object", "name", "dataPaths", "listLimit")
_EASE_FLIP = {"EASE_IN": "EASE_OUT", "EASE_OUT": "EASE_IN", "EASE_IN_OUT": "EASE_IN_OUT"}
# Blender's AUTO easing (fcurve evaluation): ease in for the transitional types, ease out for BACK, BOUNCE, ELASTIC
_AUTO_OUT = ("BACK", "BOUNCE", "ELASTIC")


def _seg_props(kp):
    return {a: getattr(kp, a) for a in ("interpolation", "easing", "back", "amplitude", "period") if hasattr(kp, a)}


def _flip_easing(props):
    e = props.get("easing")
    if e is None:
        return props
    out = dict(props)
    if e == "AUTO":
        out["easing"] = "EASE_IN" if props.get("interpolation") in _AUTO_OUT else "EASE_OUT"
    else:
        out["easing"] = _EASE_FLIP.get(e, e)
    return out


def op_reverse_action(params):
    """Play an action backwards: every chosen curve's keys mirrored in time about the middle of their keyed range, each
    handle mirrored onto the other side, each segment's interpolation and easing carried with it (ease in becomes ease
    out) - then the curve played forwards checked against the old one played backwards at every whole frame.

    action (a name) | object (its active action); dataPaths [..] narrows (a path, 'path[i]' or a path's start). Every
    slot's curves are reversed over one shared range, so the channels stay in step. Reply: frameStart, frameEnd,
    curves [{curve, keys, maxError}], maxError, modifiersKept (curves whose modifiers other than CYCLES keep their time).
    """
    tail = _TAIL
    reject_unknown(params, REVERSE_ACTION_PARAMS, "reverse_action")
    from .ops_anim2 import _action_pick, _editable_action, _path_matches, _paths_filter   # noqa: PLC0415
    take(params, "object", "name", default=None, kind=str)
    act = _action_pick(params, tail)
    _editable_action(act, tail)
    limit = _limit(params, tail)
    paths = _paths_filter(params, tail)
    curves = [(o, fc) for o, fc, _s in _bags(act) if _path_matches(fc, paths) and len(fc.keyframe_points)]
    if not curves:
        raise MifOpError("action '%s' has no keyed curve%s. %s" % (act.name, " matching dataPaths" if paths else "", tail))
    frames = [kp.co[0] for _o, fc in curves for kp in fc.keyframe_points]
    lo, hi = min(frames), max(frames)
    if hi - lo < _EPS:
        raise MifOpError("every chosen key of '%s' is on frame %g - there is no time to reverse. %s" % (act.name, lo, tail))
    if hi - lo > _FRAME_CAP:
        raise MifOpError("the keyed range %g-%g is over %d frames. %s" % (lo, hi, _FRAME_CAP, tail))
    pivot = lo + hi
    samples = [float(f) for f in range(int(math.ceil(lo - _EPS)), int(math.floor(hi + _EPS)) + 1)]
    old_vals = [[fc.evaluate(f) for f in samples] for _o, fc in curves]
    kept = []
    for _o, fc in curves:
        if any(m.type != "CYCLES" for m in fc.modifiers):
            kept.append(_label(fc))
        snaps = []
        for kp in _sorted_keys(fc):
            snaps.append({"co": (kp.co[0], kp.co[1]), "hl": (kp.handle_left[0], kp.handle_left[1]),
                          "hr": (kp.handle_right[0], kp.handle_right[1]), "hlt": kp.handle_left_type,
                          "hrt": kp.handle_right_type, "type": kp.type, "seg": _seg_props(kp)})
        n = len(snaps)
        # keyframe_points are stored sorted; each is written in place, new j = old n-1-j, so the written order is sorted
        for j, kp in enumerate(list(fc.keyframe_points)):
            src = snaps[n - 1 - j]
            seg = _flip_easing(snaps[n - 2 - j]["seg"]) if j < n - 1 else src["seg"]
            kp.co = (pivot - src["co"][0], src["co"][1])
            kp.handle_left_type, kp.handle_right_type = "FREE", "FREE"
            kp.handle_left = (pivot - src["hr"][0], src["hr"][1])
            kp.handle_right = (pivot - src["hl"][0], src["hl"][1])
            kp.handle_left_type, kp.handle_right_type = src["hrt"], src["hlt"]
            kp.type = src["type"]
            for a, v in seg.items():
                setattr(kp, a, v)
        fc.update()
    rows, worst = [], 0.0
    for (_o, fc), olds in zip(curves, old_vals):
        err = max((abs(fc.evaluate(pivot - f) - v) for f, v in zip(samples, olds)), default=0.0)
        worst = max(worst, err)
        rows.append({"curve": _label(fc), "keys": len(fc.keyframe_points), "maxError": _r(err)})
    # ALREADY READ BACK (each curve evaluated after the write against the old one played backwards); the settled key
    # carries the same measurement, and maxError stays where callers read it.
    return {"action": act.name, "frameStart": _r(lo, 4), "frameEnd": _r(hi, 4), "curves": rows[:limit],
            "curveCount": len(rows), "framesChecked": len(samples), "maxError": _r(worst),
            "modifiersKept": kept[:limit] or None,
            "readBack": {"curves": len(rows), "framesChecked": len(samples), "maxError": _r(worst),
                         "matches": worst <= 1e-4 * max(1.0, max((abs(v) for olds in old_vals for v in olds),
                                                                 default=1.0))}}


# ---------------------------------------------------------------------------------------------------- groups

GROUP_FCURVES_PARAMS = ("action", "object", "name", "mode", "group", "to", "dataPaths", "listLimit")


def _group_rows(act):
    rows = {}
    for o, fc, _s in _bags(act):
        g = fc.group
        key = g.name if g is not None else None
        rows.setdefault(key, []).append(_label(fc))
    for o in _owners(act):
        for g in o.groups:
            rows.setdefault(g.name, [])
    return rows


def _owners(act):
    """Every collection holding curves and groups: the action before 4.4, each channelbag from 4.4."""
    # keyed by as_pointer(): a Python wrapper's id() differs on every access to the same channelbag
    owners = {o.as_pointer(): o for o, _fc, _s in _bags(act)}
    layers = list(getattr(act, "layers", ()))
    if not layers and hasattr(act, "groups"):
        owners.setdefault(act.as_pointer(), act)
    for layer in layers:
        for strip in getattr(layer, "strips", ()):
            for cb in getattr(strip, "channelbags", ()):
                owners.setdefault(cb.as_pointer(), cb)
    return list(owners.values())


def op_group_fcurves(params):
    """List, make and fill, rename or remove an action's channel groups - curves filed under a group by data path, or
    every pose-bone curve under its bone's name (Blender's own layout) - each curve's group read back.

    action | object (its active action); mode LIST (default) | ASSIGN (group, dataPaths: the group made where missing)
    | BY_BONE (dataPaths narrows) | RENAME (group, to) | REMOVE (group: removed, its curves kept, ungrouped) |
    REMOVE_EMPTY. A group lives on the action before 4.4 and on each slot's channelbag from 4.4. Reply: groups
    [{group, curves}] after, ungrouped, changed; ASSIGN and BY_BONE add created [{group, action, on, slot}], the
    groups the call made (2026-12-02) - a group it only filled is not in it.
    """
    tail = _TAIL
    reject_unknown(params, GROUP_FCURVES_PARAMS, "group_fcurves")
    from .ops_anim import _bone_of_path   # noqa: PLC0415
    from .ops_anim2 import _action_pick, _editable_action, _path_matches, _paths_filter   # noqa: PLC0415
    take(params, "object", "name", default=None, kind=str)
    act = _action_pick(params, tail)
    limit = _limit(params, tail)
    mode = str(take(params, "mode", default="LIST", kind=str)).upper()
    modes = ("LIST", "ASSIGN", "BY_BONE", "RENAME", "REMOVE", "REMOVE_EMPTY")
    if mode not in modes:
        raise MifOpError("mode is one of %s, got %r. %s" % (", ".join(modes), mode, tail))
    group = take(params, "group", default=None, kind=str)
    to = take(params, "to", default=None, kind=str)
    paths = _paths_filter(params, tail)
    needs = {"ASSIGN": ("group", "dataPaths"), "RENAME": ("group", "to"), "REMOVE": ("group",)}
    takes = {"LIST": (), "ASSIGN": ("group", "dataPaths"), "BY_BONE": ("dataPaths",), "RENAME": ("group", "to"),
             "REMOVE": ("group",), "REMOVE_EMPTY": ()}
    given = {"group": group, "to": to, "dataPaths": paths}
    for k in needs.get(mode, ()):
        if not given[k]:
            raise MifOpError("mode %s needs %s. %s" % (mode, k, tail))
    extra = [k for k, v in given.items() if v is not None and k not in takes[mode]]
    if extra:
        raise MifOpError("mode %s takes no %s. %s" % (mode, ", ".join(extra), tail))
    before = _group_rows(act)
    changed, made = [], []
    if mode != "LIST":
        _editable_action(act, tail)
    if mode in ("ASSIGN", "BY_BONE"):
        pick = [(o, fc) for o, fc, _s in _bags(act) if _path_matches(fc, paths)]
        if mode == "BY_BONE":
            pick = [(o, fc, _bone_of_path(fc.data_path)) for o, fc in pick if _bone_of_path(fc.data_path)]
            if not pick:
                raise MifOpError("no curve of '%s' animates a pose bone%s. %s"
                                 % (act.name, " among dataPaths" if paths else "", tail))
        else:
            if not pick:
                raise MifOpError("no curve of '%s' matches dataPaths %s. %s" % (act.name, paths, tail))
            pick = [(o, fc, group) for o, fc in pick]
        for o, fc, gname in pick:
            if fc.group is not None and fc.group.name == gname:
                continue
            g = o.groups.get(gname)
            if g is None:
                # MADE HERE, and said (2026-12-02): the reply listed only the groups after, so a group the call made
                # read the same as one it filled. `created` names each with where it lives - the action before 4.4,
                # a slot's channelbag from 4.4.
                g = o.groups.new(gname)
                slot = getattr(o, "slot", None)
                made.append({"group": g.name, "action": act.name,
                             "on": "action" if o == act else "channelbag",
                             "slot": getattr(slot, "identifier", None) if slot is not None else None})
            fc.group = g
            changed.append({"curve": _label(fc), "group": gname})
    elif mode == "RENAME":
        hits = [g for o in _owners(act) for g in o.groups if g.name == group]
        if not hits:
            raise MifOpError("action '%s' has no group '%s' (it has %s). %s"
                             % (act.name, group, ", ".join(sorted(k for k in before if k)) or "none", tail))
        clash = [o for o in _owners(act) if o.groups.get(to) is not None]
        if clash and to != group:
            raise MifOpError("a group '%s' exists already - ASSIGN its curves instead. %s" % (to, tail))
        for g in hits:
            g.name = to
            changed.append({"group": group, "to": g.name})
    elif mode in ("REMOVE", "REMOVE_EMPTY"):
        plan = []
        for o in _owners(act):
            for g in list(o.groups):
                if (mode == "REMOVE" and g.name == group) or (mode == "REMOVE_EMPTY" and not len(g.channels)):
                    plan.append((o, g))
        if mode == "REMOVE" and not plan:
            raise MifOpError("action '%s' has no group '%s' (it has %s). %s"
                             % (act.name, group, ", ".join(sorted(k for k in before if k)) or "none", tail))
        for o, g in plan:
            changed.append({"group": g.name, "curvesUngrouped": len(g.channels)})
            o.groups.remove(g)
    after = _group_rows(act)
    ours = {c.get("group") for c in changed} | {c.get("to") for c in changed}
    dropped = sorted(k for k in before if k is not None and k not in after and k not in ours)
    if mode == "BY_BONE" or mode == "ASSIGN":
        bad = [c["curve"] for c in changed
               if c["curve"] not in after.get(c["group"], ())]
    else:
        bad = []
    groups = [{"group": k, "curves": len(v), "channels": v[:limit]} for k, v in sorted(after.items(), key=lambda kv:
                                                                                          (kv[0] is None, kv[0] or ""))
              if k is not None]
    return {"action": act.name, "mode": mode, "groups": groups[:limit], "groupCount": len(groups),
            "ungrouped": len(after.get(None, ())), "changed": changed[:limit], "changeCount": len(changed),
            "notInGroupAfter": bad or None, "groupsDroppedByBlender": dropped or None,
            "created": made[:limit] if mode in ("ASSIGN", "BY_BONE") else None}


# ---------------------------------------------------------------------------------------------------- remove curves

REMOVE_FCURVES_PARAMS = ("action", "object", "name", "dataPaths", "bones", "groups", "removeEmptyGroups", "dryRun",
                         "listLimit")


def op_remove_fcurves(params):
    """Delete whole channels from an action - by data path (a path, 'path[i]' or a path's start), by bone, or every
    curve in named groups - and the groups left empty; dryRun lists them first. Each selector must match a curve.

    action | object (its active action); dataPaths, bones, groups (any of them, joined); removeEmptyGroups (default
    true); dryRun. Every slot's curves are searched. Reply: removed [curve], curvesBefore, curvesAfter, groupsRemoved,
    stillThere (read back: 0).
    """
    tail = _TAIL
    reject_unknown(params, REMOVE_FCURVES_PARAMS, "remove_fcurves")
    from .ops_anim import _bone_of_path   # noqa: PLC0415
    from .ops_anim2 import _action_pick, _editable_action, _path_matches, _paths_filter   # noqa: PLC0415
    take(params, "object", "name", default=None, kind=str)
    act = _action_pick(params, tail)
    limit = _limit(params, tail)
    paths = _paths_filter(params, tail)
    bones, groups = params.get("bones"), params.get("groups")
    for key, v in (("bones", bones), ("groups", groups)):
        if v is not None and (not isinstance(v, list) or not v or any(not isinstance(n, str) or not n for n in v)):
            raise MifOpError("%s is a non-empty list of names. %s" % (key, tail))
    if paths is None and bones is None and groups is None:
        raise MifOpError("pass dataPaths, bones or groups - which channels to remove. %s" % tail)
    empty = take_bool(params, "removeEmptyGroups", default=True)
    dry = take_bool(params, "dryRun", default=False)
    every = list(_bags(act))
    unmatched = []
    for p in paths or ():
        if not any(_path_matches(fc, [p]) for _o, fc, _s in every):
            unmatched.append("dataPath '%s'" % p)
    for b in bones or ():
        if not any(_bone_of_path(fc.data_path) == b for _o, fc, _s in every):
            unmatched.append("bone '%s'" % b)
    for g in groups or ():
        if not any(fc.group is not None and fc.group.name == g for _o, fc, _s in every):
            unmatched.append("group '%s'" % g)
    if unmatched:
        raise MifOpError("no curve of '%s' matches %s - list them with list_keyframes or group_fcurves. %s"
                         % (act.name, ", ".join(unmatched[:10]), tail))
    pick = [(o, fc) for o, fc, _s in every
            if (paths is not None and _path_matches(fc, paths))
            or (bones is not None and _bone_of_path(fc.data_path) in bones)
            or (groups is not None and fc.group is not None and fc.group.name in groups)]
    labels = [_label(fc) for _o, fc in pick]
    if dry:
        return {"action": act.name, "dryRun": True, "wouldRemove": labels[:limit], "count": len(labels),
                "curvesBefore": len(every)}
    _editable_action(act, tail)
    ptrs = {fc.as_pointer() for _o, fc in pick}
    touched = {o.as_pointer(): o for o, _fc in pick}
    had = {g.name for o in touched.values() for g in o.groups}
    for o, fc in pick:
        o.fcurves.remove(fc)
    gone = []
    if empty:
        for o in touched.values():
            for g in list(o.groups):
                if not len(g.channels):
                    gone.append(g.name)
                    o.groups.remove(g)
    left = list(_bags(act))
    still = sum(1 for _o, fc, _s in left if fc.as_pointer() in ptrs)
    now = {g.name for o in _owners(act) for g in o.groups}
    dropped = sorted(had - now - set(gone))
    return {"action": act.name, "dryRun": False, "removed": labels[:limit], "count": len(labels),
            "curvesBefore": len(every), "curvesAfter": len(left), "groupsRemoved": gone[:limit] or None,
            "groupsDroppedByBlender": dropped[:limit] or None, "stillThere": still}


# ---------------------------------------------------------------------------------------------------- NLA tweak

NLA_TWEAK_MODE_PARAMS = ("object", "name", "mode", "track", "strip")


def _strip_pick(ad, params, tail, kinds=("CLIP",)):
    tname = take(params, "track", required=True, kind=str)
    track = ad.nla_tracks.get(tname)
    if track is None:
        raise MifOpError("no NLA track '%s' (tracks: %s). %s" % (tname, ", ".join(t.name for t in ad.nla_tracks) or
                                                                 "none", tail))
    sname = take(params, "strip", default=None, kind=str)
    if sname is None:
        if len(track.strips) != 1:
            raise MifOpError("track '%s' holds %d strips - name one with strip. %s" % (track.name, len(track.strips),
                                                                                      tail))
        strip = track.strips[0]
    else:
        strip = track.strips.get(sname)
        if strip is None:
            raise MifOpError("track '%s' has no strip '%s' (strips: %s). %s"
                             % (track.name, sname, ", ".join(s.name for s in track.strips) or "none", tail))
    if strip.type not in kinds:
        raise MifOpError("strip '%s' is a %s strip, not an action clip. %s" % (strip.name, strip.type, tail))
    return track, strip


def _slot_id(holder):
    s = getattr(holder, "action_slot", None)
    return s.identifier if s is not None else None


def op_nla_tweak_mode(params):
    """Enter or leave NLA tweak mode on an object: entering makes one strip's action the one being edited, in context
    (keys set now land in that action, through the strip's timing); leaving puts the previous action back - read back.

    object; mode ENTER (default) | EXIT; track and strip (default the track's only strip) for ENTER. Blender enters on
    the active track's selected strip, so the track is made active and that strip the only one selected; Blender saying
    nothing and not entering is refused. Reply: tweakMode, action, slot (4.4+), strip, track, actionBefore.
    """
    tail = _TAIL
    reject_unknown(params, NLA_TWEAK_MODE_PARAMS, "nla_tweak_mode")
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "changed")
    mode = str(take(params, "mode", default="ENTER", kind=str)).upper()
    if mode not in ("ENTER", "EXIT"):
        raise MifOpError("mode is ENTER or EXIT, got %r. %s" % (mode, tail))
    ad = obj.animation_data
    if ad is None or not len(ad.nla_tracks):
        raise MifOpError("'%s' has no NLA tracks - add_nla_strip makes one. %s" % (obj.name, tail))
    before = ad.action.name if ad.action is not None else None
    if mode == "EXIT":
        for k in ("track", "strip"):
            if params.get(k) is not None:
                raise MifOpError("mode EXIT takes no %s - an object has one tweak at a time. %s" % (k, tail))
        if not ad.use_tweak_mode:
            raise MifOpError("'%s' is not in NLA tweak mode. %s" % (obj.name, tail))
        ad.use_tweak_mode = False
        return {"object": obj.name, "mode": mode, "tweakMode": bool(ad.use_tweak_mode), "actionBefore": before,
                "action": ad.action.name if ad.action is not None else None, "slot": _slot_id(ad)}
    if ad.use_tweak_mode:
        raise MifOpError("'%s' is in NLA tweak mode already (editing '%s') - EXIT first. %s" % (obj.name, before, tail))
    track, strip = _strip_pick(ad, params, tail)
    if strip.action is None:
        raise MifOpError("strip '%s' plays no action. %s" % (strip.name, tail))
    sel = [(s, s.select) for t in ad.nla_tracks for s in t.strips]
    active_before = ad.nla_tracks.active
    ad.nla_tracks.active = track
    for s, _v in sel:
        s.select = False
    strip.select = True
    ad.use_tweak_mode = True
    if not ad.use_tweak_mode:
        for s, v in sel:
            s.select = v
        ad.nla_tracks.active = active_before
        raise MifOpError("Blender did not enter tweak mode on strip '%s' of track '%s'. %s" % (strip.name, track.name,
                                                                                               tail))
    for s, v in sel:
        if s != strip:
            s.select = v
    out = {"object": obj.name, "mode": mode, "tweakMode": True, "track": track.name, "strip": strip.name,
           "action": ad.action.name if ad.action is not None else None, "actionBefore": before,
           "actionIsStrips": ad.action == strip.action, "slot": _slot_id(ad),
           "stripSlot": _slot_id(strip) if hasattr(strip, "action_slot") else None,
           "note": "keys set now go into the strip's action, in the strip's time; EXIT puts actionBefore back."}
    return out


# ---------------------------------------------------------------------------------------------------- NLA transition

NLA_TRANSITION_PARAMS = ("object", "name", "track", "fromStrip", "toStrip")


def _anim_datas():
    out = []
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.curves, bpy.data.armatures, bpy.data.materials,
                 bpy.data.worlds, bpy.data.lights, bpy.data.cameras, bpy.data.shape_keys, bpy.data.node_groups,
                 bpy.data.scenes):
        for idb in coll:
            ad = getattr(idb, "animation_data", None)
            if ad is not None:
                out.append(ad)
    return out


def op_nla_transition(params):
    """Add a transition strip between two neighbouring strips on an NLA track, blending the first into the second over
    the gap between them (Blender's nla.transition_add, run in a borrowed NLA editor) - the new strip read back.

    object, track; fromStrip and toStrip (default the track's two strips), the second right after the first with a gap.
    Only those two strips are selected while it runs, and every strip's selection is put back. Reply: transition
    {name, frameStart, frameEnd}, from, to, strips (the track after).
    """
    tail = _TAIL
    reject_unknown(params, NLA_TRANSITION_PARAMS, "nla_transition")
    from .ops_common import editor_override   # noqa: PLC0415
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "changed")
    ad = obj.animation_data
    if ad is None or not len(ad.nla_tracks):
        raise MifOpError("'%s' has no NLA tracks - add_nla_strip makes one. %s" % (obj.name, tail))
    if ad.use_tweak_mode:
        raise MifOpError("'%s' is in NLA tweak mode - nla_tweak_mode EXIT first. %s" % (obj.name, tail))
    tname = take(params, "track", required=True, kind=str)
    track = ad.nla_tracks.get(tname)
    if track is None:
        raise MifOpError("no NLA track '%s' (tracks: %s). %s" % (tname, ", ".join(t.name for t in ad.nla_tracks), tail))
    strips = sorted(track.strips, key=lambda s: s.frame_start)
    fa, fb = take(params, "fromStrip", default=None, kind=str), take(params, "toStrip", default=None, kind=str)
    if (fa is None) != (fb is None):
        raise MifOpError("pass fromStrip and toStrip together, or neither (the track's two strips). %s" % tail)
    if fa is None:
        clips = [s for s in strips if s.type == "CLIP"]
        if len(strips) != 2 or len(clips) != 2:
            raise MifOpError("track '%s' holds %d strips - name fromStrip and toStrip. %s" % (track.name, len(strips),
                                                                                             tail))
        a, b = strips
    else:
        a, b = track.strips.get(fa), track.strips.get(fb)
        miss = [n for n, s in ((fa, a), (fb, b)) if s is None]
        if miss:
            raise MifOpError("track '%s' has no strip %s (strips: %s). %s"
                             % (track.name, ", ".join("'%s'" % n for n in miss), ", ".join(s.name for s in strips),
                                tail))
    for s in (a, b):
        if s.type != "CLIP":
            raise MifOpError("strip '%s' is a %s strip; a transition joins two action clips. %s" % (s.name, s.type, tail))
    ia, ib = strips.index(a), strips.index(b)
    if ib != ia + 1:
        raise MifOpError("'%s' is not the strip right after '%s' on track '%s' - a transition joins neighbours. %s"
                         % (b.name, a.name, track.name, tail))
    gap = b.frame_start - a.frame_end
    if gap <= _EPS:
        raise MifOpError("'%s' ends at %g and '%s' starts at %g - a transition needs a gap between them. %s"
                         % (a.name, a.frame_end, b.name, b.frame_start, tail))
    datas = _anim_datas()
    sel = [(s, s.select) for d in datas for t in d.nla_tracks for s in t.strips]
    tsel = [(t, t.select) for d in datas for t in d.nla_tracks]
    names_before = {s.as_pointer() for s in track.strips}
    trans_before = sum(1 for s, _v in sel if s.type == "TRANSITION")
    try:
        for s, _v in sel:
            s.select = False
        a.select = b.select = True
        track.select = True
        with editor_override("NLA_EDITOR") as ctx:
            ds = getattr(ctx.get("space"), "dopesheet", None)
            if ds is not None:
                for attr in ("show_only_selected", "show_hidden"):
                    if hasattr(ds, attr):
                        ctx_keep = getattr(ds, attr)
                        setattr(ds, attr, attr == "show_hidden")
                        ctx.setdefault("_restore", []).append((ds, attr, ctx_keep))
            try:
                res = bpy.ops.nla.transition_add()
            except RuntimeError as exc:
                raise MifOpError("Blender's nla.transition_add refused: %s. %s" % (str(exc)[:200], tail))
            finally:
                for holder, attr, v in ctx.get("_restore", ()):
                    setattr(holder, attr, v)
    finally:
        for s, v in sel:
            try:
                s.select = v
            except ReferenceError:
                pass
        for t, v in tsel:
            t.select = v
    made = [s for s in track.strips if s.as_pointer() not in names_before]
    trans_after = sum(1 for d in _anim_datas() for t in d.nla_tracks for s in t.strips if s.type == "TRANSITION")
    if len(made) != 1 or made[0].type != "TRANSITION" or trans_after != trans_before + 1:
        # Blender's own operator wrote before this could check its work: what it made on this track is taken out again
        for s in made:
            track.strips.remove(s)
        raise MifOpError("Blender's transition_add answered %s and made %d strip(s) on '%s' (%d transitions in the file "
                         "before, %d after) - not the one transition asked for; the strips it made on this track were "
                         "removed again. %s" % (sorted(res), len(made), track.name, trans_before, trans_after, tail))
    t = made[0]
    return {"object": obj.name, "track": track.name, "from": a.name, "to": b.name,
            "transition": {"name": t.name, "frameStart": _r(t.frame_start, 4), "frameEnd": _r(t.frame_end, 4)},
            "gap": _r(gap, 4), "spansGap": abs(t.frame_start - a.frame_end) <= _EPS and abs(t.frame_end - b.frame_start)
            <= _EPS,
            "strips": [{"name": s.name, "type": s.type, "frameStart": _r(s.frame_start, 4), "frameEnd": _r(s.frame_end, 4)}
                       for s in sorted(track.strips, key=lambda s: s.frame_start)]}


# ---------------------------------------------------------------------------------------------------- F-modifier edit

EDIT_FCURVE_MODIFIER_PARAMS = ("object", "name", "dataPath", "path", "index", "modifier", "type", "mute", "influence",
                               "frameRange", "restrictRange", "blendIn", "blendOut", "settings")
_FMOD_BASE = ("mute", "influence", "use_influence", "use_restricted_range", "frame_start", "frame_end", "blend_in",
              "blend_out")


def op_edit_fcurve_modifier(params):
    """Change an F-curve modifier that exists - mute it, set its influence, restrict it to a frame range with blend in /
    out, or change its own settings - on every matching curve, each value read back and the curve sampled before and
    after to say what it did. Adding and removing are add_fcurve_modifier's.

    object, dataPath (+ index); modifier (stack index) and / or type (the first of that type; default the curve's only
    modifier); mute; influence 0-1 (turns influence on); frameRange [start, end] (turns the range on) | restrictRange
    false; blendIn / blendOut (frames, inside the range); settings {property: value} checked against this build's RNA
    for the modifier's type. Reply: curves [{curve, stackIndex, type, before, after}], effect, noEffect.
    """
    tail = _TAIL
    reject_unknown(params, EDIT_FCURVE_MODIFIER_PARAMS, "edit_fcurve_modifier")
    from .ops_anim import _curves_for, _enum_ids, _fmod_read, _fmod_sample_frames, _fmod_settings   # noqa: PLC0415
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "changed")
    path = take(params, "dataPath", "path", required=True, kind=str)
    index = take_int(params, "index", default=None)
    at = take_int(params, "modifier", default=None)
    kind = take(params, "type", default=None, kind=str)
    kinds = _enum_ids(bpy.types.FModifier, "type")
    if kind is not None:
        kind = kind.upper()
        if kind not in kinds:
            raise MifOpError("type must be one of this Blender's %s, got %r. %s" % (", ".join(sorted(kinds)), kind, tail))
    if at is not None and at < 0:
        raise MifOpError("modifier is a stack index, 0 or more. %s" % tail)
    mute = params.get("mute")
    if mute is not None:
        mute = take_bool(params, "mute")
    infl = take_float(params, "influence", default=None)
    if infl is not None and not 0.0 <= infl <= 1.0:
        raise MifOpError("influence is 0 to 1, got %g. %s" % (infl, tail))
    rng = params.get("frameRange")
    if rng is not None:
        if not isinstance(rng, list) or len(rng) != 2:
            raise MifOpError("frameRange is [start, end]. %s" % tail)
        rng = finite_floats(rng, "frameRange")
        if not rng[1] > rng[0]:
            raise MifOpError("frameRange end (%g) must be after its start (%g). %s" % (rng[1], rng[0], tail))
    restrict = params.get("restrictRange")
    if restrict is not None:
        restrict = take_bool(params, "restrictRange")
        if restrict:
            raise MifOpError("restrictRange true is frameRange [start, end]; restrictRange false turns the range off. %s"
                             % tail)
        if rng is not None:
            raise MifOpError("frameRange turns the range on and restrictRange false turns it off - pass one. %s" % tail)
    bin_ = take_float(params, "blendIn", default=None)
    bout = take_float(params, "blendOut", default=None)
    for k, v in (("blendIn", bin_), ("blendOut", bout)):
        if v is not None and v < 0:
            raise MifOpError("%s is 0 or more frames, got %g. %s" % (k, v, tail))
    if (bin_ is not None or bout is not None) and restrict is False:
        raise MifOpError("blendIn / blendOut fade the modifier in and out of its range, which restrictRange false turns "
                         "off. %s" % tail)
    curves = _curves_for(obj, path, index)
    if not curves:
        raise MifOpError("no fcurve on '%s' for dataPath '%s'%s. %s" % (obj.name, path, "" if index is None else
                                                                      " index %d" % index, tail))
    plan = []
    for fc in curves:
        mods = list(fc.modifiers)
        if at is not None:
            mod = mods[at] if at < len(mods) else None
            if mod is not None and kind is not None and mod.type != kind:
                raise MifOpError("%s's modifier %d is %s, not %s. %s" % (_label(fc), at, mod.type, kind, tail))
        elif kind is not None:
            mod = next((m for m in mods if m.type == kind), None)
        else:
            if len(mods) > 1:
                raise MifOpError("%s has %d modifiers (%s) - name one with modifier (its stack index) or type. %s"
                                 % (_label(fc), len(mods), ", ".join(m.type for m in mods), tail))
            mod = mods[0] if mods else None
        if mod is None:
            raise MifOpError("%s has no %s modifier - add_fcurve_modifier adds one. %s"
                             % (_label(fc), kind or ("modifier %d" % at if at is not None else "F-curve"), tail))
        plan.append((fc, mod))
    types = {m.type for _fc, m in plan}
    settings = []
    raw = params.get("settings")
    if raw is not None:
        if len(types) != 1:
            raise MifOpError("settings are a type's own; the chosen modifiers are %s - pass type. %s"
                             % (", ".join(sorted(types)), tail))
        if isinstance(raw, dict):
            base = sorted(k for k in raw if k in _FMOD_BASE)
            if base:
                raise MifOpError("settings %s are the named mute / influence / frameRange / blendIn / blendOut. %s"
                                 % (", ".join(base), tail))
        try:
            settings = _fmod_settings(next(iter(types)), raw)
        except MifOpError as exc:
            raise MifOpError(str(exc).replace("NOTHING was added.", tail))
    named = []
    if mute is not None:
        named.append(("mute", mute))
    if infl is not None:
        named += [("use_influence", True), ("influence", infl)]
    if rng is not None:
        named += [("use_restricted_range", True), ("frame_start", rng[0]), ("frame_end", rng[1])]
    if restrict is False:
        named.append(("use_restricted_range", False))
    if bin_ is not None:
        named.append(("blend_in", bin_))
    if bout is not None:
        named.append(("blend_out", bout))
    if not named and not settings:
        raise MifOpError("nothing to change: pass mute, influence, frameRange, restrictRange, blendIn, blendOut or "
                         "settings. %s" % tail)
    for fc, mod in plan:
        lo, hi = (rng if rng is not None else (mod.frame_start, mod.frame_end))
        restricted = rng is not None or (restrict is None and mod.use_restricted_range)
        if (bin_ is not None or bout is not None) and not restricted:
            raise MifOpError("%s's %s has no frame range for blendIn / blendOut - pass frameRange. %s"
                             % (_label(fc), mod.type, tail))
        b1 = bin_ if bin_ is not None else mod.blend_in
        b2 = bout if bout is not None else mod.blend_out
        if restricted and (bin_ is not None or bout is not None) and b1 + b2 > hi - lo + _EPS:
            raise MifOpError("blendIn + blendOut (%g) is longer than the range %g-%g. %s" % (b1 + b2, lo, hi, tail))
    keys = [k for k, _v in named + settings]
    frames = [_fmod_sample_frames(fc) for fc, _m in plan]
    vals_before = [[fc.evaluate(f) for f in fr] for (fc, _m), fr in zip(plan, frames)]
    snaps = [{k: getattr(m, k) for k in keys} for _fc, m in plan]
    rows = []
    try:
        for fc, mod in plan:
            if rng is not None:
                # Blender clamps frame_start to frame_end as each is set: the end goes first when the range moves later
                order = [("frame_end", rng[1]), ("frame_start", rng[0])] if rng[0] > mod.frame_end else None
                if order:
                    for k, v in order:
                        setattr(mod, k, v)
            for k, v in named + settings:
                setattr(mod, k, v)
            fc.update()
    except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
        for (fc, mod), snap in zip(plan, snaps):
            for k, v in snap.items():
                try:
                    setattr(mod, k, v)
                except (TypeError, ValueError, AttributeError, RuntimeError):
                    pass
            fc.update()
        raise MifOpError("Blender refused the change: %s. What this call had written was put back. %s"
                         % (str(exc)[:200], tail))
    for (fc, mod), snap in zip(plan, snaps):
        rows.append({"curve": _label(fc), "stackIndex": list(fc.modifiers).index(mod), "type": mod.type,
                     "before": {k: _fmod_read_value(v) for k, v in snap.items()},
                     "after": {k: _fmod_read(mod, k) for k in keys}})
    vals_after = [[fc.evaluate(f) for f in fr] for (fc, _m), fr in zip(plan, frames)]
    changed = sum(1 for va, vb in zip(vals_after, vals_before) for a, b in zip(va, vb) if abs(a - b) > 1e-6)
    most = max((abs(a - b) for va, vb in zip(vals_after, vals_before) for a, b in zip(va, vb)), default=0.0)
    return {"object": obj.name, "dataPath": path, "curves": rows, "curveCount": len(rows),
            "effect": {"sampledFrames": sum(len(f) for f in frames), "framesChanged": changed, "maxChange": _r(most)},
            "noEffect": changed == 0}


def _fmod_read_value(v):
    if hasattr(v, "__len__") and not isinstance(v, str):
        return [round(float(x), 6) for x in v]
    return round(float(v), 6) if isinstance(v, float) else v


# ---------------------------------------------------------------------------------------------------- rotation mode

CONVERT_ROTATION_MODE_PARAMS = ("object", "name", "bone", "mode", "listLimit")
_ROT_LEAF = {"QUATERNION": ("rotation_quaternion", 4), "AXIS_ANGLE": ("rotation_axis_angle", 4)}


def _rot_leaf(mode):
    return _ROT_LEAF.get(mode, ("rotation_euler", 3))


def _to_quat(mode, v):
    from mathutils import Euler, Quaternion   # noqa: PLC0415 - the offline checks' stand-in has Vector and Matrix only
    if mode == "QUATERNION":
        q = Quaternion(v)
        return q.normalized() if q.magnitude > 1e-12 else Quaternion()
    if mode == "AXIS_ANGLE":
        axis = Vector(v[1:4])
        return Quaternion(axis.normalized(), v[0]) if axis.length > 1e-12 else Quaternion()
    return Euler(v[:3], mode).to_quaternion()


def _from_quat(mode, q, prev):
    if mode == "QUATERNION":
        if prev is not None and q.dot(prev) < 0:
            q = -q
        return list(q), q
    if mode == "AXIS_ANGLE":
        axis, angle = q.to_axis_angle()
        return [angle, axis[0], axis[1], axis[2]], q
    e = q.to_euler(mode, prev) if prev is not None else q.to_euler(mode)
    return list(e), e


def _angle_deg(a, b):
    d = min(1.0, abs(a.normalized().dot(b.normalized())))
    return math.degrees(2.0 * math.acos(d))


def op_convert_rotation_mode(params):
    """Convert an object's or a pose bone's rotation mode WITH its keys: every keyed frame of the old rotation curves
    re-keyed in the new mode (Euler, quaternion or axis-angle), quaternion signs and Euler angles kept continuous, the
    old curves removed - each key frame's rotation then compared with the old one.

    object; bone (a pose bone of an armature); mode QUATERNION | XYZ | XZY | YXZ | YZX | ZXY | ZYX | AXIS_ANGLE. A key
    takes the interpolation of the old key on that frame. Refused when nothing is keyed (set_bone_pose rotationMode
    keeps a static pose), when the old curves carry modifiers, or when the new path is keyed already. Reply:
    modeBefore, modeAfter, curvesRemoved, curvesMade, keyFrames, maxKeyErrorDegrees (0 within rounding),
    maxBetweenErrorDegrees (between keys the new interpolation is not the old one's).
    """
    tail = _TAIL
    reject_unknown(params, CONVERT_ROTATION_MODE_PARAMS, "convert_rotation_mode")
    from .ops_anim import _ensure_curve, _fcurves   # noqa: PLC0415
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "changed")
    limit = _limit(params, tail)
    bone = take(params, "bone", default=None, kind=str)
    holder, prefix = obj, ""
    if bone is not None:
        if obj.type != "ARMATURE" or obj.pose is None:
            raise MifOpError("'%s' is a %s, and bone needs an armature. %s" % (obj.name, obj.type, tail))
        holder = obj.pose.bones.get(bone)
        if holder is None:
            raise MifOpError("armature '%s' has no bone '%s'. %s" % (obj.name, bone, tail))
        prefix = 'pose.bones["%s"].' % bone.replace("\\", "\\\\").replace('"', '\\"')
    modes = sorted(i.identifier for i in type(holder).bl_rna.properties["rotation_mode"].enum_items)
    mode = take(params, "mode", required=True, kind=str).upper()
    if mode not in modes:
        raise MifOpError("mode must be one of %s, got %r. %s" % (", ".join(modes), mode, tail))
    old = holder.rotation_mode
    if mode == old:
        raise MifOpError("%s rotates in %s already. %s" % (bone or obj.name, old, tail))
    oleaf, on = _rot_leaf(old)
    nleaf, nn = _rot_leaf(mode)
    curves = _fcurves(obj)
    olds = {fc.array_index: fc for fc in curves if fc.data_path == prefix + oleaf}
    if not olds:
        raise MifOpError("%s has no keys on %s - nothing keyed to convert (set_bone_pose rotationMode converts a static "
                         "pose). %s" % (bone or obj.name, prefix + oleaf, tail))
    if nleaf != oleaf:
        clash = [_label(fc) for fc in curves if fc.data_path == prefix + nleaf]
        if clash:
            raise MifOpError("%s is keyed already (%s) - remove_fcurves those first, or they mix with the new keys. %s"
                             % (prefix + nleaf, ", ".join(clash[:4]), tail))
    moded = [_label(fc) for fc in olds.values() if len(fc.modifiers)]
    if moded:
        raise MifOpError("%s carry F-modifiers, which a re-key cannot keep - anim_sample bakes them to keys first. %s"
                         % (", ".join(moded), tail))
    static = list(getattr(holder, oleaf))
    frames = sorted({round(kp.co[0], 4) for fc in olds.values() for kp in fc.keyframe_points})
    if frames[-1] - frames[0] > _FRAME_CAP:
        raise MifOpError("the keyed range is over %d frames. %s" % (_FRAME_CAP, tail))

    def old_q(f):
        return _to_quat(old, [olds[i].evaluate(f) if i in olds else static[i] for i in range(on)])

    interp = {}
    for f in frames:
        for i in sorted(olds):
            kp = next((k for k in olds[i].keyframe_points if abs(k.co[0] - f) <= _EPS), None)
            if kp is not None:
                interp[f] = (kp.interpolation, getattr(kp, "easing", None), kp.type)
                break
    between = [float(f) for f in range(int(math.ceil(frames[0])), int(math.floor(frames[-1])) + 1)
               if all(abs(f - k) > _EPS for k in frames)]
    q_keys = [old_q(f) for f in frames]
    q_between = [old_q(f) for f in between]
    values, prev = [], None
    for q in q_keys:
        v, prev = _from_quat(mode, q, prev)
        values.append(v)
    group = bone if bone is not None else None
    removed = [_label(fc) for fc in olds.values()]
    # 5.3's OWN CONVERSION (2026-12-02): Object / PoseBone.convert_rotation_mode(rotation_mode, bake) - Blender's
    # anim.rotation_mode_convert - re-keys the animation itself and removes the old curves (measured on 5.3.0: keys
    # on the same frames, key error 0). Used where the build has it; the re-key below is the route before 5.3. Both
    # are measured the same way after, and the refusals above (nothing keyed, modifiers, new path keyed) hold for both.
    native = hasattr(holder, "convert_rotation_mode")
    if native:
        try:
            holder.convert_rotation_mode(rotation_mode=mode, bake=False)
        except (TypeError, RuntimeError, ValueError) as exc:
            raise MifOpError("Blender's convert_rotation_mode refused: %s. %s" % (exc, tail))
        made = [fc for fc in _fcurves(obj) if fc.data_path == prefix + nleaf]
    else:
        made = []
        for i in range(nn):
            fc, _new = _ensure_curve(obj, prefix + nleaf, i, group)
            for f, v in zip(frames, values):
                ip, ease, ktype = interp.get(f, ("BEZIER", None, "KEYFRAME"))
                kp = fast_key(fc.keyframe_points, f, v[i], ktype)     # the old key's type (ops_common.fast_key)
                kp.interpolation = ip
                if ease is not None and hasattr(kp, "easing"):
                    kp.easing = ease
            fc.update()
            made.append(fc)
        ptrs = {fc.as_pointer() for fc in olds.values()}
        act = obj.animation_data.action
        for o, fc, _s in list(_bags(act)):
            if fc.as_pointer() in ptrs:
                o.fcurves.remove(fc)
    holder.rotation_mode = mode
    news = {fc.array_index: fc for fc in _fcurves(obj) if fc.data_path == prefix + nleaf}

    def new_q(f):
        cur = list(getattr(holder, nleaf))
        return _to_quat(mode, [news[i].evaluate(f) if i in news else cur[i] for i in range(nn)])

    key_err = max((_angle_deg(a, new_q(f)) for f, a in zip(frames, q_keys)), default=0.0)
    mid_err = max((_angle_deg(a, new_q(f)) for f, a in zip(between, q_between)), default=0.0)
    left = [_label(fc) for fc in _fcurves(obj) if fc.data_path == prefix + oleaf] if nleaf != oleaf else []
    return {"object": obj.name, "bone": bone, "modeBefore": old, "modeAfter": holder.rotation_mode,
            "curvesRemoved": removed, "curvesMade": [_label(fc) for fc in made], "oldCurvesLeft": left or None,
            "keyFrames": len(frames), "frames": [_r(f, 4) for f in frames][:limit],
            "maxKeyErrorDegrees": _r(key_err, 6), "maxBetweenErrorDegrees": _r(mid_err, 4),
            "framesBetweenChecked": len(between),
            "route": "convert_rotation_mode (Blender 5.3+)" if native else "re-keyed by the add-on"}


# ---------------------------------------------------------------------------------------------------- scene summary

SCENE_KEYFRAME_SUMMARY_PARAMS = ("objects", "frameStart", "frameEnd", "minGap", "listLimit")
_MIN_GAP = 10           # design choice: a run of frames with no key at all is listed from this many frames up


def op_scene_keyframe_summary(params):
    """Read-only: count the keys of every animated object in the scene (its own, its data's and its shape keys' active
    actions) per frame - the busiest frames, each object's key count and keyed range, and the spans where nothing is
    keyed at all.

    objects [names] narrows (default every object in the scene); frameStart / frameEnd (default the scene range);
    minGap (default 10 frames): the shortest span with no key listed. A key between frames counts at its nearest frame
    and in subframeKeys. NLA strips are not expanded. Reply: objectsAnimated, curves, keys, framesWithKeys,
    busiestFrames [{frame, keys, objects}], perObject, unanimatedSpans [{start, end, frames}].
    """
    tail = "NOTHING was measured."
    reject_unknown(params, SCENE_KEYFRAME_SUMMARY_PARAMS, "scene_keyframe_summary")
    from .ops_anim import _anim_holders, _fcurves   # noqa: PLC0415
    sc = bpy.context.scene
    limit = _limit(params, tail)
    names = params.get("objects")
    if names is not None:
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names):
            raise MifOpError("objects is a non-empty list of object names. %s" % tail)
        objs = [get_object(n) for n in names]
    else:
        objs = list(sc.objects)
    lo = take_float(params, "frameStart", default=float(sc.frame_start))
    hi = take_float(params, "frameEnd", default=float(sc.frame_end))
    if hi < lo:
        raise MifOpError("frameEnd (%g) is before frameStart (%g). %s" % (hi, lo, tail))
    if hi - lo > 10 * _FRAME_CAP:
        raise MifOpError("the range %g-%g is over %d frames. %s" % (lo, hi, 10 * _FRAME_CAP, tail))
    gap = take_int(params, "minGap", default=_MIN_GAP)
    if gap < 1:
        raise MifOpError("minGap is 1 frame or more, got %d. %s" % (gap, tail))
    per_frame, per_obj_at, rows = {}, {}, []
    n_curves = n_keys = n_sub = 0
    for obj in objs:
        keys, curves, first, last, bones = 0, 0, None, None, set()
        for _lab, holder in _anim_holders(obj):
            for fc in _fcurves(holder):
                hit = 0
                for kp in fc.keyframe_points:
                    f = kp.co[0]
                    if f < lo - _EPS or f > hi + _EPS:
                        continue
                    hit += 1
                    w = _half_up(f)
                    if abs(f - w) > _EPS:
                        n_sub += 1
                    per_frame[w] = per_frame.get(w, 0) + 1
                    per_obj_at.setdefault(w, set()).add(obj.name)
                    first = f if first is None else min(first, f)
                    last = f if last is None else max(last, f)
                if hit:
                    curves += 1
                    keys += hit
                    if fc.data_path.startswith('pose.bones["'):
                        bones.add(fc.data_path.split('"]', 1)[0])
        if keys:
            rows.append({"object": obj.name, "keys": keys, "curves": curves, "first": _r(first, 4),
                         "last": _r(last, 4), "bonesAnimated": len(bones)})
            n_curves += curves
            n_keys += keys
    busiest = sorted(per_frame.items(), key=lambda kv: (-kv[1], kv[0]))
    spans, run = [], None
    for f in range(int(math.ceil(lo)), int(math.floor(hi)) + 1):
        if f in per_frame:
            if run is not None and f - run >= gap:
                spans.append({"start": run, "end": f - 1, "frames": f - run})
            run = None
        elif run is None:
            run = f
    if run is not None and int(math.floor(hi)) + 1 - run >= gap:
        spans.append({"start": run, "end": int(math.floor(hi)), "frames": int(math.floor(hi)) + 1 - run})
    rows.sort(key=lambda r: (-r["keys"], r["object"]))
    return {"scene": sc.name, "frameStart": lo, "frameEnd": hi, "objectsChecked": len(objs),
            "objectsAnimated": len(rows), "curves": n_curves, "keys": n_keys, "framesWithKeys": len(per_frame),
            "subframeKeys": n_sub,
            "busiestFrames": [{"frame": f, "keys": k, "objects": sorted(per_obj_at[f])[:limit]} for f, k in
                              busiest[:limit]],
            "perObject": rows[:limit], "unanimatedSpans": spans[:limit], "unanimatedSpanCount": len(spans),
            "minGap": gap}


# ---------------------------------------------------------------------------------------------------- path to curve

MOTION_PATH_TO_CURVE_PARAMS = ("object", "name", "bone", "frameStart", "frameEnd", "step", "curveType", "curveName",
                               "bakeLocation")


def op_motion_path_to_curve(params):
    """Write the world-space path an object (or a pose bone's head or tail) travels over a frame range as a new curve
    object - POLY through every sample or a BEZIER with automatic handles - each point read back from the curve.

    object; bone; bakeLocation HEADS (default) | TAILS for a bone; frameStart / frameEnd (default the scene range);
    step (whole frames, default 1; the last frame is always sampled); curveType POLY (default) | BEZIER; curveName
    (default '<object>_path'). The scene frame is put back. Reply: curve, requestedName, nameWasSuffixed, points,
    length, maxPointError.
    """
    tail = _TAIL
    reject_unknown(params, MOTION_PATH_TO_CURVE_PARAMS, "motion_path_to_curve")
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    sc = bpy.context.scene
    bone = take(params, "bone", default=None, kind=str)
    where = str(take(params, "bakeLocation", default="HEADS", kind=str)).upper()
    if where not in ("HEADS", "TAILS"):
        raise MifOpError("bakeLocation is HEADS or TAILS, got %r. %s" % (where, tail))
    if bone is not None:
        if obj.type != "ARMATURE" or obj.pose is None:
            raise MifOpError("'%s' is a %s, and bone needs an armature. %s" % (obj.name, obj.type, tail))
        if obj.pose.bones.get(bone) is None:
            raise MifOpError("armature '%s' has no bone '%s'. %s" % (obj.name, bone, tail))
    elif params.get("bakeLocation") is not None:
        raise MifOpError("bakeLocation is a bone's head or tail - pass bone. %s" % tail)
    lo = take_int(params, "frameStart", default=sc.frame_start)
    hi = take_int(params, "frameEnd", default=sc.frame_end)
    step = take_int(params, "step", default=1)
    if hi <= lo:
        raise MifOpError("frameEnd (%d) must be after frameStart (%d). %s" % (hi, lo, tail))
    if step < 1:
        raise MifOpError("step is 1 frame or more, got %d. %s" % (step, tail))
    frames = list(range(lo, hi + 1, step))
    if frames[-1] != hi:
        frames.append(hi)
    if len(frames) > _FRAME_CAP:
        raise MifOpError("%d samples is over %d - raise step. %s" % (len(frames), _FRAME_CAP, tail))
    ctype = str(take(params, "curveType", default="POLY", kind=str)).upper()
    if ctype not in ("POLY", "BEZIER"):
        raise MifOpError("curveType is POLY or BEZIER, got %r. %s" % (ctype, tail))
    want = take(params, "curveName", default=None, kind=str) or "%s_path" % (bone or obj.name)
    keep_f, keep_sub = sc.frame_current, sc.frame_subframe
    pts = []
    try:
        for f in frames:
            sc.frame_set(f)
            ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if bone is not None:
                pb = ev.pose.bones[bone]
                p = ev.matrix_world @ (pb.head if where == "HEADS" else pb.tail)
            else:
                p = ev.matrix_world.translation
            pts.append(Vector(p))
    finally:
        sc.frame_set(keep_f, subframe=keep_sub)
    cu = bpy.data.curves.new(want, "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new(ctype)
    if ctype == "POLY":
        sp.points.add(len(pts) - 1)
        for pt, p in zip(sp.points, pts):
            pt.co = (p.x, p.y, p.z, 1.0)
    else:
        sp.bezier_points.add(len(pts) - 1)
        for bp, p in zip(sp.bezier_points, pts):
            bp.co = p
            bp.handle_left_type = bp.handle_right_type = "AUTO"
    cob = bpy.data.objects.new(want, cu)
    got = assign_id_name(cob, want, bpy.data.objects)
    sc.collection.objects.link(cob)
    read = [Vector(pt.co[:3]) for pt in sp.points] if ctype == "POLY" else [Vector(bp.co) for bp in sp.bezier_points]
    err = max(((a - b).length for a, b in zip(read, pts)), default=0.0)
    length = sum((pts[i + 1] - pts[i]).length for i in range(len(pts) - 1))
    return {"curve": got, "requestedName": want, "nameWasSuffixed": got != want, "source": obj.name, "bone": bone,
            "bakeLocation": where if bone is not None else None, "curveType": ctype, "frameStart": lo, "frameEnd": hi,
            "step": step, "points": len(read), "pointsWritten": len(pts), "length": _r(length),
            "first": [_r(c) for c in pts[0]], "last": [_r(c) for c in pts[-1]], "maxPointError": _r(err)}


# ---------------------------------------------------------------------------------------------------- markers

MARKERS_FROM_KEYFRAMES_PARAMS = ("source", "objects", "dataPaths", "frameStart", "frameEnd", "step", "prefix",
                                 "skipExisting", "replace", "listLimit")
_PREFIX = {"KEYS": "K", "EXTREMES": "X", "EVERY": "F", "ACTION_STARTS": ""}


def op_markers_from_keyframes(params):
    """Make timeline markers in bulk: at every frame the chosen objects have a key, at their curves' extremes, at each
    action's or NLA strip's start, or every N frames - named by a prefix and the frame (an action start by its
    action or strip), each read back off the scene.

    source KEYS (default) | EXTREMES | ACTION_STARTS | EVERY (step); objects [names] (default every animated object in
    the scene); dataPaths narrows KEYS and EXTREMES; frameStart / frameEnd (default the scene range); prefix (default
    K, X, F, none); skipExisting (default true: a frame holding a marker gets none); replace (markers named with the
    prefix removed first). A key between frames marks its nearest frame. Reply: made [{name, frame}], skipped, removed.
    """
    tail = _TAIL
    reject_unknown(params, MARKERS_FROM_KEYFRAMES_PARAMS, "markers_from_keyframes")
    from .ops_anim import _anim_holders, _fcurves   # noqa: PLC0415
    from .ops_anim2 import _path_matches, _paths_filter   # noqa: PLC0415
    sc = bpy.context.scene
    limit = _limit(params, tail)
    src = str(take(params, "source", default="KEYS", kind=str)).upper()
    if src not in _PREFIX:
        raise MifOpError("source is KEYS, EXTREMES, ACTION_STARTS or EVERY, got %r. %s" % (src, tail))
    names = params.get("objects")
    paths = _paths_filter(params, tail)
    step = take_int(params, "step", default=None)
    if src == "EVERY":
        if step is None or step < 1:
            raise MifOpError("source EVERY needs step, a whole number of frames, 1 or more. %s" % tail)
        if names is not None or paths is not None:
            raise MifOpError("source EVERY reads no object - it takes no objects or dataPaths. %s" % tail)
    elif step is not None:
        raise MifOpError("step belongs to source EVERY. %s" % tail)
    if src == "ACTION_STARTS" and paths is not None:
        raise MifOpError("dataPaths narrows KEYS and EXTREMES; an action start is the action's. %s" % tail)
    if names is not None:
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names):
            raise MifOpError("objects is a non-empty list of object names. %s" % tail)
        objs = [get_object(n) for n in names]
    else:
        objs = list(sc.objects)
    lo = take_int(params, "frameStart", default=sc.frame_start)
    hi = take_int(params, "frameEnd", default=sc.frame_end)
    if hi < lo:
        raise MifOpError("frameEnd (%d) is before frameStart (%d). %s" % (hi, lo, tail))
    prefix = take(params, "prefix", default=None, kind=str)
    prefix = _PREFIX[src] if prefix is None else prefix
    skip = take_bool(params, "skipExisting", default=True)
    replace = take_bool(params, "replace", default=False)
    if replace and not prefix:
        raise MifOpError("replace removes the markers named with the prefix, and the prefix is empty - it would remove "
                         "every marker. Pass a prefix. %s" % tail)
    want, rounded = {}, 0
    if src == "EVERY":
        for f in range(lo, hi + 1, step):
            want.setdefault(f, prefix + str(f))
    else:
        for obj in objs:
            if src == "ACTION_STARTS":
                ad = obj.animation_data
                if ad is None:
                    continue
                if ad.action is not None:
                    fr = [kp.co[0] for fc in _fcurves(obj) for kp in fc.keyframe_points]
                    if fr:
                        want.setdefault(_half_up(min(fr)), prefix + ad.action.name)
                for t in ad.nla_tracks:
                    for s in t.strips:
                        if s.type != "CLIP":
                            continue
                        want.setdefault(_half_up(s.frame_start), prefix + s.name)
                continue
            for _lab, holder in _anim_holders(obj):
                for fc in _fcurves(holder):
                    if not _path_matches(fc, paths):
                        continue
                    fr = _extreme_frames(fc) if src == "EXTREMES" else [kp.co[0] for kp in fc.keyframe_points]
                    for f in fr:
                        w = _half_up(f)
                        if abs(w - f) > _EPS:
                            rounded += 1
                        want.setdefault(w, prefix + str(w))
        want = {f: n for f, n in want.items() if lo <= f <= hi}
        if not want:
            raise MifOpError("no %s of %s falls in frames %d-%d. %s"
                             % ({"KEYS": "key", "EXTREMES": "extreme", "ACTION_STARTS": "action start"}[src],
                                ", ".join(o.name for o in objs[:10]) if names else "any object in the scene", lo, hi,
                                tail))
    if len(want) > _MARKER_CAP:
        raise MifOpError("%d markers is over %d. %s" % (len(want), _MARKER_CAP, tail))
    before = len(sc.timeline_markers)
    removed = 0
    if replace:
        for m in [m for m in sc.timeline_markers if m.name.startswith(prefix)]:
            sc.timeline_markers.remove(m)
            removed += 1
    have = {m.frame for m in sc.timeline_markers}
    made, skipped = [], []
    for f in sorted(want):
        if skip and f in have:
            skipped.append(f)
            continue
        m = sc.timeline_markers.new(want[f], frame=f)
        made.append({"name": m.name, "frame": m.frame})
    present = {(m.name, m.frame) for m in sc.timeline_markers}
    missing = [r for r in made if (r["name"], r["frame"]) not in present]
    return {"scene": sc.name, "source": src, "prefix": prefix, "made": made[:limit], "madeCount": len(made),
            "skippedExisting": skipped[:limit], "skippedCount": len(skipped), "removed": removed,
            "subframeKeysRounded": rounded, "markersBefore": before, "markersAfter": len(sc.timeline_markers),
            "missingAfter": missing or None}


OPS = {
    "set_keyframe_type": op_set_keyframe_type,
    "snap_keyframes": op_snap_keyframes,
    "reverse_action": op_reverse_action,
    "group_fcurves": op_group_fcurves,
    "remove_fcurves": op_remove_fcurves,
    "nla_tweak_mode": op_nla_tweak_mode,
    "nla_transition": op_nla_transition,
    "edit_fcurve_modifier": op_edit_fcurve_modifier,
    "convert_rotation_mode": op_convert_rotation_mode,
    "scene_keyframe_summary": op_scene_keyframe_summary,
    "motion_path_to_curve": op_motion_path_to_curve,
    "markers_from_keyframes": op_markers_from_keyframes,
}
