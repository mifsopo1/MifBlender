"""The sequencer's timeline audited and edited as a whole: gaps, frames with no picture, strips past the scene's range,
missing media (vse_gap_report); ripple deletes, gaps closed and room made (vse_ripple); a strip's speed (vse_retime);
picture against sound (vse_sync_check). 2026-11-29.

WHAT THIS IS FOR. list_strips lists every strip and its range; what a cut is checked for before a render is what those
ranges leave out - a frame inside the scene's range where no picture strip plays renders as an empty (black or
transparent) frame, a strip that runs past the scene's end is cut off there, and a movie or image whose file has gone
renders as a magenta or empty frame. Each of those is read here off the same strips, with the frames named.

THE DATA PATH. The scene's sequence_editor; its strips through ops_audio's accessors, which own the version split
(sequences / sequences_all up to 4.2, strips / strips_all from 4.4; frame_final_* up to 5.0, left_handle /
right_handle on 5.2 - ops_video's header). Only TOP-LEVEL strips count toward coverage: a META covers its own range,
whatever its contents. A SOUND strip is never a picture, so it counts toward its channel's gaps and not toward the
picture coverage. A strip that is muted, or on a muted channel, plays nothing and covers nothing (it is named).

FRAMES are timeline frames, inclusive at both ends, as list_strips reports them (frameEnd is the last frame shown).
"""
import math
import os

import bpy

from .ops_audio import _all_strips, _fps, _seq_scene, _span, _top_strips
from .ops_common import MifOpError, editor_override, reject_unknown, take, take_bool, take_float, take_int

_MEASURED = "NOTHING was measured."
_LIST_DEFAULT = 100

VSE_GAP_REPORT_PARAMS = ("scene", "channels", "minGap", "includeMuted", "listLimit")


def _runs(frames):
    """Sorted whole frames -> [[first, last], ...] of consecutive runs."""
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def _channel_muted(ed, ch):
    chans = getattr(ed, "channels", None)
    if chans is None or ch >= len(chans):
        return False
    return bool(chans[ch].mute)


def _source_file(st):
    """(kind, absolute path) of the file a MOVIE, IMAGE or SOUND strip reads, or None."""
    if st.type == "MOVIE":
        return "movie", bpy.path.abspath(st.filepath)
    if st.type == "SOUND" and getattr(st, "sound", None) is not None:
        return "sound", bpy.path.abspath(st.sound.filepath)
    if st.type == "IMAGE" and len(st.elements):
        folder = bpy.path.abspath(st.directory)
        return "image", [os.path.join(folder, e.filename) for e in st.elements]
    return None


def op_vse_gap_report(params):
    """Audit a scene's sequencer timeline: gaps on each channel, frames in the scene's range with no picture, strips
    past the range, missing media. Read-only.

    params:
      scene (str)            whose sequencer (default as add_strip: on 5.0+ the workspace's sequencer scene)
      channels [int]         the channels whose gaps are listed (default every channel holding a strip); coverage is
                             always over every channel
      minGap (int)           a gap shorter than this many frames is not listed (default 1: every gap)
      includeMuted (bool)    default false; true counts muted strips and channels as playing
      listLimit (int)        rows listed per list (default 100)
    Reply: sceneRange; noPicture - the runs of frames in the range no playing picture strip covers, with the frame
    count; gaps per channel (the frames between one strip's end and the next one's start); pastRange (strips with
    frames before the scene's start or after its end, and how many); missingMedia (a movie, sound or image file not
    on disk); muted (the strips that play nothing); clean when there is nothing to report.
    """
    reject_unknown(params, VSE_GAP_REPORT_PARAMS, "vse_gap_report")
    tail = _MEASURED
    sc = _seq_scene(params, tail)
    min_gap = take_int(params, "minGap", default=1)
    if not 1 <= min_gap <= 1000000:
        raise MifOpError("minGap is a frame count of 1 or more, not %d. %s" % (min_gap, tail))
    include_muted = take_bool(params, "includeMuted", default=False)
    limit = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if not 1 <= limit <= 10000:
        raise MifOpError("listLimit is 1-10000, not %d. %s" % (limit, tail))
    want = params.get("channels")
    if want is not None:
        if (not isinstance(want, (list, tuple)) or not want
                or any(isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 128 for c in want)):
            raise MifOpError("channels is a list of channel numbers 1-128, not %r. %s" % (want, tail))
    ed = sc.sequence_editor
    lo, hi = int(sc.frame_start), int(sc.frame_end)
    out = {"scene": sc.name, "sceneRange": [lo, hi], "includeMuted": include_muted, "minGap": min_gap}
    strips = list(_top_strips(ed)) if ed is not None else []
    if not strips:
        out.update({"strips": 0, "noPicture": [[lo, hi]], "noPictureFrames": hi - lo + 1, "gaps": [], "pastRange": [],
                    "missingMedia": [], "muted": [], "clean": False,
                    "note": "the sequencer of '%s' holds no strips: every frame of the range is empty" % sc.name})
        return out
    rows, muted = [], []
    for st in strips:
        first, end = _span(st)
        silent = bool(st.mute) or _channel_muted(ed, int(st.channel))
        row = {"name": st.name, "type": st.type, "channel": int(st.channel), "frameStart": first, "frameEnd": end - 1}
        if silent:
            muted.append(dict(row, why="the strip is muted" if st.mute else "its channel is muted"))
        rows.append((row, silent))
    playing = [r for r, silent in rows if include_muted or not silent]
    # PICTURE COVERAGE over the scene's range
    covered = set()
    for r in playing:
        if r["type"] != "SOUND":
            covered.update(range(max(lo, r["frameStart"]), min(hi, r["frameEnd"]) + 1))
    empty = _runs([f for f in range(lo, hi + 1) if f not in covered])
    # GAPS between consecutive strips on each channel
    by_ch = {}
    for r in playing:
        by_ch.setdefault(r["channel"], []).append(r)
    gaps = []
    for ch in sorted(by_ch):
        if want is not None and ch not in want:
            continue
        seq = sorted(by_ch[ch], key=lambda r: r["frameStart"])
        for a, b in zip(seq, seq[1:]):
            n = b["frameStart"] - a["frameEnd"] - 1
            if n >= min_gap:
                gaps.append({"channel": ch, "from": a["frameEnd"] + 1, "to": b["frameStart"] - 1, "frames": n,
                             "after": a["name"], "before": b["name"]})
    past = []
    for r, _silent in rows:
        before = max(0, lo - r["frameStart"])
        after = max(0, r["frameEnd"] - hi)
        if before or after:
            past.append(dict(r, framesBeforeStart=before, framesAfterEnd=after))
    missing = []
    for st in strips:
        src = _source_file(st)
        if src is None:
            continue
        kind, path = src
        paths = path if isinstance(path, list) else [path]
        gone = [p for p in paths if not os.path.isfile(p)]
        if gone:
            missing.append({"name": st.name, "kind": kind, "missing": len(gone), "of": len(paths),
                            "first": gone[0].replace("\\", "/")})
    out.update({
        "strips": len(strips),
        "noPicture": empty[:limit], "noPictureFrames": sum(b - a + 1 for a, b in empty),
        "noPictureTruncated": len(empty) > limit,
        "gaps": gaps[:limit], "gapCount": len(gaps), "gapsTruncated": len(gaps) > limit,
        "pastRange": past[:limit], "missingMedia": missing[:limit], "muted": muted[:limit],
    })
    out["clean"] = not (empty or gaps or past or missing)
    if not include_muted and muted:
        out["mutedNote"] = "%d muted strip(s) play nothing and were left out of the coverage and gaps" % len(muted)
    return out


# ---------------------------------------------------------------------------------------------------------------
# vse_ripple: delete with the gap closed, gaps closed, room made - the timeline moved as one
# ---------------------------------------------------------------------------------------------------------------
#
# MEASURED 2026-11-29 on 3.6.23, 4.2.17, 4.4.0, 5.0.1 and 5.2.1 (headless, a scratch scene):
#   * Writing Strip.frame_start moves the strip whole AND the keys on its own RNA path (a blend_alpha key at 1 and 10
#     read 31 and 40 after frame_start 1 -> 31), so nothing here touches the scene's action.
#   * A strip moved by frame_start onto frames its channel already holds is SHUFFLED to another channel (a 10-frame
#     strip moved into a 20-frame one on channel 1 landed on channel 2) - so the moves are ordered so that no strip is
#     ever written onto an occupied frame: left shifts in ascending start order, right shifts in descending order. Every
#     strip's channel and range are read back after; a strip that is not where the plan put it puts every move back.
#   * An effect with inputs follows its inputs (a CROSS over two strips read 35-45 after both moved +5): it is never
#     written itself, and a move that would shift one input of an effect and not the other is refused.

VSE_RIPPLE_PARAMS = ("scene", "action", "strip", "frame", "frames", "scope", "channels", "fromFrame", "minGap")
_RIPPLE_ACTIONS = ("DELETE", "CLOSE_GAPS", "INSERT_GAP")
_CHANGED = "NOTHING was changed."


def _empty_runs(spans, lo, hi):
    """[[first, end), ...] of the frames in [lo, hi) no span covers - spans are (first, end) pairs."""
    cover = sorted(spans)
    runs, at = [], lo
    for a, b in cover:
        if b <= at:
            continue
        if a > at:
            runs.append([at, min(a, hi)])
        at = max(at, b)
        if at >= hi:
            break
    if at < hi:
        runs.append([at, hi])
    return [r for r in runs if r[1] > r[0]]


def _effect_inputs(st):
    out = []
    for k in ("input_1", "input_2"):
        if k in st.bl_rna.properties and getattr(st, k) is not None:
            out.append(getattr(st, k).name)
    return out


def _ripple_row(st):
    first, end = _span(st)
    return {"name": st.name, "type": st.type, "channel": int(st.channel), "frameStart": first, "frameEnd": end - 1}


def op_vse_ripple(params):
    """Ripple-edit a scene's sequencer: delete a strip and close the time it held, close the gaps, or insert empty
    frames - every later strip moved by the same frames so the cut stays in sync.

    params:
      action (str, required)  DELETE | CLOSE_GAPS | INSERT_GAP
      scene (str)             whose sequencer (default as add_strip)
      strip (str)             DELETE: the strip removed (one that feeds an effect is refused, as edit_strip refuses it)
      frame (int), frames (int)   INSERT_GAP: every strip starting at or after frame moves frames later (1 or more)
      fromFrame (int)         CLOSE_GAPS: only gaps starting at or after this frame (default every gap)
      minGap (int)            CLOSE_GAPS: a gap shorter than this many frames stays (default 1)
      scope (str)             TIMELINE (default): a gap is frames NO strip on any channel covers, and every later strip
                              on every channel moves; CHANNEL: each channel on its own - only that channel's strips move
      channels [int]          CHANNEL scope with CLOSE_GAPS or INSERT_GAP: the channels (required); DELETE uses the
                              strip's own channel
    Frames are timeline frames, inclusive, as list_strips reports them. Only top-level strips move (a meta carries its
    contents). Keys on a strip's own properties (fades, opacity) move with it. Reply: moved (each strip's channel and
    range before and after, read back), closed or inserted runs, the strips that span an insert point (not split), and
    the scene's strips range.
    """
    reject_unknown(params, VSE_RIPPLE_PARAMS, "vse_ripple", notes={
        "gap": "spelled frames (INSERT_GAP) or minGap (CLOSE_GAPS)",
        "start": "spelled frame (INSERT_GAP) or fromFrame (CLOSE_GAPS)",
        "channel": "spelled channels, a list, with scope CHANNEL",
    })
    tail = _CHANGED
    sc = _seq_scene(params, tail)
    action = str(take(params, "action", required=True, kind=str)).strip().upper()
    if action not in _RIPPLE_ACTIONS:
        raise MifOpError("action is one of %s, not '%s'. %s" % (", ".join(_RIPPLE_ACTIONS), action, tail))
    scope = str(take(params, "scope", default="TIMELINE", kind=str)).strip().upper()
    if scope not in ("TIMELINE", "CHANNEL"):
        raise MifOpError("scope is TIMELINE or CHANNEL, not '%s'. %s" % (scope, tail))
    ed = sc.sequence_editor
    strips = list(_top_strips(ed)) if ed is not None else []
    if not strips:
        raise MifOpError("the sequencer of '%s' holds no strips - nothing to ripple. %s" % (sc.name, tail))
    by_name = {s.name: s for s in strips}
    allowed = {"DELETE": {"strip", "scope"}, "CLOSE_GAPS": {"fromFrame", "minGap", "scope", "channels"},
               "INSERT_GAP": {"frame", "frames", "scope", "channels"}}[action] | {"scene", "action"}
    stray = sorted(k for k in params if params.get(k) is not None and k not in allowed)
    if stray:
        raise MifOpError("%s takes %s; %s belong to another action. %s"
                         % (action, ", ".join(sorted(allowed - {"scene", "action"})), ", ".join(stray), tail))
    channels = None
    raw_ch = params.get("channels")
    if raw_ch is not None:
        if (not isinstance(raw_ch, (list, tuple)) or not raw_ch
                or any(isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 128 for c in raw_ch)):
            raise MifOpError("channels is a list of channel numbers 1-128, not %r. %s" % (raw_ch, tail))
        if scope != "CHANNEL":
            raise MifOpError("channels picks the channels of scope CHANNEL; scope is %s, where every channel moves. %s"
                             % (scope, tail))
        channels = sorted(set(raw_ch))
    if scope == "CHANNEL" and action != "DELETE" and channels is None:
        raise MifOpError("scope CHANNEL with %s needs channels [n, ...]. %s" % (action, tail))

    spans = {s.name: _span(s) for s in strips}
    shift = {}
    out = {"scene": sc.name, "action": action, "scope": scope}
    victim = None
    if action == "DELETE":
        name = take(params, "strip", required=True, kind=str)
        victim = by_name.get(name)
        if victim is None:
            inside = _all_strips(ed).get(name) is not None
            raise MifOpError("scene '%s' has no top-level strip named '%s'%s. Strips: %s. %s"
                             % (sc.name, name, " (it is inside a meta - ripple the meta)" if inside else "",
                                ", ".join(sorted(by_name)[:40]), tail))
        fed = [s.name for s in _all_strips(ed) if victim.name in _effect_inputs(s)]
        if fed:
            raise MifOpError("strip '%s' feeds the effect(s) %s, which Blender would delete with it - delete them "
                             "first. %s" % (victim.name, ", ".join(fed), tail))
        if victim.lock:
            raise MifOpError("strip '%s' is locked - unlock it with edit_strip lock false first. %s"
                             % (victim.name, tail))
        a, b = spans[victim.name]
        rest = [s for s in strips if s.name != victim.name
                and (scope == "TIMELINE" or int(s.channel) == int(victim.channel))]
        runs = _empty_runs([spans[s.name] for s in rest], a, b)
        for s in rest:
            first = spans[s.name][0]
            d = sum(r1 - r0 for r0, r1 in runs if r1 <= first)
            if d:
                shift[s.name] = -d
        out["closed"] = [[r0, r1 - 1] for r0, r1 in runs]
        out["closedFrames"] = sum(r1 - r0 for r0, r1 in runs)
        if not runs:
            out["note"] = ("other strips still cover frames %d-%d, so no time was closed - scope CHANNEL closes it on "
                           "the strip's own channel" % (a, b - 1))
    elif action == "CLOSE_GAPS":
        from_frame = take_int(params, "fromFrame")
        min_gap = take_int(params, "minGap", default=1)
        if not 1 <= min_gap <= 1000000:
            raise MifOpError("minGap is a frame count of 1 or more, not %d. %s" % (min_gap, tail))
        groups = ([strips] if scope == "TIMELINE"
                  else [[s for s in strips if int(s.channel) == ch] for ch in channels])
        closed = []
        for group in groups:
            if len(group) < 2:
                continue
            lo = min(spans[s.name][0] for s in group)
            hi = max(spans[s.name][1] for s in group)
            runs = [r for r in _empty_runs([spans[s.name] for s in group], lo, hi)
                    if r[1] - r[0] >= min_gap and (from_frame is None or r[0] >= from_frame)]
            for s in group:
                first = spans[s.name][0]
                d = sum(r1 - r0 for r0, r1 in runs if r1 <= first)
                if d:
                    shift[s.name] = -d
            for r0, r1 in runs:
                row = {"from": r0, "to": r1 - 1, "frames": r1 - r0}
                if scope == "CHANNEL":
                    row["channel"] = int(group[0].channel)
                closed.append(row)
        out["closed"] = closed
        out["closedFrames"] = sum(r["frames"] for r in closed)
    else:
        frame = take_int(params, "frame", required=True)
        frames = take_int(params, "frames", required=True)
        if not 1 <= frames <= 1000000:
            raise MifOpError("frames is how many empty frames to insert, 1 or more, not %d. %s" % (frames, tail))
        movers = [s for s in strips if scope == "TIMELINE" or int(s.channel) in channels]
        spanning = []
        for s in movers:
            a, b = spans[s.name]
            if a >= frame:
                shift[s.name] = frames
            elif b > frame:
                spanning.append(_ripple_row(s))
        out["inserted"] = {"from": frame, "to": frame + frames - 1, "frames": frames}
        out["spanning"] = spanning
        if spanning:
            out["spanningNote"] = ("these strips play across frame %d and were not split or moved - edit_strip split "
                                   "cuts one first" % frame)

    # EFFECTS FOLLOW THEIR INPUTS: never written; an effect whose inputs would move apart is refused.
    effects = {s.name for s in strips if _effect_inputs(s)}
    for s in strips:
        ins = _effect_inputs(s)
        if not ins or (victim is not None and s.name == victim.name):
            continue
        moves = {shift.get(i, 0) for i in ins}
        if len(moves) > 1:
            raise MifOpError("effect '%s' is over %s, and this would move them by different frames (%s) - ripple with "
                             "scope TIMELINE, or move the effect's inputs together. %s"
                             % (s.name, " and ".join(ins), ", ".join(str(shift.get(i, 0)) for i in ins), tail))
        want = shift.get(s.name, 0)
        if want and want not in moves:
            raise MifOpError("effect '%s' would have to move %d frames and its inputs (%s) do not move - ripple with "
                             "scope TIMELINE. %s" % (s.name, want, ", ".join(ins), tail))
    for name in list(shift):
        if name in effects:
            shift.pop(name)
    locked = sorted(n for n in shift if by_name[n].lock)
    if locked:
        raise MifOpError("the locked strip(s) %s would move - unlock them with edit_strip lock false first. %s"
                         % (", ".join(locked), tail))
    # Frames a move would put before frame -MAXFRAME or after it are Blender's to refuse; checked here instead.
    for n, d in shift.items():
        a, b = spans[n]
        if a + d < -1048574 or b + d > 1048574:
            raise MifOpError("strip '%s' would move outside Blender's frame range. %s" % (n, tail))

    # ------------------------------------------------------------------ the writes
    before = {s.name: _ripple_row(s) for s in strips}
    if victim is not None:
        out["deleted"] = before[victim.name]
        _top_strips(ed).remove(victim)
    order = sorted(shift, key=lambda n: spans[n][0], reverse=any(d > 0 for d in shift.values()))
    done = []
    try:
        for n in order:
            st = by_name[n]
            st.frame_start = st.frame_start + shift[n]
            done.append(n)
        wrong = []
        for s in _top_strips(ed):
            if s.name not in before:
                continue
            row = _ripple_row(s)
            d = shift.get(s.name, 0)
            want = before[s.name]
            if s.name in effects:
                ins = _effect_inputs(s)
                d = shift.get(ins[0], 0) if ins else 0
            if (row["channel"], row["frameStart"], row["frameEnd"]) != (want["channel"], want["frameStart"] + d,
                                                                        want["frameEnd"] + d):
                wrong.append((s.name, row))
        if wrong:
            raise RuntimeError("strips not where the plan put them: %s" % wrong[:5])
    except RuntimeError as exc:
        for n in reversed(done):
            st = by_name[n]
            st.frame_start = st.frame_start - shift[n]
        raise MifOpError("Blender did not place the strips as planned (%s); the moves were put back%s."
                         % (exc, ", and the deleted strip stays deleted" if victim is not None else "")) from None
    moved = []
    for s in _top_strips(ed):
        if s.name in before and (s.name in shift or s.name in effects):
            row = _ripple_row(s)
            if (row["frameStart"], row["channel"]) != (before[s.name]["frameStart"], before[s.name]["channel"]):
                moved.append({"name": s.name, "before": before[s.name], "after": row,
                              "frames": row["frameStart"] - before[s.name]["frameStart"]})
    moved.sort(key=lambda r: (r["after"]["frameStart"], r["after"]["channel"]))
    out["moved"] = moved
    out["movedCount"] = len(moved)
    left = list(_top_strips(ed))
    if left:
        sp = [_span(s) for s in left]
        out["stripsRange"] = [min(a for a, _b in sp), max(b for _a, b in sp) - 1]
    out["sceneRange"] = [int(sc.frame_start), int(sc.frame_end)]
    return out


# ---------------------------------------------------------------------------------------------------------------
# vse_retime: a strip played faster or slower as a whole, its length the speed's
# ---------------------------------------------------------------------------------------------------------------
#
# MEASURED 2026-11-29 on a 10-frame image strip and a 2 s sound strip (48 frames at 24 fps):
#   * 3.6.23 has no retiming (its speed_factor is an older, per-type setting: an image strip halves, a sound strip keeps
#     its length) - refused by name there.
#   * 4.2.17 has the retiming operators and no Python access to the keys; 4.4.0 and later have Strip.retiming_keys, and
#     RetimingKeys.add() SEGFAULTS 4.4.0 and 5.0.1 on a strip that has no keys yet (5.2.1 adds them). So the speed is
#     set by Blender's sequencer.retiming_segment_speed_set in a borrowed Sequencer area on every build from 4.2.
#   * That operator does not land on the same length on every build: 10 frames at 50% read 21 frames on 4.2.17, 19 on
#     4.4.0 and 20 on 5.0.1 and 5.2.1; at 200%, 6, 6 and 5. The exact length is round(frames / speed), so the
#     operator is run again with the speed scaled by what it gave (operatorGave lists each length). Moving the last
#     retiming key onto the length instead (its timeline_frame is writable on 4.4+) collapsed a 4.4.0 sound strip to
#     nothing in one run and crashed Blender in another, so no key is ever written here. The reply reads the length
#     back off the strip.
#   * Strip types that retime: MOVIE, IMAGE, SCENE and SOUND (the classes with retiming_keys on 4.4.0 and 5.2.1).

VSE_RETIME_PARAMS = ("scene", "strip", "speed", "length", "reset", "frameRange")
_RETIME_TYPES = ("MOVIE", "IMAGE", "SCENE", "SOUND")


def _retime_keys(st):
    rk = getattr(st, "retiming_keys", None)
    return [int(k.timeline_frame) for k in rk] if rk is not None else None


def _source_frames(st):
    """The frames the strip's source holds at its own speed: an image sequence's file count, else frame_duration
    (which 4.4+ rewrites while the strip is retimed, so it is read only on an unretimed strip)."""
    if st.type == "IMAGE":
        return len(st.elements)
    return int(st.frame_duration)


def _is_retimed(st):
    keys = _retime_keys(st)
    if keys is not None:
        return bool(keys)
    # 4.2 has no keys in Python and keeps frame_duration: the shown frames plus the trims are the source's frames
    # unless it is retimed (2026-12-02: the trims were left out, so a trimmed strip read as retimed there)
    a, b = _span(st)
    return (b - a) + int(round(st.frame_offset_start)) + int(round(st.frame_offset_end)) != int(st.frame_duration)


def _has_retiming():
    """Is sequencer.retiming_segment_speed_set registered? hasattr on bpy.ops.sequencer answers True for any name, so
    the operator's RNA type is asked for - a read: get_rna_type runs nothing."""
    try:
        return bpy.ops.sequencer.retiming_segment_speed_set.get_rna_type() is not None
    except (AttributeError, KeyError, RuntimeError):
        return False


def _speed_ready(sc, st):
    """Would retiming_segment_speed_set run on st alone? Asked as _speed_set asks it, nothing run."""
    return _speed_set(sc, st, None, poll_only=True)


def _speed_set(sc, st, pct, poll_only=False, after_reset=None):
    """sequencer.retiming_segment_speed_set on st alone, in a borrowed Sequencer area; the selection is put back.
    poll_only: only whether the speed operator would run there (a bool), nothing run. after_reset: called between
    the reset and the speed (vse_retime trims the strip to the part it retimes there)."""
    ed = sc.sequence_editor
    sel = [(s, bool(s.select)) for s in _all_strips(ed)]
    active = ed.active_strip
    try:
        with editor_override("SEQUENCE_EDITOR", sc):
            for s, _v in sel:
                s.select = False
            st.select = True
            ed.active_strip = st
            if poll_only:
                return bool(bpy.ops.sequencer.retiming_segment_speed_set.poll())
            # THE SPEED OPERATOR'S POLL IS ASKED BEFORE THE RESET: asked after it, a refusal came back "NOTHING was
            # changed" with the strip's retiming already reset (only the selection is put back, by the finally)
            if pct is not None and not bpy.ops.sequencer.retiming_segment_speed_set.poll():
                raise MifOpError("Blender %s's retiming_segment_speed_set will not run on '%s' here. NOTHING was "
                                 "changed." % (bpy.app.version_string, st.name))
            # retiming_reset polls false on 4.2 and 4.4 for a strip that is not retimed (measured), so it runs only
            # where it can.
            if bpy.ops.sequencer.retiming_reset.poll():
                bpy.ops.sequencer.retiming_reset()
            if after_reset is not None:
                after_reset()
            if pct is not None:
                bpy.ops.sequencer.retiming_segment_speed_set(speed=pct)
    finally:
        for s, v in sel:
            try:
                s.select = v
            except ReferenceError:
                pass
        try:
            ed.active_strip = active
        except (ReferenceError, TypeError):
            pass


# 2026-12-02: TRIMMED STRIPS AND A SPEED ON PART OF A STRIP, still without writing a retiming key. MEASURED on 4.2.17,
# 4.4.0, 5.0.1, 5.2.1 and 5.3.0 (a 48-frame scene strip): retiming_segment_speed_set on a TRIMMED strip retimes only
# the part that shows - it lays keys at the trims (4.4+: [1, 11, 26, 34] for 10 frames off the head and 8 off the
# tail at 200%) and keeps the trims, the head and tail at their own speed. So a speed on PART of a strip is the same
# call with the strip trimmed to that part for the moment of the call (frame_offset_start / _end, not keys), the trims
# put back after: 10 frames from frame 11 at 50% gave the strip 10 + 20 + 28 frames on 4.2.17, 4.4.0, 5.2.1 and 5.3.0.
# 5.0.1 does not: its keys move and the strip's length does not (11-41 stayed 11-41 at 200%), so a trimmed strip or a
# part is refused there by name; a whole untrimmed strip retimes on 5.0.1 as before. 5.3.0 lands a slowed trimmed part
# short (30 frames at 50% gave 37), which the same re-run as for a whole strip corrects. The part's source frames are
# kept in the strip's custom property "mif_retime" {partStart (source frames before the part), sourceFrames, frames,
# speed}, because a retimed strip's source length is not readable from 4.4 (frame_duration is rewritten): that record
# is what vse_export_edl writes its speed events from.
RETIME_RECORD = "mif_retime"


def _content_first(st):
    return int(round(st.content_start if "content_start" in st.bl_rna.properties else st.frame_start))


def _trims(st):
    return int(round(st.frame_offset_start)), int(round(st.frame_offset_end))


def _trims_break_retime():
    """5.0.x moves the keys of a trimmed strip and not its length (measured on 5.0.1)."""
    return (5, 0, 0) <= bpy.app.version < (5, 1, 0)


def retime_record(st):
    """The record vse_retime left on a strip, as a dict, or None."""
    try:
        rec = st.get(RETIME_RECORD)
    except (TypeError, AttributeError):
        return None
    if rec is None:
        return None
    try:
        rec = rec.to_dict() if hasattr(rec, "to_dict") else dict(rec)
        return {k: float(rec[k]) for k in ("partStart", "sourceFrames", "frames", "speed")}
    except (KeyError, TypeError, ValueError):
        return None


def op_vse_retime(params):
    """Play a sequencer strip - or a part of it - faster or slower: a speed factor, or the length it should fill - or
    reset it to its own speed; the new length read back off the strip. Blender 4.2 and later.

    params:
      strip (str, required), scene (str)
      speed (float)       0.01-100: 2 plays twice as fast in half the frames, 0.5 half as fast in twice the frames
      length (int)        the frames it (or the part) should fill instead (the speed is the source's frames over this)
      frameRange [first, last]  timeline frames (inclusive) of the part to retime, inside the strip's shown range;
                          the frames before and after keep their speed and follow it (default: all that shows)
      reset (bool)        back to the source's own speed
    One of speed, length or reset. MOVIE, IMAGE, SCENE and SOUND strips retime; an effect is retimed through its
    inputs. A TRIMMED strip keeps its trims: what shows is retimed, the hidden head and tail keep their speed (not on
    5.0.x, which moves the keys and not the length - refused there; a whole untrimmed strip retimes on every build from
    4.2). A strip already retimed is refused (reset it first). The new end must be free on the strip's channel. Reply:
    sourceFrames (the part's), lengthBefore / lengthFrames (the strip's shown frames), partFrames, expectedLength
    (round(sourceFrames / speed)), speedRead (sourceFrames / partFrames), trims (kept), part {first, last} after, the
    retiming keys on 4.4+, record (the strip's mif_retime property, which vse_export_edl reads) and the effects it
    feeds read back.
    """
    reject_unknown(params, VSE_RETIME_PARAMS, "vse_retime", notes={
        "factor": "spelled speed", "frames": "spelled length", "speedFactor": "spelled speed",
        "range": "spelled frameRange", "frame_range": "spelled frameRange",
    })
    tail = _CHANGED
    sc = _seq_scene(params, tail)
    name = take(params, "strip", required=True, kind=str)
    ed = sc.sequence_editor
    st = _all_strips(ed).get(name) if ed is not None else None
    if st is None:
        have = sorted(s.name for s in _all_strips(ed)) if ed is not None else []
        raise MifOpError("scene '%s' has no strip named '%s'. Strips: %s. %s"
                         % (sc.name, name, ", ".join(have[:40]) or "(none - its sequencer is empty)", tail))
    speed = take_float(params, "speed")
    length = take_int(params, "length")
    reset = take_bool(params, "reset", default=False)
    rng = params.get("frameRange")
    given = [k for k, v in (("speed", speed), ("length", length), ("reset", reset or None)) if v is not None]
    if len(given) != 1:
        raise MifOpError("pass exactly one of speed, length or reset%s. %s"
                         % (" (got %s)" % ", ".join(given) if given else "", tail))
    if rng is not None:
        if reset:
            raise MifOpError("frameRange picks the part a speed or length applies to; reset takes none. %s" % tail)
        if (not isinstance(rng, (list, tuple)) or len(rng) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in rng) or rng[0] > rng[1]):
            raise MifOpError("frameRange is [first, last], two whole timeline frames with first <= last, not %r. %s"
                             % (rng, tail))
    if not _has_retiming():
        raise MifOpError("strip retiming arrived in Blender 4.0, and this is %s: a strip's speed here is its "
                         "speed_factor (edit_strip settings) or a SPEED effect over it (add_strip type SPEED). %s"
                         % (bpy.app.version_string, tail))
    if st.type not in _RETIME_TYPES:
        raise MifOpError("'%s' is a %s strip; MOVIE, IMAGE, SCENE and SOUND strips retime%s. %s"
                         % (st.name, st.type, " - retime the effect's inputs" if _effect_inputs(st) else "", tail))
    if st.lock:
        raise MifOpError("strip '%s' is locked - unlock it with edit_strip lock false first. %s" % (st.name, tail))
    if speed is not None and not 0.01 <= speed <= 100.0:
        raise MifOpError("speed is a factor from 0.01 to 100 (1 is the source's own speed), not %g. %s" % (speed, tail))
    if length is not None and not 1 <= length <= 1048574:
        raise MifOpError("length is the frames the strip should fill, 1 or more, not %d. %s" % (length, tail))
    retimed = _is_retimed(st)
    first, end = _span(st)
    head, tail_trim = _trims(st)
    p0, p1 = first, end
    if not reset:
        if retimed:
            raise MifOpError("strip '%s' is already retimed%s - reset it first (reset true), then set its speed. %s"
                             % (st.name, " (keys at %s)" % _retime_keys(st) if _retime_keys(st) else "", tail))
        if rng is not None:
            p0, p1 = int(rng[0]), int(rng[1]) + 1
            if p0 < first or p1 > end:
                raise MifOpError("frameRange [%d, %d] is not inside strip '%s', which shows frames %d-%d. %s"
                                 % (rng[0], rng[1], st.name, first, end - 1, tail))
    trimming = bool(head or tail_trim or (p0, p1) != (first, end))
    if not reset and trimming and _trims_break_retime():
        raise MifOpError("Blender %s retimes a trimmed strip's keys and not its length (measured on 5.0.1: 11-41 at "
                         "200%% stayed 11-41), so a trimmed strip or a frameRange is refused on 5.0.x; a whole, "
                         "untrimmed strip retimes here. %s" % (bpy.app.version_string, tail))
    n = (p1 - p0) if trimming else _source_frames(st)
    if reset:
        target = None if not retimed else n
    else:
        target = length if length is not None else max(1, int(math.floor(n / speed + 0.5)))
        if speed is None:
            speed = n / target            # true division: target is an int
    if target is not None and not reset:
        new_end = end + (target - n)
        clash = [s.name for s in _top_strips(ed) if s.name != st.name and int(s.channel) == int(st.channel)
                 and _span(s)[0] < new_end and _span(s)[1] > first]
        if clash:
            raise MifOpError("retimed, strip '%s' would run to frame %d over %s on channel %d - move them or pick "
                             "a free channel first. %s" % (st.name, new_end - 1, ", ".join(clash), int(st.channel),
                                                          tail))
    elif target is not None:
        clash = [s.name for s in _top_strips(ed) if s.name != st.name and int(s.channel) == int(st.channel)
                 and _span(s)[0] < first + target and _span(s)[1] > first]
        if clash and not trimming:
            raise MifOpError("at %d frames strip '%s' would run to frame %d over %s on channel %d - move them or pick "
                             "a free channel first. %s" % (target, st.name, first + target - 1, ", ".join(clash),
                                                          int(st.channel), tail))
    out = {"scene": sc.name, "strip": st.name, "type": st.type, "channel": int(st.channel), "frameStart": first,
           "sourceFrames": n, "lengthBefore": end - first, "wasRetimed": retimed}
    if trimming and not reset:
        out["trims"] = [head, tail_trim]
        out["partBefore"] = {"first": p0, "last": p1 - 1}
    # ------------------------------------------------------------------ the writes
    cf = _content_first(st)
    content_end = cf + int(st.frame_duration)        # unretimed here: frame_duration is the source's frames

    def to_part():
        st.frame_offset_start = p0 - cf
        st.frame_offset_end = content_end - p1

    def put_trims_back():
        st.frame_offset_start = head
        st.frame_offset_end = tail_trim

    attempts = 0
    gave = []
    if reset:
        _speed_set(sc, st, None)
        try:
            if RETIME_RECORD in st:
                del st[RETIME_RECORD]
        except (TypeError, KeyError):
            pass
    else:
        pct = 100.0 * speed
        try:
            while True:
                attempts += 1
                if attempts > 1 and not _speed_ready(sc, st):
                    break       # the first run retimed it: what that run gave is read back below, not refused
                _speed_set(sc, st, pct, after_reset=to_part if trimming else None)
                got = _span(st)[1] - _span(st)[0]
                gave.append([got, _retime_keys(st)])
                if got == target or attempts >= 6 or got < 1:
                    break
                # The operator's own rounding differs by build (the header), so it is run again with the speed scaled
                # by what it gave - never by writing a retiming key, which crashed 4.4.0 on a sound strip (measured).
                pct = pct * got / float(target)
                if trimming:
                    put_trims_back()
        finally:
            if trimming:
                put_trims_back()
    if trimming and not reset and gave and gave[-1][0] < target:
        # 4.2.17, 4.4.0 and 5.3.0 move a trimmed part's end no further than where the source's last frame stood at its
        # own speed (30 frames at 0.5 gave 36-37, not 60, run after run; 5.2.1 gave 60), so a slowdown that would carry
        # it further is put back and refused rather than left short.
        _speed_set(sc, st, None)
        put_trims_back()
        raise MifOpError("Blender %s stops a trimmed part's end at about frame %d, where the source's last frame stood "
                         "at its own speed: %d frames were asked and the operator gave %s. Slow less, retime the whole "
                         "untrimmed strip, or split the strip first (the part as its own strip). The strip was put "
                         "back as it was - NOTHING was changed." % (bpy.app.version_string, content_end - 1, target,
                                                                     [g[0] for g in gave]))
    a, b = _span(st)
    out["lengthFrames"] = b - a
    out["frameEnd"] = b - 1
    if not reset:
        part = gave[-1][0] if gave else (b - a)
        out["speed"] = round(float(speed), 6)
        out["expectedLength"] = target
        out["partFrames"] = part
        out["speedRead"] = round(n / float(part), 6) if part > 0 else None
        out["operatorRuns"] = attempts
        out["operatorGave"] = [g[0] for g in gave]
        if trimming:
            out["trims"] = list(_trims(st))
            out["part"] = {"first": p0, "last": p0 + part - 1}
            out["lengthExpected"] = (end - first) - n + part
            if b - a != out["lengthExpected"]:
                out["warning"] = ("the strip shows %d frames where %d were expected from the part's %d - read "
                                  "lengthFrames" % (b - a, out["lengthExpected"], part))
        if part != target:
            out["warning"] = ("Blender %s gave %d frames where %d were asked - read partFrames"
                              % (bpy.app.version_string, part, target))
        rec = {"partStart": float(p0 - cf), "sourceFrames": float(n), "frames": float(part),
               "speed": round(n / float(part), 6) if part > 0 else 0.0}
        try:
            st[RETIME_RECORD] = rec
            out["record"] = retime_record(st)
        except (TypeError, AttributeError) as exc:
            out["record"] = None
            out["recordNote"] = "the strip took no custom property (%s): vse_export_edl cannot read its speed" % exc
    else:
        out["reset"] = True
    keys = _retime_keys(st)
    if keys is not None:
        out["retimingKeys"] = keys
    if int(st.channel) != out["channel"]:
        out["warning"] = "Blender moved the strip to channel %d" % int(st.channel)
    fed = [s for s in _all_strips(ed) if st.name in _effect_inputs(s)]
    if fed:
        out["effects"] = [_ripple_row(s) for s in fed]
    return out


# ---------------------------------------------------------------------------------------------------------------
# vse_sync_check: picture and sound out of step
# ---------------------------------------------------------------------------------------------------------------
#
# WHAT GOES OUT OF STEP. A movie strip plays one source frame per scene frame, whatever the file's own rate (its
# frame_duration is its frame count, and add_strip lays it 1:1), while a sound strip always plays in real time - its
# frame_duration is its length in seconds times the scene's fps. So a 24 fps movie in a 30 fps scene holds 24 frames of
# picture against 30 of its own sound, and a sound strip nudged off its movie is late by that nudge for the whole cut.
# A movie's sound strip is the one reading the same file. A scene strip plays its scene's frames 1:1 too, so a source
# scene at another fps runs its animation and its audio at the wrong speed.

VSE_SYNC_CHECK_PARAMS = ("scene", "tolerance", "listLimit")


def _norm(path):
    return os.path.normcase(os.path.normpath(bpy.path.abspath(path))) if path else None


def op_vse_sync_check(params):
    """Check a scene's sequencer for picture and sound out of step: each movie against the sound strip of the same
    file - start offset and length drift in frames - movies and scene strips at another frame rate. Read-only.

    params:
      scene (str)         whose sequencer (default as add_strip)
      tolerance (int)     frames of offset or drift still in sync (default 1: an encoded track runs a frame long)
      listLimit (int)     rows listed per list (default 100)
    Reply: sceneFps; pairs (movie, sound, offsetFrames = sound's content start minus the movie's, lengthDiffFrames =
    the movie's content frames minus the sound's, movieFps, inSync); unpaired movies (no sound strip reads the file);
    rateMismatch (movies and scene strips whose fps is not the scene's, with the frames they would need); issues;
    clean when none; sizeMismatch (2026-12-02, found 2026-11-29: a movie or image strip whose picture is not the
    scene's render size is scaled to fit in silence) - each such strip with pictureSize (its file's, off the strip's
    first element), renderSize (resolution x and y, the size the fit is made against), its transform scale and the
    size it covers on the frame; sizeUnknown names a strip whose picture size Blender has not read. A picture of
    another size is a choice, not a sync fault, so these do not count in issues or clean.
    """
    reject_unknown(params, VSE_SYNC_CHECK_PARAMS, "vse_sync_check", notes={"frames": "spelled tolerance"})
    tail = _MEASURED
    sc = _seq_scene(params, tail)
    tol = take_int(params, "tolerance", default=1)
    if not 0 <= tol <= 100000:
        raise MifOpError("tolerance is a frame count of 0 or more, not %d. %s" % (tol, tail))
    limit = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if not 1 <= limit <= 10000:
        raise MifOpError("listLimit is 1-10000, not %d. %s" % (limit, tail))
    fps = _fps(sc)
    ed = sc.sequence_editor
    every = list(_all_strips(ed)) if ed is not None else []
    movies = sorted((s for s in every if s.type == "MOVIE"), key=lambda s: (_span(s)[0], int(s.channel)))
    sounds = [s for s in every if s.type == "SOUND" and getattr(s, "sound", None) is not None]
    by_file = {}
    for s in sounds:
        by_file.setdefault(_norm(s.sound.filepath), []).append(s)
    used = set()
    pairs, unpaired, mismatch, issues = [], [], [], []
    for mv in movies:
        cands = [s for s in by_file.get(_norm(mv.filepath), []) if s.name not in used]
        mfps = float(mv.fps) if getattr(mv, "fps", 0) else None
        if mfps and abs(mfps - fps) > 1e-3:
            need = int(math.floor(mv.frame_duration * fps / mfps + 0.5))
            row = {"name": mv.name, "type": "MOVIE", "fps": round(mfps, 6), "sceneFps": round(fps, 6),
                   "frames": int(mv.frame_duration), "framesAtSceneFps": need}
            mismatch.append(row)
        if not cands:
            unpaired.append({"name": mv.name, "channel": int(mv.channel), "frameStart": _span(mv)[0],
                             "file": mv.filepath})
            continue
        snd = min(cands, key=lambda s: abs(int(s.frame_start) - int(mv.frame_start)))
        used.add(snd.name)
        off = int(round(snd.frame_start - mv.frame_start))
        diff = int(mv.frame_duration) - int(snd.frame_duration)
        row = {"movie": mv.name, "sound": snd.name, "movieChannel": int(mv.channel), "soundChannel": int(snd.channel),
               "movieStart": int(round(mv.frame_start)), "soundStart": int(round(snd.frame_start)),
               "offsetFrames": off, "offsetSeconds": round(off / fps, 6),
               "movieFrames": int(mv.frame_duration), "soundFrames": int(snd.frame_duration),
               "lengthDiffFrames": diff, "movieFps": round(mfps, 6) if mfps else None,
               "inSync": abs(off) <= tol and abs(diff) <= tol}
        if abs(off) > tol:
            issues.append("'%s' starts %d frame(s) %s its movie '%s'" % (snd.name, abs(off),
                                                                        "after" if off > 0 else "before", mv.name))
        if abs(diff) > tol:
            issues.append("'%s' holds %d frame(s) of picture against %d of its sound '%s' - %s"
                          % (mv.name, int(mv.frame_duration), int(snd.frame_duration), snd.name,
                             "its %g fps played at the scene's %g" % (round(mfps, 3), round(fps, 3))
                             if mfps and abs(mfps - fps) > 1e-3 else "they end apart"))
        pairs.append(row)
    for s in every:
        if s.type == "SCENE" and s.scene is not None:
            sfps = _fps(s.scene)
            if abs(sfps - fps) > 1e-3:
                mismatch.append({"name": s.name, "type": "SCENE", "fps": round(sfps, 6), "sceneFps": round(fps, 6),
                                 "sourceScene": s.scene.name})
                issues.append("scene strip '%s' plays '%s' (%g fps) at %g fps" % (s.name, s.scene.name,
                                                                                 round(sfps, 3), round(fps, 3)))
    for row in mismatch:
        if row["type"] == "MOVIE" and not any(p["movie"] == row["name"] for p in pairs):
            issues.append("movie '%s' is %g fps in a %g fps scene: its %d frames last %d frames of real time"
                          % (row["name"], round(row["fps"], 3), round(fps, 3), row["frames"], row["framesAtSceneFps"]))
    rw, rh = int(sc.render.resolution_x), int(sc.render.resolution_y)
    sized, unknown = [], []
    for s in sorted((s for s in every if s.type in ("MOVIE", "IMAGE")), key=lambda s: (_span(s)[0], int(s.channel))):
        el = s.elements[0] if len(getattr(s, "elements", ()) or ()) else None
        w, h = (int(el.orig_width), int(el.orig_height)) if el is not None else (0, 0)
        if not w or not h:
            unknown.append(s.name)
            continue
        if (w, h) == (rw, rh):
            continue
        tf = getattr(s, "transform", None)
        sx, sy = (float(tf.scale_x), float(tf.scale_y)) if tf is not None else (1.0, 1.0)
        sized.append({"name": s.name, "type": s.type, "channel": int(s.channel), "pictureSize": [w, h],
                      "renderSize": [rw, rh], "scale": [round(sx, 6), round(sy, 6)],
                      "coversPixels": [round(w * sx, 2), round(h * sy, 2)],
                      "fills": abs(w * sx - rw) < 0.5 and abs(h * sy - rh) < 0.5})
    return {"scene": sc.name, "sceneFps": round(fps, 6), "tolerance": tol, "movies": len(movies),
            "renderSize": [rw, rh], "renderPercentage": int(sc.render.resolution_percentage),
            "sizeMismatch": sized[:limit], "sizeMismatchCount": len(sized), "sizeUnknown": unknown[:limit] or None,
            "pairs": pairs[:limit], "pairsTruncated": len(pairs) > limit, "unpaired": unpaired[:limit],
            "rateMismatch": mismatch[:limit], "issues": issues[:limit], "issueCount": len(issues),
            "clean": not issues}


OPS = {
    "vse_gap_report": op_vse_gap_report,
    "vse_ripple": op_vse_ripple,
    "vse_retime": op_vse_retime,
    "vse_sync_check": op_vse_sync_check,
}
