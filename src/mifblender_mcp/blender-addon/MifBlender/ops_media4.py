"""Subtitles in and out of the sequencer, music ducked under dialogue, and three read-only checks of what a mesh carries
into an engine - its modifier stack's order, its LOD chain, its collision hulls. 2026-11-29.

  vse_export_subtitles   the sequencer's TEXT strips written as an .srt or .vtt file and parsed back
  vse_import_subtitles   an .srt or .vtt file read into TEXT strips, each cue at its own frames
  vse_audio_ducking      a music strip's volume keyed down under the spans of dialogue strips
  modifier_order_audit   modifier stacks whose order changes the result: a hook or mesh deform below a modifier that
                         makes new geometry, a simulation above the deform it should see, weighted normals before a
                         topology change, a triangulate before a subdivision. Read-only.
  lod_chain_report       each LOD chain (an FBX LodGroup Empty, or <name>_LOD<n> siblings): levels, triangles and their
                         ratios, and the levels that differ from LOD0 in materials, UV maps, transform or rig. Read-only.
  collision_hull_check   UCX_ / UBX_ / USP_ / UCP_ collision meshes: closed and convex (create_collision_hull's own
                         audit), the vertex limit, the render mesh each one names, and how much of it they cover.
                         Read-only.

UNITS AND TIME.
  Subtitle time is seconds from the scene's first frame: frame f is (f - frame_start) / fps, fps the scene's real rate
  (fps / fps_base), written to the millisecond (SRT HH:MM:SS,mmm; WebVTT HH:MM:SS.mmm). A cue read in starts at
  frameOffset + round(seconds x fps), frameOffset the scene's first frame unless given - a design choice: time 0 of a
  subtitle file is the first frame of the video rendered from this scene. A strip's end is the frame after its last.
  Ducking levels are the strip's own volume (0-100, Blender's sound strip scale) times 10^(dB / 20).
  Lengths are metres in world space; triangles are an n-gon's n - 2, on the evaluated mesh (what an exporter writes).

THE DATA PATH.
  vse_export_subtitles   ops_audio's strip accessors (the 3.6-5.2 .sequences / .strips split) -> text strips ->
                         cues -> a UTF-8 file -> parsed back by this module's own reader and compared cue by cue.
  vse_import_subtitles   the file -> _parse_cues -> TEXT strips made by new_effect (its parameters read off its RNA,
                         as add_strip does) with add_strip's own text-style reader (ops_video._text_values).
  vse_audio_ducking      the voice strips' spans -> merged spans -> keys on the music strip's volume (keyframe_insert on
                         the scene's action, edit_strip's fades' path) -> the curve evaluated back at each span.
  modifier_order_audit   Object.modifiers in stack order -> rule pairs. Reads; evaluates nothing but the vertex counts.
  lod_chain_report       the scene's objects -> chains (ops_handoff's LodGroup and _LOD<n> rules) -> evaluated meshes.
  collision_hull_check   the evaluated hull meshes -> ops_mesh._hull_audit -> world-space face planes -> the source's
                         evaluated vertices tested against every hull of that source.
"""
import html
import math
import os
import re

import bpy

from .ops_common import (MifOpError, check_output_path, file_before, get_object, reject_unknown,
                         replaced_fields, take, take_bool, take_float, take_int)

_WRITTEN = "NOTHING was written."
_ADDED = "NOTHING was added."
_CHANGED = "NOTHING was changed."
_MEASURED = "NOTHING was measured."

VSE_EXPORT_SUBTITLES_PARAMS = ("file", "scene", "channels", "includeMuted", "overwrite", "listLimit")
VSE_IMPORT_SUBTITLES_PARAMS = ("file", "scene", "channel", "frameOffset", "namePrefix", "fontSize", "color", "location",
                               "alignX", "listLimit", "cueSettings")
VSE_AUDIO_DUCKING_PARAMS = ("music", "voice", "voiceChannels", "scene", "duckDb", "attack", "release", "replace",
                            "includeMuted")
MODIFIER_ORDER_AUDIT_PARAMS = ("objects", "collection", "listLimit")
LOD_CHAIN_REPORT_PARAMS = ("objects", "collection", "maxRatio", "transformTolerance", "listLimit")
COLLISION_HULL_CHECK_PARAMS = ("objects", "collection", "maxVertices", "tolerance", "listLimit")

_CUE_CAP = 5000            # design choice: one call's cues - a feature film's subtitles are about 1,500
_OBJECTS_CAP = 500         # design choice: the objects one audit call names


def _limit(params, tail, default=100):
    n = take_int(params, "listLimit", default=default)
    if not 1 <= n <= 10000:
        raise MifOpError("listLimit is 1-10000, not %d. %s" % (n, tail))
    return n


def _named_objects(params, tail):
    """The objects named by objects [names], each looked up before anything else; None when objects is absent."""
    names = params.get("objects")
    if names is None:
        return None
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names):
        raise MifOpError("objects is a non-empty list of object names. %s" % tail)
    if len(names) != len(set(names)):
        raise MifOpError("objects names an object twice. %s" % tail)
    if len(names) > _OBJECTS_CAP:
        raise MifOpError("objects takes up to %d names a call, not %d. %s" % (_OBJECTS_CAP, len(names), tail))
    out = []
    for n in names:
        try:
            out.append(get_object(n))
        except MifOpError as exc:
            raise MifOpError("%s %s" % (exc, tail))
    return out


def _collection_objects(params, tail):
    """The scene's objects in the collection named (recursive), or None when collection is absent."""
    name = take(params, "collection", kind=str)
    if name is None:
        return None
    sc = bpy.context.scene
    coll = bpy.data.collections.get(name)
    if coll is None and name in (sc.collection.name, "Scene Collection"):
        coll = sc.collection
    if coll is None:
        known = sorted(c.name for c in bpy.data.collections)[:25]
        raise MifOpError("no collection named '%s'. Present: %s. %s" % (name, ", ".join(known) or "(none)", tail))
    in_scene = {o.name for o in sc.objects}
    return [o for o in coll.all_objects if o.name in in_scene]


def _scope_objects(params, tail):
    """(objects, scope): objects named, or a collection's, or the scene's - objects and collection are exclusive."""
    named = _named_objects(params, tail)
    if named is not None and params.get("collection") is not None:
        raise MifOpError("pass objects OR collection, not both. %s" % tail)
    if named is not None:
        return named, "objects"
    coll = _collection_objects(params, tail)
    if coll is not None:
        return coll, "collection"
    return list(bpy.context.scene.objects), "scene"


# ================================================================================================= subtitle files
_TIMING = re.compile(r"^\s*((?:\d+:)?\d{1,2}:\d{1,2}[,.]\d{1,3})\s*-->\s*((?:\d+:)?\d{1,2}:\d{1,2}[,.]\d{1,3})(.*)$")
_TAG = re.compile(r"</?[A-Za-z][^>]*>")      # <i>, </b>, <font color=...>, WebVTT <c.x> <v Name>
_ASS = re.compile(r"\{\\[^}]*\}")             # {\an8} - an ASS override some SRT files carry


def _seconds(stamp):
    """'HH:MM:SS,mmm' / 'MM:SS.mmm' -> seconds, or None when a field is out of range."""
    head, frac = re.split(r"[,.]", stamp)
    parts = [int(x) for x in head.split(":")]
    h, m, s = ([0] + parts) if len(parts) == 2 else parts
    if m > 59 or s > 59:
        return None
    return h * 3600 + m * 60 + s + int(frac.ljust(3, "0")[:3]) / 1000.0


def _stamp(seconds, sep):
    ms = int(round(seconds * 1000.0))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return "%02d:%02d:%02d%s%03d" % (h, m, s, sep, ms)


def _format_of(path, tail):
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".srt", ".vtt"):
        raise MifOpError("file must be an .srt or .vtt path, got '%s'. %s" % (os.path.basename(path), tail))
    return "SRT" if ext == ".srt" else "VTT"


def _parse_cues(text, fmt, tail):
    """(cues [{start, end, text, line}], info) from a subtitle file's text. A timing line that does not parse, a cue that
    ends before it starts and a WebVTT file without its header are refused with the line number; tags are removed and
    counted, WebVTT cue settings and NOTE / STYLE / REGION blocks are skipped and counted."""
    lines = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    info = {"tagsRemoved": 0, "cueSettingsIgnored": 0, "blocksSkipped": 0, "emptyCues": 0}
    i = 0
    if fmt == "VTT":
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines) or not lines[i].startswith("WEBVTT"):
            raise MifOpError("a .vtt file starts with the line WEBVTT; this one does not. %s" % tail)
        while i < len(lines) and lines[i].strip():       # the header block
            i += 1
    cues = []
    while i < len(lines):
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines):
            break
        start_line = i
        block = []
        while i < len(lines) and lines[i].strip():
            block.append(lines[i])
            i += 1
        if fmt == "VTT" and re.match(r"^(NOTE|STYLE|REGION)(\s|$)", block[0]):
            info["blocksSkipped"] += 1
            continue
        k = 0 if "-->" in block[0] else 1
        m = _TIMING.match(block[k]) if k < len(block) else None
        if m is None:
            raise MifOpError("line %d: no timing line 'start --> end' in the cue that starts '%s'. %s"
                             % (start_line + 1, block[0][:60], tail))
        a, b = _seconds(m.group(1)), _seconds(m.group(2))
        if a is None or b is None:
            raise MifOpError("line %d: a timestamp field is out of range (minutes and seconds are 0-59): '%s'. %s"
                             % (start_line + k + 1, block[k].strip(), tail))
        if b <= a:
            raise MifOpError("line %d: the cue ends at %s, not after it starts at %s. %s"
                             % (start_line + k + 1, m.group(2), m.group(1), tail))
        settings = m.group(3).strip() if fmt == "VTT" else ""
        if m.group(3).strip() and not settings:
            info["cueSettingsIgnored"] += 1
        body = []
        for raw in block[k + 1:]:
            cleaned, n1 = _TAG.subn("", raw)
            cleaned, n2 = _ASS.subn("", cleaned)
            info["tagsRemoved"] += n1 + n2
            if fmt == "VTT":
                cleaned = html.unescape(cleaned)
            if cleaned.strip():
                body.append(cleaned.strip())
        if not body:
            info["emptyCues"] += 1
            continue
        cues.append({"start": a, "end": b, "text": "\n".join(body), "line": start_line + 1, "settings": settings})
        if len(cues) > _CUE_CAP:
            raise MifOpError("the file holds more than %d cues - one call's limit. %s" % (_CUE_CAP, tail))
    return cues, info


# WEBVTT CUE SETTINGS ONTO THE STRIP (FOUND 2026-11-29, BUILT 2026-12-02 - they were only counted). W3C WebVTT, "WebVTT
# cue settings": position:X% (with ,line-left|center|line-right) places the cue box across the frame, line:Y% (with
# ,start|center|end) down it from the top, align:start|center|end|left|right the text. A text strip's location is a
# fraction of the frame from its lower left and its alignment anchors the text there, so position -> location x,
# line -> location y = 1 - Y/100 with the line alignment as the vertical anchor (start TOP, center CENTER, end BOTTOM), and
# the position alignment - or, without one, align's own (left/start LEFT, center CENTER, right/end RIGHT, reading left to
# right, this op's choice) - as the box's horizontal anchor, and align as the text's alignment. ONE SETTING OR TWO BY
# BUILD (measured 2026-12-02 on 3.6.23, 4.4.0 and 5.3.0): 3.6 has align_x and align_y, where the anchor IS the text
# alignment; from 4.4 the text's alignment_x is apart from the box's anchor_x and anchor_y. A line given as a line NUMBER, size, vertical and region have no strip setting:
# counted in cueSettingsIgnored, named in cueSettingsIgnoredNames.
_VTT_ALIGN = {"start": "LEFT", "left": "LEFT", "center": "CENTER", "middle": "CENTER", "end": "RIGHT", "right": "RIGHT"}
_VTT_POS_ALIGN = {"line-left": "LEFT", "center": "CENTER", "line-right": "RIGHT"}
_VTT_LINE_ALIGN = {"start": "TOP", "center": "CENTER", "end": "BOTTOM"}
_VTT_PCT = re.compile(r"^(\d+(?:\.\d+)?)%$")


def _vtt_settings(raw):
    """(strip values {location: [x or None, y or None], textAlign, anchorX, anchorY}, ignored names) from one cue's
    settings text. anchorX is the position alignment, else align's (WebVTT's auto position alignment follows align)."""
    out, ignored = {}, []
    loc = [None, None]
    pos_align = None
    for tok in raw.split():
        name, _, value = tok.partition(":")
        head, _, tail = value.partition(",")
        m = _VTT_PCT.match(head)
        if name == "position" and m and float(m.group(1)) <= 100:
            loc[0] = float(m.group(1)) / 100.0
            pos_align = _VTT_POS_ALIGN.get(tail) if tail else None
            if tail and pos_align is None:
                ignored.append("position alignment %s" % tail)
        elif name == "line" and m and float(m.group(1)) <= 100:
            loc[1] = 1.0 - float(m.group(1)) / 100.0
            out["anchorY"] = _VTT_LINE_ALIGN.get(tail or "start", "TOP")
        elif name == "align" and value in _VTT_ALIGN:
            out["textAlign"] = _VTT_ALIGN[value]
        else:
            ignored.append(name or tok)
    if pos_align is not None or out.get("textAlign"):
        out["anchorX"] = pos_align or out["textAlign"]
    if loc != [None, None]:
        out["location"] = loc
    return out, ignored


def _write_cues(path, fmt, cues):
    out = ["WEBVTT", ""] if fmt == "VTT" else []
    sep = "." if fmt == "VTT" else ","
    for n, c in enumerate(cues, 1):
        if fmt == "SRT":
            out.append(str(n))
        text = html.escape(c["text"], quote=False) if fmt == "VTT" else c["text"]
        out += ["%s --> %s" % (_stamp(c["start"], sep), _stamp(c["end"], sep)), text, ""]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out))


def _text_strip_type():
    return getattr(bpy.types, "TextStrip", None) or getattr(bpy.types, "TextSequence")


# ============================================================================================== vse_export_subtitles

def op_vse_export_subtitles(params):
    """Write a scene's sequencer TEXT strips as an .srt or .vtt subtitle file - one cue per strip, timed from the
    scene's first frame - and parse the written file back.

    params:
      file (str, required)    the .srt or .vtt written (the extension decides); overwrite (default true)
      scene (str)             whose sequencer (default as add_strip: on 5.0+ the workspace's sequencer scene)
      channels [int]          only the text strips on these channels (default every channel)
      includeMuted (bool)     default false: a muted strip shows nothing, so it is not a cue
      listLimit (int)         cue rows in the reply (default 100)
    Reply: file, format, fps, cues [{index, strip, channel, startFrame, endFrame, start, end, text}], cueCount,
    skipped [{strip, why}] (muted, empty, outside the scene's range), clipped (strips cut to the range), overlaps (pairs
    of cues shown at once), readBack {cues, matches}, overwrote.
    """
    reject_unknown(params, VSE_EXPORT_SUBTITLES_PARAMS, "vse_export_subtitles", notes={
        "format": "the file's extension decides: .srt or .vtt",
        "offset": "cues are timed from the scene's first frame; set_frame_range moves it",
    })
    from .ops_audio import _all_strips, _fps, _seq_scene, _span   # noqa: PLC0415 - the strip version split
    tail = _WRITTEN
    sc = _seq_scene(params, tail)
    raw = take(params, "file", required=True, kind=str)
    path = os.path.abspath(bpy.path.abspath(raw))
    check_output_path(raw, path, "written")
    fmt = _format_of(path, tail)
    if not os.path.isdir(os.path.dirname(path)):
        raise MifOpError("the folder '%s' does not exist. %s" % (os.path.dirname(path), tail))
    overwrite = take_bool(params, "overwrite", default=True)
    before = file_before(path)
    if before is not None and not overwrite:
        raise MifOpError("'%s' exists and overwrite is false. %s" % (path, tail))
    want = params.get("channels")
    if want is not None and (not isinstance(want, list) or not want or any(
            isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 128 for c in want)):
        raise MifOpError("channels is a list of channel numbers 1-128, not %r. %s" % (want, tail))
    include_muted = take_bool(params, "includeMuted", default=False)
    limit = _limit(params, tail)
    fps = _fps(sc)
    if not fps > 0:
        raise MifOpError("the scene's frame rate is %g - no frame has a time. %s" % (fps, tail))
    ed = sc.sequence_editor
    texts = [s for s in (_all_strips(ed) if ed is not None else []) if s.type == "TEXT"
             and (want is None or int(s.channel) in want)]
    if not texts:
        raise MifOpError("the sequencer of '%s' holds no TEXT strip%s. %s"
                         % (sc.name, " on channel(s) %s" % want if want else "", tail))
    lo, hi = int(sc.frame_start), int(sc.frame_end) + 1
    cues, skipped, clipped = [], [], []
    for st in sorted(texts, key=lambda s: (_span(s)[0], int(s.channel), s.name)):
        a, b = _span(st)
        body = "\n".join(ln.strip() for ln in (st.text or "").splitlines() if ln.strip())
        if st.mute and not include_muted:
            skipped.append({"strip": st.name, "why": "muted"})
        elif not body:
            skipped.append({"strip": st.name, "why": "its text is empty"})
        elif b <= lo or a >= hi:
            skipped.append({"strip": st.name, "why": "outside the scene's range %d-%d" % (lo, hi - 1)})
        else:
            ca, cb = max(a, lo), min(b, hi)
            if (ca, cb) != (a, b):
                clipped.append(st.name)
            cues.append({"strip": st.name, "channel": int(st.channel), "startFrame": ca, "endFrame": cb,
                         "start": round((ca - lo) / fps, 3), "end": round((cb - lo) / fps, 3), "text": body})
    if not cues:
        raise MifOpError("no text strip makes a cue (%s). %s"
                         % ("; ".join("%s: %s" % (s["strip"], s["why"]) for s in skipped[:6]), tail))
    for n, c in enumerate(cues, 1):
        c["index"] = n
    overlaps = [[p["strip"], q["strip"]] for i, p in enumerate(cues) for q in cues[i + 1:i + 8]
                if q["startFrame"] < p["endFrame"]]
    _write_cues(path, fmt, cues)
    with open(path, encoding="utf-8") as fh:
        back, _info = _parse_cues(fh.read(), fmt, "The file was written; reading it back failed.")
    matches = len(back) == len(cues) and all(
        abs(x["start"] - y["start"]) < 5e-4 and abs(x["end"] - y["end"]) < 5e-4 and x["text"] == y["text"]
        for x, y in zip(back, cues))
    return {"file": path, "bytes": os.path.getsize(path), **replaced_fields(before), "scene": sc.name, "format": fmt,
            "fps": round(fps, 6), "sceneStart": lo, "cues": cues[:limit], "cueCount": len(cues),
            "cuesTruncated": len(cues) > limit, "skipped": skipped, "clipped": clipped, "overlaps": overlaps[:limit],
            "readBack": {"cues": len(back), "matches": matches}}


# ============================================================================================== vse_import_subtitles

def _occupied(ed, top_strips, span_of):
    """{channel: [(first, end)]} of every top-level strip."""
    occ = {}
    for s in top_strips(ed):
        occ.setdefault(int(s.channel), []).append(span_of(s))
    return occ


def op_vse_import_subtitles(params):
    """Read an .srt or .vtt subtitle file into the sequencer as TEXT strips - one per cue, at the cue's own frames -
    each cue on the lowest channel at or above channel that is free over its frames.

    params:
      file (str, required)    the .srt or .vtt read (the extension decides the format)
      scene (str)             whose sequencer (default as add_strip)
      channel (int)           the lowest channel a cue goes on (default the channel above every strip the cues
                              overlap in time, so the titles draw over the picture); a cue that overlaps another cue or
                              a strip goes one channel up
      frameOffset (int)       the frame time 0 lands on (default the scene's first frame)
      namePrefix (str)        strips are <prefix>_0001, _0002... (default "Sub")
      fontSize, color [r, g, b, a], location [x, y], alignX   the text style, add_strip's own TEXT settings
      cueSettings (bool)      default true: a WebVTT cue's position, line and align settings set that strip's location,
                              alignX and vertical anchor over the style above (2026-12-02); false ignores them
      listLimit (int)         strip rows in the reply (default 100)
    Reply: scene, file, format, fps, strips [{strip, channel, frameStart, frameEnd, text; with cue settings also
    cueSettings, location, alignX, anchorX, anchorY}], stripCount, channelsUsed, tagsRemoved, cueSettingsApplied (cues whose
    settings set their strip), cueSettingsIgnored (cues with a setting no strip setting holds) and its names, blocksSkipped, emptyCues, readBack (every strip's frames and text as made).
    """
    reject_unknown(params, VSE_IMPORT_SUBTITLES_PARAMS, "vse_import_subtitles", notes={
        "offset": "spelled frameOffset, in frames",
        "name": "strips are named namePrefix_0001, _0002...",
        "text": "the text comes from the file's cues",
    })
    from .ops_audio import _fps, _seq_scene, _span, _top_strips   # noqa: PLC0415 - the strip version split
    from .ops_video import _text_values                            # noqa: PLC0415 - add_strip's TEXT style reader
    tail = _ADDED
    sc = _seq_scene(params, tail)
    raw = take(params, "file", required=True, kind=str)
    path = os.path.abspath(bpy.path.abspath(raw))
    fmt = _format_of(path, tail)
    if not os.path.isfile(path):
        raise MifOpError("no file at '%s'. %s" % (path, tail))
    try:
        with open(path, encoding="utf-8-sig") as fh:
            text = fh.read()
    except UnicodeDecodeError:
        raise MifOpError("'%s' is not UTF-8 text. %s" % (path, tail)) from None
    cues, info = _parse_cues(text, fmt, tail)
    if not cues:
        raise MifOpError("'%s' holds no cue with text. %s" % (path, tail))
    fps = _fps(sc)
    if not fps > 0:
        raise MifOpError("the scene's frame rate is %g - no time has a frame. %s" % (fps, tail))
    offset = take_int(params, "frameOffset", default=int(sc.frame_start))
    if not -1048574 <= offset <= 1048574:
        raise MifOpError("frameOffset %d is outside Blender's frame range. %s" % (offset, tail))
    prefix = take(params, "namePrefix", default="Sub", kind=str)
    if not prefix.strip() or len(prefix) > 40:
        raise MifOpError("namePrefix is 1-40 characters, got %r. %s" % (prefix, tail))
    style = _text_values({k: params[k] for k in ("fontSize", "color", "location", "alignX") if params.get(k) is not None},
                         tail)
    take_float(params, "fontSize")          # read (and range-checked) by _text_values; taken here for the op's own reads
    limit = _limit(params, tail)
    use_settings = take_bool(params, "cueSettings", default=True)
    rna = (getattr(bpy.types, "TextStrip", None) or getattr(bpy.types, "TextSequence")).bl_rna.properties
    split = "anchor_x" in rna                        # 4.4+: the text's alignment apart from the box's anchor
    ax = "alignment_x" if "alignment_x" in rna else "align_x"
    anx = "anchor_x" if split else "align_x"
    any_ = "anchor_y" if "anchor_y" in rna else "align_y"
    per_cue, ignored_names, applied = [], set(), 0
    for c in cues:
        vals, ign = _vtt_settings(c.get("settings") or "") if use_settings else ({}, [])
        if not use_settings and c.get("settings"):
            info["cueSettingsIgnored"] += 1
            ignored_names.add("all (cueSettings false)")
        if ign:
            info["cueSettingsIgnored"] += 1
            ignored_names.update(ign)
        if vals:
            applied += 1
        per_cue.append(vals)
    spans = []
    for c in cues:
        a = offset + int(round(c["start"] * fps))
        b = max(a + 1, offset + int(round(c["end"] * fps)))
        if b > 1048574:
            raise MifOpError("the cue at line %d ends past Blender's last frame. %s" % (c["line"], tail))
        spans.append((a, b))
    ed = sc.sequence_editor
    occ = _occupied(ed, _top_strips, _span) if ed is not None else {}
    lo_all, hi_all = min(a for a, _ in spans), max(b for _, b in spans)
    base = take_int(params, "channel")
    if base is None:
        under = [ch for ch, rows in occ.items() if any(a < hi_all and b > lo_all for a, b in rows)]
        base = max(under) + 1 if under else 1
    if not 1 <= base <= 128:
        raise MifOpError("channel is 1-128, not %d. %s" % (base, tail))
    placed = []
    for c, (a, b) in zip(cues, spans):
        ch = base
        while ch <= 128 and any(x < b and y > a for x, y in occ.get(ch, [])):
            ch += 1
        if ch > 128:
            raise MifOpError("the cue at line %d (frames %d-%d) finds no free channel from %d to 128. %s"
                             % (c["line"], a, b - 1, base, tail))
        occ.setdefault(ch, []).append((a, b))
        placed.append((c, a, b, ch))
    ed = sc.sequence_editor_create()
    coll = _top_strips(ed)
    fn = coll.bl_rna.functions["new_effect"]
    made = []
    try:
        for n, (c, a, b, ch) in enumerate(placed, 1):
            kw = {"length": b - a} if "length" in fn.parameters else {"frame_end": b}
            st = coll.new_effect(name="%s_%04d" % (prefix, n), type="TEXT", channel=ch, frame_start=a, **kw)
            made.append(st)
            st.text = c["text"]
            for attr, value in style.items():
                setattr(st, attr, value)
            cue = per_cue[n - 1]
            if cue.get("location"):
                st.location = [st.location[k] if v is None else v for k, v in enumerate(cue["location"])]
            if cue.get("anchorX"):
                setattr(st, anx, cue["anchorX"])
            if split and cue.get("textAlign"):
                setattr(st, ax, cue["textAlign"])
            if cue.get("anchorY"):
                setattr(st, any_, cue["anchorY"])
    except (RuntimeError, TypeError, ValueError) as exc:
        for st in made:
            coll.remove(st)
        raise MifOpError("Blender would not make text strip %d: %s. The strips made were removed again; %s"
                         % (len(made) + 1, exc, tail)) from None
    rows = []
    for st, (c, a, b, ch) in zip(made, placed):
        fa, fb = _span(st)
        row = {"strip": st.name, "channel": int(st.channel), "frameStart": fa, "frameEnd": fb,
               "text": st.text, "asCued": (fa, fb, int(st.channel), st.text) == (a, b, ch, c["text"])}
        if c.get("settings"):
            row["cueSettings"] = c["settings"]
            row["location"] = [round(float(v), 6) for v in st.location]
            row["alignX"] = getattr(st, ax)
            row["anchorX"] = getattr(st, anx)
            row["anchorY"] = getattr(st, any_)
        rows.append(row)
    return {"scene": sc.name, "file": path, "format": fmt, "fps": round(fps, 6), "frameOffset": offset,
            "strips": rows[:limit], "stripCount": len(rows), "stripsTruncated": len(rows) > limit,
            "channelsUsed": sorted({r["channel"] for r in rows}), "baseChannel": base, **info,
            "cueSettingsApplied": applied, "cueSettingsIgnoredNames": sorted(ignored_names) or None,
            "readBack": {"strips": len(rows), "matches": all(r["asCued"] for r in rows)},
            "requestedName": prefix}


# ================================================================================================= vse_audio_ducking

def _volume_curve(sc, st):
    from .ops_anim import _fcurves      # noqa: PLC0415 - the slotted-action accessor (4.4+ layers)
    path = st.path_from_id("volume")
    return path, next((fc for fc in _fcurves(sc) if fc.data_path == path), None)


def op_vse_audio_ducking(params):
    """Key a music strip's volume down under dialogue: the voice strips' spans merged where the ramps would meet, the
    level dropped by duckDb over attack frames before each span and raised again over release frames after it - and
    the curve evaluated back at every span.

    params:
      music (str | [str], required)   the SOUND strip(s) to duck
      voice [str]                     the strips whose frames the music ducks under (any strip type)
      voiceChannels [int]             or every top-level strip on these channels; voice and voiceChannels add up
      scene (str)                     whose sequencer (default as add_strip)
      duckDb (float)                  the drop, -60 to -0.1 dB (default -12, a design choice: speech over a bed)
      attack / release (int)          frames the level takes to go down before a span / back up after it (default a
                                      quarter and a half of a second at the scene's rate, a design choice)
      replace (bool)                  default false: a music strip already keyed on volume (fades) is refused; true
                                      deletes its volume keys first
      includeMuted (bool)             default false: a muted voice strip plays nothing, so it ducks nothing
    Reply: duckDb, attack, release, spans [{from, to, voices}], music [{strip, baseVolume, duckedVolume, dataPath,
    keys [[frame, volume]], spansDucked, check [{frame, expect, value}], matches, keysReplaced}].
    """
    reject_unknown(params, VSE_AUDIO_DUCKING_PARAMS, "vse_audio_ducking", notes={
        "strip": "spelled music (the strips ducked) - the dialogue is voice or voiceChannels",
        "db": "spelled duckDb",
        "fade": "spelled attack / release, in frames",
    })
    from .ops_audio import _fps, _seq_scene, _span, _top_strips   # noqa: PLC0415 - the strip version split
    from .ops_video import _find_strip                             # noqa: PLC0415 - one strip lookup, metas included
    tail = _CHANGED
    sc = _seq_scene(params, tail)
    raw_music = params.get("music")
    if isinstance(raw_music, str):
        raw_music = [raw_music]
    if not isinstance(raw_music, list) or not raw_music or any(not isinstance(n, str) or not n for n in raw_music):
        raise MifOpError("music is a strip name or a list of them (the sound strips to duck). %s" % tail)
    if len(set(raw_music)) != len(raw_music):
        raise MifOpError("music names a strip twice. %s" % tail)
    music = [_find_strip(sc, n, tail, "music") for n in raw_music]
    for st in music:
        if st.type != "SOUND":
            raise MifOpError("'%s' is a %s strip - only a SOUND strip has a volume to duck. %s" % (st.name, st.type, tail))
    voice_names = params.get("voice")
    if voice_names is not None and (not isinstance(voice_names, list) or not voice_names
                                    or any(not isinstance(n, str) or not n for n in voice_names)):
        raise MifOpError("voice is a list of strip names. %s" % tail)
    chans = params.get("voiceChannels")
    if chans is not None and (not isinstance(chans, list) or not chans or any(
            isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 128 for c in chans)):
        raise MifOpError("voiceChannels is a list of channel numbers 1-128, not %r. %s" % (chans, tail))
    if voice_names is None and chans is None:
        raise MifOpError("pass voice [strip names] or voiceChannels [numbers] - the dialogue the music ducks under. %s"
                         % tail)
    duck_db = take_float(params, "duckDb", default=-12.0)
    if not -60.0 <= duck_db <= -0.1:
        raise MifOpError("duckDb is -60 to -0.1 dB, not %g. %s" % (duck_db, tail))
    fps = _fps(sc)
    attack = take_int(params, "attack", default=max(1, int(round(fps * 0.25))))
    release = take_int(params, "release", default=max(1, int(round(fps * 0.5))))
    for key, v in (("attack", attack), ("release", release)):
        if not 1 <= v <= 100000:
            raise MifOpError("%s is 1 or more frames, not %d. %s" % (key, v, tail))
    replace = take_bool(params, "replace", default=False)
    include_muted = take_bool(params, "includeMuted", default=False)
    music_names = {st.name for st in music}
    voices = [_find_strip(sc, n, tail, "voice") for n in voice_names or []]
    if chans is not None:
        have = {v.name for v in voices}
        voices += [s for s in _top_strips(sc.sequence_editor) if int(s.channel) in chans and s.name not in have
                   and s.name not in music_names]
    clash = sorted(v.name for v in voices if v.name in music_names)
    if clash:
        raise MifOpError("%s is named as both music and voice. %s" % (", ".join(clash), tail))
    playing = [v for v in voices if include_muted or not v.mute]
    if not playing:
        raise MifOpError("no voice strip plays (%d named, all muted or none on those channels). %s"
                         % (len(voices), tail))
    spans = []
    for v in sorted(playing, key=lambda s: _span(s)):
        a, b = _span(v)
        if spans and a - attack <= spans[-1]["to"] + release:
            spans[-1]["to"] = max(spans[-1]["to"], b)
            spans[-1]["voices"].append(v.name)
        else:
            spans.append({"from": a, "to": b, "voices": [v.name]})
    plans = []
    for st in music:
        m0, m1 = _span(st)
        path, curve = _volume_curve(sc, st)
        if curve is not None and len(curve.keyframe_points) and not replace:
            raise MifOpError("'%s' already has %d volume key(s) (fades or an earlier duck) - pass replace true to delete "
                             "them first. %s" % (st.name, len(curve.keyframe_points), tail))
        base = float(st.volume)
        ducked = base * 10.0 ** (duck_db / 20.0)
        pts = {}
        hit = []
        for sp in spans:
            a, b = sp["from"], sp["to"]
            if b <= m0 or a >= m1:
                continue
            hit.append(sp)
            for f, v in ((a - attack, base), (a, ducked), (b, ducked), (b + release, base)):
                pts[f] = v

        def level(f, base=base, ducked=ducked, hit=hit):
            for sp in hit:
                a, b = sp["from"], sp["to"]
                if a <= f <= b:
                    return ducked
                if a - attack < f < a:
                    return base + (ducked - base) * (f - (a - attack)) / attack
                if b < f < b + release:
                    return ducked + (base - ducked) * (f - b) / release
            return base
        last = m1 - 1
        keys = {f: v for f, v in pts.items() if m0 <= f <= last}
        if hit and min(pts) < m0:
            keys[m0] = level(m0)
        if hit and max(pts) > last:
            keys[last] = level(last)
        plans.append({"strip": st, "base": base, "ducked": ducked, "keys": sorted(keys.items()), "hit": hit,
                      "level": level, "old": len(curve.keyframe_points) if curve is not None else 0})
    if not any(pl["hit"] for pl in plans):
        raise MifOpError("no voice span overlaps %s in time. %s" % (", ".join(sorted(music_names)), tail))
    out_music = []
    for pl in plans:
        st = pl["strip"]
        path, curve = _volume_curve(sc, st)
        if curve is not None and pl["old"]:
            for f in sorted({float(kp.co[0]) for kp in curve.keyframe_points}):
                st.keyframe_delete("volume", frame=f)
        for f, v in pl["keys"]:
            st.volume = v
            st.keyframe_insert("volume", frame=f)
        st.volume = pl["base"]
        path, curve = _volume_curve(sc, st)
        rows, check = [], []
        if curve is not None:
            for kp in curve.keyframe_points:
                kp.interpolation = "LINEAR"
            curve.update()
            rows = [[round(float(kp.co[0]), 4), round(float(kp.co[1]), 6)] for kp in curve.keyframe_points]
            m0, m1 = _span(st)
            probes = [max(m0, min(m1 - 1, (sp["from"] + sp["to"]) // 2)) for sp in pl["hit"]]
            for x, y in zip(pl["hit"], pl["hit"][1:]):
                probes.append((x["to"] + y["from"]) // 2)
            for f in probes:
                check.append({"frame": f, "expect": round(pl["level"](f), 6), "value": round(float(curve.evaluate(f)), 6)})
        out_music.append({"strip": st.name, "baseVolume": round(pl["base"], 6), "duckedVolume": round(pl["ducked"], 6),
                          "dataPath": path, "keys": rows, "spansDucked": len(pl["hit"]), "keysReplaced": pl["old"],
                          "check": check,
                          "matches": bool(check) and all(abs(c["expect"] - c["value"]) < 1e-4 for c in check)})
    return {"scene": sc.name, "duckDb": duck_db, "attack": attack, "release": release, "fps": round(fps, 6),
            "spans": spans, "spanCount": len(spans), "music": out_music}


# ============================================================================================== modifier_order_audit
# The rules. Each pair (upper, lower) is a modifier above another in the stack (evaluated first).
_GENERATORS = frozenset({"SUBSURF", "MULTIRES", "REMESH", "DECIMATE", "BEVEL", "SOLIDIFY", "ARRAY", "MIRROR", "SCREW",
                         "SKIN", "WELD", "BOOLEAN", "EDGE_SPLIT", "TRIANGULATE", "WIREFRAME", "BUILD", "MASK"})
# A deform bound to the cage's vertices - by index (Hook), by a bind (Mesh / Surface / Laplacian Deform): below a modifier
# that makes new geometry it acts on the new mesh. Measured on 3.6.23-5.0.1: a Hook on vertex 0 of a cube below a level-1
# Subdivision Surface moves 1 of the 26 vertices; above it, 25 move (the cage is pulled and smoothed).
_BOUND_DEFORMS = frozenset({"HOOK", "MESH_DEFORM", "SURFACE_DEFORM", "LAPLACIANDEFORM"})
# A weight deform below a subdivision gives the same shape for the cage's vertices at the cost of deforming every
# generated vertex - a cost, not a break.
_WEIGHT_DEFORMS = frozenset({"ARMATURE", "LATTICE"})
_MULTIPLIERS = frozenset({"SUBSURF", "MULTIRES", "REMESH"})
_SIMS = frozenset({"CLOTH", "SOFT_BODY", "COLLISION"})
_SIM_DEFORMS = frozenset({"ARMATURE", "LATTICE", "HOOK", "CURVE", "MESH_DEFORM", "SURFACE_DEFORM", "LAPLACIANDEFORM"})
# Measured: on 5.2.1 a Subdivision Surface below a Weighted Normal leaves the mesh with no custom normals; on 3.6.23-5.0.1
# it interpolates them over the new faces.
_NORMAL_BREAKERS = frozenset({"SUBSURF", "MULTIRES", "REMESH", "DECIMATE", "BEVEL", "SOLIDIFY", "WELD", "SCREW",
                              "SKIN", "TRIANGULATE", "BOOLEAN"})
_RULES = {
    "boundDeformAfterGenerate": ("breaks", "%s binds or indexes the cage's vertices; below %s it acts on the generated "
                                           "mesh instead (a hook pulls one vertex of the dense mesh, a mesh deform's "
                                           "bind no longer matches)"),
    "weightDeformAfterSubdivide": ("cost", "%s below %s gives the same shape but deforms every generated vertex - "
                                           "deform the cage, then subdivide"),
    "simulationBeforeDeform": ("breaks", "%s above %s simulates (or collides with) the shape before it is deformed, "
                                         "so it sees the rest pose"),
    "weightedNormalBeforeTopology": ("shading", "%s above %s: the custom normals it writes are interpolated over, or "
                                                "dropped from, the faces the later modifier makes"),
    "triangulateBeforeSubdivide": ("topology", "%s above %s subdivides triangles: more vertices and pinched poles "
                                               "than the quads would give"),
}


# the rules whose sentence names the lower modifier first - it is the one moved up to fix them
_LOWER_FIRST = frozenset({"boundDeformAfterGenerate", "weightDeformAfterSubdivide"})


# the object types whose modifier stack evaluates (an Empty, a camera or a light carries an empty one)
_STACK_TYPES = frozenset({"MESH", "CURVE", "SURFACE", "FONT", "LATTICE", "CURVES", "POINTCLOUD", "VOLUME"})


def _live(m):
    return bool(m.show_viewport or m.show_render)


def op_modifier_order_audit(params):
    """Find modifier stacks whose order changes the result: a hook or mesh deform below a modifier that makes new
    geometry, an armature below a subdivision, a cloth or collision above the deform it should see, weighted normals
    before a topology change, a triangulate before a subdivision. Read-only.

    params:
      objects [str]        the objects to read (default every object in the scene with two or more modifiers)
      collection (str)     or every object in this collection (recursive)
      listLimit (int)      finding rows listed (default 100)
    A modifier off in both viewport and render is skipped. Each finding names the upper and lower modifier with their
    stack indices, a severity (breaks, cost, shading, topology), why, and the set_modifier move that fixes it.
    Reply: objectsRead, findings [{rule, severity, object, upper, lower, why, fix}], findingCount, byRule,
    objectsWithFindings, cageVertices / evaluatedVertices per object with a finding, skippedDisabled, clean.
    """
    reject_unknown(params, MODIFIER_ORDER_AUDIT_PARAMS, "modifier_order_audit", notes={
        "object": "spelled objects, a list",
        "fix": "read-only - set_modifier index or move reorders a stack",
    })
    tail = _MEASURED
    objs, scope = _scope_objects(params, tail)
    limit = _limit(params, tail)
    if scope == "objects":
        bad = ["%s (%s)" % (o.name, o.type) for o in objs if o.type not in _STACK_TYPES]
        if bad:
            raise MifOpError("%s has no modifier stack. %s" % (", ".join(bad), tail))
    pool = [o for o in objs if o.type in _STACK_TYPES and (scope == "objects" or len(o.modifiers) >= 2)]
    findings, skipped, counts = [], [], {}
    dg = bpy.context.evaluated_depsgraph_get()
    for o in pool:
        stack = list(o.modifiers)
        skipped += ["%s/%s" % (o.name, m.name) for m in stack if not _live(m)]
        live = [(i, m) for i, m in enumerate(stack) if _live(m)]
        own = []
        for j, (jj, low) in enumerate(live):
            above = live[:j]

            def first(types, above=above):
                return next(((i, m) for i, m in above if m.type in types), None)
            hits = []
            if low.type in _BOUND_DEFORMS:
                hits.append(("boundDeformAfterGenerate", first(_GENERATORS)))
            if low.type in _WEIGHT_DEFORMS:
                hits.append(("weightDeformAfterSubdivide", first(_MULTIPLIERS)))
            if low.type in _SIM_DEFORMS:
                hits.append(("simulationBeforeDeform", first(_SIMS)))
            if low.type in _NORMAL_BREAKERS and not (low.type == "TRIANGULATE" and getattr(low, "keep_custom_normals",
                                                                                            False)):
                hits.append(("weightedNormalBeforeTopology", first({"WEIGHTED_NORMAL"})))
            if low.type in ("SUBSURF", "MULTIRES"):
                hits.append(("triangulateBeforeSubdivide", first({"TRIANGULATE"})))
            for rule, up in hits:
                if up is None:
                    continue
                ui, um = up
                sev, why = _RULES[rule]
                lower_first = rule in _LOWER_FIRST
                lo_txt, up_txt = "%s '%s'" % (low.type, low.name), "%s '%s'" % (um.type, um.name)
                fix = ("set_modifier object '%s' modifier '%s' index %d" % (o.name, low.name, ui) if lower_first
                       else "set_modifier object '%s' modifier '%s' index %d" % (o.name, um.name, jj))
                own.append({"rule": rule, "severity": sev, "object": o.name,
                            "upper": {"name": um.name, "type": um.type, "index": ui},
                            "lower": {"name": low.name, "type": low.type, "index": jj},
                            "why": why % ((lo_txt, up_txt) if lower_first else (up_txt, lo_txt)), "fix": fix})
                counts[rule] = counts.get(rule, 0) + 1
        if own and o.type == "MESH":
            ev = o.evaluated_get(dg)
            n_eval = len(ev.data.vertices) if getattr(ev, "data", None) is not None else None
            for f in own:
                f["cageVertices"] = len(o.data.vertices)
                f["evaluatedVertices"] = n_eval
        findings += own
    with_findings = sorted({f["object"] for f in findings})
    return {"scope": scope, "objectsRead": len(pool), "findings": findings[:limit], "findingCount": len(findings),
            "findingsTruncated": len(findings) > limit, "byRule": dict(sorted(counts.items())),
            "objectsWithFindings": with_findings, "skippedDisabled": skipped[:limit], "clean": not findings}


# ================================================================================================== lod_chain_report
_LOD_SUFFIX = re.compile(r"^(.*)_LOD(\d+)$")


def _eval_counts(o, dg):
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        tris = sum(len(p.vertices) - 2 for p in me.polygons)
        return tris, len(me.vertices)
    finally:
        ev.to_mesh_clear()


def _lod_chains(objs):
    """[(base, group Empty or None, [(lod index, object)])] of every chain the objects belong to - an FBX LodGroup
    Empty's mesh children (build_lod_chain's layout), else <base>_LOD<n> meshes with <base> itself as LOD0 when no
    <base>_LOD0 exists."""
    from .ops_handoff import _lod_group, _lod_index    # noqa: PLC0415 - the hand-off's own chain rules
    scene_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    chains, seen = [], set()
    groups = {}
    for o in objs:
        g = o if (o.type == "EMPTY" and o.get("fbx_type") == "LodGroup") else (_lod_group(o) if o.type == "MESH" else None)
        if g is not None:
            groups[g.name] = g
    for gname in sorted(groups):
        g = groups[gname]
        kids = sorted((k for k in g.children if k.type == "MESH"), key=lambda k: (_lod_index(k), k.name))
        if kids:
            base = gname[:-len("_LODGroup")] if gname.endswith("_LODGroup") else gname
            chains.append((base, g, [(_lod_index(k), k) for k in kids]))
            seen.update(k.name for k in kids)
    by_base = {}
    for o in scene_meshes:
        if o.name in seen:
            continue
        m = _LOD_SUFFIX.match(o.name)
        if m:
            by_base.setdefault(m.group(1), []).append((int(m.group(2)), o))
    wanted = {o.name for o in objs}
    for base in sorted(by_base):
        levels = by_base[base]
        lod0 = bpy.data.objects.get(base)
        if lod0 is not None and lod0.type == "MESH" and lod0.name not in seen and not any(i == 0 for i, _ in levels):
            levels.append((0, lod0))
        levels.sort(key=lambda t: (t[0], t[1].name))
        if len(levels) < 2 or not any(o.name in wanted for _i, o in levels):
            continue
        chains.append((base, None, levels))
        seen.update(o.name for _i, o in levels)
    return chains


def _matrix_gap(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(4) for j in range(4))


def op_lod_chain_report(params):
    """Report each LOD chain - an FBX LodGroup Empty's levels or <name>_LOD<n> meshes beside <name> - with each level's
    triangles and ratio to the one before, and the levels that skip an index, do not reduce, or differ from LOD0 in
    materials, UV maps, transform or rig. Read-only.

    params:
      objects [str]               the chains these objects (a level, or a LodGroup Empty) belong to (default every
                                  chain in the scene)
      collection (str)            or the chains of this collection's objects
      maxRatio (float)            a level holding more than this share of the previous level's triangles is
                                  notReducing (default 0.75, a design choice; 1 or more is a level that grows)
      transformTolerance (float)  the largest world-matrix entry difference from LOD0 still the same place
                                  (default 0.0001)
      listLimit (int)             chains listed (default 100)
    Reply: chains [{base, group, levels [{object, lod, triangles, vertices, ratio, ratioToLod0, materials, uvMaps,
    rig}], findings [{kind, object, detail}]}], chainCount, findingCount, byKind, clean.
    """
    reject_unknown(params, LOD_CHAIN_REPORT_PARAMS, "lod_chain_report", notes={
        "object": "spelled objects, a list",
        "ratio": "spelled maxRatio",
        "screenSize": "Blender stores no LOD screen size; the engine's import sets it",
    })
    tail = _MEASURED
    objs, scope = _scope_objects(params, tail)
    max_ratio = take_float(params, "maxRatio", default=0.75)
    if not 0.01 <= max_ratio <= 1.0:
        raise MifOpError("maxRatio is 0.01-1, not %g. %s" % (max_ratio, tail))
    tol = take_float(params, "transformTolerance", default=1e-4)
    if not 0.0 <= tol <= 1.0:
        raise MifOpError("transformTolerance is 0-1, not %g. %s" % (tol, tail))
    limit = _limit(params, tail)
    chains = _lod_chains(objs)
    if scope == "objects":
        inside = set()
        for _b, g, lv in chains:
            inside.update(o.name for _i, o in lv)
            if g is not None:
                inside.add(g.name)
        loose = [o.name for o in objs if o.name not in inside]
        if loose:
            raise MifOpError("%s is in no LOD chain (an FBX LodGroup Empty's child, or <name>_LOD<n> beside <name>). %s"
                             % (", ".join(loose), tail))
    from .ops_handoff import _rig_of     # noqa: PLC0415 - the hand-off's skinned-mesh rule
    dg = bpy.context.evaluated_depsgraph_get()
    rows, total, kinds = [], 0, {}
    for base, g, levels in chains:
        lv_rows, findings = [], []

        def find(kind, obj, detail, findings=findings):
            findings.append({"kind": kind, "object": obj, "detail": detail})
            kinds[kind] = kinds.get(kind, 0) + 1
        for idx, o in levels:
            tris, verts = _eval_counts(o, dg)
            rig = _rig_of(o)
            lv_rows.append({"object": o.name, "lod": idx, "triangles": tris, "vertices": verts,
                            "materials": [s.material.name if s.material else None for s in o.material_slots],
                            "uvMaps": [u.name for u in o.data.uv_layers], "rig": rig.name if rig else None})
        l0 = lv_rows[0]
        mw0 = levels[0][1].matrix_world
        idxs = [r["lod"] for r in lv_rows]
        if idxs[0] != 0:
            find("noLod0", l0["object"], "the chain's lowest level is LOD%d" % idxs[0])
        dup = sorted({i for i in idxs if idxs.count(i) > 1})
        if dup:
            find("duplicateLevel", None, "more than one object is LOD %s" % ", ".join(str(i) for i in dup))
        gaps = [i for i in range(idxs[0], idxs[-1] + 1) if i not in idxs]
        if gaps:
            find("missingLevel", None, "no LOD%s between LOD%d and LOD%d - an importer numbers the levels it finds"
                 % (", LOD".join(str(i) for i in gaps), idxs[0], idxs[-1]))
        prev = None
        for r, (_i, o) in zip(lv_rows, levels):
            r["ratio"] = round(r["triangles"] / prev["triangles"], 4) if prev and prev["triangles"] else None
            r["ratioToLod0"] = round(r["triangles"] / l0["triangles"], 4) if l0["triangles"] else None
            if r["ratio"] is not None and r["ratio"] > max_ratio:
                find("notReducing", r["object"], "%d triangles, %.4g of %s's %d (maxRatio %g)%s"
                     % (r["triangles"], r["ratio"], prev["object"], prev["triangles"], max_ratio,
                        " - it grows" if r["ratio"] >= 1 else ""))
            if r is not l0:
                if sorted(m or "" for m in r["materials"]) != sorted(m or "" for m in l0["materials"]):
                    find("materialsDiffer", r["object"], "materials %s, LOD0 %s" % (r["materials"], l0["materials"]))
                if r["uvMaps"] != l0["uvMaps"]:
                    find("uvMapsDiffer", r["object"], "UV maps %s, LOD0 %s" % (r["uvMaps"], l0["uvMaps"]))
                gap = _matrix_gap(o.matrix_world, mw0)
                if gap > tol:
                    find("transformDiffers", r["object"], "its world matrix differs from LOD0's by up to %.6g" % gap)
                if r["rig"] != l0["rig"]:
                    find("rigDiffers", r["object"], "deformed by %s, LOD0 by %s" % (r["rig"], l0["rig"]))
            prev = r
        total += len(findings)
        rows.append({"base": base, "group": g.name if g is not None else None, "levels": lv_rows,
                     "findings": findings, "clean": not findings})
    return {"scope": scope, "chains": rows[:limit], "chainCount": len(rows), "chainsTruncated": len(rows) > limit,
            "findingCount": total, "byKind": dict(sorted(kinds.items())), "maxRatio": max_ratio,
            "clean": total == 0}


# ============================================================================================== collision_hull_check
_SPHERE_SLACK = 0.05       # design choice: a USP_ hull's vertices within 5% of their mean distance from the centre


def _hull_source(hull, prefix):
    """The render mesh a hull names: UCX_<name> or UCX_<name>_<nn> - the longest name that is a mesh in the file."""
    rest = hull.name[len(prefix):]
    cands = [rest]
    m = re.match(r"^(.*)_\d+$", rest)
    if m:
        cands.append(m.group(1))
    for c in cands:
        o = bpy.data.objects.get(c)
        if o is not None and o.type == "MESH":
            return o
    return None


def _world_planes(hull, me):
    """World-space face planes of a hull's evaluated mesh (ops_mesh._face_planes), and its world span."""
    from .ops_mesh import _face_planes      # noqa: PLC0415 - the hull audit's own plane builder
    mw = hull.matrix_world
    nm = mw.to_3x3().inverted_safe().transposed()
    verts = [mw @ v.co for v in me.vertices]
    if not verts:
        return [], 1.0
    span = max((max(v[i] for v in verts) - min(v[i] for v in verts)) for i in range(3)) or 1.0
    faces = []
    for p in me.polygons:
        n = nm @ p.normal
        faces.append(([tuple(verts[i]) for i in p.vertices], tuple(n)))
    return _face_planes(faces), span


def op_collision_hull_check(params):
    """Check UCX_ / UBX_ / USP_ / UCP_ collision meshes: each closed and convex (create_collision_hull's own audit),
    within the vertex limit, a box or a sphere where its prefix says so, naming a render mesh that exists - and how
    many of that mesh's vertices lie outside every one of its hulls. Read-only.

    params:
      objects [str]        the hulls to check (default every mesh in the scene named with one of the four prefixes)
      collection (str)     or the hulls in this collection
      maxVertices (int)    a convex hull's vertex limit (default 255, the limit create_collision_hull holds to)
      tolerance (float)    metres a source vertex may stand outside its hulls and count as covered (default 0.001)
      listLimit (int)      rows listed per list (default 100)
    Reply: hulls [{object, prefix, source, vertices, faces, audit, failures, withinVertexLimit, shape}], sources
    [{source, hulls, vertices, verticesOutside, worstOutsideM, covered}], findings [{kind, object, detail}],
    findingCount, byKind, clean.
    """
    reject_unknown(params, COLLISION_HULL_CHECK_PARAMS, "collision_hull_check", notes={
        "object": "spelled objects, a list",
        "make": "read-only - create_collision_hull makes a hull",
    })
    from .ops_handoff import _HULL_PREFIXES                                         # noqa: PLC0415
    from .ops_mesh import (_CONVEX_SLACK, _UE_HULL_VERT_LIMIT, _hull_audit,        # noqa: PLC0415 - one hull audit
                           _hull_failures, _past_plane_worst)
    import numpy as np                                                              # noqa: PLC0415 - bundled on every build
    tail = _MEASURED
    objs, scope = _scope_objects(params, tail)
    max_v = take_int(params, "maxVertices", default=_UE_HULL_VERT_LIMIT)
    if not 4 <= max_v <= 100000:
        raise MifOpError("maxVertices is 4-100000, not %d. %s" % (max_v, tail))
    tol = take_float(params, "tolerance", default=0.001)
    if not 0.0 <= tol <= 10.0:
        raise MifOpError("tolerance is 0-10 m, not %g. %s" % (tol, tail))
    limit = _limit(params, tail)
    if scope == "objects":
        bad = [o.name for o in objs if o.type != "MESH" or not o.name.startswith(_HULL_PREFIXES)]
        if bad:
            raise MifOpError("%s is not a mesh named %s. %s" % (", ".join(bad), " / ".join(_HULL_PREFIXES), tail))
    hulls = [o for o in objs if o.type == "MESH" and o.name.startswith(_HULL_PREFIXES)]
    if not hulls:
        raise MifOpError("no mesh named %s in the %s. %s" % (" / ".join(_HULL_PREFIXES), scope, tail))
    dg = bpy.context.evaluated_depsgraph_get()
    rows, findings, kinds, by_source = [], [], {}, {}

    def find(kind, obj, detail):
        findings.append({"kind": kind, "object": obj, "detail": detail})
        kinds[kind] = kinds.get(kind, 0) + 1
    for h in sorted(hulls, key=lambda o: o.name):
        prefix = next(p for p in _HULL_PREFIXES if h.name.startswith(p))
        ev = h.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            audit = _hull_audit(me)
            failures = _hull_failures(audit)
            planes, span = _world_planes(h, me)
            shape = None
            if prefix == "UBX_":
                shape = {"box": audit["vertices"] == 8 and audit["faces"] == 6 and not failures}
                if not shape["box"]:
                    find("notABox", h.name, "%d vertices and %d faces - a UBX_ box is 8 and 6, closed and convex"
                         % (audit["vertices"], audit["faces"]))
            elif prefix == "USP_" and me.vertices:
                c = [sum(v.co[i] for v in me.vertices) / len(me.vertices) for i in range(3)]
                ds = [math.dist(v.co, c) for v in me.vertices]
                mean = sum(ds) / len(ds)
                spread = (max(ds) - min(ds)) / mean if mean > 0 else 0.0
                shape = {"sphere": spread <= 2 * _SPHERE_SLACK, "radiusSpread": round(spread, 4)}
                if not shape["sphere"]:
                    find("notASphere", h.name, "its vertices lie %.3g to %.3g from their centre - not a sphere"
                         % (min(ds), max(ds)))
        finally:
            ev.to_mesh_clear()
        if failures:
            find("notASoundHull", h.name, "; ".join(failures))
        within = audit["vertices"] <= max_v
        if not within:
            find("overVertexLimit", h.name, "%d vertices, over %d" % (audit["vertices"], max_v))
        src = _hull_source(h, prefix)
        if src is None:
            find("noSource", h.name, "no mesh named '%s' (or without its _<nn> suffix) - the hull belongs to nothing"
                 % h.name[len(prefix):])
        else:
            by_source.setdefault(src.name, []).append((h, planes, span, not failures))
        rows.append({"object": h.name, "prefix": prefix, "source": src.name if src else None,
                     "vertices": audit["vertices"], "faces": audit["faces"], "audit": audit, "failures": failures,
                     "withinVertexLimit": within, "shape": shape})
    sources = []
    for sname in sorted(by_source):
        src = bpy.data.objects[sname]
        hs = by_source[sname]
        ev = src.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            mw = src.matrix_world
            pts = [tuple(mw @ v.co) for v in me.vertices]
        finally:
            ev.to_mesh_clear()
        # per vertex: how far past its nearest hull it stands - the least, over this source's hulls, of how far past
        # that hull's farthest plane it is (_past_plane_worst; numpy since 1.5.5, it was every vertex x every face in Python)
        best = None
        for _h, planes, span, _ok in hs:
            far = _past_plane_worst(pts, planes, max(_CONVEX_SLACK * span, 1e-7))
            best = far if best is None else np.minimum(best, far)
        outside = int((best > tol).sum()) if best is not None and len(best) else 0
        worst = float(best.max()) if best is not None and len(best) else 0.0
        unsound = [h.name for h, _p, _s, ok in hs if not ok]
        covered = outside == 0
        if not covered:
            find("sourceNotCovered", sname, "%d of %d vertices lie outside every hull of it, the farthest %.4g m"
                 % (outside, len(pts), worst))
        sources.append({"source": sname, "hulls": [h.name for h, _p, _s, _ok in hs], "vertices": len(pts),
                        "verticesOutside": outside, "worstOutsideM": round(worst, 6), "covered": covered,
                        "coverageNote": ("measured against %s, which failed the hull audit" % ", ".join(unsound))
                        if unsound else None})
    return {"scope": scope, "maxVertices": max_v, "tolerance": tol, "hulls": rows[:limit], "hullCount": len(rows),
            "hullsTruncated": len(rows) > limit, "sources": sources[:limit], "findings": findings[:limit],
            "findingCount": len(findings), "byKind": dict(sorted(kinds.items())), "clean": not findings}


OPS = {
    "vse_export_subtitles": op_vse_export_subtitles,
    "vse_import_subtitles": op_vse_import_subtitles,
    "vse_audio_ducking": op_vse_audio_ducking,
    "modifier_order_audit": op_modifier_order_audit,
    "lod_chain_report": op_lod_chain_report,
    "collision_hull_check": op_collision_hull_check,
}
