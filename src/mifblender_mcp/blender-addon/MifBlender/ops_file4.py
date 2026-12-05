"""Files and data the .blend carries or hands on as plain data: an EXR's layers read off its header (list_exr_layers),
the fake user set on datablocks by kind and name (set_fake_user), internal text blocks (text_block), colour palettes
(palette_edit), a pose as JSON (pose_json), an action's curves as JSON (action_json) and a layout of placed objects as
JSON (layout_json). 2026-11-29.

WHAT THIS IS FOR. Each is data that travels: a render's multilayer EXR whose layers a compositor or another program must
name, a material or node group kept through a save with nothing using it, a note or a settings block kept inside the
.blend, a palette a painter picks from, a pose or a clip carried to another rig or another program, a set dressing
placed again in another file or by an engine's placement script.

UNITS AND SPACES.
  list_exr_layers   the EXR's own: pixel windows in pixels (inclusive corners, as the file stores them), pixel types
                    UINT / HALF / FLOAT as the file names them.
  palette_edit      a palette colour's own space, which MOVED: PaletteColor.color is COLOR_GAMMA (display sRGB) on 3.6,
                    4.2 and 4.4 and COLOR (scene linear) on 5.0 and 5.2 (measured, bl_rna subtype, all five). Colours a
                    caller gives are written as given; FROM_IMAGE converts the image's values into the palette's space.
  pose_json         each bone's own channels (location in the bone's rest frame, rotation in its rotation mode, scale) -
                    what key_pose keys and copy_pose copies; not world space.
  action_json       the fcurves' own: frames and values as the action stores them (radians for a rotation).
  layout_json       Blender's: metres, the object's world matrix (rows), radians.

THE DATA PATH.
  list_exr_layers   the file's header bytes (magic, version flags, each part's attributes) parsed here; no image is
                    loaded and nothing in the session is touched.
  set_fake_user     ID.use_fake_user on the named datablocks of one bpy.data collection, read back.
  text_block        bpy.data.texts: as_string / clear / write / name. A text registered as a module (use_module, which
                    runs when the file opens) is never written here.
  palette_edit      bpy.data.palettes: colors.new / remove / clear; FROM_IMAGE reads Image.pixels.
  pose_json         ops_pose's channel readers and writers (read_channels, flip_channels, write_channels, partner_name)
                    -> a JSON file -> read back; IMPORT writes the channels and reads them back.
  action_json       ops_anim._fcurves (the 3.6-5.2 slotted-action split) -> a JSON file; IMPORT makes a new action
                    through ops_anim._ensure_curve and evaluates every written curve at its keys.
  layout_json       object.matrix_world, data, instance collection, collections, custom properties -> a JSON file;
                    IMPORT makes objects sharing the named data (or Empties instancing the named collection) and reads
                    each world matrix back.
"""
import fnmatch
import json
import math
import os
import struct

import bpy

from .ops_common import (MifOpError, assign_id_name, check_output_path, file_before, finite_float, get_object,
                         reject_unknown, replaced_fields, take, take_bool, take_int)

_WRITTEN = "NOTHING was written."
_MEASURED = "NOTHING was measured."
_CHANGED = "NOTHING was changed."

LIST_EXR_LAYERS_PARAMS = ("file", "image", "listLimit")
SET_FAKE_USER_PARAMS = ("kind", "names", "match", "fakeUser")
TEXT_BLOCK_PARAMS = ("action", "name", "text", "mode", "newName", "maxChars")
PALETTE_EDIT_PARAMS = ("action", "palette", "colors", "indices", "image", "count", "levels")
POSE_JSON_PARAMS = ("action", "object", "name", "file", "bones", "namePrefix", "all", "flipped", "nameRule", "overwrite")
ACTION_JSON_PARAMS = ("action", "object", "file", "newAction", "overwrite")
LAYOUT_JSON_PARAMS = ("action", "objects", "collection", "prefix", "file", "into", "skipMissing", "overwrite",
                      "listLimit")


def _limit(params, tail, default=100):
    n = take_int(params, "listLimit", default=default)
    if not 1 <= n <= 10000:
        raise MifOpError("listLimit is 1-10000, not %d. %s" % (n, tail))
    return n


def _action(params, allowed, default, tail):
    raw = take(params, "action", default=default, kind=str)
    a = str(raw).strip().upper()
    if a not in allowed:
        raise MifOpError("action is one of %s, got %r. %s" % (", ".join(allowed), raw, tail))
    return a


def _output(params, tail):
    """(absolute path, file_before) for a caller's .json output, refused before anything is made."""
    raw = take(params, "file", required=True, kind=str)
    path = os.path.abspath(bpy.path.abspath(raw))
    check_output_path(raw, path, "written")
    if os.path.splitext(path)[1].lower() != ".json":
        raise MifOpError("file must be a .json path, got %r. %s" % (raw, tail))
    folder = os.path.dirname(path)
    if not os.path.isdir(folder):
        raise MifOpError("the folder '%s' does not exist. %s" % (folder, tail))
    overwrite = take_bool(params, "overwrite", default=True)
    before = file_before(path)
    if before is not None and not overwrite:
        raise MifOpError("'%s' exists and overwrite is false. %s" % (path, tail))
    return path, before


def _input_json(params, fmt, tail):
    """(path, document) for a caller's .json input of format `fmt`, refused before anything is written."""
    raw = take(params, "file", required=True, kind=str)
    path = os.path.abspath(bpy.path.abspath(raw))
    if not os.path.isfile(path):
        raise MifOpError("no file at '%s'. %s" % (path, tail))
    if os.path.getsize(path) > 64 * 1024 * 1024:     # a design choice: far past any pose, clip or layout
        raise MifOpError("'%s' is over 64 MB - not a file this op writes. %s" % (path, tail))
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        raise MifOpError("'%s' is not readable JSON: %s. %s" % (path, str(exc)[:200], tail))
    if not isinstance(doc, dict) or doc.get("format") != fmt:
        raise MifOpError("'%s' is not a %s file (its format field reads %r). %s"
                         % (path, fmt, doc.get("format") if isinstance(doc, dict) else None, tail))
    return path, doc


def _write_json(path, doc):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _r(v, places=6):
    v = round(float(v), places)
    return 0.0 if v == 0 else v


# ========================================================================================================= list_exr_layers
# THE HEADER IS THE WHOLE ANSWER, so no image is loaded: an EXR opens with the magic 76 2f 31 01, a 4-byte version
# field (low byte the format version, 2; bit 9 single-part tiled, 10 long names, 11 deep data, 12 multi-part), then one
# header per part - attributes (name\0 type\0 int32 size, value) ended by a zero byte - and a multi-part file ends its
# header list with one more zero byte. The OpenEXR file layout; the bytes Blender writes MEASURED on all five builds
# (an RGBA OPEN_EXR: channels A, B, G, R as HALF, compression 3 = ZIP, the default codec).
_EXR_MAGIC = b"\x76\x2f\x31\x01"
_EXR_COMPRESSION = ("NONE", "RLE", "ZIPS", "ZIP", "PIZ", "PXR24", "B44", "B44A", "DWAA", "DWAB", "HTJ2K")
_EXR_PIXEL = ("UINT", "HALF", "FLOAT")
_EXR_HEADER_CAP = 8 * 1024 * 1024        # bytes read for the headers, a design choice: real headers are a few kB


class _Bytes:
    def __init__(self, data, tail):
        self.d, self.i, self.tail = data, 0, tail

    def need(self, n):
        if self.i + n > len(self.d):
            raise MifOpError("the EXR header ends early (byte %d of %d read) - a truncated or damaged file. %s"
                             % (self.i, len(self.d), self.tail))

    def cstr(self):
        j = self.d.find(b"\x00", self.i)
        if j < 0:
            raise MifOpError("the EXR header has an unterminated name at byte %d - a truncated or damaged file. %s"
                             % (self.i, self.tail))
        s = self.d[self.i:j].decode("latin-1")
        self.i = j + 1
        return s

    def read(self, n):
        self.need(n)
        b = self.d[self.i:self.i + n]
        self.i += n
        return b


def _exr_value(typ, raw):
    if typ == "chlist":
        out, k = [], 0
        while k < len(raw) and raw[k] != 0:
            j = raw.index(b"\x00", k)
            name = raw[k:j].decode("latin-1")
            ptype, _linear, xs, ys = struct.unpack("<iB3xii", raw[j + 1:j + 17])
            out.append({"name": name, "pixelType": _EXR_PIXEL[ptype] if 0 <= ptype < 3 else ptype,
                        "xSampling": xs, "ySampling": ys})
            k = j + 17
        return out
    if typ == "compression" and len(raw) == 1:
        return _EXR_COMPRESSION[raw[0]] if raw[0] < len(_EXR_COMPRESSION) else int(raw[0])
    if typ == "box2i" and len(raw) == 16:
        return list(struct.unpack("<4i", raw))
    if typ in ("string", "text"):
        return raw.decode("utf-8", "replace")
    if typ == "int" and len(raw) == 4:
        return struct.unpack("<i", raw)[0]
    if typ == "float" and len(raw) == 4:
        return _r(struct.unpack("<f", raw)[0])
    if typ == "v2f" and len(raw) == 8:
        return [_r(x) for x in struct.unpack("<2f", raw)]
    if typ == "lineOrder" and len(raw) == 1:
        return ("INCREASING_Y", "DECREASING_Y", "RANDOM_Y")[raw[0]] if raw[0] < 3 else int(raw[0])
    return None


def _exr_headers(path, tail):
    with open(path, "rb") as fh:
        data = fh.read(_EXR_HEADER_CAP)
    if data[:4] != _EXR_MAGIC:
        raise MifOpError("'%s' is not an OpenEXR file (it does not start with the EXR magic number). %s" % (path, tail))
    if len(data) < 8:
        raise MifOpError("'%s' ends inside the EXR version field. %s" % (path, tail))
    ver = struct.unpack("<I", data[4:8])[0]
    flags = {"version": ver & 0xFF, "tiled": bool(ver & 0x200), "longNames": bool(ver & 0x400),
             "deep": bool(ver & 0x800), "multipart": bool(ver & 0x1000)}
    rd = _Bytes(data, tail)
    rd.i = 8
    parts = []
    while True:
        rd.need(1)
        if flags["multipart"] and parts and data[rd.i] == 0:
            break
        attrs = {}
        while True:
            rd.need(1)
            if data[rd.i] == 0:
                rd.i += 1
                break
            name = rd.cstr()
            typ = rd.cstr()
            (size,) = struct.unpack("<i", rd.read(4))
            if size < 0:
                raise MifOpError("the EXR attribute '%s' has a negative size - a damaged file. %s" % (name, tail))
            attrs[name] = (typ, rd.read(size))
        parts.append(attrs)
        if not flags["multipart"]:
            break
        if len(parts) > 4096:                 # a design choice: no real file has more parts
            raise MifOpError("'%s' lists more than 4096 parts - not read. %s" % (path, tail))
    return flags, parts


def _split_channel(name, part_name):
    """(layer, pass, channel) the way a multilayer EXR names them: Layer.Pass.Channel, or Pass.Channel, or Channel; in
    a multi-part file the part's own name stands before a channel that carries no layer of its own."""
    full = name if not part_name or "." in name else "%s.%s" % (part_name, name)
    bits = full.split(".")
    if len(bits) >= 3:
        return ".".join(bits[:-2]), bits[-2], bits[-1]
    if len(bits) == 2:
        return "", bits[0], bits[1]
    return "", "", bits[0]


def op_list_exr_layers(params):
    """Read an OpenEXR file's header - single- or multi-part, scanline or tiled - and list each part's channels with
    their pixel type, the layers and passes the channel names make (Layer.Pass.Channel), the compression and the data
    and display windows. No image is loaded; read-only.

    params:
      file (str)       the .exr read; or
      image (str)      an image datablock whose file is read (its packed or generated pixels have no header to read)
      listLimit (int)  channel rows per part in the reply (default 100)
    """
    reject_unknown(params, LIST_EXR_LAYERS_PARAMS, "list_exr_layers", notes={
        "renderResult": "a Render Result lives in memory and has no file header: save it as OPEN_EXR_MULTILAYER first",
        "load": "nothing is loaded - load_image loads the file as an image",
    })
    tail = _MEASURED
    raw = take(params, "file", kind=str)
    img_name = take(params, "image", kind=str)
    if (raw is None) == (img_name is None):
        raise MifOpError("give file (a path) or image (an image datablock's name) - exactly one. %s" % tail)
    limit = _limit(params, tail)
    if img_name is not None:
        img = bpy.data.images.get(img_name)
        if img is None:
            raise MifOpError("no image named '%s'. %s" % (img_name, tail))
        if img.source != "FILE" or not img.filepath:
            raise MifOpError("'%s' is a %s image with no file behind it - there is no header to read. %s"
                             % (img.name, img.source, tail))
        path = os.path.abspath(bpy.path.abspath(img.filepath, library=img.library))
    else:
        path = os.path.abspath(bpy.path.abspath(raw))
    if not os.path.isfile(path):
        raise MifOpError("no file at '%s'. %s" % (path, tail))
    flags, parts = _exr_headers(path, tail)
    rows, layers = [], {}
    for idx, attrs in enumerate(parts):
        val = {k: _exr_value(t, b) for k, (t, b) in attrs.items()}
        chans = val.get("channels")
        if not isinstance(chans, list):
            raise MifOpError("part %d of '%s' has no channel list - a damaged file. %s" % (idx, path, tail))
        pname = val.get("name") if isinstance(val.get("name"), str) else None
        dw = val.get("dataWindow")
        size = [dw[2] - dw[0] + 1, dw[3] - dw[1] + 1] if isinstance(dw, list) else None
        for c in chans:
            lay, pas, ch = _split_channel(c["name"], pname)
            entry = layers.setdefault(lay, {})
            p = entry.setdefault(pas, {"channels": [], "pixelTypes": set(), "parts": set()})
            p["channels"].append(ch)
            p["pixelTypes"].add(c["pixelType"])
            p["parts"].add(idx)
        rows.append({"index": idx, "name": pname, "type": val.get("type"), "compression": val.get("compression"),
                     "dataWindow": dw, "displayWindow": val.get("displayWindow"), "size": size,
                     "lineOrder": val.get("lineOrder"), "pixelAspectRatio": val.get("pixelAspectRatio"),
                     "channelCount": len(chans), "channels": chans[:limit], "channelsTruncated": len(chans) > limit,
                     "attributes": sorted("%s (%s)" % (k, t) for k, (t, _b) in attrs.items())[:200]})
    layer_rows = [{"layer": lay, "passes": [{"pass": pas, "channels": d["channels"],
                                             "pixelType": sorted(map(str, d["pixelTypes"])),
                                             "parts": sorted(d["parts"])}
                                            for pas, d in sorted(passes.items())]}
                  for lay, passes in sorted(layers.items())]
    named = any(r["layer"] or any(p["pass"] for p in r["passes"]) for r in layer_rows)
    from .ops_common import empty_listing        # noqa: PLC0415 - the list ops' empty-result rule
    empty_listing("EXR parts", len(parts), len(parts), refuse_unscanned="'%s' has no header part. %s" % (path, tail))
    return {"file": path, "bytes": os.path.getsize(path), **flags, "partCount": len(parts), "parts": rows,
            "layers": layer_rows, "layerCount": len(layer_rows),
            "passCount": sum(len(r["passes"]) for r in layer_rows),
            "channelCount": sum(r["channelCount"] for r in rows), "namedLayers": named,
            "note": ("channel names carry layers and passes (Layer.Pass.Channel) - a multilayer EXR, opened as a "
                     "MULTILAYER image" if named else
                     "plain channels (R, G, B, A ...) with no layer or pass names - an ordinary EXR image")}


# =========================================================================================================== set_fake_user
# A FAKE USER IS A DELIBERATE REFERENCE meaning "keep this through a save although nothing uses it" - the shield on
# every Outliner and browser row. It was writable only where one kind was made: create_action, set_action (actions),
# create_image / load_image (images), mark_asset (sets it as Blender's asset_mark does), purge_orphans clearFakeUser
# (clears it to purge). A material, node group, brush or world kept for later had no route at all.

def _kinds():
    from .ops_datablock import _KINDS            # noqa: PLC0415 - the one kind -> bpy.data table
    return _KINDS


def op_set_fake_user(params):
    """Set or clear the fake user - Blender's "keep this through a save although nothing uses it" - on datablocks of
    one kind, by names or a name pattern, each row read back with its users and whether the next save keeps it.

    params:
      kind (str, required)      OBJECT, MESH, MATERIAL, IMAGE, ACTION, NODE_GROUP, WORLD, TEXT, PALETTE, BRUSH ... (or
                                the bpy.data collection's own name, 'materials')
      names [str] | match (str) the datablocks: a list of names, or a pattern (* and ?, case-sensitive) - exactly one
      fakeUser (bool, required) true sets it, false clears it
    """
    reject_unknown(params, SET_FAKE_USER_PARAMS, "set_fake_user", notes={
        "all": "a file-wide flip is not a thing to ask for by accident: match '*' says it",
        "purge": "purge_orphans removes what no user and no fake user holds",
    })
    tail = _CHANGED
    table = _kinds()
    raw = take(params, "kind", required=True, kind=str)
    k = str(raw).strip().upper().replace(" ", "_").replace("-", "_")
    if k not in table:
        k = {v.upper(): key for key, v in table.items()}.get(k, k)
    if k not in table or not hasattr(bpy.data, table[k]):
        have = [x for x in sorted(table) if hasattr(bpy.data, table[x])]
        raise MifOpError("kind %r is not one of %s on Blender %s. %s" % (raw, ", ".join(have), bpy.app.version_string,
                                                                         tail))
    coll = getattr(bpy.data, table[k])
    want = params.get("fakeUser")
    if want is None:
        raise MifOpError("fakeUser is required: true sets the fake user, false clears it. %s" % tail)
    want = take_bool(params, "fakeUser")
    names = params.get("names")
    pattern = take(params, "match", kind=str)
    if (names is None) == (pattern is None):
        raise MifOpError("give names [list] or match (a pattern) - exactly one. %s" % tail)
    if names is not None:
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names):
            raise MifOpError("names is a non-empty list of %s names. %s" % (k.lower(), tail))
        if len(set(names)) != len(names):
            raise MifOpError("names lists one name twice. %s" % tail)
        missing = [n for n in names if coll.get(n) is None]
        if missing:
            raise MifOpError("no %s named %s. Present: %s. %s"
                             % (k.lower(), ", ".join("'%s'" % n for n in missing[:20]),
                                ", ".join(sorted(b.name for b in coll)[:25]) or "(none)", tail))
        blocks = [coll[n] for n in names]
    else:
        if not pattern:
            raise MifOpError("match is a non-empty pattern. %s" % tail)
        blocks = sorted((b for b in coll if fnmatch.fnmatchcase(b.name, pattern)), key=lambda b: b.name)
        if not blocks:
            raise MifOpError("no %s name matches %r. %s" % (k.lower(), pattern, tail))
    linked = [b.name for b in blocks if getattr(b, "library", None) is not None]
    if linked:
        raise MifOpError("%s linked from another file - its fake user is that file's. %s"
                         % (", ".join("'%s' is" % n for n in linked[:10]), tail))
    embedded = [b.name for b in blocks if getattr(b, "is_embedded_data", False)]
    if embedded:
        raise MifOpError("%s embedded data with no fake user of its own. %s" % (", ".join(embedded[:10]), tail))
    before = {b.name: (bool(b.use_fake_user), int(b.users)) for b in blocks}
    for b in blocks:
        if bool(b.use_fake_user) != want:
            b.use_fake_user = want
    rows, dropped = [], []
    for b in blocks:
        was, users_before = before[b.name]
        fake = bool(b.use_fake_user)
        real = int(b.users) - (1 if fake else 0)
        rows.append({"name": b.name, "fakeUserBefore": was, "fakeUser": fake, "changed": was != fake,
                     "usersBefore": users_before, "users": int(b.users), "survivesSave": fake or real > 0})
        if not fake and real <= 0:
            dropped.append(b.name)
    out = {"kind": k, "fakeUser": want, "count": len(rows), "changed": sum(r["changed"] for r in rows),
           "datablocks": rows[:500], "datablocksTruncated": len(rows) > 500,
           "allMatch": all(r["fakeUser"] == want for r in rows)}
    if dropped:
        out["dropsOnSave"] = dropped[:200]
        out["warning"] = ("%d datablock(s) now have no user and no fake user - the next save drops them "
                          "(purge_orphans would remove them now)." % len(dropped))
    return out


# ============================================================================================================= text_block
# A TEXT DATABLOCK IS DATA UNTIL BLENDER RUNS IT: one registered as a module (Text.use_module, "Register" in the text
# editor) runs when the file opens, where auto-run is allowed. So this op never writes or creates one with that flag,
# never sets it, and refuses to write into a text that has it - the script is edited in Blender's own text editor, by a
# person. Everything else - a README carried in the .blend, a settings block, a log - is ordinary text.
_TEXT_ACTIONS = ("LIST", "READ", "WRITE", "RENAME", "DELETE")


def _text_row(t):
    s = t.as_string()
    return {"name": t.name, "lines": len(t.lines), "characters": len(s), "filepath": t.filepath or None,
            "inMemory": bool(t.is_in_memory), "modified": bool(t.is_modified), "registeredModule": bool(t.use_module),
            "users": int(t.users), "fakeUser": bool(t.use_fake_user),
            "linked": getattr(t, "library", None) is not None}


def _script_nodes_using(text):
    rows = []
    trees = [(m.name, m.node_tree) for m in bpy.data.materials if getattr(m, "node_tree", None) is not None]
    trees += [(g.name, g) for g in bpy.data.node_groups]
    for owner, tree in trees:
        for n in tree.nodes:
            if getattr(n, "bl_idname", "") == "ShaderNodeScript" and getattr(n, "script", None) == text:
                rows.append("%s: %s" % (owner, n.name))
    return rows


def op_text_block(params):
    """Internal text datablocks - notes, settings, logs carried inside the .blend: LIST them, READ one, WRITE one (made
    when missing; replace or append), RENAME or DELETE one - each change read back. A text registered to run when the
    file opens is never written.

    params:
      action (str)     LIST (default) | READ | WRITE | RENAME | DELETE
      name (str)       the text (READ, WRITE, RENAME, DELETE)
      text (str)       WRITE: the content
      mode (str)       WRITE: REPLACE (default) | APPEND
      newName (str)    RENAME: the new name (a name in use is refused)
      maxChars (int)   READ: characters returned (default 20000)
    """
    reject_unknown(params, TEXT_BLOCK_PARAMS, "text_block", notes={
        "useModule": "a text registered to run when the file opens is never set or written here - Blender's text editor",
        "run": "this op stores text; nothing it writes is run",
        "filepath": "a text bound to a file keeps its path; save it from Blender's text editor",
    })
    tail = _CHANGED
    action = _action(params, _TEXT_ACTIONS, "LIST", tail)
    owners = {"text": ("WRITE",), "mode": ("WRITE",), "newName": ("RENAME",), "maxChars": ("READ",)}
    for key, acts in owners.items():
        if params.get(key) is not None and action not in acts:
            raise MifOpError("%s is %s's, not %s's. %s" % (key, "/".join(acts), action, tail))
    if action == "LIST":
        if params.get("name") is not None:
            raise MifOpError("LIST lists every text; READ reads one by name. %s" % tail)
        rows = [_text_row(t) for t in sorted(bpy.data.texts, key=lambda t: t.name)]
        return {"action": "LIST", "texts": rows[:500], "count": len(rows), "textsTruncated": len(rows) > 500}
    name = take(params, "name", required=True, kind=str)
    if not name:
        raise MifOpError("name is a non-empty text name. %s" % tail)
    t = bpy.data.texts.get(name)
    if action == "READ":
        if t is None:
            raise MifOpError("no text named '%s'. Texts: %s. %s"
                             % (name, ", ".join(sorted(x.name for x in bpy.data.texts)[:25]) or "(none)", tail))
        cap = take_int(params, "maxChars", default=20000)
        if not 1 <= cap <= 1000000:
            raise MifOpError("maxChars is 1-1000000, not %d. %s" % (cap, tail))
        s = t.as_string()
        return {"action": "READ", **_text_row(t), "text": s[:cap], "textTruncated": len(s) > cap}
    if action == "WRITE":
        body = take(params, "text", required=True, kind=str)
        mode = str(take(params, "mode", default="REPLACE", kind=str)).upper()
        if mode not in ("REPLACE", "APPEND"):
            raise MifOpError("mode is REPLACE or APPEND, got %r. %s" % (params.get("mode"), tail))
        if "\x00" in body:
            raise MifOpError("text holds a NUL character, which a text datablock cannot store. %s" % tail)
        if len(body) > 10 * 1024 * 1024:        # a design choice: a note, not a data dump
            raise MifOpError("text is over 10 MB. %s" % tail)
        if t is not None and getattr(t, "library", None) is not None:
            raise MifOpError("'%s' is linked from %s - write it in that file. %s" % (t.name, t.library.filepath, tail))
        if t is not None and t.use_module:
            raise MifOpError("'%s' is registered to run when the file opens (use_module) - a script is edited in "
                             "Blender's text editor by a person, not written here. %s" % (t.name, tail))
        created = t is None
        if created:
            t = bpy.data.texts.new(name)
            mode = "REPLACE"
        before = t.as_string()
        if mode == "REPLACE":
            t.clear()
            t.write(body)
            want = body
        else:
            t.cursor_set(len(t.lines) - 1, character=len(t.lines[-1].body))
            t.write(body)
            want = before + body
        got = t.as_string()
        return {"action": "WRITE", **_text_row(t), "requestedName": name, "nameWasSuffixed": t.name != name,
                "created": created, "mode": mode, "charactersBefore": len(before), "matches": got == want,
                "note": "stored in the .blend at the next save; nothing written here is run"}
    if t is None:
        raise MifOpError("no text named '%s'. Texts: %s. %s"
                         % (name, ", ".join(sorted(x.name for x in bpy.data.texts)[:25]) or "(none)", tail))
    if getattr(t, "library", None) is not None:
        raise MifOpError("'%s' is linked from %s - change it in that file. %s" % (t.name, t.library.filepath, tail))
    if action == "RENAME":
        new = take(params, "newName", required=True, kind=str)
        if not new:
            raise MifOpError("newName is a non-empty name. %s" % tail)
        if bpy.data.texts.get(new) is not None and new != t.name:
            raise MifOpError("a text named '%s' exists - Blender would suffix one of the two. %s" % (new, tail))
        old = t.name
        assign_id_name(t, new, bpy.data.texts)
        return {"action": "RENAME", "previousName": old, "requestedName": new, **_text_row(t),
                "nameWasSuffixed": t.name != new}
    users = _script_nodes_using(t)
    if users:
        raise MifOpError("'%s' is the script of %s - a Script node with no text renders nothing. %s"
                         % (t.name, ", ".join(users[:10]), tail))
    gone = t.name
    bpy.data.texts.remove(t)
    return {"action": "DELETE", "name": gone, "removed": bpy.data.texts.get(gone) is None,
            "count": len(bpy.data.texts)}


# =========================================================================================================== palette_edit
_PAL_ACTIONS = ("LIST", "CREATE", "SET", "ADD", "REMOVE", "FROM_IMAGE")


def _palette_space():
    sub = bpy.types.PaletteColor.bl_rna.properties["color"].subtype
    return "sRGB (display)" if sub == "COLOR_GAMMA" else "scene linear"


def _pal_row(pal):
    return {"name": pal.name, "colors": [[_r(c, 4) for c in col.color] for col in pal.colors],
            "count": len(pal.colors), "users": int(pal.users), "fakeUser": bool(pal.use_fake_user)}


def _colors(params, tail):
    raw = params.get("colors")
    if not isinstance(raw, list) or not raw:
        raise MifOpError("colors is a non-empty list of [r, g, b] (0-1). %s" % tail)
    if len(raw) > 1024:
        raise MifOpError("colors holds at most 1024 entries. %s" % tail)
    out = []
    for i, c in enumerate(raw):
        if not isinstance(c, list) or len(c) not in (3, 4):
            raise MifOpError("colors[%d] is [r, g, b], got %r. %s" % (i, c, tail))
        v = [finite_float(x, "colors[%d]" % i) for x in c[:3]]
        if any(x < 0 or x > 1 for x in v):
            raise MifOpError("colors[%d] has a value outside 0-1: %r. %s" % (i, c, tail))
        out.append(v)
    return out


def _lin_to_srgb(x):
    return 12.92 * x if x <= 0.0031308 else 1.055 * (x ** (1 / 2.4)) - 0.055


def _srgb_to_lin(x):
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def _image_palette(img, count, levels, tail):
    """The `count` commonest colours of an image, each the mean of the pixels in one bucket of a levels^3 grid, with
    the share of the opaque pixels it covers, in the palette's own space."""
    w, h = img.size
    if w * h == 0:
        raise MifOpError("'%s' has no pixels (size %dx%d). %s" % (img.name, w, h, tail))
    if w * h > 16 * 1024 * 1024:            # a design choice: a reference image, not a render plate
        raise MifOpError("'%s' is %dx%d - over 16 megapixels. %s" % (img.name, w, h, tail))
    px = list(img.pixels[:])
    ch = img.channels
    if ch < 3:
        raise MifOpError("'%s' has %d channel(s) - a colour image has 3 or 4. %s" % (img.name, ch, tail))
    linear_src = bool(img.is_float) or img.colorspace_settings.name not in ("sRGB",)
    to_srgb = _palette_space().startswith("sRGB")
    buckets = {}
    opaque = 0
    for i in range(0, len(px), ch):
        if ch == 4 and px[i + 3] < 0.5:
            continue
        rgb = [min(1.0, max(0.0, px[i + j])) for j in range(3)]
        opaque += 1
        key = tuple(min(levels - 1, int(v * levels)) for v in rgb)
        b = buckets.get(key)
        if b is None:
            buckets[key] = [1, rgb[0], rgb[1], rgb[2]]
        else:
            b[0] += 1
            b[1] += rgb[0]
            b[2] += rgb[1]
            b[3] += rgb[2]
    if not opaque:
        raise MifOpError("'%s' has no pixel with alpha 0.5 or more. %s" % (img.name, tail))
    top = sorted(buckets.items(), key=lambda kv: (-kv[1][0], kv[0]))[:count]
    rows = []
    for _key, (n, r, g, b) in top:
        mean = [r / n, g / n, b / n]
        if linear_src and to_srgb:
            mean = [_lin_to_srgb(v) for v in mean]
        elif not linear_src and not to_srgb:
            mean = [_srgb_to_lin(v) for v in mean]
        rows.append({"color": [_r(v, 4) for v in mean], "pixels": n, "share": _r(n / opaque, 4)})
    return rows, opaque, len(buckets), linear_src


def op_palette_edit(params):
    """Colour palettes: LIST them, CREATE one, SET (replace) its colours, ADD colours, REMOVE colours by index, or fill
    one FROM_IMAGE with an image's commonest colours - each change read back, in the palette's own colour space.

    params:
      action (str)      LIST (default) | CREATE | SET | ADD | REMOVE | FROM_IMAGE
      palette (str)     the palette (CREATE: its name; FROM_IMAGE: made when missing)
      colors [[r,g,b]]  CREATE (optional), SET, ADD: 0-1 values in the palette's own space
      indices [int]     REMOVE: the colours taken out
      image (str)       FROM_IMAGE: the image read
      count (int)       FROM_IMAGE: colours kept (default 8, 1-64)
      levels (int)      FROM_IMAGE: buckets per channel the pixels are sorted into (default 8, 2-32, a design choice)
    """
    reject_unknown(params, PALETTE_EDIT_PARAMS, "palette_edit", notes={
        "delete": "a palette no brush uses goes with purge_orphans (only: ['palettes:<name>']) or set_fake_user false",
        "hex": "colors are [r, g, b] 0-1 in the palette's own space",
    })
    tail = _CHANGED
    action = _action(params, _PAL_ACTIONS, "LIST", tail)
    space = _palette_space()
    owners = {"colors": ("CREATE", "SET", "ADD"), "indices": ("REMOVE",), "image": ("FROM_IMAGE",),
              "count": ("FROM_IMAGE",), "levels": ("FROM_IMAGE",)}
    for key, acts in owners.items():
        if params.get(key) is not None and action not in acts:
            raise MifOpError("%s is %s's, not %s's. %s" % (key, "/".join(acts), action, tail))
    if action == "LIST":
        name = take(params, "palette", kind=str)
        pals = sorted(bpy.data.palettes, key=lambda x: x.name)
        if name is not None:
            pals = [x for x in pals if x.name == name]
            if not pals:
                raise MifOpError("no palette named '%s'. %s" % (name, tail))
        return {"action": "LIST", "palettes": [_pal_row(x) for x in pals[:200]], "count": len(pals),
                "colorSpace": space}
    name = take(params, "palette", required=True, kind=str)
    if not name:
        raise MifOpError("palette is a non-empty name. %s" % tail)
    pal = bpy.data.palettes.get(name)
    if pal is not None and getattr(pal, "library", None) is not None:
        raise MifOpError("'%s' is linked from %s - edit it in that file. %s" % (name, pal.library.filepath, tail))
    if action == "CREATE":
        if pal is not None:
            raise MifOpError("a palette named '%s' exists - SET or ADD change it. %s" % (name, tail))
        cols = _colors(params, tail) if params.get("colors") is not None else []
        pal = bpy.data.palettes.new(name)
        for c in cols:
            pal.colors.new().color = c
        return {"action": "CREATE", **_pal_row(pal), "requestedName": name, "nameWasSuffixed": pal.name != name,
                "colorSpace": space}
    if action == "FROM_IMAGE":
        img_name = take(params, "image", required=True, kind=str)
        img = bpy.data.images.get(img_name)
        if img is None:
            raise MifOpError("no image named '%s'. %s" % (img_name, tail))
        count = take_int(params, "count", default=8)
        if not 1 <= count <= 64:
            raise MifOpError("count is 1-64, not %d. %s" % (count, tail))
        levels = take_int(params, "levels", default=8)
        if not 2 <= levels <= 32:
            raise MifOpError("levels is 2-32, not %d. %s" % (levels, tail))
        if not img.has_data:
            try:
                img.reload()
            except RuntimeError:
                pass
        rows, opaque, used, linear_src = _image_palette(img, count, levels, tail)
        created = pal is None
        if created:
            pal = bpy.data.palettes.new(name)
        before = len(pal.colors)
        pal.colors.clear()
        for r in rows:
            pal.colors.new().color = r["color"]
        out = {"action": "FROM_IMAGE", **_pal_row(pal), "requestedName": name, "nameWasSuffixed": pal.name != name,
               "created": created, "countBefore": before, "image": img.name, "opaquePixels": opaque,
               "bucketsUsed": used, "levels": levels, "swatches": rows,
               "imageValues": "linear" if linear_src else "sRGB", "colorSpace": space}
        if len(rows) < count:
            out["note"] = "the image holds %d distinct bucket(s), fewer than the %d asked" % (len(rows), count)
        return out
    if pal is None:
        raise MifOpError("no palette named '%s'. Palettes: %s. %s"
                         % (name, ", ".join(sorted(x.name for x in bpy.data.palettes)[:25]) or "(none)", tail))
    before = len(pal.colors)
    if action == "REMOVE":
        idx = params.get("indices")
        if not isinstance(idx, list) or not idx or any(not isinstance(i, int) or isinstance(i, bool) for i in idx):
            raise MifOpError("indices is a non-empty list of colour indices. %s" % tail)
        bad = [i for i in idx if not 0 <= i < before]
        if bad:
            raise MifOpError("'%s' has %d colour(s) (0-%d); %s out of range. %s"
                             % (pal.name, before, before - 1, bad[:10], tail))
        if len(set(idx)) != len(idx):
            raise MifOpError("indices names one colour twice. %s" % tail)
        doomed = [pal.colors[i] for i in sorted(idx, reverse=True)]
        for c in doomed:
            pal.colors.remove(c)
        return {"action": "REMOVE", **_pal_row(pal), "removed": len(idx), "countBefore": before, "colorSpace": space}
    cols = _colors(params, tail)
    if action == "SET":
        pal.colors.clear()
    for c in cols:
        pal.colors.new().color = c
    row = _pal_row(pal)
    tailcols = row["colors"][-len(cols):]
    return {"action": action, **row, "countBefore": before, "written": len(cols),
            "matches": all(abs(a - b) < 1e-4 for got, want in zip(tailcols, cols) for a, b in zip(got, want)),
            "colorSpace": space}


# ============================================================================================================== pose_json
# A POSE THAT LEAVES THE FILE: create_pose_asset stores a pose as an action asset in a .blend - for another Blender.
# This writes the bones' own channels as JSON, which any program reads, and reads it back onto a rig of the same bone
# names (or flipped onto the other side, ops_pose's mirror rule). The channels are the bone's own (rest-relative), so
# the pose lands the same on any rig whose rests match, and the reply says which bones did not.
_POSE_FORMAT = "mif.pose"


def op_pose_json(params):
    """Write an armature's pose - each bone's own location, rotation (in its mode) and scale - to a JSON file (EXPORT),
    or read such a file onto an armature (IMPORT), optionally flipped onto the other side, each bone read back.

    params:
      action (str)                    EXPORT (default) | IMPORT
      object (str, required)          the armature
      file (str, required)            the .json written or read
      bones [str] | namePrefix | all  the bones written (EXPORT) or applied (IMPORT); default all
      flipped (bool)                  IMPORT: each bone onto its partner, mirrored across X (default false)
      nameRule                        IMPORT flipped: FLIP_NAME (default), a suffix pair, or a {name: partner} table
      overwrite (bool)                EXPORT: replace an existing file (default true)
    """
    from .ops_pose import (_armature, flip_channels, parse_name_rule, partner_name, pick_bones,   # noqa: PLC0415
                           read_channels, write_channels)
    reject_unknown(params, POSE_JSON_PARAMS, "pose_json", notes={
        "frame": "the pose is the rig's as it stands; key_pose keys it after an IMPORT",
        "space": "channels are each bone's own (rest-relative): what key_pose keys and copy_pose copies",
    })
    action = _action(params, ("EXPORT", "IMPORT"), "EXPORT", _CHANGED)
    tail = _WRITTEN if action == "EXPORT" else _CHANGED
    take(params, "object", "name", default=None, kind=str)
    obj = _armature(params, "written" if action == "EXPORT" else "changed")
    for key in ("flipped", "nameRule"):
        if params.get(key) is not None and action != "IMPORT":
            raise MifOpError("%s is IMPORT's. %s" % (key, tail))
    if params.get("overwrite") is not None and action != "EXPORT":
        raise MifOpError("overwrite is EXPORT's. %s" % tail)
    pbs = pick_bones(obj, params, "written" if action == "EXPORT" else "changed", default_all=True)
    if action == "EXPORT":
        path, before = _output(params, tail)
        bones = {}
        for pb in pbs:
            mode, loc, rot, scl = read_channels(pb)
            bones[pb.name] = {"rotationMode": mode, "location": [_r(v) for v in loc],
                              "rotation": [_r(v) for v in rot], "scale": [_r(v) for v in scl]}
        doc = {"format": _POSE_FORMAT, "version": 1, "armature": obj.name,
               "space": "each bone's own channels: location in its rest frame, rotation in its rotation mode, scale",
               "bones": bones}
        back = _write_json(path, doc)
        return {"action": "EXPORT", "object": obj.name, "file": path, "bytes": os.path.getsize(path),
                **replaced_fields(before), "boneCount": len(bones), "bones": sorted(bones)[:200],
                "readBack": {"bones": len(back.get("bones") or {}), "matches": back.get("bones") == bones}}
    path, doc = _input_json(params, _POSE_FORMAT, tail)
    src = doc.get("bones")
    if not isinstance(src, dict) or not src:
        raise MifOpError("'%s' holds no bones. %s" % (path, tail))
    flipped = take_bool(params, "flipped", default=False)
    rule = parse_name_rule(params.get("nameRule") or "FLIP_NAME", "nameRule", "changed") if flipped else None
    picked = {pb.name for pb in pbs}
    plan, missing, outside = [], [], []
    for bname, row in src.items():
        ok = (isinstance(row, dict) and isinstance(row.get("rotationMode"), str) and
              all(isinstance(row.get(k), list) for k in ("location", "rotation", "scale")))
        if not ok or len(row["location"]) != 3 or len(row["scale"]) != 3 or len(row["rotation"]) not in (3, 4):
            raise MifOpError("bone '%s' in '%s' is not {rotationMode, location[3], rotation[3|4], scale[3]}. %s"
                             % (bname, path, tail))
        mode = row["rotationMode"]
        if (mode in ("QUATERNION", "AXIS_ANGLE")) != (len(row["rotation"]) == 4):
            raise MifOpError("bone '%s': rotation mode %s and %d rotation values do not agree. %s"
                             % (bname, mode, len(row["rotation"]), tail))
        ch = (mode, [finite_float(v, bname + ".location") for v in row["location"]],
              [finite_float(v, bname + ".rotation") for v in row["rotation"]],
              [finite_float(v, bname + ".scale") for v in row["scale"]])
        dst = bname
        if flipped:
            dst = partner_name(bname, rule) or bname
            ch = flip_channels(ch)
        if obj.pose.bones.get(dst) is None:
            missing.append(dst)
            continue
        if dst not in picked:
            outside.append(dst)
            continue
        plan.append((bname, dst, ch))
    if not plan:
        raise MifOpError("no bone of the file lands on '%s' (%d missing%s). %s"
                         % (obj.name, len(missing), ", e.g. %s" % ", ".join(missing[:5]) if missing else "", tail))
    converted = []
    for _s, dst, ch in plan:
        if write_channels(obj.pose.bones[dst], ch):
            converted.append(dst)
    bpy.context.view_layer.update()
    err = 0.0
    for _s, dst, ch in plan:
        pb = obj.pose.bones[dst]
        if dst in converted:
            continue
        got = read_channels(pb)
        err = max(err, max(abs(a - b) for a, b in zip(got[1] + got[2] + got[3], ch[1] + ch[2] + ch[3])))
    out = {"action": "IMPORT", "object": obj.name, "file": path, "fromArmature": doc.get("armature"),
           "flipped": flipped, "bonesWritten": [d for _s, d, _c in plan][:200], "bonesWrittenCount": len(plan),
           "bonesMissing": sorted(set(missing))[:100], "bonesNotPicked": sorted(set(outside))[:100],
           "convertedRotationMode": converted[:100], "maxChannelError": _r(err, 8),
           "keyNote": "the pose is written, not keyed - key_pose keys it."}
    if flipped:
        out["writtenFrom"] = [{"from": s, "to": d} for s, d, _c in plan][:200]
    from .ops_anim import animated_channels       # noqa: PLC0415
    from .ops_pose import rotation_path            # noqa: PLC0415
    paths = {obj.pose.bones[d].path_from_id(p) for _s, d, _c in plan
             for p in ("location", rotation_path(obj.pose.bones[d]), "scale")}
    animated = animated_channels(obj, paths)
    if animated:
        out["animatedChannels"] = sorted(animated)[:50]
        out["animatedNote"] = ("%d channel(s) written here are animated by the rig's action, which puts its own value "
                               "back at the next frame change - key them (key_pose) to keep the pose." % len(animated))
    return out


# ============================================================================================================ action_json
# A CLIP AS DATA: export_actions writes an FBX for an engine; list_keyframes reads keys into a reply. Neither gives a
# file another tool diffs or reads, nor carries a clip back. Each curve's keys are written with their interpolation,
# easing and handles, so a Bezier clip comes back the shape it left; F-curve modifiers are named, not carried.
_ACTION_FORMAT = "mif.action"


def _key_row(k):
    return {"co": [_r(k.co[0]), _r(k.co[1])], "interpolation": k.interpolation, "easing": k.easing,
            "handleLeft": [_r(k.handle_left[0]), _r(k.handle_left[1])], "handleLeftType": k.handle_left_type,
            "handleRight": [_r(k.handle_right[0]), _r(k.handle_right[1])], "handleRightType": k.handle_right_type}


def _enum_ids(struct_rna, prop):
    return {i.identifier for i in struct_rna.bl_rna.properties[prop].enum_items}


def op_action_json(params):
    """Write the action animating an object - every curve's keys with interpolation, easing and handles - to a JSON
    file (EXPORT), or read such a file into a NEW action on an object (IMPORT), each curve evaluated back at its keys.

    params:
      action (str)            EXPORT (default) | IMPORT
      object (str, required)  the object whose action is written, or which takes the new one
      file (str, required)    the .json written or read
      newAction (str)         IMPORT: the new action's name (default the file's action name)
      overwrite (bool)        EXPORT: replace an existing file (default true)
    """
    from .ops_anim import _ensure_curve, _fcurves      # noqa: PLC0415 - the 3.6-5.2 action split, in one place
    reject_unknown(params, ACTION_JSON_PARAMS, "action_json", notes={
        "modifiers": "F-curve modifiers are listed in the file (notCarried), not rebuilt - add_fcurve_modifier",
        "into": "IMPORT always makes a new action; the object's previous one stays in the file, reported",
    })
    action = _action(params, ("EXPORT", "IMPORT"), "EXPORT", _CHANGED)
    tail = _WRITTEN if action == "EXPORT" else _CHANGED
    obj = get_object(take(params, "object", required=True, kind=str))
    if params.get("newAction") is not None and action != "IMPORT":
        raise MifOpError("newAction is IMPORT's. %s" % tail)
    if params.get("overwrite") is not None and action != "EXPORT":
        raise MifOpError("overwrite is EXPORT's. %s" % tail)
    if action == "EXPORT":
        ad = obj.animation_data
        act = ad.action if ad is not None else None
        if act is None:
            raise MifOpError("'%s' has no action - nothing animates it. %s" % (obj.name, tail))
        path, before = _output(params, tail)
        curves, mods = [], []
        for fc in _fcurves(obj):
            curves.append({"dataPath": fc.data_path, "index": fc.array_index,
                           "group": fc.group.name if fc.group is not None else None,
                           "extrapolation": fc.extrapolation, "mute": bool(fc.mute),
                           "keyframes": [_key_row(k) for k in fc.keyframe_points]})
            if len(fc.modifiers):
                mods.append({"dataPath": fc.data_path, "index": fc.array_index,
                             "modifiers": [m.type for m in fc.modifiers]})
        if not curves:
            raise MifOpError("'%s''s action '%s' has no curves for it. %s" % (obj.name, act.name, tail))
        fr = [_r(v) for v in act.frame_range]
        doc = {"format": _ACTION_FORMAT, "version": 1, "action": act.name, "object": obj.name, "frameRange": fr,
               "fcurves": curves, "notCarried": mods}
        back = _write_json(path, doc)
        keys = sum(len(c["keyframes"]) for c in curves)
        return {"action": "EXPORT", "object": obj.name, "actionName": act.name, "file": path,
                "bytes": os.path.getsize(path), **replaced_fields(before), "curveCount": len(curves),
                "keyframeCount": keys, "frameRange": fr, "modifiersNotCarried": mods[:50],
                "readBack": {"curves": len(back.get("fcurves") or []), "matches": back.get("fcurves") == curves}}
    path, doc = _input_json(params, _ACTION_FORMAT, tail)
    curves = doc.get("fcurves")
    if not isinstance(curves, list) or not curves:
        raise MifOpError("'%s' holds no curves. %s" % (path, tail))
    interp = _enum_ids(bpy.types.Keyframe, "interpolation")
    easing = _enum_ids(bpy.types.Keyframe, "easing")
    htypes = _enum_ids(bpy.types.Keyframe, "handle_left_type")
    extrap = _enum_ids(bpy.types.FCurve, "extrapolation")
    seen = set()
    for i, c in enumerate(curves):
        if not isinstance(c, dict) or not isinstance(c.get("dataPath"), str) or not c["dataPath"] \
                or not isinstance(c.get("index"), int) or not isinstance(c.get("keyframes"), list):
            raise MifOpError("fcurves[%d] is not {dataPath, index, keyframes}. %s" % (i, tail))
        if (c["dataPath"], c["index"]) in seen:
            raise MifOpError("fcurves[%d] repeats %s[%d]. %s" % (i, c["dataPath"], c["index"], tail))
        seen.add((c["dataPath"], c["index"]))
        if c.get("extrapolation") is not None and c["extrapolation"] not in extrap:
            raise MifOpError("fcurves[%d].extrapolation %r is not one of %s. %s"
                             % (i, c["extrapolation"], ", ".join(sorted(extrap)), tail))
        for j, k in enumerate(c["keyframes"]):
            where = "fcurves[%d].keyframes[%d]" % (i, j)
            if not isinstance(k, dict) or not isinstance(k.get("co"), list) or len(k["co"]) != 2:
                raise MifOpError("%s is not {co [frame, value], ...}. %s" % (where, tail))
            for v in k["co"] + list(k.get("handleLeft") or []) + list(k.get("handleRight") or []):
                finite_float(v, where)
            for key, pool in (("interpolation", interp), ("easing", easing), ("handleLeftType", htypes),
                              ("handleRightType", htypes)):
                if k.get(key) is not None and k[key] not in pool:
                    raise MifOpError("%s.%s %r is not one of %s. %s" % (where, key, k[key], ", ".join(sorted(pool)),
                                                                          tail))
    wanted = take(params, "newAction", default=None, kind=str) or str(doc.get("action") or "Action")
    unresolved = []
    for c in curves:
        try:
            obj.path_resolve(c["dataPath"])
        except ValueError:
            unresolved.append("%s[%d]" % (c["dataPath"], c["index"]))
    ad = obj.animation_data_create()
    prev = ad.action
    if prev is not None:
        ad.action = None
    made = None
    for c in curves:
        fc, _created = _ensure_curve(obj, c["dataPath"], c["index"], c.get("group"))
        if made is None:
            made = obj.animation_data.action
        kps = c["keyframes"]
        fc.keyframe_points.add(len(kps))
        for kp, k in zip(fc.keyframe_points, kps):
            kp.co = (float(k["co"][0]), float(k["co"][1]))
            if k.get("interpolation"):
                kp.interpolation = k["interpolation"]
            if k.get("easing"):
                kp.easing = k["easing"]
            for side in ("Left", "Right"):
                if k.get("handle%sType" % side):
                    setattr(kp, "handle_%s_type" % side.lower(), k["handle%sType" % side])
                if k.get("handle%s" % side):
                    setattr(kp, "handle_%s" % side.lower(), [float(v) for v in k["handle%s" % side]])
        if c.get("extrapolation"):
            fc.extrapolation = c["extrapolation"]
        if c.get("mute") is not None:
            fc.mute = bool(c["mute"])
        fc.update()
    assign_id_name(made, wanted, bpy.data.actions)
    made.use_fake_user = False
    err, checked = 0.0, 0
    by_key = {(fc.data_path, fc.array_index): fc for fc in _fcurves(obj)}
    for c in curves:
        fc = by_key.get((c["dataPath"], c["index"]))
        if fc is None:
            continue
        for k in c["keyframes"]:
            err = max(err, abs(fc.evaluate(float(k["co"][0])) - float(k["co"][1])))
            checked += 1
    out = {"action": "IMPORT", "object": obj.name, "file": path, "actionName": made.name, "requestedName": wanted,
           "nameWasSuffixed": made.name != wanted, "assigned": obj.animation_data.action == made,
           "curveCount": len(by_key), "keyframesChecked": checked, "maxValueError": _r(err, 8),
           "pathsUnresolved": unresolved[:100], "fromAction": doc.get("action"),
           "modifiersNotCarried": (doc.get("notCarried") or [])[:50]}
    if prev is not None:
        real = int(prev.users) - (1 if prev.use_fake_user else 0)
        out["previousAction"] = prev.name
        out["previousSurvivesSave"] = bool(prev.use_fake_user) or real > 0
    if unresolved:
        out["note"] = ("%d curve(s) name a property '%s' does not have - kept in the action, they animate nothing "
                       "here." % (len(unresolved), obj.name))
    return out


# ============================================================================================================ layout_json
# A SET DRESSING AS DATA: which object sits where, sharing which mesh or instancing which collection, in which
# collections, with which custom properties - in Blender's own frame, so a script in another file (or an engine's own
# placement script, converting as it reads) places them again. uefn_marker_manifest is the UEFN-specific cousin (Unreal
# centimetres and rotator, a device per marker); this one keeps Blender's metres and reads back in.
_LAYOUT_FORMAT = "mif.layout"
_DATA_COLLECTIONS = ("meshes", "curves", "lights", "cameras", "armatures", "lattices", "metaballs", "grease_pencils",
                     "hair_curves", "pointclouds", "volumes", "speakers", "lightprobes")


def _simple_props(o):
    out = {}
    for k in o.keys():
        if k.startswith("_") or k in ("cycles",):
            continue
        v = o.get(k)
        if isinstance(v, (bool, int, float, str)):
            out[k] = v
    return out


def _data_kind(data):
    for attr in _DATA_COLLECTIONS:
        coll = getattr(bpy.data, attr, None)
        if coll is not None and data.name in coll and coll[data.name] == data:
            return attr
    return None


def _pick_layout_objects(params, tail):
    names = params.get("objects")
    coll_name = take(params, "collection", kind=str)
    prefix = take(params, "prefix", kind=str)
    if sum(v is not None for v in (names, coll_name, prefix)) != 1:
        raise MifOpError("give the objects one way: objects [names], collection, or prefix. %s" % tail)
    if names is not None:
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
            raise MifOpError("objects is a non-empty list of object names, not %r. %s" % (names, tail))
        if len(set(names)) != len(names):
            raise MifOpError("objects names one object twice. %s" % tail)
        return [get_object(n) for n in names]
    if coll_name is not None:
        coll = bpy.data.collections.get(coll_name)
        if coll is None:
            raise MifOpError("no collection named '%s'. %s" % (coll_name, tail))
        objs = sorted(coll.all_objects, key=lambda o: o.name)
    else:
        if not prefix:
            raise MifOpError("prefix is a non-empty name start. %s" % tail)
        objs = sorted((o for o in bpy.context.scene.objects if o.name.startswith(prefix)), key=lambda o: o.name)
    if not objs:
        raise MifOpError("no object is picked by %s. %s"
                         % ("collection '%s'" % coll_name if coll_name is not None else "prefix '%s'" % prefix, tail))
    return objs


def _matrix_rows(m):
    return [[_r(m[i][j]) for j in range(4)] for i in range(4)]


def op_layout_json(params):
    """Write placed objects - name, type, world matrix, the data they share or the collection they instance,
    collections, simple custom properties - to a JSON layout (EXPORT), or place a layout again in this file (IMPORT):
    objects sharing the named data, Empties instancing the named collection, each world matrix read back.

    params:
      action (str)                                     EXPORT (default) | IMPORT
      objects [str] | collection (str) | prefix (str)  EXPORT: the objects, exactly one way
      file (str, required)                             the .json written or read
      into (str)                                       IMPORT: the collection the objects go in (default the scene's)
      skipMissing (bool)                               IMPORT: place the rows whose data is here and list the rest
                                                       (default false: a missing source refuses the whole call)
      overwrite (bool)                                 EXPORT: replace an existing file (default true)
      listLimit (int)                                  rows in the reply (default 100; the file holds them all)
    """
    reject_unknown(params, LAYOUT_JSON_PARAMS, "layout_json", notes={
        "units": "Blender's metres and world matrix; uefn_marker_manifest writes Unreal's centimetres and rotator",
        "geometry": "a layout names data that is already in the file; export_scene writes geometry",
    })
    action = _action(params, ("EXPORT", "IMPORT"), "EXPORT", _CHANGED)
    tail = _WRITTEN if action == "EXPORT" else _CHANGED
    for key in ("into", "skipMissing"):
        if params.get(key) is not None and action != "IMPORT":
            raise MifOpError("%s is IMPORT's. %s" % (key, tail))
    for key in ("objects", "collection", "prefix", "overwrite"):
        if params.get(key) is not None and action != "EXPORT":
            raise MifOpError("%s is EXPORT's. %s" % (key, tail))
    limit = _limit(params, tail)
    if action == "EXPORT":
        objs = _pick_layout_objects(params, tail)
        path, before = _output(params, tail)
        rows = []
        for o in objs:
            inst = o.instance_collection.name if o.instance_type == "COLLECTION" and o.instance_collection else None
            rows.append({"name": o.name, "type": o.type, "data": o.data.name if o.data is not None else None,
                         "dataKind": _data_kind(o.data) if o.data is not None else None,
                         "instanceCollection": inst, "parent": o.parent.name if o.parent is not None else None,
                         "collections": sorted(c.name for c in o.users_collection),
                         "matrixWorld": _matrix_rows(o.matrix_world),
                         "location": [_r(v) for v in o.matrix_world.translation],
                         "customProperties": _simple_props(o)})
        doc = {"format": _LAYOUT_FORMAT, "version": 1, "units": "metres",
               "space": "Blender world: Z up, right-handed; matrixWorld rows", "objects": rows}
        back = _write_json(path, doc)
        return {"action": "EXPORT", "file": path, "bytes": os.path.getsize(path), **replaced_fields(before),
                "objectCount": len(rows), "objects": rows[:limit], "objectsTruncated": len(rows) > limit,
                "instances": sum(1 for r in rows if r["instanceCollection"]),
                "readBack": {"objects": len(back.get("objects") or []), "matches": back.get("objects") == rows}}
    path, doc = _input_json(params, _LAYOUT_FORMAT, tail)
    rows = doc.get("objects")
    if not isinstance(rows, list) or not rows:
        raise MifOpError("'%s' holds no objects. %s" % (path, tail))
    into_name = take(params, "into", kind=str)
    if into_name is not None:
        into = bpy.data.collections.get(into_name)
        if into is None:
            raise MifOpError("no collection named '%s' - create_collection makes one. %s" % (into_name, tail))
    else:
        into = bpy.context.scene.collection
    skip = take_bool(params, "skipMissing", default=False)
    from mathutils import Matrix                    # noqa: PLC0415
    plan, missing = [], []
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not isinstance(r.get("name"), str) or not r["name"]:
            raise MifOpError("objects[%d] has no name. %s" % (i, tail))
        m = r.get("matrixWorld")
        if not isinstance(m, list) or len(m) != 4 or any(not isinstance(row, list) or len(row) != 4 for row in m):
            raise MifOpError("objects[%d] ('%s') has no 4x4 matrixWorld. %s" % (i, r["name"], tail))
        mat = Matrix([[finite_float(v, "objects[%d].matrixWorld" % i) for v in row] for row in m])
        inst, data_name, kind = r.get("instanceCollection"), r.get("data"), r.get("dataKind")
        if inst:
            src = bpy.data.collections.get(inst)
            if src is None:
                missing.append({"name": r["name"], "missing": "collection '%s'" % inst})
                continue
            plan.append((r, mat, None, src))
        elif data_name:
            coll = getattr(bpy.data, kind, None) if isinstance(kind, str) and kind in _DATA_COLLECTIONS else None
            data = coll.get(data_name) if coll is not None else None
            if data is None:
                missing.append({"name": r["name"], "missing": "%s '%s'" % (kind or "data", data_name)})
                continue
            plan.append((r, mat, data, None))
        else:
            plan.append((r, mat, None, None))
    if missing and not skip:
        raise MifOpError("%d row(s) name data this file lacks (%s) - append it first, or pass skipMissing true. %s"
                         % (len(missing), "; ".join("%s: %s" % (x["name"], x["missing"]) for x in missing[:5]), tail))
    if not plan:
        raise MifOpError("no row of '%s' can be placed here. %s" % (path, tail))
    placed = []
    for r, mat, data, src in plan:
        o = bpy.data.objects.new(r["name"], data)
        if src is not None:
            o.instance_type = "COLLECTION"
            o.instance_collection = src
        into.objects.link(o)
        o.matrix_world = mat
        for k, v in (r.get("customProperties") or {}).items():
            if isinstance(k, str) and k and isinstance(v, (bool, int, float, str)) and \
                    not (isinstance(v, float) and not math.isfinite(v)):
                o[k] = v
        placed.append((r, mat, o))
    bpy.context.view_layer.update()
    out_rows, worst = [], 0.0
    for r, mat, o in placed:
        e = max(abs(o.matrix_world[i][j] - mat[i][j]) for i in range(4) for j in range(4))
        worst = max(worst, e)
        out_rows.append({"name": o.name, "requestedName": r["name"], "nameWasSuffixed": o.name != r["name"],
                         "type": o.type, "data": o.data.name if o.data is not None else None,
                         "instanceCollection": o.instance_collection.name if o.instance_collection else None,
                         "location": [_r(v) for v in o.matrix_world.translation], "matrixError": _r(e, 8)})
    return {"action": "IMPORT", "file": path, "into": into.name, "placedCount": len(placed),
            "placed": out_rows[:limit], "placedTruncated": len(out_rows) > limit, "notPlaced": missing[:limit],
            "maxMatrixError": _r(worst, 8),
            "suffixed": sum(1 for x in out_rows if x["nameWasSuffixed"]),
            "note": "objects share the named data (linked duplicates); object_relations MAKE_SINGLE_USER separates them"}


OPS = {
    "list_exr_layers": op_list_exr_layers,
    "set_fake_user": op_set_fake_user,
    "text_block": op_text_block,
    "palette_edit": op_palette_edit,
    "pose_json": op_pose_json,
    "action_json": op_action_json,
    "layout_json": op_layout_json,
}
