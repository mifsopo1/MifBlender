"""File hand-offs that leave Blender as a description rather than a model: UEFN placement markers as a manifest
(uefn_marker_manifest), two .blend files compared (file_diff), a render farm job written as a file (render_farm_job),
the sequencer's cut as a CMX 3600 EDL (vse_export_edl), an existing mask edited (edit_mask) and the add-ons checked
for what they collide on (addon_conflict_check). 2026-11-29.

WHAT THIS IS FOR. Each of these is something a person hands to another program, not to an engine importer: a list of
points to place devices at in UEFN, the question "what did this save change", a job a render farm's queue reads, a
cut an editing program conforms, a roto mask corrected after it was made, and the add-on set checked before a
person's keys and menus behave oddly.

UNITS AND SPACES.
  uefn_marker_manifest  Unreal's: centimetres, Blender (x, y, z) m is Unreal (100x, -100y, 100z), the axes of the FBX
                        hand-off (export_mesh), rotations as Unreal's pitch / yaw / roll in degrees read off the mirrored
                        matrix the way Unreal's FMatrix::Rotator reads one - the same conversion the MCP server uses to
                        place Blender instances in Unreal.
  vse_export_edl        timeline frames at the scene's frame rate, written as non-drop-frame timecode HH:MM:SS:FF.
  edit_mask             the mask's own space: 0 to 1 across the frame's width, (0, 0) at the bottom left (create_mask's).
  file_diff             metres and radians, as Blender stores them, rounded to 5 places.

THE DATA PATH.
  uefn_marker_manifest  object.matrix_world -> the conversion -> a JSON file -> read back and compared.
  file_diff             each .blend opened by a background child Blender of this same build (--factory-startup,
                        --disable-autoexec, through childproc's slot and memory watchdog) which runs mif_dump and writes
                        a JSON summary; the open session is summarised in-process by the same source. Nothing in this
                        session changes.
  render_farm_job       the scene's render settings and frame range -> chunks -> a JSON job file -> read back. It never
                        submits, starts or contacts anything: the file is the whole of what it does.
  vse_export_edl        ops_audio's strip accessors (the 3.6-5.2 version split) -> events -> a text file -> parsed back.
  edit_mask             bpy.data.masks: layers, splines, points (create_mask's writers' shapes).
  addon_conflict_check  addon_utils (error_duplicates), the window manager's key configurations, and the draw functions
                        appended to Blender's menus, headers and panels. Read-only.
"""
import json
import math
import os
import re
import tempfile

import bpy

from .ops_common import (MifOpError, check_output_path, file_before, finite_floats, get_object, reject_unknown,
                         replaced_fields, take, take_bool, take_float, take_int)

_WRITTEN = "NOTHING was written."
_MEASURED = "NOTHING was measured."
_CHANGED = "NOTHING was changed."

UEFN_MARKER_MANIFEST_PARAMS = ("objects", "collection", "prefix", "file", "overwrite", "deviceProperty", "minSpacing",
                               "listLimit")
FILE_DIFF_PARAMS = ("file", "against", "tolerance", "listLimit", "timeout")
RENDER_FARM_JOB_PARAMS = ("file", "scene", "frameStart", "frameEnd", "frameStep", "chunkSize", "outputPath", "blender",
                          "overwrite")
VSE_EXPORT_EDL_PARAMS = ("file", "scene", "channel", "audioChannels", "title", "startTimecode", "overwrite", "listLimit")
EDIT_MASK_PARAMS = ("mask", "action", "layer", "spline", "points", "primitive", "center", "size", "feather", "cyclic",
                    "fill", "settings", "name")
ADDON_CONFLICT_CHECK_PARAMS = ("keymaps", "menus", "listLimit")


def _limit(params, tail, default=100):
    n = take_int(params, "listLimit", default=default)
    if not 1 <= n <= 10000:
        raise MifOpError("listLimit is 1-10000, not %d. %s" % (n, tail))
    return n


def _output(params, ext, tail):
    """(absolute path, file_before) for a caller's output file of this extension, refused before anything is made."""
    raw = take(params, "file", required=True, kind=str)
    # read before any test, so a malformed overwrite is refused whether or not the file exists
    overwrite = take_bool(params, "overwrite", default=True)
    path = os.path.abspath(bpy.path.abspath(raw))
    check_output_path(raw, path, "written")
    if os.path.splitext(path)[1].lower() != ext:
        raise MifOpError("file must be a %s path, got %r. %s" % (ext, raw, tail))
    folder = os.path.dirname(path)
    if not os.path.isdir(folder):
        raise MifOpError("the folder '%s' does not exist. %s" % (folder, tail))
    before = file_before(path)
    if before is not None and not overwrite:
        raise MifOpError("'%s' exists and overwrite is false. %s" % (path, tail))
    return path, before


# ===================================================================================================== uefn_marker_manifest
# UEFN LOADS NO EDITOR SCRIPT FROM OUTSIDE, so a layout planned in Blender reaches it as a list a person (or a Verse
# device's editable array) places from. Each marker is an object - an Empty usually - and its device is a custom property
# (default "uefnDevice"). The checks are the ones a placement list goes wrong on: two markers on one spot (stacked), a
# mirrored marker (negative scale: Unreal has no mirrored device), a marker that names no device.

def _matrix_to_unreal(m):
    """A Blender world matrix -> Unreal {location cm, rotation {pitch, yaw, roll} degrees, scale}: M_ue = S M S with
    S = diag(1, -1, 1), the rotator read the way Unreal's FMatrix::Rotator reads one."""
    s = (1.0, -1.0, 1.0)
    r = [[m[i][j] * s[i] * s[j] for j in range(3)] for i in range(3)]
    loc = [m[0][3] * 100.0, -m[1][3] * 100.0, m[2][3] * 100.0]
    cols = [[r[0][c], r[1][c], r[2][c]] for c in range(3)]
    scl = [math.sqrt(sum(v * v for v in col)) for col in cols]
    det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
           + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
    if det < 0:
        scl[0] = -scl[0]
    ax = [[v / (scl[c] or 1.0) for v in cols[c]] for c in range(3)]
    x, y, z = ax
    pitch = math.degrees(math.atan2(x[2], math.sqrt(x[0] ** 2 + x[1] ** 2)))
    yaw = math.degrees(math.atan2(x[1], x[0]))
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    sy_axis = (-sy, cy, 0.0)
    roll = math.degrees(math.atan2(sum(a * b for a, b in zip(z, sy_axis)), sum(a * b for a, b in zip(y, sy_axis))))

    def r4(v):
        v = round(v, 4)
        return 0.0 if v == 0 else v
    return {"location": {"x": r4(loc[0]), "y": r4(loc[1]), "z": r4(loc[2])},
            "rotation": {"pitch": r4(pitch), "yaw": r4(yaw), "roll": r4(roll)},
            "scale": {"x": r4(scl[0]), "y": r4(scl[1]), "z": r4(scl[2])}}, det < 0


def op_uefn_marker_manifest(params):
    """Write placement markers - objects named by list, collection or name prefix - to a JSON manifest in Unreal's
    centimetres and rotator, each with the UEFN device its custom property names, checked for stacked, mirrored and
    unnamed markers, and read back.

    params:
      objects [str] | collection (str) | prefix (str)   the markers: exactly one of the three (a collection counts its
                                                         children's objects too; a prefix matches the scene's objects)
      file (str, required)      the .json written; overwrite (default true)
      deviceProperty (str)      the custom property naming each marker's device (default uefnDevice)
      minSpacing (float)        two markers closer than this many metres are stacked (default 0.01, a design choice:
                                one centimetre, the manifest's own rounding is far finer)
      listLimit (int)           marker rows in the reply (default 100; the file holds them all)
    Reply: file, markerCount, markers [{name, device, blenderLocation, location {x, y, z} cm, rotation {pitch, yaw, roll},
    scale}], stacked [{a, b, distance}], mirrored, missingDevice, readBack {markers, matches}, overwrote.
    """
    reject_unknown(params, UEFN_MARKER_MANIFEST_PARAMS, "uefn_marker_manifest", notes={
        "place": "UEFN takes no editor script from outside: the manifest is placed from in UEFN",
        "format": "the manifest is JSON; Unreal's units and rotator are written in it",
    })
    tail = _WRITTEN
    names = params.get("objects")
    coll_name = take(params, "collection", kind=str)
    prefix = take(params, "prefix", kind=str)
    if sum(v is not None for v in (names, coll_name, prefix)) != 1:
        raise MifOpError("give the markers one way: objects [names], collection, or prefix. %s" % tail)
    if names is not None:
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise MifOpError("objects is a non-empty list of object names, not %r. %s" % (names, tail))
        if len(set(names)) != len(names):
            raise MifOpError("objects names one object twice. %s" % tail)
        objs = [get_object(n) for n in names]
    elif coll_name is not None:
        coll = bpy.data.collections.get(coll_name)
        if coll is None:
            raise MifOpError("no collection named '%s'. Collections: %s. %s"
                             % (coll_name, ", ".join(sorted(c.name for c in bpy.data.collections)[:25]) or "(none)",
                                tail))
        objs = sorted(coll.all_objects, key=lambda o: o.name)
    else:
        if not prefix:
            raise MifOpError("prefix is a non-empty name start. %s" % tail)
        objs = sorted((o for o in bpy.context.scene.objects if o.name.startswith(prefix)), key=lambda o: o.name)
    if not objs:
        raise MifOpError("no object is a marker by %s. %s"
                         % ("collection '%s'" % coll_name if coll_name is not None else "prefix '%s'" % prefix, tail))
    prop = take(params, "deviceProperty", default="uefnDevice", kind=str)
    if not prop:
        raise MifOpError("deviceProperty is a custom property name. %s" % tail)
    spacing = take_float(params, "minSpacing", default=0.01)
    if not spacing >= 0:
        raise MifOpError("minSpacing is 0 or more metres, not %r. %s" % (spacing, tail))
    limit = _limit(params, tail)
    path, before = _output(params, ".json", tail)

    rows, mirrored, missing = [], [], []
    for o in objs:
        conv, mirror = _matrix_to_unreal(o.matrix_world)
        dev = o.get(prop)
        dev = str(dev) if isinstance(dev, (str, int, float)) and not isinstance(dev, bool) and str(dev) else None
        row = {"name": o.name, "type": o.type, "device": dev,
               "blenderLocation": [round(v, 6) for v in o.matrix_world.translation], **conv}
        rows.append(row)
        if mirror:
            mirrored.append(o.name)
        if dev is None:
            missing.append(o.name)
    stacked = []
    pts = [(r["name"], r["blenderLocation"]) for r in rows]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.dist(pts[i][1], pts[j][1])
            if d < spacing:
                stacked.append({"a": pts[i][0], "b": pts[j][0], "distance": round(d, 6)})
    doc = {"format": "mif.uefn_markers", "version": 1, "units": "centimeters",
           "axes": "Unreal: Blender (x, y, z) m is (100x, -100y, 100z) cm; rotation pitch/yaw/roll degrees",
           "deviceProperty": prop,
           "markers": [{k: r[k] for k in ("name", "device", "location", "rotation", "scale")} for r in rows]}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    with open(path, encoding="utf-8") as fh:
        back = json.load(fh)
    got = back.get("markers") or []
    matches = (len(got) == len(rows) and all(g.get("name") == r["name"] and g.get("location") == r["location"]
                                             for g, r in zip(got, rows)))
    return {"file": path, "bytes": os.path.getsize(path), **replaced_fields(before), "markerCount": len(rows),
            "markers": rows[:limit], "markersTruncated": len(rows) > limit, "deviceProperty": prop,
            "stacked": stacked, "mirrored": mirrored, "missingDevice": missing,
            "clean": not (stacked or mirrored or missing),
            "readBack": {"markers": len(got), "matches": matches},
            "note": "UEFN places devices by hand or from a Verse device's editable list; this file is that list"}


# ================================================================================================================ file_diff
# ONE SOURCE FOR BOTH SIDES: the child Blender runs this function's own source (inspect.getsource), and the open session
# calls it in-process, so a difference is never a difference between two summarisers. It imports nothing of this add-on.
def mif_dump(bpy):
    kinds = ("objects", "meshes", "materials", "images", "actions", "collections", "scenes", "node_groups", "cameras",
             "lights", "textures", "worlds", "armatures", "curves", "texts", "sounds", "movieclips", "masks",
             "libraries", "volumes", "fonts")
    names = {}
    for k in kinds:
        coll = getattr(bpy.data, k, None)
        if coll is not None:
            names[k] = sorted(b.name for b in coll if getattr(b, "library", None) is None or k == "libraries")
    def r5(v):
        return [round(float(x), 5) for x in v]
    objects = {}
    for o in bpy.data.objects:
        row = {"type": o.type, "data": o.data.name if o.data is not None else None,
               "parent": o.parent.name if o.parent is not None else None,
               "collections": sorted(c.name for c in o.users_collection),
               "location": r5(o.location), "rotation": r5(o.rotation_euler), "scale": r5(o.scale),
               "materials": [s.material.name if s.material is not None else None for s in o.material_slots],
               "modifiers": [[m.name, m.type] for m in o.modifiers],
               "hideRender": bool(o.hide_render)}
        if o.type == "MESH" and o.data is not None:
            row["vertices"] = len(o.data.vertices)
            row["faces"] = len(o.data.polygons)
        objects[o.name] = row
    scenes = {}
    for s in bpy.data.scenes:
        r = s.render
        scenes[s.name] = {"frameStart": s.frame_start, "frameEnd": s.frame_end,
                          "fps": round(r.fps / (r.fps_base or 1.0), 5), "engine": r.engine,
                          "camera": s.camera.name if s.camera is not None else None,
                          "resolution": [r.resolution_x, r.resolution_y, r.resolution_percentage]}
    return {"blenderVersion": bpy.app.version_string, "file": bpy.data.filepath, "names": names,
            "objects": objects, "scenes": scenes}


def _dump_session():
    return mif_dump(bpy)


def _is_blend(path):
    with open(path, "rb") as fh:
        head = fh.read(7)
    # an uncompressed .blend, a zstd-compressed one (3.0+ default when compressed), a gzip one (older compression)
    return head.startswith(b"BLENDER") or head[:4] == b"\x28\xb5\x2f\xfd" or head[:2] == b"\x1f\x8b"


def _dump_file(path, timeout, tail):
    from . import childproc                                         # noqa: PLC0415
    work = tempfile.mkdtemp(prefix="mif_file_diff_")
    out = os.path.join(work, "dump.json")
    script = os.path.join(work, "dump.py")
    import inspect                                                  # noqa: PLC0415
    with open(script, "w", encoding="utf-8") as fh:
        fh.write("import bpy, json\n\n" + inspect.getsource(mif_dump) + "\n\nwith open(%r, 'w', encoding='utf-8') as fh:\n"
                 "    json.dump(mif_dump(bpy), fh)\n" % out)
    args = [bpy.app.binary_path, "-b", "--factory-startup", "--disable-autoexec", path, "--python", script]
    try:
        # A FREE SLOT IS WAITED FOR, up to a minute (a design choice): the read is short, and a refusal because another
        # Blender's job held the machine's one slot for a few seconds sent the caller round again for nothing.
        import time                                                 # noqa: PLC0415
        wait_until = time.monotonic() + min(60.0, timeout)
        while True:
            proc, rep, refusal = childproc.run(args, "file_diff", label=os.path.basename(path), timeout=timeout)
            # a slot held, or the slot registry's lock held past its own 5 s: both pass; a program that would not
            # start does not
            if proc is not None or time.monotonic() > wait_until or "could not start" in (refusal or ""):
                break
            time.sleep(1.0)
        if proc is None:
            raise MifOpError("%s %s" % (refusal, tail))
        if (rep or {}).get("timedOut"):
            raise MifOpError("reading %s took longer than %g s and was ended. %s" % (path, timeout, tail))
        if not os.path.isfile(out):
            err = (proc.stderr or proc.stdout or "")[-400:]
            raise MifOpError("this Blender (%s) could not read %s in a background process: %s %s"
                             % (bpy.app.version_string, path, err.strip() or "no summary was written.", tail))
        with open(out, encoding="utf-8") as fh:
            return json.load(fh)
    finally:
        for f in (out, script):
            try:
                os.remove(f)
            except OSError:
                pass
        try:
            os.rmdir(work)
        except OSError:
            pass


def _differs(a, b, tol):
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in a + b):
        return any(abs(x - y) > tol for x, y in zip(a, b))
    return a != b


def _diff_rows(a, b, tol, limit):
    added = sorted(set(b) - set(a))
    removed = sorted(set(a) - set(b))
    changed = []
    for name in sorted(set(a) & set(b)):
        fields = {k: [a[name].get(k), b[name].get(k)] for k in sorted(set(a[name]) | set(b[name]))
                  if _differs(a[name].get(k), b[name].get(k), tol)}
        if fields:
            changed.append({"name": name, "fields": fields})
    return {"added": added[:limit], "removed": removed[:limit], "changed": changed[:limit],
            "counts": {"added": len(added), "removed": len(removed), "changed": len(changed)}}


def op_file_diff(params):
    """Compare a .blend file with the open session, or with a second .blend - datablocks added and removed by kind,
    objects changed field by field (transform, parent, data, materials, modifiers, counts), scenes changed - each file
    read by a background Blender, so this session does not change. Read-only.

    params:
      file (str, required)   the .blend compared (side a)
      against (str)          a second .blend (side b); default this session as it is in memory
      tolerance (float)      a number differing by less than this is equal (default 1e-5, a design choice: the
                             summary rounds to 5 places)
      listLimit (int)        rows per list (default 100)
      timeout (float)        seconds each background read may take (default 120, 5-600)
    Reply: a {file, blenderVersion}, b {file or "session", blenderVersion}, datablocks {kind: {added, removed}} (by name;
    added means in b and not a), objects {added, removed, changed [{name, fields {field: [a, b]}}], counts}, scenes the
    same, identical.
    """
    reject_unknown(params, FILE_DIFF_PARAMS, "file_diff", notes={
        "merge": "file_diff reads both sides and writes nothing; append_from_file brings datablocks in",
    })
    tail = _MEASURED
    files = []
    for key in ("file", "against"):
        raw = take(params, key, required=key == "file", kind=str)
        if raw is None:
            files.append(None)
            continue
        path = os.path.abspath(bpy.path.abspath(raw))
        if not os.path.isfile(path):
            raise MifOpError("%s: no such file %s. %s" % (key, path, tail))
        if not _is_blend(path):
            raise MifOpError("%s: %s is not a .blend (its header is neither BLENDER nor a compressed one). %s"
                             % (key, path, tail))
        files.append(path)
    if files[1] is not None and os.path.normcase(files[0]) == os.path.normcase(files[1]):
        raise MifOpError("file and against are the same file. %s" % tail)
    tol = take_float(params, "tolerance", default=1e-5)
    if not tol >= 0:
        raise MifOpError("tolerance is 0 or more, not %r. %s" % (tol, tail))
    limit = _limit(params, tail)
    timeout = take_float(params, "timeout", default=120.0)
    if not 5 <= timeout <= 600:
        raise MifOpError("timeout is 5-600 seconds, not %r. %s" % (timeout, tail))
    a = _dump_file(files[0], timeout, tail)
    b = _dump_file(files[1], timeout, tail) if files[1] is not None else _dump_session()
    kinds = {}
    for k in sorted(set(a["names"]) | set(b["names"])):
        na, nb = set(a["names"].get(k, [])), set(b["names"].get(k, []))
        if na != nb:
            kinds[k] = {"added": sorted(nb - na)[:limit], "removed": sorted(na - nb)[:limit],
                        "addedCount": len(nb - na), "removedCount": len(na - nb)}
    objs = _diff_rows(a["objects"], b["objects"], tol, limit)
    scenes = _diff_rows(a["scenes"], b["scenes"], tol, limit)
    same = not kinds and not any(objs["counts"].values()) and not any(scenes["counts"].values())
    return {"a": {"file": files[0], "blenderVersion": a["blenderVersion"]},
            "b": {"file": files[1] or "session", "blenderVersion": b["blenderVersion"]},
            "datablocks": kinds, "objects": objs, "scenes": scenes, "identical": same, "tolerance": tol,
            "note": "names are compared per kind; only objects and scenes are compared field by field"}


# ========================================================================================================== render_farm_job
# A JOB FILE, NEVER A SUBMISSION. Every farm queue takes a frame range split into chunks and the command each chunk
# runs; this writes that description and stops. It names what a farm machine will not have: an unsaved session (the
# farm renders the file on disk), external files missing here or at absolute paths of this machine, no camera.

def op_render_farm_job(params):
    """Write a render farm job description - the saved .blend, the scene, its frame range split into chunks, each
    chunk's Blender command line, the output path and format, and the external files a farm machine would miss - to a
    JSON file, read back; nothing is submitted, started or contacted.

    params:
      file (str, required)       the job .json written; overwrite (default true)
      scene (str)                default the current scene
      frameStart / frameEnd / frameStep (int)   default the scene's
      chunkSize (int)            frames per chunk (default 10, 1-100000)
      outputPath (str)           the render output each command sets with -o (default the scene's own, not passed)
      blender (str)              the program each command starts (default "blender", a design choice: a farm machine's
                                 Blender is not this one's path)
    Reply: file, blendFile, scene, engine, frames, chunks [{index, frameStart, frameEnd, frames, command}], chunkCount,
    output {path, absolute, format}, unsavedChanges, externalFiles {missing, absolute, packed}, warnings, submitted
    (always false), readBack {chunks, frames, matches}, overwrote.
    """
    reject_unknown(params, RENDER_FARM_JOB_PARAMS, "render_farm_job", notes={
        "submit": "render_farm_job writes the job file only; submitting it is the farm's own tool",
        "url": "render_farm_job contacts nothing: no farm address is taken",
        "manager": "render_farm_job contacts nothing: no farm address is taken",
    })
    tail = _WRITTEN
    name = take(params, "scene", kind=str)
    sc = bpy.data.scenes.get(name) if name is not None else bpy.context.scene
    if sc is None:
        raise MifOpError("there is no scene named '%s'. Scenes: %s. %s"
                         % (name, ", ".join(s.name for s in bpy.data.scenes), tail))
    blend = bpy.data.filepath
    if not blend:
        raise MifOpError("this session has never been saved, and a farm renders a .blend on disk - save_file it first. "
                         "%s" % tail)
    if sc.camera is None:
        raise MifOpError("the scene '%s' has no camera, so every chunk would render nothing. %s" % (sc.name, tail))
    start = take_int(params, "frameStart", default=int(sc.frame_start))
    end = take_int(params, "frameEnd", default=int(sc.frame_end))
    step = take_int(params, "frameStep", default=int(sc.frame_step))
    if end < start:
        raise MifOpError("frameEnd %d is before frameStart %d. %s" % (end, start, tail))
    if not 1 <= step <= 100000:
        raise MifOpError("frameStep is 1-100000, not %d. %s" % (step, tail))
    size = take_int(params, "chunkSize", default=10)
    if not 1 <= size <= 100000:
        raise MifOpError("chunkSize is 1-100000 frames, not %d. %s" % (size, tail))
    out_path = take(params, "outputPath", kind=str)
    if out_path is not None and (not out_path or any(ord(ch) < 32 for ch in out_path)):
        raise MifOpError("outputPath is a render output path, not %r. %s" % (out_path, tail))
    prog = take(params, "blender", default="blender", kind=str)
    if not prog or any(ord(ch) < 32 for ch in prog):
        raise MifOpError("blender is the program a farm machine runs, not %r. %s" % (prog, tail))
    path, before = _output(params, ".json", tail)

    frames = list(range(start, end + 1, step))
    chunks = []
    for i in range(0, len(frames), size):
        part = frames[i:i + size]
        cmd = [prog, "-b", blend, "-S", sc.name]
        if out_path is not None:
            cmd += ["-o", out_path]
        cmd += ["-s", str(part[0]), "-e", str(part[-1]), "-j", str(step), "-a"]
        chunks.append({"index": len(chunks), "frameStart": part[0], "frameEnd": part[-1], "frames": len(part),
                       "command": cmd})
    from .ops_datablock import _external_rows   # noqa: PLC0415 - the one external-file reader (save_file's)
    from .ops_file import _is_dirty             # noqa: PLC0415 - file_info's unsaved-work test
    ext = _external_rows(["IMAGE", "SOUND", "FONT", "MOVIECLIP", "CACHE_FILE", "LIBRARY", "VOLUME"])
    missing = sorted(r["name"] for r in ext if not r["exists"] and not r["packed"])
    absolute = sorted(r["name"] for r in ext if not r["relative"] and not r["packed"])
    shown = out_path if out_path is not None else sc.render.filepath
    out_abs = not shown.startswith("//")
    dirty = _is_dirty()
    warnings = []
    if dirty:
        warnings.append("this session has unsaved changes; the farm renders %s as saved" % blend)
    if missing:
        warnings.append("%d external file(s) are missing here: %s" % (len(missing), ", ".join(missing[:10])))
    if absolute:
        warnings.append("%d external file(s) are at absolute paths of this machine: %s - manage_external_data "
                        "MAKE_RELATIVE or PACK_ALL" % (len(absolute), ", ".join(absolute[:10])))
    if out_abs:
        warnings.append("the output path %r is absolute; on a farm machine it names that machine's folder" % shown)
    r = sc.render
    job = {"format": "mif.render_job", "version": 1, "submitted": False, "blendFile": blend,
           "blenderVersion": bpy.app.version_string, "scene": sc.name, "engine": r.engine,
           "camera": sc.camera.name, "resolution": [r.resolution_x, r.resolution_y, r.resolution_percentage],
           "fps": round(r.fps / (r.fps_base or 1.0), 5), "frameStart": start, "frameEnd": end, "frameStep": step,
           "frames": len(frames), "chunkSize": size,
           "output": {"path": shown, "absolute": out_abs, "format": r.image_settings.file_format},
           "chunks": chunks, "externalFiles": {"missing": missing, "absolute": absolute,
                                               "packed": sum(1 for x in ext if x["packed"])},
           "warnings": warnings}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(job, fh, indent=1)
    with open(path, encoding="utf-8") as fh:
        back = json.load(fh)
    got = back.get("chunks") or []
    back_frames = sum(int(c.get("frames", 0)) for c in got)
    return {"file": path, "bytes": os.path.getsize(path), **replaced_fields(before),
            **{k: job[k] for k in ("blendFile", "scene", "engine", "camera", "frameStart", "frameEnd", "frameStep",
                                   "chunkSize", "output", "externalFiles", "warnings", "submitted")},
            "frames": len(frames), "chunkCount": len(chunks), "chunks": chunks[:50], "chunksTruncated": len(chunks) > 50,
            "unsavedChanges": dirty,
            "readBack": {"chunks": len(got), "frames": back_frames,
                         "matches": len(got) == len(chunks) and back_frames == len(frames)},
            "note": "a job description only: nothing was submitted, started or contacted"}


# =========================================================================================================== vse_export_edl
# CMX 3600, the cut list every editing program reads. One picture track (V) from one channel - a channel's strips never
# overlap, which the format needs - and up to two audio tracks (A, A2), each from its own channel. Cuts only: a
# transition, an effect strip, a title, a colour card, a meta and a retimed strip have no event here and are named in
# notCarried. The reel is AX for every source and the strip and file are named in comment lines (a design choice: AX
# with FROM CLIP NAME is the form editing programs relink by; an 8-character reel cut from a file name collides).
_PICTURE = ("MOVIE", "IMAGE", "SCENE", "MOVIECLIP")
_TC = re.compile(r"^(\d{2}):(\d{2}):(\d{2}):(\d{2})$")
_EVENT = re.compile(r"^(\d{3})\s+(\S+)\s+(\S+)\s+C\s+(\d\d:\d\d:\d\d:\d\d) (\d\d:\d\d:\d\d:\d\d) "
                    r"(\d\d:\d\d:\d\d:\d\d) (\d\d:\d\d:\d\d:\d\d)\s*$")


def _tc(frames, fps):
    f = frames % fps
    s = frames // fps
    return "%02d:%02d:%02d:%02d" % (s // 3600, (s // 60) % 60, s % 60, f)


def _tc_frames(tc, fps):
    m = _TC.match(tc)
    h, mi, s, f = (int(g) for g in m.groups())
    return ((h * 60 + mi) * 60 + s) * fps + f


def _content_start(st):
    """The timeline frame the strip's source frame 0 sits at - content_start on 5.2, frame_start before."""
    return float(st.content_start if "content_start" in st.bl_rna.properties else st.frame_start)


def _retimed(st):
    keys = getattr(st, "retiming_keys", None)
    if keys is not None and len(keys) > 2:
        return True
    sf = getattr(st, "speed_factor", None)
    return sf is not None and abs(float(sf) - 1.0) > 1e-6


def _source_path(st):
    if st.type == "MOVIE":
        return bpy.path.abspath(st.filepath)
    if st.type == "SOUND" and getattr(st, "sound", None) is not None:
        return bpy.path.abspath(st.sound.filepath)
    if st.type == "IMAGE" and len(st.elements):
        return os.path.join(bpy.path.abspath(st.directory), st.elements[0].filename)
    if st.type == "SCENE" and st.scene is not None:
        return "scene:" + st.scene.name
    if st.type == "MOVIECLIP" and st.clip is not None:
        return bpy.path.abspath(st.clip.filepath)
    return None


def op_vse_export_edl(params):
    """Write a scene's sequencer cut as a CMX 3600 EDL - one picture channel as track V and up to two sound channels
    as A and A2, each strip an event with source and record timecode, the clip and file named in comments - and parse
    the written file back; transitions, effects, metas and retimed strips are named as not carried.

    params:
      file (str, required)      the .edl written; overwrite (default true)
      scene (str)               whose sequencer (default as add_strip)
      channel (int)             the picture channel (default the lowest channel holding a movie, image, scene or clip
                                strip; 0 writes no picture track)
      audioChannels [int]       up to two sound channels, as A and A2 (default none)
      title (str)               the EDL's TITLE (default the scene's name)
      startTimecode (str)       the record timecode of the scene's first frame, HH:MM:SS:FF (default 01:00:00:00, a
                                design choice: the broadcast convention)
      listLimit (int)           event rows in the reply (default 100)
    Reply: file, fps (the timecode rate), dropFrame (always false), timecodeNote, events [{event, track, strip, reel,
    sourceIn, sourceOut, recordIn, recordOut, frames}], eventCount, notCarried [{strip, why}], clipped, readBack
    {events, matches}, overwrote.
    """
    reject_unknown(params, VSE_EXPORT_EDL_PARAMS, "vse_export_edl", notes={
        "format": "the EDL is CMX 3600; other cut lists are not written",
        "dropFrame": "the timecode is non-drop-frame at the scene's rate rounded to a whole number",
    })
    from .ops_audio import _fps, _seq_scene, _span, _top_strips   # noqa: PLC0415 - the strip version split
    tail = _WRITTEN
    sc = _seq_scene(params, tail)
    ed = sc.sequence_editor
    strips = list(_top_strips(ed)) if ed is not None else []
    if not strips:
        raise MifOpError("the sequencer of '%s' holds no strips. %s" % (sc.name, tail))
    chan = take_int(params, "channel", default=None)
    if chan is None:
        pics = sorted(int(s.channel) for s in strips if s.type in _PICTURE)
        chan = pics[0] if pics else 0
    elif not 0 <= chan <= 128:
        raise MifOpError("channel is 0 (no picture) to 128, not %d. %s" % (chan, tail))
    auds = params.get("audioChannels")
    if auds is None:
        auds = []
    elif (not isinstance(auds, list) or len(auds) > 2 or len(set(auds)) != len(auds)
          or any(isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 128 for c in auds)):
        raise MifOpError("audioChannels is up to two different channel numbers 1-128, not %r. %s" % (auds, tail))
    if chan in auds:
        raise MifOpError("channel %d is given as both picture and sound. %s" % (chan, tail))
    if not chan and not auds:
        raise MifOpError("no picture channel and no audioChannels: the EDL would hold no event. %s" % tail)
    title = take(params, "title", default=sc.name, kind=str)
    if any(ord(ch) < 32 for ch in title):
        raise MifOpError("title is one line of text. %s" % tail)
    real_fps = _fps(sc)
    fps = int(round(real_fps))
    if fps < 1:
        raise MifOpError("the scene's frame rate %g rounds to no whole frame a second. %s" % (real_fps, tail))
    start_tc = take(params, "startTimecode", default="01:00:00:00", kind=str)
    m = _TC.match(start_tc)
    if m is None or int(m.group(2)) > 59 or int(m.group(3)) > 59 or int(m.group(4)) >= fps:
        raise MifOpError("startTimecode is HH:MM:SS:FF with frames under %d, not %r. %s" % (fps, start_tc, tail))
    limit = _limit(params, tail)
    path, before = _output(params, ".edl", tail)

    lo, hi = int(sc.frame_start), int(sc.frame_end) + 1
    rec0 = _tc_frames(start_tc, fps)
    tracks = ([("V", chan)] if chan else []) + list(zip(("A", "A2"), auds))
    events, not_carried, clipped = [], [], []
    for st in sorted(strips, key=lambda s: (_span(s)[0], int(s.channel))):
        ch = int(st.channel)
        track = next((t for t, c in tracks if c == ch), None)
        if track is None:
            continue
        want = ("SOUND",) if track != "V" else _PICTURE
        if st.type not in want:
            not_carried.append({"strip": st.name, "type": st.type, "why": "an effect, transition, title, colour or meta "
                                "strip has no event in a cuts-only EDL" if st.type not in _PICTURE + ("SOUND",)
                                else "a %s strip on the %s track's channel" % (st.type, track)})
            continue
        if st.mute:
            not_carried.append({"strip": st.name, "type": st.type, "why": "muted"})
            continue
        if _retimed(st):
            not_carried.append({"strip": st.name, "type": st.type, "why": "retimed: a speed change has no event here"})
            continue
        a, b = _span(st)
        if b <= lo or a >= hi:
            not_carried.append({"strip": st.name, "type": st.type, "why": "outside the scene's range"})
            continue
        ca, cb = max(a, lo), min(b, hi)
        if (ca, cb) != (a, b):
            clipped.append(st.name)
        src_in = int(round(ca - _content_start(st)))
        events.append({"track": track, "strip": st.name, "type": st.type, "reel": "AX",
                       "source": _source_path(st),
                       "sourceIn": _tc(src_in, fps), "sourceOut": _tc(src_in + (cb - ca), fps),
                       "recordIn": _tc(rec0 + ca - lo, fps), "recordOut": _tc(rec0 + cb - lo, fps),
                       "frames": cb - ca})
    if not events:
        raise MifOpError("no strip on channel(s) %s makes an event (%s). %s"
                         % ([c for _t, c in tracks], "; ".join("%s: %s" % (n["strip"], n["why"])
                                                               for n in not_carried[:6]) or "they hold nothing", tail))
    for i, e in enumerate(events, 1):
        e["event"] = i
    lines = ["TITLE: %s" % title, "FCM: NON-DROP FRAME", ""]
    for e in events:
        lines.append("%03d  %-8s %-5s C        %s %s %s %s" % (e["event"], e["reel"], e["track"], e["sourceIn"],
                                                              e["sourceOut"], e["recordIn"], e["recordOut"]))
        lines.append("* FROM CLIP NAME: %s" % e["strip"])
        if e["source"]:
            lines.append("* SOURCE FILE: %s" % e["source"])
        lines.append("")
    with open(path, "w", encoding="ascii", errors="replace", newline="\r\n") as fh:
        fh.write("\n".join(lines))
    parsed = []
    with open(path, encoding="ascii", errors="replace") as fh:
        for line in fh:
            mm = _EVENT.match(line.rstrip("\r\n"))
            if mm:
                parsed.append(mm.groups())
    matches = len(parsed) == len(events) and all(
        int(p[0]) == e["event"] and p[2] == e["track"] and list(p[3:]) == [e["sourceIn"], e["sourceOut"], e["recordIn"],
                                                                          e["recordOut"]]
        for p, e in zip(parsed, events))
    return {"file": path, "bytes": os.path.getsize(path), **replaced_fields(before), "scene": sc.name, "title": title,
            "fps": fps, "dropFrame": False,
            "timecodeNote": None if abs(real_fps - fps) < 1e-6 else
            "the scene runs at %g fps; the timecode is written non-drop-frame at %d" % (real_fps, fps),
            "tracks": {t: c for t, c in tracks}, "startTimecode": start_tc,
            "events": events[:limit], "eventCount": len(events), "eventsTruncated": len(events) > limit,
            "notCarried": not_carried, "clipped": clipped,
            "readBack": {"events": len(parsed), "matches": matches}}


# ================================================================================================================ edit_mask
# create_mask makes a mask and refuses an existing name, so a roto mask could not be corrected after it was made. This
# edits one in place. A layer that holds keyed points is not restructured: removing a spline renumbers the ones after
# it, and the F-curves are stored by index, so the keys would move to another spline - refused, by name.
_MASK_ACTIONS = ("LIST", "ADD_LAYER", "REMOVE_LAYER", "SET_LAYER", "ADD_SPLINE", "REMOVE_SPLINE", "SET_POINTS",
                 "SET_SPLINE")
_LAYER_SETTINGS = {"invert": ("invert", bool), "alpha": ("alpha", float), "blend": ("blend", "enum"),
                   "falloff": ("falloff", "enum"), "hide": ("hide", bool), "hideRender": ("hide_render", bool),
                   "fillHoles": ("use_fill_holes", bool), "fillOverlap": ("use_fill_overlap", bool)}
_MASK_ACTION_KEYS = {
    "LIST": set(),
    "ADD_LAYER": {"layer", "settings"},
    "REMOVE_LAYER": {"layer"},
    "SET_LAYER": {"layer", "settings", "name"},
    "ADD_SPLINE": {"layer", "points", "primitive", "center", "size", "feather", "cyclic", "fill"},
    "REMOVE_SPLINE": {"layer", "spline"},
    "SET_POINTS": {"layer", "spline", "points", "feather"},
    "SET_SPLINE": {"layer", "spline", "cyclic", "fill", "feather"},
}


def _mask_rows(mask):
    out = []
    for layer in mask.layers:
        out.append({"name": layer.name, "invert": bool(layer.invert), "alpha": round(float(layer.alpha), 6),
                    "blend": layer.blend, "falloff": layer.falloff, "hide": bool(layer.hide),
                    "hideRender": bool(layer.hide_render),
                    "splines": [{"index": i, "points": [[round(c, 6) for c in p.co] for p in s.points],
                                 "cyclic": bool(s.use_cyclic), "fill": bool(s.use_fill),
                                 "feather": [round(float(p.weight), 6) for p in s.points]}
                                for i, s in enumerate(layer.splines)]})
    return out


def _keyed_in_layer(mask, layer):
    ad = mask.animation_data
    act = ad.action if ad is not None else None
    if act is None:
        return 0
    from .ops_anim import _fcurves      # noqa: PLC0415 - the slotted-action accessor (4.4+ layers)
    tag = 'layers["%s"]' % bpy.utils.escape_identifier(layer.name)
    return sum(1 for fc in _fcurves(mask) if fc.data_path.startswith(tag))


def _mask_points(params, tail):
    """(points [[x, y]], handle type) from points or a primitive with center and size."""
    from .ops_video import _mask_primitive  # noqa: PLC0415 - create_mask's own primitives
    if (params.get("points") is None) == (params.get("primitive") is None):
        raise MifOpError("give points [[x, y], ...] OR primitive CIRCLE | SQUARE. %s" % tail)
    if params.get("primitive") is not None:
        if not isinstance(params["primitive"], str):
            raise MifOpError("primitive is CIRCLE or SQUARE. %s" % tail)
        c = params.get("center", [0.5, 0.5])
        if not isinstance(c, list) or len(c) != 2:
            raise MifOpError("center is [x, y]. %s" % tail)
        c = finite_floats(c, "center")
        size = take_float(params, "size", default=0.5)
        if not size > 0:
            raise MifOpError("size is above 0. %s" % tail)
        return _mask_primitive(params["primitive"].upper(), c, size, tail)
    for k in ("center", "size"):
        if params.get(k) is not None:
            raise MifOpError("%s goes with primitive. %s" % (k, tail))
    raw = params["points"]
    if not isinstance(raw, list) or len(raw) < 2 or not all(isinstance(p, list) and len(p) == 2 for p in raw):
        raise MifOpError("points is a list of at least 2 [x, y]. %s" % tail)
    return [finite_floats(p, "points") for p in raw], "VECTOR"


def _feather(params, tail):
    if params.get("feather") is None:
        return None
    f = take_float(params, "feather")
    if not 0.0 <= f <= 1.0:
        raise MifOpError("feather is 0-1, not %g. %s" % (f, tail))
    return f


def _layer_settings(raw, tail):
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not raw:
        raise MifOpError("settings is {%s}. %s" % (", ".join(sorted(_LAYER_SETTINGS)), tail))
    bad = sorted(set(raw) - set(_LAYER_SETTINGS))
    if bad:
        raise MifOpError("settings has unknown key(s) %s - accepted: %s. %s"
                         % (bad, ", ".join(sorted(_LAYER_SETTINGS)), tail))
    out = {}
    for k, v in raw.items():
        attr, kind = _LAYER_SETTINGS[k]
        if kind is bool:
            if not isinstance(v, bool):
                raise MifOpError("settings.%s is true or false, got %r. %s" % (k, v, tail))
        elif kind is float:
            v = finite_floats([v], "settings." + k)[0]
            if not 0.0 <= v <= 1.0:
                raise MifOpError("settings.%s is 0-1, got %g. %s" % (k, v, tail))
        else:
            items = [e.identifier for e in bpy.types.MaskLayer.bl_rna.properties[attr].enum_items]
            v = v.upper() if isinstance(v, str) else None
            if v not in items:
                raise MifOpError("settings.%s is one of %s, got %r. %s" % (k, ", ".join(items), raw[k], tail))
        out[attr] = v
    return out


def op_edit_mask(params):
    """List or edit an existing mask: add, remove or set a layer (invert, alpha, blend, falloff, hide, fill), add or
    remove a spline, replace a spline's points, set a spline's cyclic, fill and feather - each change read back;
    create_mask makes a new one.

    params:
      mask (str, required)     the mask
      action (str)             LIST (default) | ADD_LAYER | REMOVE_LAYER | SET_LAYER | ADD_SPLINE | REMOVE_SPLINE |
                               SET_POINTS | SET_SPLINE
      layer (str)              the layer (required but for LIST; for ADD_LAYER the new layer's name)
      spline (int)             the spline's index in its layer (REMOVE_SPLINE, SET_POINTS, SET_SPLINE)
      points [[x, y], ...] | primitive CIRCLE|SQUARE + center [x, y] + size   ADD_SPLINE; SET_POINTS takes points
      feather (0-1)            every point's feather weight; cyclic (bool), fill (bool)   ADD_SPLINE, SET_SPLINE
      settings {invert, alpha, blend, falloff, hide, hideRender, fillHoles, fillOverlap}   ADD_LAYER, SET_LAYER
      name (str)               SET_LAYER: the layer's new name
    A layer with keyed points is not restructured (REMOVE_SPLINE, SET_POINTS with another count, REMOVE_LAYER): the
    keys are stored by spline and point index and would move to others. Coordinates are create_mask's.
    Reply: mask, action, layers (each spline's points, cyclic, fill, feather, read back), changed.
    """
    reject_unknown(params, EDIT_MASK_PARAMS, "edit_mask", notes={
        "keys": "edit_mask does not key; create_mask keys points at frames",
        "parent": "create_mask parents a spline to a tracking marker",
    })
    tail = _CHANGED
    mask_name = take(params, "mask", required=True, kind=str)
    mask = bpy.data.masks.get(mask_name)
    if mask is None:
        raise MifOpError("no mask named '%s'. Masks: %s. %s"
                         % (mask_name, ", ".join(sorted(m.name for m in bpy.data.masks)) or "(none)", tail))
    action = take(params, "action", default="LIST", kind=str).upper()
    if action not in _MASK_ACTIONS:
        raise MifOpError("action is one of %s, got %r. %s" % (", ".join(_MASK_ACTIONS), params.get("action"), tail))
    extra = sorted(k for k in params if k not in ("mask", "action") and k not in _MASK_ACTION_KEYS[action]
                   and params[k] is not None)
    if extra:
        raise MifOpError("%s takes %s; %s %s not for it. %s"
                         % (action, ", ".join(sorted(_MASK_ACTION_KEYS[action])) or "nothing more", ", ".join(extra),
                            "is" if len(extra) == 1 else "are", tail))
    if action == "LIST":
        return {"mask": mask.name, "action": action, "layers": _mask_rows(mask), "changed": False,
                "space": "0 to 1 across the frame's width, (0, 0) bottom left"}
    lname = take(params, "layer", required=True, kind=str)
    layer = mask.layers.get(lname)
    changed = {}
    if action == "ADD_LAYER":
        if layer is not None:
            raise MifOpError("the mask '%s' has a layer '%s' already. %s" % (mask.name, lname, tail))
        sets = _layer_settings(params.get("settings"), tail)
        layer = mask.layers.new(name=lname)
        for k, v in sets.items():
            setattr(layer, k, v)
        changed = {"addedLayer": layer.name, "requestedName": lname, "settings": sets or None}
        return {"mask": mask.name, "action": action, "layers": _mask_rows(mask), "changed": changed}
    if layer is None:
        raise MifOpError("the mask '%s' has no layer '%s'. Layers: %s. %s"
                         % (mask.name, lname, ", ".join(lr.name for lr in mask.layers) or "(none)", tail))
    keyed = _keyed_in_layer(mask, layer)
    spline = None
    if action in ("REMOVE_SPLINE", "SET_POINTS", "SET_SPLINE"):
        si = take_int(params, "spline", required=True)
        if not 0 <= si < len(layer.splines):
            raise MifOpError("spline %d is not in layer '%s', which has %d (0-%d). %s"
                             % (si, layer.name, len(layer.splines), len(layer.splines) - 1, tail))
        spline = layer.splines[si]
    if action == "REMOVE_LAYER":
        if keyed:
            raise MifOpError("the layer '%s' has %d keyed channel(s); removing it leaves them pointing at nothing. %s"
                             % (layer.name, keyed, tail))
        mask.layers.remove(layer)
        changed = {"removedLayer": lname}
    elif action == "SET_LAYER":
        sets = _layer_settings(params.get("settings"), tail)
        new = take(params, "name", kind=str)
        if new is not None:
            if not new or mask.layers.get(new) is not None:
                raise MifOpError("name %r is empty or another layer's. %s" % (new, tail))
            if keyed:
                raise MifOpError("the layer '%s' has %d keyed channel(s), stored under its name - a rename would cut "
                                 "them off. %s" % (layer.name, keyed, tail))
        if not sets and new is None:
            raise MifOpError("SET_LAYER needs settings or name. %s" % tail)
        for k, v in sets.items():
            setattr(layer, k, v)
        if new is not None:
            layer.name = new
        changed = {"layer": layer.name, "settings": {k: getattr(layer, k) for k in sets} or None,
                   "renamedFrom": lname if new is not None else None}
    elif action == "ADD_SPLINE":
        pts, handle = _mask_points(params, tail)
        feather = _feather(params, tail)
        cyc = take_bool(params, "cyclic", default=True)
        fill = take_bool(params, "fill", default=True)
        spl = layer.splines.new()
        spl.points.add(len(pts) - len(spl.points))      # a new spline starts with one point (create_mask's measure)
        for p, xy in zip(spl.points, pts):
            p.co = xy
            p.handle_left_type = p.handle_right_type = handle
            p.weight = feather if feather is not None else 0.0
        spl.use_cyclic = cyc
        spl.use_fill = fill
        changed = {"addedSpline": len(layer.splines) - 1, "points": len(spl.points)}
    elif action == "REMOVE_SPLINE":
        if keyed:
            raise MifOpError("the layer '%s' has %d keyed channel(s), stored by spline index; removing spline %d "
                             "would move them to the next one. %s" % (layer.name, keyed, si, tail))
        layer.splines.remove(spline)
        changed = {"removedSpline": si}
    elif action == "SET_POINTS":
        if params.get("primitive") is not None:
            raise MifOpError("SET_POINTS takes points. %s" % tail)
        pts, _h = _mask_points(params, tail)
        feather = _feather(params, tail)
        if keyed and len(pts) != len(spline.points):
            raise MifOpError("the layer '%s' has %d keyed channel(s), stored by point index; give the same %d points. "
                             "%s" % (layer.name, keyed, len(spline.points), tail))
        have = len(spline.points)
        if len(pts) > have:
            spline.points.add(len(pts) - have)
            for p in list(spline.points)[have:]:
                p.handle_left_type = p.handle_right_type = "VECTOR"
        while len(spline.points) > len(pts):
            spline.points.remove(spline.points[len(spline.points) - 1])
        for p, xy in zip(spline.points, pts):
            p.co = xy
            if feather is not None:
                p.weight = feather
        changed = {"spline": si, "pointsBefore": have, "points": len(spline.points),
                   "keyedNote": "the layer is keyed: a keyed point returns to its key on the next frame change"
                   if keyed else None}
    elif action == "SET_SPLINE":
        feather = _feather(params, tail)
        cyc = take_bool(params, "cyclic", default=None) if params.get("cyclic") is not None else None
        fill = take_bool(params, "fill", default=None) if params.get("fill") is not None else None
        if cyc is None and fill is None and feather is None:
            raise MifOpError("SET_SPLINE needs cyclic, fill or feather. %s" % tail)
        if cyc is not None:
            spline.use_cyclic = cyc
        if fill is not None:
            spline.use_fill = fill
        if feather is not None:
            for p in spline.points:
                p.weight = feather
        changed = {"spline": si, "cyclic": bool(spline.use_cyclic), "fill": bool(spline.use_fill),
                   "feather": feather}
    return {"mask": mask.name, "action": action, "layers": _mask_rows(mask), "changed": changed,
            "space": "0 to 1 across the frame's width, (0, 0) bottom left"}


# ===================================================================================================== addon_conflict_check
# THREE COLLISIONS THAT BREAK A SESSION QUIETLY. An add-on module found twice on the add-on paths (Blender loads one and
# names the other only in addon_utils.error_duplicates). Two key map items on one chord in one key map with different
# operators (whichever Blender meets first wins; a person sees a key "stop working"). A draw function appended to a menu,
# header or panel more than once (the entry draws twice: an add-on registered twice without its unregister), or one
# whose module is an add-on that is no longer enabled (an unregister that forgot to remove it).
#
# IN A BACKGROUND BLENDER Blender's default key configuration holds almost nothing (measured: 12 items on 3.6.23 and
# 5.2.1 against thousands in a window), so a chord against Blender's own keys is found only in a windowed session; the
# add-on key configuration is complete in both.

def _chord(item):
    return (item.type, item.value, bool(item.any), bool(item.ctrl), bool(item.shift), bool(item.alt), bool(item.oskey),
            item.key_modifier)


def op_addon_conflict_check(params):
    """Check the installed add-ons for what they collide on - a module found twice on the add-on paths, two key map
    items on one chord bound to different operators, a draw function appended twice to one menu or left by an add-on
    no longer enabled. Read-only.

    params:
      keymaps (bool)   check key maps (default true): the add-on key configuration against itself and against Blender's
                       own and the user's, where they hold items
      menus (bool)     check the draw functions appended to menus, headers and panels (default true)
      listLimit (int)  rows per list (default 100)
    Reply: duplicates [{module, paths}], keymapConflicts [{keymap, space, region, chord, a {operator, keyconfig},
    b {...}}], keyconfigItems {default, addon, user}, menuDuplicates [{type, function, module, count}], menuStale
    [{type, function, module}], clean, keymapNote.
    """
    reject_unknown(params, ADDON_CONFLICT_CHECK_PARAMS, "addon_conflict_check", notes={
        "fix": "addon_conflict_check is read-only; enable_addon disables an add-on",
    })
    tail = _MEASURED
    do_keys = take_bool(params, "keymaps", default=True)
    do_menus = take_bool(params, "menus", default=True)
    if not do_keys and not do_menus:
        raise MifOpError("keymaps and menus are both false: nothing would be checked (duplicates are always). "
                         "Set one. %s" % tail)
    limit = _limit(params, tail)
    import addon_utils                                             # noqa: PLC0415
    import sys                                                     # noqa: PLC0415
    addon_utils.modules(refresh=False)
    dups = [{"module": d[0], "paths": [str(x) for x in d[1:]]} for d in getattr(addon_utils, "error_duplicates", [])]
    out = {"duplicates": dups}
    if do_keys:
        wm = bpy.context.window_manager
        configs = [(n, getattr(wm.keyconfigs, n, None)) for n in ("addon", "default", "user")]
        configs = [(n, kc) for n, kc in configs if kc is not None]
        counts = {n: sum(len(km.keymap_items) for km in kc.keymaps) for n, kc in configs}
        by_key = {}
        for n, kc in configs:
            for km in kc.keymaps:
                for it in km.keymap_items:
                    if not it.active or it.type in ("NONE", "") or not it.idname:
                        continue
                    k = (km.name, km.space_type, km.region_type, _chord(it))
                    by_key.setdefault(k, []).append((n, it))
        conflicts = []
        for (kmn, space, region, _c), items in sorted(by_key.items(), key=lambda kv: kv[0][:3]):
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    (na, ia), (nb, ib) = items[i], items[j]
                    if ia.idname == ib.idname or "addon" not in (na, nb):
                        continue
                    if {na, nb} == {"default", "user"}:
                        continue
                    conflicts.append({"keymap": kmn, "space": space, "region": region,
                                      "chord": "%s %s" % (ia.to_string(), ia.value),
                                      "a": {"operator": ia.idname, "keyconfig": na},
                                      "b": {"operator": ib.idname, "keyconfig": nb}})
        out.update({"keymapConflicts": conflicts[:limit], "keymapConflictCount": len(conflicts),
                    "keyconfigItems": counts,
                    "keymapNote": ("this is a background Blender: Blender's own key configuration holds %d items here, "
                                   "so a chord against Blender's own keys is found only in a windowed session"
                                   % counts.get("default", 0)) if bpy.app.background else None})
    if do_menus:
        enabled = {a.module for a in bpy.context.preferences.addons}
        addon_names = {m.__name__ for m in addon_utils.modules(refresh=False)}
        dupes, stale = [], []
        for tname in sorted(dir(bpy.types)):
            cls = getattr(bpy.types, tname, None)
            if not isinstance(cls, type) or not issubclass(cls, (bpy.types.Menu, bpy.types.Header, bpy.types.Panel)):
                continue
            funcs = getattr(getattr(cls, "draw", None), "_draw_funcs", None)
            if not funcs:
                continue
            seen = {}
            for f in funcs:
                seen.setdefault(id(f), [f, 0])[1] += 1
            for f, n in seen.values():
                mod = getattr(f, "__module__", None) or "?"
                fname = getattr(f, "__qualname__", None) or getattr(f, "__name__", None) or repr(f)
                if n > 1:
                    dupes.append({"type": tname, "function": fname, "module": mod, "count": n})
                top = mod.split(".")[0]
                if (mod in addon_names or top in addon_names) and mod not in enabled and top not in enabled:
                    stale.append({"type": tname, "function": fname, "module": mod,
                                  "loaded": mod in sys.modules})
        out.update({"menuDuplicates": dupes[:limit], "menuStale": stale[:limit]})
    out["clean"] = not (dups or out.get("keymapConflicts") or out.get("menuDuplicates") or out.get("menuStale"))
    return out


OPS = {
    "uefn_marker_manifest": op_uefn_marker_manifest,
    "file_diff": op_file_diff,
    "render_farm_job": op_render_farm_job,
    "vse_export_edl": op_vse_export_edl,
    "edit_mask": op_edit_mask,
    "addon_conflict_check": op_addon_conflict_check,
}
