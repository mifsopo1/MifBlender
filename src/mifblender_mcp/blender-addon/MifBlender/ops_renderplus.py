"""Render batches, render time estimates and a render's noise, measured (2026-11-29).

WHAT THIS IS FOR. Looking at a scene from several cameras or frames at once, knowing before a render whether it will
take two seconds or two hours, and telling a noisy render from a clean one without looking at it. render_still renders
one frame from the scene camera; render_animation renders a saved file's range out of process; nothing rendered a set
of cameras and frames into one sheet, said how long a render would take, or measured noise.

THE DATA PATH.
  render_batch           each render is render_still's own call (its output checks, its file measurement and its
                         restore of the render settings), the scene camera switched before it; the scene camera and
                         frame are put back after. The sheet is the rendered files read back (Image.pixels) and tiled.
  render_time_estimate   two render_still calls of the current frame into the system temp folder - a tiny one for the
                         fixed cost and one at probeScale of the target size at the target samples - and a fit
                         t = overhead + k x pixels x samples between them. The files are removed.
  render_preflight       compositor_info, the external-file reader, the writable-folder probe and render_time_estimate,
                         called in turn and each answer turned into a pass / fail / warn row; nothing is written.
  render_noise_report    an image's pixels (a file on disk, loaded and removed again, or an image in the file), as
                         stored, read with Image.pixels.foreach_get.
"""
import math
import os
import tempfile
import time

import bpy

from .ops_common import (MifOpError, abs_output_path, check_output_path, check_writable_dir, get_object,
                         live_simulations, reject_unknown, take, take_bool, take_float, take_int)

_RENDERED = "NOTHING was rendered."
_READ = "NOTHING was read."
_BATCH_CAP = 64                      # design choice: renders one batch call makes (each holds Blender's one thread)


def _pixels(img):
    """An image's pixels as a numpy (h, w, channels) float array, bottom row first, as Blender stores them."""
    import numpy as np
    w, h = img.size
    ch = img.channels
    buf = np.empty(w * h * ch, dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape(h, w, ch)


def _load(path, tail):
    try:
        return bpy.data.images.load(path, check_existing=False)
    except RuntimeError as exc:
        raise MifOpError("Blender cannot read '%s' as an image (%s). %s" % (path, str(exc).strip(), tail))


# ------------------------------------------------------------------------------------------------------ render_batch

RENDER_BATCH_PARAMS = ("frames", "cameras", "outputDir", "prefix", "overwrite", "sheet", "columns", "resolutionX",
                       "resolutionY", "samples", "maxSeconds", "allowSimulation")


def op_render_batch(params):
    """Render a set of cameras and frames in one call, one file each, and tile them into one contact sheet - a scene
    seen from every angle, or a shot at several moments - each render measured on disk.

    params:
      frames [int]          the frames (default the current one)
      cameras [str]         camera objects (default the scene camera); every camera renders every frame
      outputDir (str)       required, where the files go: <prefix>_<camera>_<frame>.<the scene's format>
      prefix (str)          default "batch"
      overwrite (bool)      default false: a file already there is refused before anything renders
      sheet (str)           also write a PNG contact sheet here: one cell per render, one row per camera with its frames
                            left to right (or `columns` cells a row in render order)
      columns (int)         cells per sheet row
      resolutionX / resolutionY / samples   this batch's render size and samples (render_still's; put back after)
      maxSeconds (float)    stop starting renders after this long (default 120, at most 600)
      allowSimulation (bool) frames that step a live simulation are refused without it
    Reply: renders [{camera, frame, file, wroteFile, fileBytes, seconds}], rendered, skipped (past maxSeconds), sheet
    {file, width, height, columns, rows, cell}, cameraRestored, frameRestored.
    """
    reject_unknown(params, RENDER_BATCH_PARAMS, "render_batch")
    tail = _RENDERED
    sc = bpy.context.scene
    cams = params.get("cameras")
    if cams is None:
        if sc.camera is None:
            raise MifOpError("the scene has no camera - pass cameras, or make one with create_camera. %s" % tail)
        cam_objs = [sc.camera]
    else:
        if not isinstance(cams, list) or not cams or not all(isinstance(c, str) for c in cams):
            raise MifOpError("cameras is a non-empty list of camera object names, not %r. %s" % (cams, tail))
        if len(set(cams)) != len(cams):
            raise MifOpError("cameras names one camera twice. %s" % tail)
        cam_objs = []
        for c in cams:
            o = get_object(c)
            if o.type != "CAMERA":
                raise MifOpError("'%s' is a %s, not a camera. %s" % (o.name, o.type, tail))
            cam_objs.append(o)
    frames = params.get("frames")
    if frames is None:
        frames = [int(sc.frame_current)]
    elif (not isinstance(frames, list) or not frames
          or not all(isinstance(f, int) and not isinstance(f, bool) for f in frames)):
        raise MifOpError("frames is a non-empty list of whole frame numbers, not %r. %s" % (frames, tail))
    if len(set(frames)) != len(frames):
        raise MifOpError("frames names one frame twice. %s" % tail)
    n = len(frames) * len(cam_objs)
    if n > _BATCH_CAP:
        raise MifOpError("%d cameras x %d frames is %d renders; one call makes up to %d. %s"
                         % (len(cam_objs), len(frames), n, _BATCH_CAP, tail))
    out_dir = take(params, "outputDir", required=True, kind=str)
    out_dir = abs_output_path(out_dir)
    prefix = take(params, "prefix", default="batch", kind=str)
    if not prefix or any(ch in prefix for ch in '\\/:*?"<>|'):
        raise MifOpError("prefix is a plain file-name part, not %r. %s" % (prefix, tail))
    overwrite = take_bool(params, "overwrite", default=False)
    max_s = take_float(params, "maxSeconds", default=120.0)
    if not (math.isfinite(max_s) and 0 < max_s <= 600):
        raise MifOpError("maxSeconds is above 0 and at most 600, not %r. %s" % (max_s, tail))
    allow = take_bool(params, "allowSimulation", default=False)
    sheet = take(params, "sheet", kind=str)
    columns = take_int(params, "columns", default=None)
    if columns is not None and not 1 <= columns <= n:
        raise MifOpError("columns is 1-%d (the renders), not %d. %s" % (n, columns, tail))
    overrides = {}
    for k in ("resolutionX", "resolutionY", "samples"):
        v = take_int(params, k, default=None)
        if v is not None:
            if not 1 <= v <= 65536:
                raise MifOpError("%s is 1-65536, not %d. %s" % (k, v, tail))
            overrides[k] = v
    try:
        check_writable_dir(out_dir)
    except OSError as exc:
        raise MifOpError("cannot write to %s: %s. %s" % (out_dir, exc, tail))
    ext = sc.render.file_extension or ".png"
    plan = []
    for cam in cam_objs:
        for f in frames:
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in cam.name)
            # the frame number is written into the name here: a still render keeps a '#' in its path literally
            stem = os.path.join(out_dir, "%s_%s_%04d" % (prefix, safe, f))
            plan.append((cam, f, stem, stem + ext))
    if not overwrite:
        there = [p for _c, _f, _s, p in plan if os.path.exists(p)]
        if there:
            raise MifOpError("%d file(s) are already there (%s) - pass overwrite true, or another prefix. %s"
                             % (len(there), os.path.basename(there[0]), tail))
    sheet_path = None
    if sheet is not None:
        sheet_path = abs_output_path(sheet)
        if not sheet_path.lower().endswith(".png"):
            raise MifOpError("sheet is a .png path, not %r. %s" % (sheet, tail))
        check_output_path(sheet, sheet_path, "rendered")
        if os.path.exists(sheet_path) and not overwrite:
            raise MifOpError("the sheet %s is already there - pass overwrite true. %s" % (sheet_path, tail))
    others, _cols, _gn = live_simulations(frames + [int(sc.frame_current)], sc)
    if others and not allow:
        raise MifOpError("rendering frames %s steps %d live simulation(s) (%s) - bake them, or pass "
                         "allowSimulation true. %s" % (frames, len(others), ", ".join(
                             "%s%s" % (r["object"] + " / " if r["object"] else "", r["modifier"]) for r in others),
                             tail))
    from .ops_render import op_render_still
    cam0, frame0 = sc.camera, int(sc.frame_current)
    rows, skipped, t0 = [], [], time.time()
    try:
        for cam, f, stem, _path in plan:
            if time.time() - t0 > max_s:
                skipped.append({"camera": cam.name, "frame": f})
                continue
            sc.camera = cam
            call = dict(overrides, filePath=stem, frame=f, allowSimulation=True)
            r = op_render_still(call)
            rows.append({"camera": cam.name, "frame": f, "file": r.get("filePath"),
                         "wroteFile": bool(r.get("wroteFile")), "fileBytes": r.get("fileBytes"),
                         "seconds": r.get("elapsedSeconds"), "resolution": r.get("resolution")})
    finally:
        sc.camera = cam0
        if int(sc.frame_current) != frame0:
            sc.frame_set(frame0)
    out = {"rendered": sum(1 for r in rows if r["wroteFile"]), "renders": rows, "skipped": skipped,
           "totalSeconds": round(time.time() - t0, 3), "cameraRestored": sc.camera == cam0,
           "frameRestored": int(sc.frame_current) == frame0}
    if skipped:
        out["skippedNote"] = "%d render(s) not started: maxSeconds %g passed" % (len(skipped), max_s)
    if sheet_path is not None:
        out["sheet"] = _sheet(rows, sheet_path, columns, len(frames))
    return out


def _sheet(rows, path, columns, per_camera):
    # Absolute again here, not only in the caller: every Image.save() the add-on makes takes a resolved path
    # (ops_common.abs_output_path; a relative one writes nothing with no .blend open). Idempotent on an absolute one.
    path = abs_output_path(path)
    import numpy as np
    done = [r for r in rows if r["wroteFile"]]
    if not done:
        return {"file": None, "note": "no render was written, so no sheet"}
    imgs = []
    try:
        for r in done:
            imgs.append(_load(r["file"], "The sheet was not written."))
        sizes = {tuple(i.size) for i in imgs}
        if len(sizes) != 1:
            return {"file": None, "note": "the renders are different sizes (%s); no sheet" % sorted(sizes)}
        w, h = imgs[0].size
        cols = columns or per_camera
        nrows = int(math.ceil(len(imgs) / float(cols)))
        canvas = np.zeros((nrows * h, cols * w, 4), dtype=np.float32)
        canvas[..., 3] = 1.0
        for k, img in enumerate(imgs):
            px = _pixels(img)
            if px.shape[2] == 3:
                px = np.concatenate([px, np.ones((h, w, 1), dtype=np.float32)], axis=2)
            r, c = divmod(k, cols)
            top = (nrows - 1 - r) * h          # Blender's rows run bottom-up; row 0 of the sheet is at the top
            canvas[top:top + h, c * w:(c + 1) * w, :] = px[..., :4]
    finally:
        for img in imgs:
            bpy.data.images.remove(img)
    out = bpy.data.images.new("mif_render_sheet", cols * w, nrows * h, alpha=True)
    try:
        out.pixels.foreach_set(canvas.ravel())
        out.filepath_raw = path
        out.file_format = "PNG"
        out.save()
    finally:
        bpy.data.images.remove(out)
    return {"file": path, "written": os.path.isfile(path), "bytes": os.path.getsize(path) if os.path.isfile(path)
            else None, "width": cols * w, "height": nrows * h, "columns": cols, "rows": nrows, "cell": [w, h],
            "order": "left to right, top to bottom, in render order"}


# ----------------------------------------------------------------------------------------------- render_time_estimate

RENDER_TIME_ESTIMATE_PARAMS = ("probeScale", "frames", "resolutionX", "resolutionY", "percentage", "samples")


def op_render_time_estimate(params):
    """Estimate how long the scene's render will take - a frame and its whole range - from two small timed renders of
    the current frame, before committing to the real one.

    params:
      probeScale (float)    the measured probe's size as a share of the target's width and height (default 0.25,
                            0.05-1): larger is slower to measure and closer to the truth
      frames (int)          frames to multiply by (default the scene's range at its frame step)
      resolutionX / resolutionY / percentage / samples   estimate for these instead of the scene's own
    THE MODEL, a design choice: render time t = overhead + k x pixels x samples. A 4 x 4 one-sample render gives the
    overhead (after one warm-up render, which pays one-off costs such as loading kernels); the probe at the target's
    samples gives k. Not modelled: content that changes over the frames, adaptive sampling, denoising, a cache built
    once. Nothing in the scene changes; the probe files go to the system temp folder and are removed.
    Reply: engine, target {resolution, samples, pixels}, probes [{resolution, samples, seconds}], warmupSeconds,
    overheadSeconds, secondsPerFrame, frames, totalSeconds, overInProcessLimit (the add-on's 150 s for one call:
    render_still past it reads as a hung bridge; render_animation renders out of process).
    """
    reject_unknown(params, RENDER_TIME_ESTIMATE_PARAMS, "render_time_estimate")
    tail = _RENDERED
    sc = bpy.context.scene
    if sc.camera is None:
        raise MifOpError("the scene has no camera, so there is nothing to time. %s" % tail)
    scale = take_float(params, "probeScale", default=0.25)
    if not (math.isfinite(scale) and 0.05 <= scale <= 1.0):
        raise MifOpError("probeScale is 0.05-1, not %r. %s" % (scale, tail))
    r = sc.render
    dims = {}
    for k, cur, lo, hi in (("resolutionX", r.resolution_x, 4, 65536), ("resolutionY", r.resolution_y, 4, 65536),
                           ("percentage", r.resolution_percentage, 1, 32767)):
        v = take_int(params, k, default=cur)
        if not lo <= v <= hi:
            raise MifOpError("%s is %d-%d, not %d. %s" % (k, lo, hi, v, tail))
        dims[k] = v
    from .ops_render import _samples_in_use, op_render_still
    s_now, s_on = _samples_in_use(sc)
    samples = take_int(params, "samples", default=s_now if s_now is not None else 1)
    if params.get("samples") is not None and s_now is None:
        raise MifOpError("the %s engine has no sample count to estimate for. %s" % (r.engine, tail))
    if not 1 <= samples <= 1 << 24:
        raise MifOpError("samples is 1 or more, not %d. %s" % (samples, tail))
    step = max(int(sc.frame_step), 1)
    frames = take_int(params, "frames", default=len(range(int(sc.frame_start), int(sc.frame_end) + 1, step)))
    if not 1 <= frames <= 1000000:
        raise MifOpError("frames is 1-1000000, not %d. %s" % (frames, tail))
    tw = max(int(dims["resolutionX"] * dims["percentage"] / 100.0), 1)
    th = max(int(dims["resolutionY"] * dims["percentage"] / 100.0), 1)
    px_target = tw * th
    pw, ph = max(int(round(tw * scale)), 4), max(int(round(th * scale)), 4)
    tmp = os.path.join(tempfile.gettempdir(), "mif_time_probe_%d" % os.getpid())
    with_samples = s_now is not None

    def probe(w, h, s):
        call = {"filePath": tmp, "resolutionX": w, "resolutionY": h, "percentage": 100}
        if with_samples:
            call["samples"] = s
        res = op_render_still(call)
        path = res.get("filePath")
        if path and os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass
        return float(res.get("elapsedSeconds") or 0.0)

    warm = probe(4, 4, 1)
    t_a = probe(4, 4, 1)
    t_b = probe(pw, ph, samples)
    work_a, work_b = 16.0 * 1, float(pw * ph * (samples if with_samples else 1))
    work_t = float(px_target * (samples if with_samples else 1))
    k = max((t_b - t_a) / (work_b - work_a), 0.0) if work_b > work_a else 0.0
    per_frame = t_a + k * (work_t - work_a)
    from .server import DEFAULT_JOB_TIMEOUT
    out = {"engine": r.engine, "samplesOn": s_on,
           "target": {"resolution": [tw, th], "samples": samples if with_samples else None, "pixels": px_target},
           "probes": [{"resolution": [4, 4], "samples": 1 if with_samples else None, "seconds": round(t_a, 4)},
                      {"resolution": [pw, ph], "samples": samples if with_samples else None,
                       "seconds": round(t_b, 4)}],
           "warmupSeconds": round(warm, 4), "overheadSeconds": round(t_a, 4),
           "secondsPerMegaPixelSample": round(k * 1e6, 6), "secondsPerFrame": round(per_frame, 3),
           "frames": frames, "totalSeconds": round(per_frame * frames, 3),
           "overInProcessLimit": per_frame > DEFAULT_JOB_TIMEOUT, "inProcessLimitSeconds": DEFAULT_JOB_TIMEOUT,
           "model": "overhead + k x pixels x samples, fitted on two renders of the current frame"}
    if t_b <= t_a:
        out["probeNote"] = ("the probe took no longer than the 4 x 4 render, so the work term is 0 - raise probeScale "
                            "for a measurable probe")
    return out


# --------------------------------------------------------------------------------------------------- render_preflight

RENDER_PREFLIGHT_PARAMS = ("viewLayer", "estimateTime", "probeScale")
# Formats that store scene-linear floats; every other one is a display format, written through the view transform
_FLOAT_FORMATS = ("OPEN_EXR", "OPEN_EXR_MULTILAYER", "HDR")


def _row(check, ok, value, why=None, status=None):
    return {"check": check, "status": status or ("pass" if ok else "fail"), "value": value,
            **({"why": why} if why else {})}


def _pf_camera(sc):
    cam = sc.camera
    if cam is None:
        return _row("camera", False, None, "the scene has no camera - a render stops at once with 'no camera found'; "
                    "set_active_camera picks one")
    if cam.type != "CAMERA":
        return _row("camera", False, {"object": cam.name, "type": cam.type},
                    "the scene camera '%s' is a %s - Blender renders from it as if it were a camera, with the default "
                    "lens" % (cam.name, cam.type), status="warn")
    return _row("camera", True, {"object": cam.name, "type": cam.type})


def _pf_output(sc):
    """render.filepath's folder, proved writable by check_writable_dir - on the folder itself when it exists, on its
    nearest existing parent when it does not (the render makes the rest; check_writable_dir would make it here, which
    a read-only check must not)."""
    raw = sc.render.filepath
    full = abs_output_path(raw or "//")
    folder = full if raw.endswith(("/", "\\")) or not raw else os.path.dirname(full)
    probe = folder
    while probe and not os.path.isdir(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    value = {"filepath": raw, "folder": folder, "exists": os.path.isdir(folder)}
    try:
        check_writable_dir(probe)
    except MifOpError as exc:
        return _row("outputFolder", False, value, str(exc))
    except OSError as exc:
        return _row("outputFolder", False, value, "a file cannot be written in %s: %s" % (probe, exc))
    if not value["exists"]:
        value["createdByRender"] = probe
        return _row("outputFolder", True, value, "the folder does not exist yet; the render makes it under %s, "
                    "which a file can be written in" % probe)
    return _row("outputFolder", True, value)


def _pf_compositor(sc, info):
    """compositor_info's read, as two rows: the two switches, and its other blockers."""
    from .ops_nodes import compositor_tree
    tree = compositor_tree(sc)
    sw = {"useNodes": info.get("useNodes"), "useCompositing": info.get("useCompositing"),
          "tree": info.get("treeName"), "compositorApi": info.get("compositorApi")}
    if tree is not None and not info.get("useCompositing"):
        rows = [_row("compositorSwitches", False, sw, "the scene has a compositor tree and render.use_compositing is "
                     "OFF, so the render skips it and the file is unprocessed - set_compositing useCompositing true")]
    elif tree is None:
        rows = [_row("compositorSwitches", True, sw, "no compositor tree - the render is written unprocessed, which "
                     "is what a scene without compositing means")]
    else:
        rows = [_row("compositorSwitches", True, sw)]
    other = [b for b in info.get("blockers") or [] if "use_compositing is OFF" not in b
             and "no compositing" not in b and "use_nodes is OFF" not in b]
    if tree is not None:
        rows.append(_row("compositorBlockers", not other, other or [], "; ".join(other) if other else None))
    return rows, tree


def _pf_passes(sc, tree):
    """Every Render Layers output the compositor reads, against the passes its view layer outputs: a link from a pass
    that is switched off carries nothing (the socket is disabled and the link stays)."""
    if tree is None:
        return _row("compositorPasses", True, {"read": [], "off": []}, "no compositor tree, so no pass is read",
                    status="skip")
    read, off, layers = [], [], []
    for n in tree.nodes:
        if n.bl_idname != "CompositorNodeRLayers":
            continue
        vl = sc.view_layers.get(n.layer)
        if vl is None:
            layers.append("node '%s' reads view layer '%s', which is not in the scene" % (n.name, n.layer))
        elif not vl.use:
            layers.append("node '%s' reads view layer '%s', which has use OFF and is never rendered" % (n.name, vl.name))
        for sock in n.outputs:
            if not sock.is_linked:
                continue
            row = "%s.%s" % (n.name, sock.name)
            read.append(row)
            if not sock.enabled:
                off.append(row)
    value = {"read": read, "off": off, "layerProblems": layers}
    why = []
    if off:
        why.append("%d linked Render Layers output(s) are passes the view layer does not output, so they carry "
                   "nothing: %s - set_view_layer enablePasses" % (len(off), ", ".join(off[:8])))
    why.extend(layers)
    return _row("compositorPasses", not why, value, "; ".join(why) if why else None)


def _pf_images():
    from .ops_datablock import _external_rows   # noqa: PLC0415 - the one external-file reader
    rows = _external_rows(["IMAGE"])
    gone = [r["name"] for r in rows if not r["exists"] and not r["packed"] and r["users"] > 0]
    value = {"images": len(rows), "missing": gone[:50]}
    return _row("missingImages", not gone, value,
                ("%d image file(s) are neither on disk nor packed and render as magenta: %s - manage_external_data "
                 "FIND_MISSING searches a folder" % (len(gone), ", ".join(gone[:10]))) if gone else None)


def _pf_colour(sc):
    """The view transform the file is written through. A display format written with Raw (or display None) holds
    scene-linear values unconverted and reads dark; other departures from the defaults are named as warnings."""
    img = sc.render.image_settings
    override = getattr(img, "color_management", "FOLLOW_SCENE") == "OVERRIDE"
    view = img.view_settings if override else sc.view_settings
    disp = img.display_settings if override else sc.display_settings
    fmt = img.file_format
    value = {"displayDevice": disp.display_device, "viewTransform": view.view_transform, "look": view.look,
             "exposure": round(float(view.exposure), 4), "gamma": round(float(view.gamma), 4),
             "fileOverride": override, "fileFormat": fmt}
    if fmt not in _FLOAT_FORMATS and (view.view_transform == "Raw" or disp.display_device == "None"):
        return _row("colourManagement", False, value,
                    "the %s file is written through view transform %s / display %s, so it holds scene-linear values "
                    "with no display conversion and reads dark - set_color_management viewTransform Standard or AgX, or "
                    "write OPEN_EXR" % (fmt, view.view_transform, disp.display_device))
    odd = []
    if abs(view.exposure) > 1e-6:
        odd.append("exposure %g" % view.exposure)
    if abs(view.gamma - 1.0) > 1e-6:
        odd.append("gamma %g" % view.gamma)
    if view.look not in ("None", ""):
        odd.append("look %s" % view.look)
    if override:
        odd.append("the file overrides the scene's colour management")
    if odd:
        return _row("colourManagement", False, value, "differs from the defaults (%s) - right if meant"
                    % ", ".join(odd), status="warn")
    return _row("colourManagement", True, value)


def _pf_device(sc):
    """ops_render's device guard, read: a Cycles scene that asks for the GPU with no device of the chosen backend
    enabled renders on the CPU and says nothing."""
    from .ops_render import cycles_device_state, gpu_request_unmet, gpu_unmet_message
    if "CYCLES" not in sc.render.engine:
        return _row("renderDevice", True, {"engine": sc.render.engine}, "not a Cycles render", status="skip")
    unmet = gpu_request_unmet(sc)
    if unmet is not None:
        return _row("renderDevice", False, unmet, gpu_unmet_message(unmet, "").strip())
    return _row("renderDevice", True, cycles_device_state(sc))


def _pf_time(sc, params):
    if not take_bool(params, "estimateTime", default=True):
        return _row("timeEstimate", True, None, "estimateTime false", status="skip")
    if sc.camera is None:
        return _row("timeEstimate", True, None, "no camera to time (the camera row fails)", status="skip")
    call = {"probeScale": params["probeScale"]} if params.get("probeScale") is not None else {}
    try:
        est = op_render_time_estimate(call)
    except MifOpError as exc:
        return _row("timeEstimate", False, None, "render_time_estimate refused: %s" % exc)
    value = {k: est.get(k) for k in ("engine", "secondsPerFrame", "frames", "totalSeconds", "overInProcessLimit",
                                     "inProcessLimitSeconds")}
    value["target"] = est.get("target")
    if est.get("overInProcessLimit"):
        return _row("timeEstimate", False, value, "a frame takes about %.0f s, past the add-on's %s s for one call - "
                    "render it with render_animation, which runs out of process"
                    % (est["secondsPerFrame"], est["inProcessLimitSeconds"]), status="warn")
    return _row("timeEstimate", True, value)


def op_render_preflight(params):
    """Every way a render can run and come out wrong without saying so, checked in one read-only call before a long
    render: camera, output folder, both compositor switches, the passes the compositor reads against the passes the
    view layer outputs, missing images, colour management, the Cycles render device and a time estimate. Each is a row {check, status pass |
    fail | warn | skip, value (what was read), why}; nothing in the scene is changed.

    The checks are the ops that own them, called: compositor_info (switches and blockers), manage_external_data's
    file reader (missing images), render_time_estimate (two small timed renders, removed after) and the add-on's
    writable-folder probe.

    params:
      viewLayer (str)       the layer compositor_info reports passes for (default the active one)
      estimateTime (bool)   run render_time_estimate (default true; it renders two small probes)
      probeScale (float)    passed to render_time_estimate
    Reply: checks [...], failed [names], warned [names], ready (no row failed), and each row's value.
    """
    reject_unknown(params, RENDER_PREFLIGHT_PARAMS, "render_preflight")
    from .ops_nodes import op_compositor_info
    sc = bpy.context.scene
    take_bool(params, "estimateTime", default=True)             # a bad value refused before any check runs
    comp_call = {"viewLayer": params["viewLayer"]} if params.get("viewLayer") is not None else {}
    info = op_compositor_info(comp_call)                         # refuses an unknown view layer by name
    checks = [_pf_camera(sc), _pf_output(sc)]
    comp_rows, tree = _pf_compositor(sc, info)
    checks.extend(comp_rows)
    checks.append(_pf_passes(sc, tree))
    checks.append(_pf_images())
    checks.append(_pf_colour(sc))
    checks.append(_pf_device(sc))
    checks.append(_pf_time(sc, params))
    failed = [c["check"] for c in checks if c["status"] == "fail"]
    return {"scene": sc.name, "engine": sc.render.engine, "viewLayer": info.get("viewLayer"), "checks": checks,
            "failed": failed, "warned": [c["check"] for c in checks if c["status"] == "warn"],
            "passed": sum(1 for c in checks if c["status"] == "pass"), "ready": not failed}


# ----------------------------------------------------------------------------------------------- render_noise_report

RENDER_NOISE_REPORT_PARAMS = ("image", "file", "tiles", "threshold", "listLimit")
_LUMA = (0.2126, 0.7152, 0.0722)           # Rec. 709 luminance weights


def _sigma(lum):
    """Immerkaer's fast noise estimate: the standard deviation of Gaussian noise, from the image convolved with the
    difference of two Laplacians (1 -2 1 / -2 4 -2 / 1 -2 1). J. Immerkaer, 'Fast Noise Variance Estimation', 1996."""
    import numpy as np
    h, w = lum.shape
    if h < 3 or w < 3:
        return None
    c = (lum[:-2, :-2] - 2 * lum[:-2, 1:-1] + lum[:-2, 2:]
         - 2 * lum[1:-1, :-2] + 4 * lum[1:-1, 1:-1] - 2 * lum[1:-1, 2:]
         + lum[2:, :-2] - 2 * lum[2:, 1:-1] + lum[2:, 2:])
    return float(math.sqrt(math.pi / 2.0) * np.abs(c).sum() / (6.0 * (w - 2) * (h - 2)))


def op_render_noise_report(params):
    """How noisy a render is, overall and tile by tile - the number that says whether more samples or a denoiser is
    needed, and where. Read-only.

    params:
      image (str) | file (str)   an image in the file, or an image file on disk (loaded, read and removed again)
      tiles (int)                the grid, tiles x tiles (default 4, 1-32; each tile at least 8 x 8 pixels)
      threshold (float)          also list the tiles whose noise is above this
      listLimit (int)            tiles listed, noisiest first (default 16)
    THE MEASURE: Immerkaer's estimate of Gaussian noise (sigma, in the image's own 0-1 values) on the luminance (Rec.
    709 weights on the stored RGB). Edges and fine texture read as noise too, so compare like with like - the same
    frame at two sample counts, or tiles of one flat surface.
    Reply: size, sigma (whole image), tiles [{row, column, x, y, width, height, sigma}] noisiest first (row 0 at the
    top), median, max, maxOverMedian, aboveThreshold, nonFinitePixels.
    """
    import numpy as np
    reject_unknown(params, RENDER_NOISE_REPORT_PARAMS, "render_noise_report")
    tail = _READ
    name = take(params, "image", kind=str)
    path = take(params, "file", kind=str)
    if (name is None) == (path is None):
        raise MifOpError("give one of image (an image in the file) or file (a path). %s" % tail)
    n = take_int(params, "tiles", default=4)
    if not 1 <= n <= 32:
        raise MifOpError("tiles is 1-32, not %d. %s" % (n, tail))
    thr = take_float(params, "threshold", default=None)
    if thr is not None and not (math.isfinite(thr) and thr >= 0):
        raise MifOpError("threshold is 0 or more, not %r. %s" % (thr, tail))
    limit = take_int(params, "listLimit", default=16)
    if not 0 <= limit <= 1024:
        raise MifOpError("listLimit is 0-1024, not %d. %s" % (limit, tail))
    loaded = None
    if path is not None:
        full = os.path.abspath(bpy.path.abspath(path))
        if not os.path.isfile(full):
            raise MifOpError("no file at %s. %s" % (full, tail))
        img = loaded = _load(full, tail)
    else:
        img = bpy.data.images.get(name)
        if img is None:
            raise MifOpError("no image named '%s'. Images: %s. %s"
                             % (name, ", ".join(sorted(i.name for i in bpy.data.images)[:25]) or "none", tail))
    try:
        w, h = img.size
        if w < 8 * n or h < 8 * n:
            raise MifOpError("'%s' is %d x %d; %d x %d tiles need at least %d x %d pixels. %s"
                             % (img.name, w, h, n, n, 8 * n, 8 * n, tail))
        px = _pixels(img)
        rgb = px[..., :3] if px.shape[2] >= 3 else np.repeat(px[..., :1], 3, axis=2)
    finally:
        if loaded is not None:
            bpy.data.images.remove(loaded)
    bad = int((~np.isfinite(rgb)).any(axis=2).sum())
    lum = (rgb * np.array(_LUMA, dtype=np.float32)).sum(axis=2).astype(np.float64)
    lum = np.where(np.isfinite(lum), lum, 0.0)
    whole = _sigma(lum)
    rows = []
    for r in range(n):
        for c in range(n):
            y0, y1 = (h * r) // n, (h * (r + 1)) // n
            x0, x1 = (w * c) // n, (w * (c + 1)) // n
            s = _sigma(lum[y0:y1, x0:x1])
            # Blender stores rows bottom-up; tile row 0 here is the TOP of the picture
            rows.append({"row": n - 1 - r, "column": c, "x": x0, "y": h - y1, "width": x1 - x0, "height": y1 - y0,
                         "sigma": round(s, 6)})
    sig = sorted(t["sigma"] for t in rows)
    med = sig[len(sig) // 2] if len(sig) % 2 else (sig[len(sig) // 2 - 1] + sig[len(sig) // 2]) / 2.0
    rows.sort(key=lambda t: -t["sigma"])
    out = {"image": img.name if loaded is None else None, "file": os.path.abspath(bpy.path.abspath(path)) if path
           else None, "size": [w, h], "sigma": round(whole, 6), "tilesGrid": n, "tiles": rows[:limit],
           "median": round(med, 6), "max": round(sig[-1], 6),
           "maxOverMedian": round(sig[-1] / med, 3) if med > 0 else None, "nonFinitePixels": bad,
           "measure": "Immerkaer noise sigma on Rec. 709 luminance, in the image's stored values"}
    if thr is not None:
        out["aboveThreshold"] = [t for t in rows if t["sigma"] > thr]
    return out


OPS = {
    "render_batch": op_render_batch,
    "render_time_estimate": op_render_time_estimate,
    "render_preflight": op_render_preflight,
    "render_noise_report": op_render_noise_report,
}
