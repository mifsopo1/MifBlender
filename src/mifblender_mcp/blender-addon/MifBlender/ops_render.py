"""Render settings and a still render - the gap that turns the other three into a picture.

WHY THIS ONE NEXT. Lights, cameras and keyframes were closed first because they gate everything;
rendering is what makes them visible. Without it an agent can build and light a scene and still
cannot produce a single image without leaving the typed path.

=============================================================================
RENDERING BLOCKS THE MAIN THREAD, AND THAT IS NOT A DETAIL
=============================================================================
This addon dispatches on Blender's main thread, so a render holds it for the whole exposure -
Blender is frozen and the bridge answers nothing until it finishes. A Cycles render at default
samples on a real scene is minutes, which will hit the addon's job timeout and look like a hung
bridge rather than a slow render.

So: samples and resolution are FIRST-CLASS parameters rather than buried, the response reports how
long it actually took, and the docstring says plainly to start small. A caller who wants a
production frame should set the settings here and press F12 themselves.

=============================================================================
ok:true IS NOT AN IMAGE
=============================================================================
bpy.ops.render.render(write_still=True) returns {'FINISHED'} whether or not a file appeared - a bad
path, a permissions problem or a disabled file format all still report FINISHED. So this stats the
file afterwards and reports its real size, the same way the UE arm's ui_scenario_capture does:
"wroteFile" is a measurement, not the operator's opinion.
"""
import base64
import math
import tempfile
import os
import re
import subprocess
import time

import bpy
from mathutils import Vector

from . import ops_common
from . import childproc                          # no window; one heavy job at a time under a memory ceiling

from .ops_common import (set_data_colorspace, abs_output_path, MifOpError, get_object, simulation_guard, _is_id_struct, check_output_path, check_writable_dir, finite_float, finite_floats, finite_int,
                         file_before, reject_unknown, replaced_fields, rna_properties, take,
                         take_bool, take_float, take_int, write_rna_property)

_SETTINGS_KEYS = {
    "engine", "resolutionX", "resolutionY", "percentage", "samples",
    "filePath", "output", "fileFormat", "filmTransparent", "colorMode",
    "useDenoising", "exposure", "colorDepth", "eeveeRaytracing", "eevee", "cycles", "render", "ffmpeg",
    # THE RENDER DEVICE: the scene's Cycles device and the compute backend preference, read back
    "device", "computeBackend",
    # THE OUTPUT FILE'S OWN SETTINGS (2026-10-04): scene.render.image_settings by identifier - exr_codec, the colour
    # management override and its nested linear_colorspace_settings.name / view_settings.view_transform, use_preview
    "image",
    # HOW CYCLES DRAWS HAIR (2026-10-05): scene.cycles_curves - shape RIBBONS | THICK | THICK_LINEAR (5.0+), subdivisions
    "cyclesCurves",
    # THE CYCLES TEXTURE CACHE, 5.2 AND LATER (2026-10-05): GENERATE or CLEAR the .tx files, and measure a preview
    "textureCache", "textureCacheMemory",
    # WORKBENCH'S LOOK (1.4, FOUND 2026-11-18): scene.display by identifier, its shading struct dotted - shading.light,
    # shading.color_type, shading.single_color, render_aa - unreachable while silhouettes were made outside Blender
    "display",
}

# THE ENGINES' OWN SETTINGS, BY RNA IDENTIFIER (2026-09-21). This op curated fourteen keys and nothing reached the
# hundred-odd others on scene.eevee and scene.cycles - found building a fire, where EEVEE draws every volume on an
# 8-pixel grid (volumetric_tile_size) and so turned a baked flame into a soft blob, with no typed op able to set a
# finer grid, more volume samples, or Cycles' volume step rate. So `eevee` and `cycles` take {identifier: value},
# written through ops_common.write_rna_property - each value checked against the property's own type - and inside
# this op's snapshot, so a refusal puts the whole call back. render_info {rna: true} is the read twin.
#
# A SETTING THIS OP ALREADY CURATES IS NOT TAKEN TWICE. `samples` writes taa_render_samples on EEVEE and samples on
# Cycles, `eeveeRaytracing` the raytracing switches, `useDenoising` Cycles' denoiser: naming one both ways in one call
# is two answers to one question, refused as set_modifier refuses it.
_ENGINE_CURATED = {
    "eevee": {"taa_render_samples": "samples", "use_raytracing": "eeveeRaytracing", "use_ssr": "eeveeRaytracing",
              "use_ssr_refraction": "eeveeRaytracing"},
    "cycles": {"samples": "samples", "use_denoising": "useDenoising", "device": "device"},
    "render": {"engine": "engine", "resolution_x": "resolutionX", "resolution_y": "resolutionY",
               "resolution_percentage": "percentage", "filepath": "filePath", "film_transparent": "filmTransparent"},
    "ffmpeg": {},
    # the format, depth and mode are this op's own keys: fileFormat picks the media type that accepts the format
    "image": {"file_format": "fileFormat", "color_depth": "colorDepth", "color_mode": "colorMode",
              "media_type": "fileFormat"},
    "cyclesCurves": {},
    "display": {},
}
# A VIDEO'S CONTAINER, CODECS AND SOUNDTRACK (2026-09-23): scene.render.ffmpeg, the fourth group - format, codec,
# audio_codec, audio_bitrate, audio_mixrate, audio_channels and every other setting there, by identifier. A video with
# audio_codec NONE is silent whatever the scene plays, which is how a mixdown gets MUXED into a render: this group, then
# save_file, then render_animation. Measured 2026-09-23 on 3.6.23, 4.2.17, 4.4.0, 5.0.1 and 5.2.1: an MPEG4/H264/AAC
# render of a sequencer tone at scene volume 0.5 carries the tone 6.02 dB down, read back out of the file.
# HAIR AS CYCLES RENDERS IT (2026-10-05): scene.cycles_curves is a struct the Cycles add-on registers OUTSIDE
# scene.cycles (CyclesCurveRenderSettings) - shape RIBBONS or THICK, THICK_LINEAR from 5.0 (measured: absent on 4.2.23
# and 4.4.0, present on 5.0.1 and 5.2.2), and subdivisions - so hair rendered as 3D curves instead of ribbons had no
# typed route. The sixth group, the same writer as the others; absent with the add-on off.
_GROUP_PATH = {"eevee": "scene.eevee", "cycles": "scene.cycles", "render": "scene.render",
               "ffmpeg": "scene.render.ffmpeg", "image": "scene.render.image_settings",
               "cyclesCurves": "scene.cycles_curves", "display": "scene.display"}
_GROUPS = ("eevee", "cycles", "render", "ffmpeg", "image", "cyclesCurves", "display")


def _group_holder(sc, group):
    if group == "ffmpeg":
        return sc.render.ffmpeg
    if group == "image":
        return sc.render.image_settings
    if group == "cyclesCurves":
        return getattr(sc, "cycles_curves", None)
    return getattr(sc, group, None)


# A DOTTED IDENTIFIER REACHES A NESTED SETTINGS STRUCT (2026-10-04): EEVEE's ray-tracing resolution lives on
# scene.eevee.ray_tracing_options (4.2 and later; MEASURED absent on 3.6.23, present on 4.4.0 and 5.2.1), and an output
# file's colour management override on image_settings.linear_colorspace_settings / view_settings / display_settings
# (all three builds). A flat identifier map could not write any of them. Each step must be a struct POINTER, never a
# datablock: following an ID would write into whatever it points at, which is another op's business.
def _walk_dotted(holder, dotted, group):
    """(the struct holding the last name, the last name) for 'a.b.c', or a refusal naming the structs on the way."""
    parts = dotted.split(".")
    path = _GROUP_PATH[group]
    for part in parts[:-1]:
        prop = holder.bl_rna.properties.get(part)
        fixed = getattr(prop, "fixed_type", None) if prop is not None else None
        nested = sorted(q.identifier for q in holder.bl_rna.properties
                        if q.type == "POINTER" and q.identifier != "rna_type"
                        and not _is_id_struct(getattr(q, "fixed_type", None)))
        if prop is None or prop.type != "POINTER" or _is_id_struct(fixed):
            raise MifOpError("%s has no settings struct %r on Blender %s, so %r cannot be reached. The nested structs "
                             "it has: %s. NOTHING was changed."
                             % (path, part, bpy.app.version_string, dotted, ", ".join(nested) or "(none)"))
        holder = getattr(holder, part)
        path += "." + part
    return holder, parts[-1], path


def _set_file_format(img, fmt):
    """image_settings.file_format = fmt -> the media_type it took, or None where this build has none.

    FROM 5.0 A FORMAT BELONGS TO A MEDIA TYPE (IMAGE, MULTI_LAYER_IMAGE, VIDEO), and file_format only accepts the
    current type's formats: measured 2026-09-23, FFMPEG is refused on 5.0.1 and 5.2.1 with enum "FFMPEG" not found in
    ('JPEG', 'OPEN_EXR', 'PNG', ...) until media_type is VIDEO - while the static enum still lists it, so the check
    above every write passes and the assignment raised a bare TypeError after the engine and path had moved. So the
    build decides: the format is tried under each media type it has, and the first that accepts it stays. Raises
    TypeError when none does; the caller puts the call's writes back."""
    try:
        img.file_format = fmt
        return getattr(img, "media_type", None)
    except TypeError:
        if not hasattr(img, "media_type"):
            raise
    before = img.media_type
    for item in img.bl_rna.properties["media_type"].enum_items:
        if item.identifier == before:
            continue
        img.media_type = item.identifier
        try:
            img.file_format = fmt
            return item.identifier
        except TypeError:
            continue
    img.media_type = before
    raise TypeError("no media type of this Blender (%s) accepts file_format %r"
                    % (", ".join(i.identifier for i in img.bl_rna.properties["media_type"].enum_items), fmt))


def _video_settings(sc):
    """What a video render will be, or None when the output is not a video container."""
    img = sc.render.image_settings
    if img.file_format not in _CONTAINER_FORMATS:
        return None
    ff = sc.render.ffmpeg
    out = {"container": ff.format, "codec": ff.codec, "audioCodec": ff.audio_codec,
           "audioChannels": ff.audio_channels, "audioSampleRate": ff.audio_mixrate,
           "audioBitrateKbps": ff.audio_bitrate, "carriesAudio": ff.audio_codec != "NONE"}
    if img.file_format != "FFMPEG":
        out["carriesAudio"] = False        # the AVI formats write no audio stream at all
    if not out["carriesAudio"]:
        out["silentNote"] = ("this video carries NO sound, whatever the scene plays - set ffmpeg {audio_codec: AAC} "
                             "(or FLAC, PCM, ...) with fileFormat FFMPEG to mux the scene's audio into it")
    return out
# scene.render's OWN GROUP (2026-09-21, the same day): motion blur - use_motion_blur and motion_blur_shutter, on
# scene.render from 4.2 for EEVEE and Cycles alike - was the next setting a fire's sparks needed and nothing reached.
# Some of its properties belong to another op, which the refusal names rather than letting two ops own one setting.
_RENDER_ELSEWHERE = {"fps": "set_frame_range", "fps_base": "set_frame_range", "frame_map_old": "set_frame_range",
                     "frame_map_new": "set_frame_range", "use_compositing": "set_compositing",
                     "use_sequencer": "set_compositing"}
_RENDER_KEYS = {"filePath", "output", "frame", "samples", "resolutionX", "resolutionY",
                "percentage", "writeStill", "returnImage", "previewMaxPx",
                "previewMaxBytes", "allowSimulation", "computeBackend", "region", "regionPx", "crop",
                # 1.5.2: a named camera for this render only; a GPU request with no device renders on the CPU only when
                # this flag says it may
                "camera", "allowCpuFallback",
                # REVIEW RENDERS (1.4): ops_lookdev.REVIEW_KEYS, spelt out for parity_check's static read
                "mode", "clayColor", "wireColor", "wirePx", "silhouette", "preview", "soloLight", "castCheck"}
_STILL_BACKENDS = ("NONE", "OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")


def _still_backend(sc, params, tail="NOTHING was rendered."):
    """render_still computeBackend, THE CHECKS: (prefs, backend, devices, was) or None. Writes nothing - the write is
    _still_backend_apply, after every other refusal render_still can make (audit_mutate_then_deny).

    Refuses when the engine is not Cycles, the name is unknown, or the backend lists no device here.
    MEASURED 2026-10-05 headless on 5.2.2 with no GPU: compute_device_type takes CUDA though get_devices_for_type
    ('CUDA') is empty (its enum lists nothing to check against), and the render then runs on the CPU in silence - which
    is why an empty backend is refused rather than written."""
    raw = take(params, "computeBackend", default=None, kind=str)
    if raw is None:
        return None
    backend = str(raw).upper()
    # CPU IS NONE (FOUND 2026-11-18 by three builds): Blender's enum spells the CPU NONE, and every caller wrote CPU first
    backend = "NONE" if backend == "CPU" else backend
    if backend not in _STILL_BACKENDS:
        raise MifOpError("computeBackend must be one of CPU (or NONE, Blender's own word for it), %s, got %r. %s"
                         % (", ".join(_STILL_BACKENDS[1:]), raw, tail))
    if sc.render.engine != "CYCLES":
        # audit-ok: set_render_settings - the op that sets the engine, named as the fix for every caller, not a blame
        raise MifOpError("computeBackend chooses Cycles' device and the scene renders with %s. Set engine CYCLES "
                         "(set_render_settings) first. %s" % (sc.render.engine, tail))
    addon = bpy.context.preferences.addons.get("cycles")
    if addon is None:
        raise MifOpError("the Cycles add-on is not enabled, so there is no compute preference to set. %s" % tail)
    prefs = addon.preferences
    was = str(prefs.compute_device_type)

    def listed(b):
        try:
            return [d for d in prefs.get_devices_for_type(compute_device_type=b) if d.type != "CPU"]
        except Exception:  # noqa: BLE001 - a backend this build or machine cannot load lists nothing
            return []
    devices = []
    if backend != "NONE":
        devices = listed(backend)
        if not devices:
            others = [b for b in _STILL_BACKENDS[1:] if b != backend and listed(b)]
            raise MifOpError("computeBackend %s lists no device on this machine, so Cycles would render on the CPU and "
                             "say nothing. Backends that list one here: %s. The preference is as it was (%s). %s"
                             % (backend, ", ".join(others) or "none - render on the CPU (NONE)", was, tail))
    return prefs, backend, devices, was


def _still_backend_apply(sc, plan):
    """Write what _still_backend checked: the preference, the devices ticked, the scene's device. The reply's block."""
    prefs, backend, _devices, was = plan
    prefs.compute_device_type = backend
    prefs.get_devices()
    used = []
    for d in prefs.devices:
        if backend != "NONE" and d.type == backend:
            d.use = True
            used.append(d.name)
    sc.cycles.device = "GPU" if backend != "NONE" else "CPU"
    return {"backend": backend, "device": sc.cycles.device, "devices": used, "preferenceWas": was,
            "preferenceNow": str(prefs.compute_device_type),
            "note": ("compute_device_type is a USER PREFERENCE, not a scene setting: it is %s now for every Cycles "
                     "render in this Blender session (and kept if the preferences are saved); the scene's device is "
                     "%s." % (backend, sc.cycles.device))}


# THE RENDER DEVICE GUARD. With the Cycles preference compute_device_type at NONE, as on
# every fresh Blender, scene.cycles.device = "GPU" renders on the CPU with no error: 69.27 s against 1.10 s a frame once
# a backend and its devices were enabled. computeBackend (render_still) and gpu (render_animation) choose a device when
# asked; this reads what a render WILL use when nobody asks, without writing a preference.

def _devices_listed(backend):
    """Device ids Cycles lists for `backend` on this machine, or None when it cannot be asked. _cycles directly, not
    the preferences' get_devices_for_type: that one adds entries to the preferences (ticked, for a GPU) as it reads."""
    try:
        import _cycles                                      # noqa: PLC0415 - Blender's own module, Cycles on
        return {d[2] for d in _cycles.available_devices(backend) if d[1] == backend}
    except Exception:                                       # noqa: BLE001 - a backend this build cannot load lists none
        return None


def cycles_device_state(sc):
    """What a Cycles render of `sc` runs on: the scene's device, the compute_device_type preference, the devices of
    that backend ticked and present here, and the result (rendersOn GPU or CPU). Writes nothing."""
    cyc = getattr(sc, "cycles", None)
    scene_dev = str(cyc.device) if cyc is not None and hasattr(cyc, "device") else None
    addon = bpy.context.preferences.addons.get("cycles")
    if addon is None:
        return {"sceneDevice": scene_dev, "computeDeviceType": None, "enabledDevices": [], "rendersOn": "CPU",
                "backend": "CPU", "note": "the Cycles add-on is not enabled"}
    prefs = addon.preferences
    cdt = str(prefs.compute_device_type or "NONE")
    enabled = []
    if cdt != "NONE":
        present = _devices_listed(cdt)
        enabled = [d.name for d in prefs.devices
                   if d.use and d.type == cdt and (present is None or d.id in present)]
    gpu = scene_dev == "GPU" and bool(enabled)
    return {"sceneDevice": scene_dev, "computeDeviceType": cdt, "enabledDevices": enabled,
            "rendersOn": "GPU" if gpu else "CPU", "backend": cdt if gpu else "CPU"}


def backends_with_devices():
    """The GPU backends that list a device on this machine (read-only)."""
    return [b for b in _STILL_BACKENDS[1:] if _devices_listed(b)]


def gpu_request_unmet(sc):
    """The device state when `sc` renders with Cycles, asks for the GPU and would get the CPU; else None."""
    if "CYCLES" not in sc.render.engine or getattr(getattr(sc, "cycles", None), "device", None) != "GPU":
        return None
    state = cycles_device_state(sc)
    return state if state["rendersOn"] == "CPU" else None


def gpu_unmet_message(state, tail):
    others = backends_with_devices()
    return ("the scene asks Cycles for the GPU (cycles.device GPU), and the preference compute_device_type is %s with "
            "no device of it enabled here, so Cycles would render on the CPU and say nothing (measured: 69.27 s "
            "against 1.10 s a frame). Pass computeBackend (%s), or allowCpuFallback true to render on the CPU and be "
            "told; set_render_settings {computeBackend} sets it for the session. %s"
            % (state["computeDeviceType"], ("a backend with a device here: " + ", ".join(others)) if others
               else "no backend lists a device on this machine - CPU (NONE) or device CPU", tail))

# The longest edge of a returned preview, when the caller does not say. Not a limit on the RENDER -
# the file on disk is always full size - only on the copy handed back over the socket.
_PREVIEW_MAX_PX_DEFAULT = 128
# A floor, so previewMaxPx:1 cannot ask for something that carries no information at all.
_PREVIEW_MIN_PX = 32
# A transport guard, not a render limit. Base64 expands the PNG by roughly one third and the
# receiving client's result budget may be smaller than the bridge's socket budget. The caller may
# raise this deliberately, but the default stays below the smallest measured client failure.
_PREVIEW_MAX_BYTES_DEFAULT = 30000
_PREVIEW_MIN_BYTES = 1024


def _encode_preview(path, max_px, max_bytes):
    """(dict) describing a base64 PNG of `path`, downscaled to max_px on its longest edge.

    NEVER RAISES. A render that reached disk is a success, and failing to hand back a picture of it
    must not turn that into a failure - the caller still has the file. Anything that goes wrong is
    reported as imageError beside a null image, which is a different thing from silence.

    THE LOADED IMAGE IS REMOVED. bpy.data.images.load puts a datablock in the file; leaving it there
    would be this op quietly changing the scene to answer a question about it, which is exactly what
    the rest of this addon refuses to do.
    """
    out = {"image": None, "imageError": None}
    img = None
    tmp = None
    try:
        img = bpy.data.images.load(path)
        src_w, src_h = int(img.size[0]), int(img.size[1])
        out["renderedWidth"], out["renderedHeight"] = src_w, src_h
        if src_w <= 0 or src_h <= 0:
            out["imageError"] = "the rendered file loaded with a zero dimension (%dx%d)" % (src_w, src_h)
            return out

        longest = max(src_w, src_h)
        if longest > max_px:
            factor = float(max_px) / float(longest)
            new_w = max(1, int(round(src_w * factor)))
            new_h = max(1, int(round(src_h * factor)))
            img.scale(new_w, new_h)
            out["downscaledFrom"] = [src_w, src_h]
        out["imageWidth"], out["imageHeight"] = int(img.size[0]), int(img.size[1])

        # PNG regardless of what the render wrote. The caller asked for something to LOOK at, and a
        # preview in EXR or a raw format is not that.
        tmp = os.path.join(tempfile.gettempdir(),
                           "mif_preview_%d_%d.png" % (os.getpid(), int(time.time() * 1000)))
        img.filepath_raw = tmp
        img.file_format = "PNG"
        img.save()

        preview_bytes = os.path.getsize(tmp)
        estimated_b64_bytes = 4 * ((preview_bytes + 2) // 3)
        out["imageBytes"] = preview_bytes
        out["estimatedBase64Bytes"] = estimated_b64_bytes
        out["imageFormat"] = "png"
        if preview_bytes > max_bytes:
            out["imageOmitted"] = True
            out["imageOmittedReason"] = (
                "the %d-byte preview exceeds previewMaxBytes=%d and would expand to about %d "
                "base64 bytes. Reduce previewMaxPx or use filePath to inspect the full render."
                % (preview_bytes, max_bytes, estimated_b64_bytes)
            )
            return out

        with open(tmp, "rb") as fh:
            raw = fh.read()
        out["image"] = base64.b64encode(raw).decode("ascii")
        out["imageOmitted"] = False
    except Exception as exc:                                        # noqa: BLE001 - reported in imageError
        out["imageError"] = "%s: %s" % (type(exc).__name__, str(exc)[:160])
    finally:
        if img is not None:
            try:
                bpy.data.images.remove(img)
            except Exception as exc:                                # noqa: BLE001 - reported in imageError
                # SAID, NOT SWALLOWED. A datablock left behind is a change to the file, and the
                # caller is entitled to know this op left one.
                out["previewDatablockLeaked"] = str(exc)[:120]
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return out


# ---------------------------------------------------------------------------
# compare_to_reference
# ---------------------------------------------------------------------------

# The comparison resolution. Shape is legible here and the pixel loop stays cheap; comparing at
# render resolution is slower and no more informative about a silhouette.
_COMPARE_PX_DEFAULT = 128
_COMPARE_PX_MIN = 16
_COMPARE_PX_MAX = 512


def _load_scaled(path, px, sizes=None):
    """(rgba numpy array (h, w, 4) float32, w, h) for an image scaled to fit px on its longest edge, bottom row first
    as Blender stores it.

    THE DATABLOCK IS REMOVED HERE - this returns a plain array precisely so the image does not have to stay alive,
    because leaving one behind would be this op quietly adding something to the file to answer a question about it.
    """
    import numpy as np                                   # noqa: PLC0415 - Blender bundles numpy on every build
    img = bpy.data.images.load(path)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            raise MifOpError("'%s' loaded with a zero dimension (%dx%d)" % (path, w, h))
        if sizes is not None:
            sizes.append((w, h))
        longest = max(w, h)
        if longest > px:
            f = float(px) / float(longest)
            img.scale(max(1, int(round(w * f))), max(1, int(round(h * f))))
            w, h = int(img.size[0]), int(img.size[1])
        buf = np.empty(w * h * 4, dtype=np.float32)
        # foreach_get is a C-level bulk copy - a Python loop over pixels costs orders of magnitude more
        img.pixels.foreach_get(buf)
        # float64 from here, so a threshold test reads the value as the old per-pixel Python floats did
        return buf.reshape(h, w, 4).astype(np.float64), w, h
    finally:
        try:
            bpy.data.images.remove(img)
        except Exception:  # noqa: BLE001 - a temporary image left behind has no users and is not saved with the file
            pass


def _luma(rgba):
    return 0.2126 * rgba[..., 0] + 0.7152 * rgba[..., 1] + 0.0722 * rgba[..., 2]


def _shift(mask, dy, dx):
    import numpy as np                                   # noqa: PLC0415
    out = np.zeros_like(mask)
    h, w = mask.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = mask[ys, xs]
    return out


def _dilate(mask, r):
    m = mask.copy()
    for _ in range(r):
        m = m | _shift(m, 1, 0) | _shift(m, -1, 0) | _shift(m, 0, 1) | _shift(m, 0, -1)
    return m


def _erode(mask, r):
    m = mask.copy()
    for _ in range(r):
        m = m & _shift(m, 1, 0) & _shift(m, -1, 0) & _shift(m, 0, 1) & _shift(m, 0, -1)
    return m


def _components(mask):
    """(labels, sizes): 4-connected components of a boolean grid by min-label propagation. 0 is background."""
    import numpy as np                                   # noqa: PLC0415
    h, w = mask.shape
    big = h * w + 1
    lab = np.where(mask, np.arange(1, h * w + 1).reshape(h, w), big)
    while True:
        nxt = lab.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = _shift(lab, dy, dx)
            nb[nb == 0] = big
            nxt = np.minimum(nxt, nb)
        nxt = np.where(mask, nxt, big)
        # POINTER JUMPING: a label is a pixel's index + 1, so each pixel takes its label's own label - a blob's
        # smallest index crosses it in a few passes instead of one pixel per pass
        flat = nxt.ravel()
        inside = flat < big
        for _ in range(4):
            flat[inside] = flat[flat[inside] - 1]
        nxt = flat.reshape(h, w)
        if np.array_equal(nxt, lab):
            break
        lab = nxt
    lab = np.where(mask, lab, 0)
    ids, inv = np.unique(lab, return_inverse=True)
    inv = inv.reshape(h, w)
    sizes = np.bincount(inv.ravel())
    return inv, sizes, ids[0] == 0


_KEY_KEYS = ("background", "tolerance", "mode", "close", "minSpeck")


def _parse_key(raw, tail, allow_off=False, label="subjectKey"):
    if raw is None:
        return None
    if raw is False and allow_off:
        return False
    if not isinstance(raw, dict):
        raise MifOpError("%s is {background, tolerance, mode, close, minSpeck}%s, got %r. %s"
                         % (label, " or false (not keyed)" if allow_off else "", raw, tail))
    bad = sorted(k for k in raw if k not in _KEY_KEYS)
    if bad:
        raise MifOpError("subjectKey takes %s; %s is not one. %s" % (", ".join(_KEY_KEYS), ", ".join(bad), tail))
    bg = raw.get("background", "auto")
    if isinstance(bg, str) and bg.lower() == "row_edges":
        bg = "row_edges"
    if bg not in ("auto", "row_edges"):
        if not isinstance(bg, (list, tuple)) or len(bg) not in (3, 4):
            raise MifOpError("subjectKey.background is 'auto', 'row_edges' (each row's own, from its outer pixels - a "
                             "gradient backdrop) or [r, g, b] (0-1, as the file stores it), got %r. %s"
                             % (bg, tail))
        bg = finite_floats(list(bg)[:3], "subjectKey.background")
    mode = str(raw.get("mode", "rgb")).lower()
    if mode not in ("rgb", "chroma"):
        raise MifOpError("subjectKey.mode is rgb (color distance) or chroma (hue and saturation, ignoring how bright - "
                         "for a background lit unevenly), got %r. %s" % (raw.get("mode"), tail))
    tol = finite_float(raw.get("tolerance", 0.12 if mode == "rgb" else 0.06), "subjectKey.tolerance")
    close = raw.get("close", 2)
    speck = raw.get("minSpeck", 8)
    for k, v, top in (("close", close, 16), ("minSpeck", speck, 100000)):
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= top:
            raise MifOpError("subjectKey.%s is a whole number 0-%d, got %r. %s" % (k, top, v, tail))
    if tol <= 0:
        raise MifOpError("subjectKey.tolerance must be above 0. %s" % tail)
    return {"background": bg, "tolerance": tol, "mode": mode, "close": close, "minSpeck": speck}


def _key_mask(rgba, key):
    """A subject mask keyed off a background color: distance from it in RGB or in chromaticity, closed by `close`
    pixels, specks under `minSpeck` pixels dropped. Returns (mask, report)."""
    import numpy as np                                   # noqa: PLC0415
    rgb = rgba[..., :3].astype(np.float64)
    if key["background"] == "row_edges":
        # A GRADIENT BACKDROP (2026-12-02): one background colour read every row of a studio gradient as subject, so each
        # row's background is the median of its own outer two pixels at each end
        edges = np.concatenate([rgb[:, :2], rgb[:, -2:]], axis=1)
        bg_rows = np.median(edges, axis=1)
        bg = bg_rows.mean(axis=0)
        bg_from = "each row's own: the median of its outer two pixels at each end (the mean shown)"
        bg_full = bg_rows[:, None, :]
    elif key["background"] == "auto":
        ring = np.concatenate([rgb[:2].reshape(-1, 3), rgb[-2:].reshape(-1, 3), rgb[:, :2].reshape(-1, 3),
                               rgb[:, -2:].reshape(-1, 3)])
        bg = np.median(ring, axis=0)
        bg_from = "the median of the outer two-pixel border"
    else:
        bg = np.array(key["background"], dtype=np.float64)
        bg_from = "given"
    if key["background"] != "row_edges":
        bg_full = bg[None, None, :]
    if key["mode"] == "chroma":
        def chrom(a):
            s = a.sum(axis=-1, keepdims=True)
            return np.where(s > 1e-6, a / np.maximum(s, 1e-6), 1.0 / 3.0)
        d = np.linalg.norm(chrom(rgb) - chrom(bg_full), axis=-1)
    else:
        d = np.linalg.norm(rgb - bg_full, axis=-1)
    mask = d > key["tolerance"]
    raw_cover = float(mask.mean())
    if key["close"]:
        mask = _erode(_dilate(mask, key["close"]), key["close"])
    dropped = 0
    if key["minSpeck"]:
        inv, sizes, has_bg = _components(mask)
        small = sizes < key["minSpeck"]
        if has_bg:
            small[0] = False
        dropped = int(small.sum())
        mask = mask & ~small[inv]
    return mask, {"background": [round(float(c), 4) for c in bg], "backgroundFrom": bg_from, "mode": key["mode"],
                  "tolerance": key["tolerance"], "close": key["close"], "minSpeck": key["minSpeck"],
                  "coverageBeforeCleanup": round(raw_cover, 4), "specksDropped": dropped}


def _mask_from_file(path, w, h, tail):
    """A mask image (alpha when it has transparency, else luminance above 0.5) at the compare size."""
    px = max(w, h)
    m, mw, mh = _load_scaled(path, px)
    if (mw, mh) != (w, h):
        raise MifOpError("the mask '%s' scales to %dx%d and its image to %dx%d - a mask is the same shape as the "
                         "picture it masks. No comparison was performed." % (path, mw, mh, w, h))
    if (m[..., 3] < 0.999).any():
        return m[..., 3] > 0.5, "alpha of %s" % os.path.basename(path)
    return _luma(m) > 0.5, "luminance > 0.5 of %s (it has no transparency)" % os.path.basename(path)


def _row_runs(mask_row):
    """[[start, end], ...] (inclusive pixel columns) of the subject in one mask row."""
    import numpy as np                                   # noqa: PLC0415
    m = np.concatenate([[False], mask_row.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
    return [[int(a), int(b)] for a, b in zip(starts, ends)]


def parse_rows(raw, tail):
    """rows: [y, ...] - a number 0-1 is a fraction of the height from the top; a whole number above 1 a pixel row of
    the compared grid (comparedAt)."""
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw or len(raw) > 200:
        raise MifOpError("rows is a list of 1-200 rows: fractions 0-1 of the height from the top, or pixel rows of the "
                         "compared grid, got %r. %s" % (raw, tail))
    out = []
    for y in raw:
        if isinstance(y, bool) or not isinstance(y, (int, float)) or y < 0:
            raise MifOpError("rows takes numbers 0 and up, got %r. %s" % (y, tail))
        out.append(("px", int(y)) if isinstance(y, int) and y > 1 else ("frac", float(y)))
    for kind, y in out:
        if kind == "frac" and y > 1.0:
            raise MifOpError("a row fraction is 0-1, got %r. %s" % (y, tail))
    return out


def _rows_report(a_mask, b_mask, rows, w, h):
    """Per asked row: each image's subject runs (start, end, width in px and as a share of the width), and the
    difference of total subject width image less reference."""
    out = []
    for kind, y in rows:
        py = min(h - 1, int(round(y * (h - 1)))) if kind == "frac" else y
        if py >= h:
            out.append({"row": y, "pixelRow": py, "error": "past the compared grid's %d rows" % h})
            continue
        ra, rb = _row_runs(a_mask[h - 1 - py]), _row_runs(b_mask[h - 1 - py])
        wa = sum(e - s + 1 for s, e in ra)
        wb = sum(e - s + 1 for s, e in rb)

        def rows_of(runs):
            return [{"start": s, "end": e, "width": e - s + 1, "share": round((e - s + 1) / float(w), 4)} for s, e in runs]
        out.append({"row": y, "pixelRow": py, "imageRuns": rows_of(ra), "referenceRuns": rows_of(rb),
                    "imageWidth": wa, "referenceWidth": wb, "widthDiff": wa - wb,
                    "widthRatio": round(wa / float(wb), 4) if wb else None,
                    "runCounts": [len(ra), len(rb)]})
    return out


def _region_rects(regions, aw, ah, orig, tail):
    """Each region's box as array slices at the compare size: (name, box as given, units, [c0, r0, c1, r1] counted from
    the top left at the compare size, (row slice, column slice) into the bottom-row-first arrays)."""
    out = []
    ow, oh = orig
    for rg in regions or ():
        x0, y0, x1, y1 = rg["box"]
        if rg["units"] == "pixels":
            x0, x1, y0, y1 = x0 / float(ow), x1 / float(ow), y0 / float(oh), y1 / float(oh)
        c0, c1 = int(math.floor(x0 * aw + 1e-9)), int(math.ceil(x1 * aw - 1e-9))
        r0, r1 = int(math.floor(y0 * ah + 1e-9)), int(math.ceil(y1 * ah - 1e-9))
        c0, r0, c1, r1 = max(0, c0), max(0, r0), min(aw, c1), min(ah, r1)
        if c1 <= c0 or r1 <= r0:
            raise MifOpError("region '%s' (%s) covers no pixel at the compare size %dx%d. %s"
                             % (rg["name"], rg["box"], aw, ah, tail))
        out.append((rg["name"], rg["box"], rg["units"], [c0, r0, c1, r1], (slice(ah - r1, ah - r0), slice(c0, c1))))
    return out


def _compare_one(img_path, ref_path, px, thresh, ref_mask_path, img_mask_path, key, img_key=None, regions=None,
                 rows=None):
    """One image against one reference: the scores, the masks and the RGB, for the reply and the overlay.

    key keys the reference's background and img_key the image's (False: that side is not keyed); regions are scored
    one by one beside the whole frame; rows reports each asked row's subject runs."""
    import numpy as np                                   # noqa: PLC0415
    orig = []
    a, aw, ah = _load_scaled(img_path, px, orig)
    b, bw, bh = _load_scaled(ref_path, px)
    # DIFFERENT ASPECT RATIOS ARE NOT COMPARED PIXEL-FOR-PIXEL. Two images scaled to the same longest edge can still
    # differ in the other dimension, and lining those up by index would compare a pixel against whatever happened to
    # land at the same offset - a number that looks like a measurement and means nothing.
    if (aw, ah) != (bw, bh):
        # NO GLOBAL CLAIM ABOUT STATE: both images were loaded and removed again before this (audit_mutate_then_deny)
        raise MifOpError(
            "the two images have different aspect ratios (%dx%d vs %dx%d after scaling), so a "
            "pixel-for-pixel comparison would be meaningless. No comparison was performed. Render "
            "at the reference's aspect ratio first - set_render_settings resolutionX/resolutionY."
            % (aw, ah, bw, bh))
    n = aw * ah
    a_luma, b_luma = _luma(a), _luma(b)
    a_has_alpha = bool((a[..., 3] < 0.999).any())
    b_has_alpha = bool((b[..., 3] < 0.999).any())
    use_alpha = a_has_alpha and b_has_alpha
    key_report = None
    # EACH IMAGE BY ITS OWN BEST MASK (FOUND 2026-11-09): one opaque image used to put BOTH on the luminance threshold,
    # so a transparent render against an opaque painted reference lost every dark part of the model. An image with
    # alpha keeps it; only the opaque one is thresholded, and the reply says which.
    # THE REFERENCE'S MASK, best first: a mask file, a background key, its alpha, the luminance threshold. A threshold
    # cannot find the subject on a dark painted sheet (a glowing floor counts as subject), which is what the first two
    # are for (2026-11-15).
    opaque = [label for label, has in (("image", a_has_alpha), ("reference", b_has_alpha)) if not has]
    if ref_mask_path:
        b_mask, b_src = _mask_from_file(ref_mask_path, aw, ah, "")
    elif key:
        b_mask, key_report = _key_mask(b, key)
        b_src = "subjectKey (%s distance from the background over %g)" % (key["mode"], key["tolerance"])
    elif b_has_alpha:
        b_mask, b_src = b[..., 3] > 0.5, "alpha"
    else:
        b_mask, b_src = b_luma > thresh, "luminance > %.3f" % thresh
    # THE IMAGE IS KEYED TOO (2026-12-02): with two opaque images - a render on a grey world against a painted
    # reference on grey - subjectKey keyed the reference while the render stayed on the luminance threshold, which
    # covered the whole frame, and silhouetteIoU came back null. An opaque image is keyed by imageSubjectKey, else by
    # the subjectKey the reference uses; an image with real alpha keeps its alpha, and imageSubjectKey false keeps the
    # threshold.
    img_key_report = None
    if img_mask_path:
        a_mask, a_src = _mask_from_file(img_mask_path, aw, ah, "")
    elif a_has_alpha:
        a_mask, a_src = a[..., 3] > 0.5, "alpha"
    elif img_key:
        a_mask, img_key_report = _key_mask(a, img_key)
        a_src = "subjectKey (%s distance from the background over %g)" % (img_key["mode"], img_key["tolerance"])
    else:
        a_mask, a_src = a_luma > thresh, "luminance > %.3f" % thresh
    if not ref_mask_path and not key and not img_mask_path and img_key_report is None:
        if use_alpha:
            mask_source = "alpha (both images have transparency, which is a better mask than a threshold)"
        else:
            mask_source = ("luminance > %.3f (one or both images are fully opaque, so alpha could not be used for: %s)"
                           % (thresh, " and ".join(opaque)))
            if len(opaque) == 1:
                mask_source += "; alpha for the %s" % ("reference" if opaque == ["image"] else "image")
    else:
        mask_source = "image: %s; reference: %s" % (a_src, b_src)
    opaque_note = None
    if "image" in opaque and not img_mask_path:
        opaque_note = ("the image is fully opaque, so its subject is whatever is brighter than threshold %.3f. A render "
                       "keeps a real silhouette in its alpha only when it is rendered with a transparent film AND saved "
                       "with alpha: set_render_settings filmTransparent true and colorMode 'RGBA' (a PNG saved RGB "
                       "drops it)." % thresh)

    inter = int((a_mask & b_mask).sum())
    union = int((a_mask | b_mask).sum())
    iou = (float(inter) / float(union)) if union else None
    mad = float(np.abs(a_luma - b_luma).mean()) if n else None

    # A MASK COVERING ALMOST THE WHOLE FRAME IS NOT A SILHOUETTE. Measured the first time this ran: a cube and the same
    # cube at 0.3x scale both scored IoU 1.0, because the opaque grey world background is brighter than the
    # threshold, so every pixel counted as subject. A degenerate mask returns NULL rather than a number: a null cannot
    # be optimised against by mistake.
    a_cover = float(a_mask.mean()) if n else 0.0
    b_cover = float(b_mask.mean()) if n else 0.0
    degenerate = None
    if max(a_cover, b_cover) > 0.95:
        degenerate = ("the %s's subject mask covers %.0f%% of the frame, so it is not separating a "
                      "subject from a background - almost certainly an OPAQUE BACKGROUND brighter "
                      "than the threshold. silhouetteIoU is null rather than a meaningless number. "
                      "FIX: render with a transparent film (set_render_settings filmTransparent, or "
                      "Render Properties > Film > Transparent) and the alpha channel becomes a real "
                      "mask, which this op prefers automatically. Raising `threshold` can also work "
                      "when the subject is much brighter than the background. For a render, colorMode 'RGBA' "
                      "on set_render_settings keeps the alpha in the saved file. For a painted reference, pass "
                      "referenceMask or subjectKey."
                      % ("image" if a_cover >= b_cover else "reference", max(a_cover, b_cover) * 100.0))
    elif max(a_cover, b_cover) < 0.01:
        degenerate = ("the subject mask covers under 1%% of the frame - the render may be blank, or "
                      "`threshold` (%.3f) may be above everything in it. silhouetteIoU is null "
                      "rather than a number derived from a handful of pixels." % thresh)
    if degenerate:
        iou = None
    warnings = []
    ys, xs = np.nonzero(b_mask)
    if len(xs):
        box_w = (int(xs.max()) - int(xs.min()) + 1) / float(aw)
        box_h = (int(ys.max()) - int(ys.min()) + 1) / float(ah)
        if box_w >= 0.98 and box_h >= 0.98:
            warnings.append("the reference mask's box fills the frame (%.0f%% x %.0f%%), so it is probably picking up "
                            "background - a floor, a glow, a frame line - and not only the subject. Pass "
                            "referenceMask, or subjectKey to key the background off by color."
                            % (box_w * 100, box_h * 100))
    sa, sb = int(a_mask.sum()), int(b_mask.sum())
    # ONE MASK UNDER HALF THE OTHER (FOUND 2026-11-09: on a dark painted reference the luminance mask kept only the
    # bright plates, 4515 pixels against the render's 9142, and the score of .35 said little about the shape)
    mismatch = None
    if sa and sb and min(sa, sb) < 0.5 * max(sa, sb):
        small = "reference" if sb < sa else "image"
        thresholded = (small == "reference" and "luminance" in b_src) or (small == "image" and "luminance" in a_src)
        hint = (" The %s is opaque, so its mask is a brightness threshold: a dark subject on it reads as background. "
                "Give it real alpha (a cut-out PNG), or key its background color before comparing (%s)."
                % (small, "subjectKey or referenceMask" if small == "reference" else "imageMask")
                if thresholded else "")
        mismatch = ("the %s's mask covers %d pixels and the other's %d, under half: the score mostly measures that gap.%s"
                    % (small, min(sa, sb), max(sa, sb), hint))
    row = {
        "image": img_path, "reference": ref_path, "comparedAt": [aw, ah],
        "silhouetteIoU": round(iou, 4) if iou is not None else None,
        "meanAbsDiff": round(mad, 4) if mad is not None else None,
        "maskSource": mask_source,
        "maskSources": {"image": a_src, "reference": b_src},
        "opaqueImages": opaque or None,
        "opaqueNote": opaque_note,
        "maskMismatchNote": mismatch,
        "subjectPixels": {"image": sa, "reference": sb},
        "maskCoverage": {"image": round(a_cover, 4), "reference": round(b_cover, 4)},
        "missingPixels": int((b_mask & ~a_mask).sum()), "extraPixels": int((a_mask & ~b_mask).sum()),
        "degenerateMask": degenerate,
        "emptyMaskNote": (None if union else
                          "NEITHER image has any subject pixels at this threshold, so IoU is "
                          "undefined rather than 0 - raise threshold, or check the render is not "
                          "blank."),
    }
    if ref_mask_path:
        row["referenceMask"] = ref_mask_path
    if img_mask_path:
        row["imageMask"] = img_mask_path
    if key_report is not None:
        row["subjectKey"] = key_report
    if img_key_report is not None:
        row["imageSubjectKey"] = img_key_report
    if warnings:
        row["maskWarnings"] = warnings
    if rows:
        row["rows"] = _rows_report(a_mask, b_mask, rows, aw, ah)
    # NAMED REGIONS (2026-12-02): a whole-frame IoU of 0.988 hid joins that were wrong in kind - an arch's tip and the
    # roof it sits on. Each region is scored on its own: IoU, missing and extra pixels inside its box.
    rects = _region_rects(regions, aw, ah, orig[0], "No comparison was performed.")
    if rects:
        rrows = []
        for name, box, units, px_box, (rs, cs) in rects:
            am, bm = a_mask[rs, cs], b_mask[rs, cs]
            ri, ru = int((am & bm).sum()), int((am | bm).sum())
            rrows.append({"name": name, "box": box, "units": units, "comparedBox": px_box,
                          "silhouetteIoU": round(ri / float(ru), 4) if ru else None,
                          "missingPixels": int((bm & ~am).sum()), "extraPixels": int((am & ~bm).sum()),
                          "subjectPixels": {"image": int(am.sum()), "reference": int(bm.sum())},
                          **({} if ru else {"note": "neither mask has a subject pixel inside this box"})})
        row["regions"] = rrows
        scored = [r for r in rrows if r["silhouetteIoU"] is not None]
        row["worstRegion"] = min(scored, key=lambda r: r["silhouetteIoU"])["name"] if scored else None
    return row, (a, b, a_mask, b_mask, [r[3] for r in rects])


def _write_overlay(path, tiles):
    """One row per view, top to bottom: the image, the reference, and the overlay - both gray, missing (in the
    reference, not the image) red, extra (in the image, not the reference) cyan."""
    import numpy as np                                   # noqa: PLC0415
    rows = []
    gap = 4
    for a, b, am, bm, boxes in tiles:
        h, w = am.shape
        def over_dark(x):
            alpha = x[..., 3:4]
            return x[..., :3] * alpha + 0.12 * (1.0 - alpha)
        ov = np.zeros((h, w, 3), dtype=np.float32)
        ov[am & bm] = (0.78, 0.78, 0.78)
        ov[bm & ~am] = (1.0, 0.18, 0.18)
        ov[am & ~bm] = (0.15, 0.85, 1.0)
        for c0, r0, c1, r1 in boxes:              # each region's box, yellow, top-left counted, bottom row first here
            top, bot = h - r0 - 1, h - r1
            ov[bot:top + 1, c0] = ov[bot:top + 1, c1 - 1] = (1.0, 0.9, 0.1)
            ov[top, c0:c1] = ov[bot, c0:c1] = (1.0, 0.9, 0.1)
        sep = np.full((h, gap, 3), 0.5, dtype=np.float32)
        rows.append(np.concatenate([over_dark(a), sep, over_dark(b), sep, ov], axis=1))
    width = max(r.shape[1] for r in rows)
    padded = []
    for r in rows:
        if r.shape[1] < width:
            r = np.concatenate([r, np.full((r.shape[0], width - r.shape[1], 3), 0.5, dtype=np.float32)], axis=1)
        padded.append(r)
    stack = []
    # Blender stores the bottom row first, so the first view goes LAST in the array to sit on top of the picture
    for i, r in enumerate(reversed(padded)):
        if i:
            stack.append(np.full((gap, width, 3), 0.5, dtype=np.float32))
        stack.append(r)
    pic = np.concatenate(stack, axis=0)
    hh, ww = pic.shape[:2]
    rgba = np.concatenate([pic, np.ones((hh, ww, 1), dtype=np.float32)], axis=2)
    # ITS OWN abs_output_path, though compare_to_reference resolves the path before calling: every Image.save() the
    # add-on makes resolves its path where it saves (test_blender_bake_relative_path BR100), so a second caller
    # cannot hand it a '//' path that writes nothing.
    path = abs_output_path(path)
    img = bpy.data.images.new("MifCompareOverlay", ww, hh, alpha=False)
    try:
        img.pixels.foreach_set(rgba.astype(np.float32).ravel())
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return {"path": path, "width": ww, "height": hh, "bytes": os.path.getsize(path) if os.path.isfile(path) else 0,
            "layout": "one row per view, top to bottom: image | reference | overlay",
            "legend": {"gray": "in both", "red": "missing - in the reference, not the image",
                       "cyan": "extra - in the image, not the reference", "yellow": "a region's box"}}


_COMPARE_KEYS = {"image", "reference", "comparePx", "threshold", "referenceMask", "imageMask", "subjectKey", "views",
                 "overlay", "overwrite", "imageSubjectKey", "referenceSubjectKey", "regions", "fullResolution",
                 "differenceImage", "rows"}
_VIEW_KEYS = {"name", "image", "reference", "referenceMask", "imageMask", "subjectKey", "threshold", "imageSubjectKey",
              "referenceSubjectKey", "regions", "rows"}
_REGION_KEYS = {"name", "box", "units"}
_FULLRES_MAX_PIXELS = 64 * 1024 * 1024     # a design choice: two RGBA float64 copies of this are 4 GB


def _parse_regions(raw, tail, where="regions"):
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw or len(raw) > 64:
        raise MifOpError("%s is a list of 1-64 {name, box: [x0, y0, x1, y1], units}, got %r. %s" % (where, raw, tail))
    out, seen = [], set()
    for i, rg in enumerate(raw):
        if not isinstance(rg, dict) or rg.get("box") is None:
            raise MifOpError("%s[%d] is {name, box: [x0, y0, x1, y1], units}. %s" % (where, i, tail))
        bad = sorted(k for k in rg if k not in _REGION_KEYS)
        if bad:
            raise MifOpError("%s[%d] takes name, box and units; %s is not one. %s" % (where, i, ", ".join(bad), tail))
        name = str(rg.get("name") or "region%d" % i)
        if name in seen:
            raise MifOpError("%s names '%s' twice. %s" % (where, name, tail))
        seen.add(name)
        box = rg["box"]
        if not isinstance(box, (list, tuple)) or len(box) != 4 or any(isinstance(v, bool) for v in box):
            raise MifOpError("%s[%d].box is [x0, y0, x1, y1] from the top left, got %r. %s" % (where, i, box, tail))
        box = finite_floats(list(box), "%s[%d].box" % (where, i))
        units = rg.get("units")
        if units is None:
            units = "fraction" if all(0.0 <= v <= 1.0 for v in box) else "pixels"
        if units not in ("fraction", "pixels"):
            raise MifOpError("%s[%d].units is fraction or pixels, got %r. %s" % (where, i, units, tail))
        if box[2] <= box[0] or box[3] <= box[1] or min(box) < 0 or (units == "fraction" and max(box) > 1.0):
            raise MifOpError("%s[%d].box %s is not [x0, y0, x1, y1] with x0 < x1 and y0 < y1 inside the frame (%s). %s"
                             % (where, i, box, units, tail))
        out.append({"name": name, "box": box, "units": units})
    return out


def _full_resolution(img_path, ref_path, tail):
    """The two files compared at their own size: PSNR over RGB, the largest texel difference and where, the mean."""
    import numpy as np                                   # noqa: PLC0415
    a, aw, ah = _load_scaled(img_path, 1 << 30)
    b, bw, bh = _load_scaled(ref_path, 1 << 30)
    if (aw, ah) != (bw, bh):
        raise MifOpError("fullResolution compares texel for texel, and the image is %dx%d and the reference %dx%d. %s"
                         % (aw, ah, bw, bh, tail))
    if aw * ah > _FULLRES_MAX_PIXELS:
        raise MifOpError("the images are %dx%d - over %d pixels a full-resolution compare would need several GB. %s"
                         % (aw, ah, _FULLRES_MAX_PIXELS, tail))
    d = np.abs(a - b)
    rgb = d[..., :3]
    mse = float((rgb * rgb).mean())
    per = rgb.max(axis=2)
    idx = int(per.argmax())
    row_b, col = divmod(idx, aw)
    out = {"size": [aw, ah], "psnr": round(10.0 * math.log10(1.0 / mse), 4) if mse > 0 else None,
           "identical": mse == 0.0, "mse": round(mse, 10), "meanAbsDiff": round(float(rgb.mean()), 6),
           "maxAbsDiff": round(float(per.max()), 6), "maxAbsDiffAt": [col, ah - 1 - row_b],
           "maxAbsDiffPerChannel": [round(float(d[..., c].max()), 6) for c in range(4)],
           "differingTexels": int((per > 0).sum()),
           "note": "values as the files store them (0-1); PSNR over R, G and B with a peak of 1, null when identical; "
                   "maxAbsDiffAt counts from the top left"}
    return out, d


def op_compare_to_reference(params):
    """How close is an image to a reference? Two numbers, because they fail differently.

    params:
      image (str)                the render to judge (or views)
      reference (str)            the picture it is supposed to match
      comparePx (int)            longest edge both are scaled to, default 128
      threshold (float)          luminance above which a pixel counts as subject, default 0.1.
                                 Ignored when the image has real alpha, which is a better mask.
      referenceMask (str)        (2026-11-15) a mask image for the reference: its alpha, or its luminance over 0.5 when
                                 it is opaque. A hole painted out of it is a hole in the subject
      imageMask (str)            the same for the image
      subjectKey (dict)          {background 'auto' | [r, g, b], tolerance, mode rgb | chroma, close, minSpeck}: build
                                 the reference's mask by keying its background off by color, closing small gaps and
                                 dropping specks - for a painted sheet a threshold cannot separate
      views (list)               [{name, image, reference, referenceMask, imageMask, subjectKey, threshold}, ...]: one
                                 row per view and a total, in one call; the top-level keys are each view's defaults
      overlay (str)              a .png path: image | reference | overlay per view (gray both, red missing, cyan extra,
                                 yellow each region's box)
      rows (list)                (2026-12-02) [y, ...]: fractions 0-1 of the height from the top, or pixel rows of the
                                 compared grid - each row's subject runs in both images {start, end, width, share},
                                 imageWidth, referenceWidth, widthDiff and widthRatio ("27% too wide at this height",
                                 which whole-frame IoU cannot say). subjectKey background 'row_edges' takes each row's
                                 background from its own outer pixels, for a gradient studio backdrop
      overwrite (bool)           default true for the overlay file
      imageSubjectKey (dict|false)     (2026-12-02) the image's own key; default: subjectKey keys an OPAQUE image too
                                 (an image with alpha keeps its alpha); false keeps the luminance threshold
      referenceSubjectKey (dict|false) the reference's own key, over subjectKey; false: not keyed
      regions (list)             (2026-12-02) [{name, box: [x0, y0, x1, y1], units}] from the top left, in fractions of
                                 the frame or the image's own pixels (units default: fraction when every value is
                                 within 0-1): each scored on its own (IoU, missing, extra) and drawn on the overlay
      fullResolution (bool)      (2026-12-02) also compare the two files at their own size (they must match): psnr,
                                 mse, maxAbsDiff and where, per channel, meanAbsDiff, differingTexels
      differenceImage (str)      a float Non-Color image datablock made with |image - reference| per channel at full
                                 size (one image and one reference; implies fullResolution)
    """
    reject_unknown(params, _COMPARE_KEYS, "compare_to_reference")
    tail = "NOTHING was compared."
    px = finite_int(take_float(params, "comparePx", default=_COMPARE_PX_DEFAULT), "comparePx")
    if px < _COMPARE_PX_MIN or px > _COMPARE_PX_MAX:
        raise MifOpError("comparePx must be between %d and %d - below that a silhouette carries no "
                         "information and above it the comparison is slower for no gain. "
                         "NOTHING was compared." % (_COMPARE_PX_MIN, _COMPARE_PX_MAX))
    thresh = finite_float(take_float(params, "threshold", default=0.1), "threshold")
    key = _parse_key(params.get("subjectKey"), tail)
    top_rows = parse_rows(params.get("rows"), tail)
    img_key = _parse_key(params.get("imageSubjectKey"), tail, True, "imageSubjectKey")
    ref_key = _parse_key(params.get("referenceSubjectKey"), tail, True, "referenceSubjectKey")
    regions = _parse_regions(params.get("regions"), tail)
    diff_name = take(params, "differenceImage", kind=str)
    if diff_name is not None and (not diff_name.strip() or params.get("views") is not None):
        raise MifOpError("differenceImage names one new image for one image and one reference%s. %s"
                         % (" - not with views" if params.get("views") is not None else ", not an empty name", tail))
    if params.get("fullResolution") is False and diff_name is not None:
        raise MifOpError("differenceImage is made at full resolution, and fullResolution is false. %s" % tail)
    full = take_bool(params, "fullResolution", default=False) or diff_name is not None

    def _keys(v):
        """(reference key, image key) for one view: its own over the call's, each side's own over subjectKey."""
        k = _parse_key(v["subjectKey"], tail) if v.get("subjectKey") is not None else key
        rk = (_parse_key(v["referenceSubjectKey"], tail, True, "referenceSubjectKey")
              if v.get("referenceSubjectKey") is not None else ref_key)
        ik = (_parse_key(v["imageSubjectKey"], tail, True, "imageSubjectKey")
              if v.get("imageSubjectKey") is not None else img_key)
        return (k if rk is None else rk), (k if ik is None else ik)
    views = params.get("views")
    if views is not None:
        if params.get("image") is not None or params.get("reference") is not None:
            raise MifOpError("views lists every image and reference; image and reference go inside it. %s" % tail)
        if not isinstance(views, list) or not views or len(views) > 24:
            raise MifOpError("views is a list of 1-24 {image, reference, ...}, got %r. %s"
                             % (type(views).__name__ if not isinstance(views, list) else len(views), tail))
        specs = []
        for i, v in enumerate(views):
            if not isinstance(v, dict):
                raise MifOpError("views[%d] is {image, reference, ...}, got %r. %s" % (i, v, tail))
            bad = sorted(k for k in v if k not in _VIEW_KEYS)
            if bad:
                raise MifOpError("views[%d] takes %s; %s is not one. %s" % (i, ", ".join(sorted(_VIEW_KEYS)),
                                                                           ", ".join(bad), tail))
            rk, ik = _keys(v)
            specs.append({"name": str(v.get("name") or "view%d" % i), "image": v.get("image"),
                          "reference": v.get("reference"),
                          "referenceMask": v.get("referenceMask", params.get("referenceMask")),
                          "imageMask": v.get("imageMask", params.get("imageMask")),
                          "subjectKey": rk, "imageSubjectKey": ik,
                          "regions": (_parse_regions(v["regions"], tail, "views[%d].regions" % i)
                                      if v.get("regions") is not None else regions),
                          "threshold": finite_float(v["threshold"], "views[%d].threshold" % i)
                          if v.get("threshold") is not None else thresh,
                          "rows": parse_rows(v["rows"], tail) if v.get("rows") is not None else top_rows})
    else:
        rk, ik = _keys({})
        specs = [{"name": None, "image": take(params, "image", required=True, kind=str),
                  "reference": take(params, "reference", required=True, kind=str),
                  "referenceMask": params.get("referenceMask"), "imageMask": params.get("imageMask"),
                  "subjectKey": rk, "imageSubjectKey": ik, "regions": regions, "threshold": thresh, "rows": top_rows}]
    for s in specs:
        for label in ("image", "reference", "referenceMask", "imageMask"):
            raw = s[label]
            if raw is None:
                if label in ("image", "reference"):
                    raise MifOpError("%s'%s' is required. %s" % ("%s: " % s["name"] if s["name"] else "", label, tail))
                continue
            if not isinstance(raw, str):
                raise MifOpError("'%s' must be a file path, got %r. %s" % (label, raw, tail))
            p = bpy.path.abspath(raw)
            if not os.path.isfile(p):
                raise MifOpError("%s '%s' does not exist. NOTHING was compared." % (label, p))
            s[label] = p
    overlay = take(params, "overlay", kind=str)
    # READ BEFORE the exists test, so a malformed overwrite is refused whether or not the file is there yet
    overwrite = take_bool(params, "overwrite", default=True)
    out_path = None
    if overlay is not None:
        if not overlay.lower().endswith(".png"):
            raise MifOpError("overlay is a .png path, got %r. %s" % (overlay, tail))
        out_path = abs_output_path(overlay)
        check_output_path(overlay, out_path, "compared")
        if os.path.exists(out_path) and not overwrite:
            raise MifOpError("%s already exists and overwrite is false. %s" % (out_path, tail))
        parent = os.path.dirname(out_path)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)

    rows, tiles = [], []
    for s in specs:
        row, tile = _compare_one(s["image"], s["reference"], px, s["threshold"], s["referenceMask"], s["imageMask"],
                                 s["subjectKey"], s["imageSubjectKey"], s["regions"], s["rows"])
        if s["name"] is not None:
            row = dict({"name": s["name"]}, **row)
        if full:
            # FULL RESOLUTION (2026-12-02): the scores above are at comparePx; a texture check wants the difference at
            # the files' own size - PSNR, the largest texel difference - and, asked for, the difference as an image
            row["fullResolution"], diff = _full_resolution(s["image"], s["reference"], tail)
            if diff_name is not None:
                import numpy as np                       # noqa: PLC0415
                fw, fh = row["fullResolution"]["size"]
                dimg = bpy.data.images.new(diff_name, fw, fh, alpha=True, float_buffer=True)
                set_data_colorspace(dimg.colorspace_settings)
                diff[..., 3] = 1.0
                dimg.pixels.foreach_set(diff.astype(np.float32).ravel())
                dimg.update()
                row["differenceImage"] = {"image": dimg.name, "size": [fw, fh], "requestedName": diff_name,
                                          "nameWasSuffixed": dimg.name != diff_name,
                                          "holds": "|image - reference| per R, G, B at full size, float, Non-Color; "
                                                   "alpha 1. No fake user: save_image keeps it, a purge drops it"}
            del diff
        rows.append(row)
        tiles.append(tile)
    notes = {
        "iouNote": ("silhouetteIoU ignores colour and lighting and asks only whether the subject "
                    "occupies the same space in frame - it is the number for matching a blockout. "
                    "1.0 is identical, and there is no threshold here that means 'good enough': "
                    "that depends on what you are matching."),
        "limitNote": ("this is PIXEL similarity, not semantic similarity. A render matching a "
                      "blockout's silhouette exactly with entirely wrong materials scores well on "
                      "IoU and should. A high score is not 'this looks right'."),
    }
    overlay_out = None
    if out_path is not None:
        before = file_before(out_path)
        overlay_out = _write_overlay(out_path, tiles)
        overlay_out.update(replaced_fields(before))
    if views is None:
        out = dict(rows[0], **notes)
        if overlay_out is not None:
            out["overlay"] = overlay_out
        return out
    scored = [r for r in rows if r["silhouetteIoU"] is not None]
    worst = min(scored, key=lambda r: r["silhouetteIoU"]) if scored else None
    out = {"views": rows, "viewCount": len(rows),
           "total": {"meanIoU": round(sum(r["silhouetteIoU"] for r in scored) / len(scored), 4) if scored else None,
                     "minIoU": worst["silhouetteIoU"] if worst else None,
                     "worstView": worst["name"] if worst else None,
                     "scored": len(scored), "unscored": [r["name"] for r in rows if r["silhouetteIoU"] is None],
                     "meanAbsDiff": round(sum(r["meanAbsDiff"] for r in rows) / len(rows), 4),
                     **({"minPsnr": min((r["fullResolution"]["psnr"] for r in rows
                                         if r["fullResolution"]["psnr"] is not None), default=None)} if full else {})},
           "comparedAt": rows[0]["comparedAt"]}
    out.update(notes)
    if overlay_out is not None:
        out["overlay"] = overlay_out
    return out


# ---------------------------------------------------------------------------
# solve_camera_from_reference
# ---------------------------------------------------------------------------
# THE GAP (filed 2026-11-09, built 2026-11-15). No tool solved a camera from a picture: agents fitted cameras with their
# own grid and pattern search, and a local search alone stayed at .49 on a three-quarter view until a coarse grid ran.
# This does both, on silhouettes it draws itself in numpy (the mesh projected and rasterized - no render, so a candidate
# costs milliseconds and it runs in a background Blender): a coarse grid over the direction and lens near the one asked
# for, a pattern search from the best, the frame matched by scale and offset, then the camera's own distance and shift
# solved from that and the result measured again through the real projection. Several views of one model share the
# model's orientation, so the yaw each view needs off its nominal direction is compared: on a painted sheet a
# three-quarter view reached .853 only by dropping front, side and back to about .75, and viewsDisagree says so.

_SC_KEYS = {"object", "objects", "reference", "referenceMask", "subjectKey", "threshold", "direction", "views", "lens",
            "camera", "apply", "comparePx", "searchDegrees", "setResolution"}
_SC_VIEW_KEYS = {"name", "reference", "referenceMask", "subjectKey", "threshold", "direction"}
_SC_NAMED = {"front": (0.0, 0.0), "right": (90.0, 0.0), "back": (180.0, 0.0), "left": (-90.0, 0.0),
             "top": (0.0, 85.0), "bottom": (0.0, -85.0), "three_quarter": (45.0, 15.0),
             "three_quarter_left": (-45.0, 15.0), "side": (90.0, 0.0)}
_SC_LENSES = (18.0, 24.0, 35.0, 50.0, 85.0, 135.0, 200.0)
_SC_SENSOR = 36.0


def _sc_direction(raw, tail):
    if raw is None:
        return 0.0, 0.0, "front (default)"
    if isinstance(raw, str):
        key = raw.strip().lower().replace(" ", "_").replace("-", "_")
        if key not in _SC_NAMED:
            raise MifOpError("direction is one of %s or {azimuth, elevation} in degrees, got %r. %s"
                             % (", ".join(sorted(_SC_NAMED)), raw, tail))
        return _SC_NAMED[key][0], _SC_NAMED[key][1], key
    if isinstance(raw, dict) and set(raw) <= {"azimuth", "elevation"} and raw:
        az = finite_float(raw.get("azimuth", 0.0), "direction.azimuth")
        el = finite_float(raw.get("elevation", 0.0), "direction.elevation")
        if not -89.0 <= el <= 89.0:
            raise MifOpError("direction.elevation runs -89 to 89 degrees, got %g. %s" % (el, tail))
        return az, el, "azimuth %g, elevation %g" % (az, el)
    raise MifOpError("direction is a name (front, right, back, left, top, three_quarter ...) or {azimuth, elevation} "
                     "in degrees, got %r. %s" % (raw, tail))


def _sc_geometry(objs):
    """World vertices (N, 3) and triangles (T, 3) of the evaluated meshes, joined."""
    import numpy as np                                   # noqa: PLC0415
    dg = bpy.context.evaluated_depsgraph_get()
    verts, tris, base = [], [], 0
    for o in objs:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            n = len(me.vertices)
            co = np.empty(n * 3, dtype=np.float64)
            me.vertices.foreach_get("co", co)
            co = co.reshape(n, 3)
            m = np.array(o.matrix_world, dtype=np.float64)
            co = co @ m[:3, :3].T + m[:3, 3]
            me.calc_loop_triangles()
            t = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
            me.loop_triangles.foreach_get("vertices", t)
            verts.append(co)
            tris.append(t.reshape(-1, 3) + base)
            base += n
        finally:
            ev.to_mesh_clear()
    return np.concatenate(verts), np.concatenate(tris)


def _sc_camera(center, radius, az, el, lens):
    """(position, rotation matrix 3x3 world-from-camera, distance, ortho scale or None) for a camera looking at center
    from the azimuth / elevation given, far enough back that the whole radius fits."""
    import numpy as np                                   # noqa: PLC0415
    a, e = math.radians(az), math.radians(el)
    off = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    if lens is None:
        dist = radius * 3.0
        ortho = radius * 2.4
    else:
        half = math.atan(_SC_SENSOR / 2.0 / lens)
        dist = radius / math.sin(half) * 1.15
        ortho = None
    pos = center + off * dist
    fwd = -off
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rot = np.stack([right, up, -fwd], axis=1)           # columns: camera X, Y, Z in world
    return pos, rot, dist, ortho


def _sc_project(verts, pos, rot, lens, ortho, shift, w, h):
    """Pixel coordinates (N, 2) as Blender's camera frames them (sensor fit AUTO, 36 mm sensor), bottom row first."""
    import numpy as np                                   # noqa: PLC0415
    cam = (verts - pos) @ rot                            # into camera space: x right, y up, z back
    big = float(max(w, h))
    if ortho is None:
        z = -cam[:, 2]
        z = np.where(z > 1e-6, z, 1e-6)
        n = cam[:, :2] / z[:, None] * (lens / _SC_SENSOR)
    else:
        n = cam[:, :2] / ortho
    n = n + np.array(shift)
    return np.stack([w / 2.0 + n[:, 0] * big, h / 2.0 + n[:, 1] * big], axis=1)


def _sc_raster(px, tris, w, h):
    import numpy as np                                   # noqa: PLC0415
    from .ops_uv import _raster_triangles
    cov = np.zeros((h, w), dtype=bool)
    _raster_triangles(cov, px[tris])
    return cov


def _sc_iou(a, b):
    u = int((a | b).sum())
    return (float((a & b).sum()) / u) if u else 0.0


def _sc_fit(px, tris, ref, w, h):
    """Score of the projection after matching its scale and centroid to the reference's, and that (s, offset)."""
    import numpy as np                                   # noqa: PLC0415
    sil = _sc_raster(px, tris, w, h)
    area = int(sil.sum())
    if area == 0:
        return 0.0, 1.0, np.zeros(2), sil
    ys, xs = np.nonzero(sil)
    c_sil = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
    s = math.sqrt(ref["area"] / float(area))
    moved = ref["centroid"] + s * (px - c_sil)
    fitted = _sc_raster(moved, tris, w, h)
    return _sc_iou(fitted, ref["mask"]), s, ref["centroid"] - s * c_sil, fitted


def _sc_solve_view(verts, tris, center, radius, ref, az0, el0, lenses, window, w, h, fixed_az=None):
    """Grid then pattern search over azimuth, elevation and lens; returns the best candidate's numbers."""
    best = None
    tried = 0
    aw, ew = window
    az_steps = [az0] if fixed_az is not None else [az0 + d for d in range(-int(aw), int(aw) + 1, 15)]
    el_steps = [max(-85.0, min(85.0, el0 + d)) for d in range(-int(ew), int(ew) + 1, 10)]
    for lens in lenses:
        for az in az_steps:
            for el in sorted(set(el_steps)):
                pos, rot, dist, ortho = _sc_camera(center, radius, az, el, lens)
                px = _sc_project(verts, pos, rot, lens, ortho, (0.0, 0.0), w, h)
                score = _sc_fit(px, tris, ref, w, h)[0]
                tried += 1
                if best is None or score > best[0]:
                    best = (score, az, el, lens)
    coarse = best
    step = 7.5
    while step >= 0.9:
        improved = False
        for daz, del_ in ((step, 0), (-step, 0), (0, step), (0, -step)):
            if fixed_az is not None and daz:
                continue
            az, el = best[1] + daz, max(-85.0, min(85.0, best[2] + del_))
            # THE WINDOW HOLDS THE REFINEMENT TOO (FOUND 2026-12-06): it bounded only the coarse grid, so searchDegrees
            # [20, 0] - a level side sheet - came back at elevation 13.1 on a near-ellipsoid head, whose silhouette
            # barely constrains a side view's tilt, and two solved views then disagreed by 10 px at the mouth
            if abs(az - az0) > aw + 1e-9 or abs(el - el0) > ew + 1e-9:
                continue
            pos, rot, dist, ortho = _sc_camera(center, radius, az, el, best[3])
            px = _sc_project(verts, pos, rot, best[3], ortho, (0.0, 0.0), w, h)
            score = _sc_fit(px, tris, ref, w, h)[0]
            tried += 1
            if score > best[0] + 1e-6:
                best = (score, az, el, best[3])
                improved = True
        if not improved:
            step /= 2.0
    return best, coarse, tried


def _sc_place(verts, tris, center, radius, ref, az, el, lens, w, h):
    """Turn the matched scale and offset into the camera's own distance (or ortho scale) and shift, measured again
    through the plain projection, refined three times."""
    import numpy as np                                   # noqa: PLC0415
    pos, rot, dist, ortho = _sc_camera(center, radius, az, el, lens)
    shift = np.zeros(2)
    big = float(max(w, h))
    a, e = math.radians(az), math.radians(el)
    off = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    for _ in range(4):
        px = _sc_project(verts, pos, rot, lens, ortho, shift, w, h)
        sil = _sc_raster(px, tris, w, h)
        area = int(sil.sum())
        if not area:
            break
        ys, xs = np.nonzero(sil)
        c_sil = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
        s = math.sqrt(ref["area"] / float(area))
        if ortho is not None:
            ortho = ortho / s
        else:
            dist = dist / s
            pos = center + off * dist
        mid = np.array([w / 2.0, h / 2.0])
        shift = shift * s + (ref["centroid"] - mid - s * (c_sil - mid)) / big
        if abs(s - 1.0) < 0.002:
            break
    px = _sc_project(verts, pos, rot, lens, ortho, shift, w, h)
    sil = _sc_raster(px, tris, w, h)
    return {"score": _sc_iou(sil, ref["mask"]), "position": pos, "rotation": rot, "distance": dist, "ortho": ortho,
            "shift": shift, "silhouette": sil}


def op_solve_camera_from_reference(params):
    """Find the camera that makes a mesh's silhouette match a reference picture.

    params:
      object (str) | objects (list)   the mesh(es) the reference shows
      reference (str)                 the picture (or views)
      referenceMask / subjectKey / threshold   how the reference's subject is found - compare_to_reference's rules
      direction                       a name (front, right, back, left, top, three_quarter ...) or {azimuth,
                                      elevation} degrees: the rough view, searched +-searchDegrees around
      views (list)                    [{name, reference, referenceMask, subjectKey, threshold, direction}]: views of the
                                      same model; the yaw each needs off its nominal direction is compared
      lens                            mm (a fixed perspective), "ortho", or "search" (default: 18-200 mm and ortho)
      searchDegrees                   [azimuth, elevation] half-windows, default [45, 30]
      comparePx (int)                 the silhouette size the search works at, default 96 (32-256)
      apply (bool)                    set a camera to the solution (the first view's), default false: report only
      camera (str)                    the camera to set or create, default "SolvedCamera"
      setResolution (bool)            with apply: set the scene's resolution to the reference's aspect (width kept)
    """
    import numpy as np                                   # noqa: PLC0415
    reject_unknown(params, _SC_KEYS, "solve_camera_from_reference")
    tail = "NOTHING was changed."
    names = params.get("objects") or ([params["object"]] if params.get("object") else None)
    if not names or not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise MifOpError("pass object (a mesh) or objects (a list of meshes). %s" % tail)
    objs = [get_object(n) for n in names]
    bad = [o.name for o in objs if o.type not in ("MESH", "CURVE", "FONT", "SURFACE")]
    if bad:
        raise MifOpError("%s %s no surface to draw a silhouette from. %s" % (", ".join(bad),
                                                                            "has" if len(bad) == 1 else "have", tail))
    px_size = finite_int(take_float(params, "comparePx", default=96), "comparePx")
    if not 32 <= px_size <= 256:
        raise MifOpError("comparePx runs 32-256, got %d. %s" % (px_size, tail))
    win = params.get("searchDegrees", [45, 30])
    if not isinstance(win, (list, tuple)) or len(win) != 2:
        raise MifOpError("searchDegrees is [azimuth, elevation] half-windows in degrees. %s" % tail)
    window = tuple(finite_floats(list(win), "searchDegrees"))
    if not (0 <= window[0] <= 180 and 0 <= window[1] <= 85):
        raise MifOpError("searchDegrees runs 0-180 for azimuth and 0-85 for elevation, got %s. %s" % (list(win), tail))
    lens_raw = params.get("lens", "search")
    if lens_raw == "search":
        lenses = list(_SC_LENSES) + [None]
    elif lens_raw == "ortho":
        lenses = [None]
    else:
        lv = finite_float(lens_raw, "lens")
        if not 1.0 <= lv <= 5000.0:
            raise MifOpError("lens is mm (1-5000), 'ortho' or 'search', got %r. %s" % (lens_raw, tail))
        lenses = [lv]
    thresh = finite_float(take_float(params, "threshold", default=0.1), "threshold")
    key = _parse_key(params.get("subjectKey"), tail)
    if params.get("views") is not None:
        if params.get("reference") is not None:
            raise MifOpError("views lists every reference; reference goes inside it. %s" % tail)
        views = params["views"]
        if not isinstance(views, list) or not 1 <= len(views) <= 12:
            raise MifOpError("views is a list of 1-12 {name, reference, direction, ...}. %s" % tail)
        specs = []
        for i, v in enumerate(views):
            if not isinstance(v, dict) or v.get("reference") is None:
                raise MifOpError("views[%d] is {name, reference, direction, ...} with a reference. %s" % (i, tail))
            extra = sorted(k for k in v if k not in _SC_VIEW_KEYS)
            if extra:
                raise MifOpError("views[%d] takes %s; %s is not one. %s" % (i, ", ".join(sorted(_SC_VIEW_KEYS)),
                                                                           ", ".join(extra), tail))
            specs.append({"name": str(v.get("name") or "view%d" % i), "reference": v["reference"],
                          "referenceMask": v.get("referenceMask", params.get("referenceMask")),
                          "subjectKey": _parse_key(v["subjectKey"], tail) if v.get("subjectKey") is not None else key,
                          "threshold": finite_float(v["threshold"], "threshold") if v.get("threshold") is not None
                          else thresh, "direction": _sc_direction(v.get("direction"), tail)})
    else:
        if params.get("reference") is None:
            raise MifOpError("reference (a picture) or views is required. %s" % tail)
        specs = [{"name": "view", "reference": params["reference"], "referenceMask": params.get("referenceMask"),
                  "subjectKey": key, "threshold": thresh, "direction": _sc_direction(params.get("direction"), tail)}]
    for s in specs:
        for label in ("reference", "referenceMask"):
            if s[label] is None:
                continue
            if not isinstance(s[label], str):
                raise MifOpError("%s is a file path, got %r. %s" % (label, s[label], tail))
            p = bpy.path.abspath(s[label])
            if not os.path.isfile(p):
                raise MifOpError("%s '%s' does not exist. %s" % (label, p, tail))
            s[label] = p
    apply = take_bool(params, "apply", default=False)
    cam_name = take(params, "camera", default="SolvedCamera", kind=str)
    set_res = take_bool(params, "setResolution", default=False)
    if set_res and not apply:
        raise MifOpError("setResolution goes with apply - it is the scene half of setting the camera. %s" % tail)
    if apply:
        existing = bpy.data.objects.get(cam_name)
        if existing is not None and existing.type != "CAMERA":
            raise MifOpError("'%s' is a %s, not a camera - pass another camera name. %s"
                             % (cam_name, existing.type, tail))

    verts, tris = _sc_geometry(objs)
    if not len(tris):
        raise MifOpError("%s evaluate to no faces, so there is no silhouette. %s" % (", ".join(names), tail))
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    center = (lo + hi) / 2.0
    radius = max(float(np.linalg.norm(hi - lo)) / 2.0, 1e-6)

    rows = []
    for s in specs:
        rgba, w, h = _load_scaled(s["reference"], px_size)
        if s["referenceMask"]:
            mask, src = _mask_from_file(s["referenceMask"], w, h, tail)
        elif s["subjectKey"] is not None:
            mask, _rep = _key_mask(rgba, s["subjectKey"])
            src = "subjectKey (%s)" % s["subjectKey"]["mode"]
        elif (rgba[..., 3] < 0.999).any():
            mask, src = rgba[..., 3] > 0.5, "alpha"
        else:
            mask, src = _luma(rgba) > s["threshold"], "luminance > %.3f" % s["threshold"]
        cover = float(mask.mean())
        if not 0.01 <= cover <= 0.95:
            raise MifOpError("the reference mask of %s covers %.0f%% of the frame, so it does not separate a subject - "
                             "pass referenceMask or subjectKey. %s" % (s["name"], cover * 100, tail))
        ys, xs = np.nonzero(mask)
        ref = {"mask": mask, "area": float(mask.sum()), "centroid": np.array([xs.mean() + 0.5, ys.mean() + 0.5])}
        az0, el0, asked = s["direction"]
        best, coarse, tried = _sc_solve_view(verts, tris, center, radius, ref, az0, el0, lenses, window, w, h)
        placed = _sc_place(verts, tris, center, radius, ref, best[1], best[2], best[3], w, h)
        rows.append({"name": s["name"], "reference": s["reference"], "maskSource": src, "comparedAt": [w, h],
                     "asked": asked, "nominalAzimuth": az0, "score": round(placed["score"], 4),
                     "searchScore": round(best[0], 4), "coarseBest": {"score": round(coarse[0], 4),
                                                                      "azimuth": coarse[1], "elevation": coarse[2]},
                     "candidatesTried": tried, "azimuth": round(best[1], 2), "elevation": round(best[2], 2),
                     "lens": round(best[3], 2) if best[3] is not None else None,
                     "type": "PERSP" if best[3] is not None else "ORTHO",
                     "orthoScale": round(placed["ortho"], 5) if placed["ortho"] is not None else None,
                     "distance": round(placed["distance"], 5),
                     "shiftX": round(-float(placed["shift"][0]), 5), "shiftY": round(-float(placed["shift"][1]), 5),
                     "yawOffset": round(((best[1] - az0 + 180.0) % 360.0) - 180.0, 2),
                     "_placed": placed, "_ref": ref, "_wh": (w, h)})

    out = {"objects": names, "views": None, "frameAspect": None}
    if len(rows) > 1:
        offs = [r["yawOffset"] for r in rows]
        mean = math.degrees(math.atan2(sum(math.sin(math.radians(o)) for o in offs),
                                       sum(math.cos(math.radians(o)) for o in offs)))
        spread = max(abs(((o - mean + 180.0) % 360.0) - 180.0) for o in offs)
        joint = []
        for r in rows:
            w, h = r["_wh"]
            jb, _c, _t = _sc_solve_view(verts, tris, center, radius, r["_ref"], r["nominalAzimuth"] + mean,
                                        r["elevation"], [r["lens"]] if r["type"] == "PERSP" else [None], (0, 20), w, h,
                                        fixed_az=True)
            jp = _sc_place(verts, tris, center, radius, r["_ref"], jb[1], jb[2], jb[3], w, h)
            joint.append({"name": r["name"], "score": round(jp["score"], 4), "alone": r["score"]})
        out["consistency"] = {
            "yawOffsets": {r["name"]: r["yawOffset"] for r in rows}, "commonYaw": round(mean, 2),
            "spread": round(spread, 2), "viewsDisagree": spread > 10.0,
            "jointScores": joint,
            "note": ("each view's yawOffset is how far off its nominal direction its best camera sits; views of one "
                     "model should share one. jointScores holds every view at the common yaw: a view that scores well "
                     "alone and badly there is bought at the others' expense, or its nominal direction is wrong.")}
        if spread > 10.0:
            out["consistency"]["disagreement"] = (
                "the views need yaws %.1f degrees apart (%s) - they do not agree on how the model is turned. Check "
                "each view's nominal direction, or the reference sheet's own consistency, before trusting the "
                "best single score." % (spread * 2.0 if len(rows) == 2 else spread,
                                        ", ".join("%s %+.1f" % (r["name"], r["yawOffset"]) for r in rows)))
    first = rows[0]
    w, h = first["_wh"]
    out["frameAspect"] = round(w / float(h), 5)
    sc = bpy.context.scene
    scene_aspect = (sc.render.resolution_x * sc.render.pixel_aspect_x) / float(
        sc.render.resolution_y * sc.render.pixel_aspect_y)
    if apply:
        placed = first["_placed"]
        cam = bpy.data.objects.get(cam_name)
        created = cam is None
        if created:
            data = bpy.data.cameras.new(cam_name)
            cam = bpy.data.objects.new(cam_name, data)
            sc.collection.objects.link(cam)
        from mathutils import Matrix as _M
        m = _M.Identity(4)
        for i in range(3):
            for j in range(3):
                m[i][j] = float(placed["rotation"][i][j])
            m[i][3] = float(placed["position"][i])
        cam.matrix_world = m
        cd = cam.data
        cd.sensor_fit = "AUTO"
        cd.sensor_width = _SC_SENSOR
        if first["type"] == "PERSP":
            cd.type = "PERSP"
            cd.lens = first["lens"]
        else:
            cd.type = "ORTHO"
            cd.ortho_scale = float(placed["ortho"])
        # BLENDER'S SHIFT MOVES THE FRAME, so the subject moves the other way: the projection here adds the offset to the
        # subject, and the camera takes it negated
        cd.shift_x, cd.shift_y = -float(placed["shift"][0]), -float(placed["shift"][1])
        cd.clip_end = max(cd.clip_end, float(placed["distance"]) + radius * 4.0)
        if set_res:
            sc.render.resolution_y = max(4, int(round(sc.render.resolution_x * h / float(w))))
            sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
            scene_aspect = sc.render.resolution_x / float(sc.render.resolution_y)
        bpy.context.view_layer.update()
        out["camera"] = {"name": cam.name, "created": created, "type": cd.type,
                         "lens": round(cd.lens, 3) if cd.type == "PERSP" else None,
                         "orthoScale": round(cd.ortho_scale, 5) if cd.type == "ORTHO" else None,
                         "shift": [round(cd.shift_x, 5), round(cd.shift_y, 5)],
                         "location": [round(v, 5) for v in cam.matrix_world.translation],
                         "rotationEuler": [round(v, 5) for v in cam.matrix_world.to_euler()],
                         "resolution": [sc.render.resolution_x, sc.render.resolution_y],
                         "activeCamera": sc.camera.name if sc.camera else None}
    if abs(scene_aspect - out["frameAspect"]) > 0.01:
        out["aspectWarning"] = ("the scene renders at aspect %.4f and the reference is %.4f, so a render through this "
                                "camera frames differently from the solve. Pass setResolution with apply, or set "
                                "the resolution to the reference's aspect." % (scene_aspect, out["frameAspect"]))
    for r in rows:
        for k in ("_placed", "_ref", "_wh"):
            r.pop(k, None)
    out["views"] = rows
    out["best"] = max(rows, key=lambda r: r["score"])["name"]
    out["note"] = ("score is silhouetteIoU at the solved camera, drawn from the mesh (not rendered): what "
                   "compare_to_reference reports for a transparent-film render of it, within a pixel's edge. Lens is "
                   "searched over 18-200 mm and orthographic unless given; an unknown perspective is a real "
                   "ambiguity, and two lenses scoring alike are reported by the best only.")
    return out


def _engine_ids():
    """The render engines THIS build offers - asked of Blender, never read off the RNA.

    FOUND BY A HAND CHECK, 2026-09-13. This used to return
    bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items: the static read of a DYNAMIC enum.
    On Blender 4.4.0 it listed only BLENDER_EEVEE_NEXT, so BLENDER_WORKBENCH - compiled into every
    build - and CYCLES were both refused as "unknown render engine", and the alias table in
    op_set_render_settings could never resolve two of its three names. No suite saw it: the ops that
    need Cycles set scene.render.engine directly (ops_material bake), so this path was only ever tried
    with EEVEE or with a name meant to be refused. ops_anim's set_keyframe warns about the same read.

    Assigning an identifier that cannot exist makes Blender's own TypeError name every member the
    property offers - "... not found in ('BLENDER_EEVEE_NEXT', 'BLENDER_WORKBENCH', 'CYCLES')". The
    failed assignment changes nothing, and the engine is put back anyway in case a build ever differs.
    If the message stops listing members, the old static read is the fallback, plus the engine already
    selected - never an empty set, which would refuse every engine including the current one.
    """
    render = bpy.context.scene.render
    before = render.engine
    try:
        render.engine = "MIF_NO_SUCH_ENGINE"
    except TypeError as exc:
        listed = str(exc).rsplit("not found in", 1)
        if len(listed) == 2:
            found = set(re.findall(r"'([A-Za-z0-9_]+)'", listed[1]))
            if found:
                return found
    finally:
        if render.engine != before:
            render.engine = before
    return {i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} | {before}


def _apply_common(sc, params):
    """Settings shared by set_render_settings and the overrides render_still accepts."""
    applied = {}
    rx = take_float(params, "resolutionX", default=None)
    ry = take_float(params, "resolutionY", default=None)
    pct = take_float(params, "percentage", default=None)
    samples = take_float(params, "samples", default=None)

    # WHERE THE SAMPLE COUNT LIVES IS RESOLVED BEFORE ANYTHING IS WRITTEN. It lives in a different
    # place per engine, and writing the wrong one is a silent no-op: setting cycles.samples on
    # EEVEE changes nothing and reports nothing. That refusal used to fire AFTER resolution,
    # resolutionY and percentage had already been written - and in render_still it also runs before
    # the frame and output-path checks, so a call ending "NOTHING was rendered" had permanently
    # changed the scene's resolution on the way past. Deciding the target first costs nothing:
    # which attribute exists is a property of the engine, not of the value being written.
    samples_target = None
    if samples is not None:
        if "CYCLES" in sc.render.engine and hasattr(sc, "cycles"):
            samples_target = (sc.cycles, "samples", "cycles.samples")
        elif hasattr(sc, "eevee"):
            for attr in ("taa_render_samples", "taa_samples"):
                if hasattr(sc.eevee, attr):
                    samples_target = (sc.eevee, attr, "eevee.%s" % attr)
                    break
        if samples_target is None:
            raise MifOpError("this Blender's %s engine exposes no sample count this op knows how "
                             "to write, so `samples` would have been silently ignored. Set it "
                             "through the engine's own property instead. NOTHING was changed."
                             % sc.render.engine)

    # CONVERTED ABOVE THE COMMIT, all of them, before a single one is written. finite_int CAN
    # refuse - Blender's int properties are 32-bit and a caller can send 2**40 - so converting each
    # one inside its own `if` put a refusal between two writes: set_render_settings{resolutionX:
    # 123, resolutionY: 2**40} moved the width to 123 and then answered "NOTHING was changed".
    # Measured, and introduced by the fix for the raw ValueError these used to throw.
    want_x = finite_int(rx, "resolutionX") if rx is not None else None
    want_y = finite_int(ry, "resolutionY") if ry is not None else None
    want_pct = finite_int(pct, "percentage") if pct is not None else None
    want_samples = finite_int(samples, "samples") if samples_target is not None else None

    # COMMIT. Nothing below can refuse.
    if want_x is not None:
        sc.render.resolution_x = want_x
        applied["resolutionX"] = sc.render.resolution_x
    if want_y is not None:
        sc.render.resolution_y = want_y
        applied["resolutionY"] = sc.render.resolution_y
    if want_pct is not None:
        sc.render.resolution_percentage = want_pct
        applied["percentage"] = sc.render.resolution_percentage
    if samples_target is not None:
        holder, attr, label = samples_target
        setattr(holder, attr, want_samples)
        applied["samples"] = int(getattr(holder, attr))
        applied["samplesOn"] = label
    return applied


def _eevee_raytracing(sc):
    """EEVEE's scene raytracing as this build holds it: eevee.use_raytracing from 4.2, use_ssr AND use_ssr_refraction on
    EEVEE Legacy - see set_render_settings' eeveeRaytracing for the measurement behind both."""
    eevee = getattr(sc, "eevee", None)
    if eevee is None:
        return None
    if hasattr(eevee, "use_raytracing"):
        return bool(eevee.use_raytracing)
    return bool(getattr(eevee, "use_ssr", False) and getattr(eevee, "use_ssr_refraction", False))


def _render_snapshot(sc):
    """Every scene setting set_render_settings can write, as (holder, attr, value), in the order they go back.

    WHY A SNAPSHOT AND NOT JUST ORDERING (2026-09-21). Most of this op's values are checked before its first write,
    but two cannot be: a colorDepth or colorMode is legal or not PER FILE FORMAT, and Blender only says which on
    assignment - with the new format already in place. Their refusals used to say "anything set before it in this
    call stands", so {engine, resolutionX: 324, fileFormat: JPEG, colorMode: RGBA} left the scene on the other engine
    at 324 wide. Now the whole call goes back. ORDER MATTERS: the engine first, and the file format before the depth
    and mode it constrains.
    """
    rs, img = sc.render, sc.render.image_settings
    # media_type BEFORE file_format: from 5.0 a format is only accepted under its own media type (_set_file_format)
    items = [(rs, "engine"), (rs, "resolution_x"), (rs, "resolution_y"), (rs, "resolution_percentage"),
             (rs, "filepath"), (img, "media_type"), (img, "file_format"), (img, "color_depth"), (img, "color_mode"),
             (rs, "film_transparent"), (sc.view_settings, "exposure")]
    cycles = getattr(sc, "cycles", None)
    if cycles is not None:
        items += [(cycles, "samples"), (cycles, "use_denoising"), (cycles, "device")]
    eevee = getattr(sc, "eevee", None)
    if eevee is not None:
        items += [(eevee, a) for a in ("taa_render_samples", "taa_samples", "use_raytracing", "use_ssr",
                                       "use_ssr_refraction")]
    return [(h, a, getattr(h, a)) for h, a in items if hasattr(h, a)]


def _render_restore(snap):
    for holder, attr, value in snap:
        try:
            setattr(holder, attr, value)
        except (TypeError, ValueError, AttributeError):      # noqa: PERF203 - put back what can be
            pass


def _detached(value):
    """A value that stays what it was - an array read off a struct is a LIVE view, and restoring from it restores
    nothing; a flag enum reads as a set."""
    if isinstance(value, (set, frozenset)):
        return set(value)
    if hasattr(value, "__len__") and not isinstance(value, str) and not hasattr(value, "bl_rna"):
        return tuple(value)
    return value


def _engine_settings_wanted(sc, params):
    """set_render_settings' `eevee`, `cycles`, `render` and `ffmpeg`, checked above every write -> [(group, holder,
    key, value)].

    What can be known before writing is refused here: the engine's settings struct is missing (its add-on is off),
    the group is not a non-empty object, a key is not a writable property of it, or a key is a setting this op also
    curates and the call names it both ways (_ENGINE_CURATED). The VALUE is checked by write_rna_property as it is
    written, which is why those writes come last and inside the snapshot."""
    wanted = []
    for group in _GROUPS:
        if params.get(group) is None:
            continue
        want = params[group]
        holder = _group_holder(sc, group)
        if holder is None:
            raise MifOpError("this Blender (%s) has no %s - that engine's add-on is off - so `%s` has nothing to "
                             "write on. NOTHING was changed." % (bpy.app.version_string, _GROUP_PATH[group], group))
        if not isinstance(want, dict) or not want:
            raise MifOpError("`%s` takes a non-empty object of RNA identifier -> value, got %r. NOTHING was changed."
                             % (group, want))
        items = list(want.items())
        if group == "ffmpeg":
            # THE CONTAINER BEFORE THE CODEC: Blender offers the codecs the current container takes, so a codec written
            # ahead of its container can be refused for an order the caller never chose
            items.sort(key=lambda kv: (kv[0] != "format", kv[0] != "codec"))
        if group == "image":
            # THE OVERRIDE SWITCH BEFORE THE NESTED SETTINGS IT GOVERNS
            items.sort(key=lambda kv: (kv[0] != "color_management", "." in str(kv[0])))
        for key, value in items:
            if isinstance(key, str) and "." in key:
                nested, last, path = _walk_dotted(holder, key, group)
                prop = nested.bl_rna.properties.get(last)
                if prop is None or prop.is_readonly or last.startswith("bl_") or last == "rna_type":
                    writable = sorted(q.identifier for q in nested.bl_rna.properties
                                      if not q.is_readonly and not q.identifier.startswith("bl_")
                                      and q.identifier != "rna_type")
                    raise MifOpError("%s has no writable setting %r on Blender %s. It has: %s. NOTHING was changed."
                                     % (path, last, bpy.app.version_string, ", ".join(writable) or "(none)"))
                wanted.append((group, nested, last, value, key, path))
                continue
            owner = _RENDER_ELSEWHERE.get(key) if group == "render" else None
            if owner:
                raise MifOpError("render.%s belongs to %s, which checks it against what else it moves. NOTHING was "
                                 "changed." % (key, owner))
            curated = _ENGINE_CURATED[group].get(key)
            if curated is not None and group == "image":
                # ALWAYS this op's own key: from 5.0 a format is accepted only under its media type, and fileFormat
                # is the path that picks the media type (_set_file_format); a depth or mode is checked per format there
                raise MifOpError("image.%s is `%s` - pass that instead; it is written in the order the format needs. "
                                 "NOTHING was changed." % (key, curated))
            if curated is not None and params.get(curated) is not None:
                raise MifOpError("%s.%s and `%s` in one call write the same setting - two answers to one question. "
                                 "Pass one. NOTHING was changed." % (group, key, curated))
            prop = holder.bl_rna.properties.get(key) if isinstance(key, str) else None
            if prop is None or prop.is_readonly or key.startswith("bl_") or key == "rna_type":
                writable = sorted(p.identifier for p in holder.bl_rna.properties
                                  if not p.is_readonly and not p.identifier.startswith("bl_")
                                  and p.identifier != "rna_type")
                raise MifOpError("%s has no writable setting %r on Blender %s. It has: %s. NOTHING was changed."
                                 % (_GROUP_PATH[group], key, bpy.app.version_string, ", ".join(writable) or "(none)"))
            wanted.append((group, holder, key, value, key, _GROUP_PATH[group]))
    return wanted


# THE CYCLES TEXTURE CACHE (5.2 and later). render.generate_texture_cache writes a tiled, mipmapped .tx file for every
# image the shader nodes use into a blender_tx folder beside the image, and clear_texture_cache deletes them; Cycles
# then loads only the tiles a render touches. Measured 2026-10-05 on 5.2.2: a 2048 px PNG on a plane rendered at 64 px
# with 1 sample peaked at 17 MB with use_texture_cache off and 1 MB with it on after GENERATE. Neither the operators
# nor render.use_texture_cache exist on 5.0.1 or before.
_TX_ACTIONS = ("GENERATE", "CLEAR")


def _texture_cache_plan(sc, params):
    """(action, measure) for textureCache / textureCacheMemory, or None - every refusal before any write."""
    want = take(params, "textureCache", default=None, kind=str)
    mem = take_bool(params, "textureCacheMemory", default=False) if params.get("textureCacheMemory") is not None \
        else False
    if want is None:
        if mem:
            raise MifOpError("textureCacheMemory measures a preview render before and after textureCache GENERATE - "
                             "pass that too. NOTHING was changed.")
        return None
    want = str(want).upper()
    if not hasattr(sc.render, "use_texture_cache") or "generate_texture_cache" not in dir(bpy.ops.render):
        raise MifOpError("the Cycles texture cache (render.generate_texture_cache, render.use_texture_cache) arrived in "
                         "Blender 5.2, and this is %s. NOTHING was changed." % bpy.app.version_string)
    if want not in _TX_ACTIONS:
        raise MifOpError("textureCache is GENERATE or CLEAR, got %r. NOTHING was changed." % want)
    if mem and want != "GENERATE":
        raise MifOpError("textureCacheMemory compares a preview with the cache off and with the cache GENERATE wrote - "
                         "it goes with GENERATE, not %s. NOTHING was changed." % want)
    if mem and sc.camera is None:
        raise MifOpError("textureCacheMemory renders a preview, and there is no scene camera. NOTHING was changed.")
    return want, mem


def _tx_files():
    """Every .tx file in the blender_tx folder beside an image file this file uses."""
    found = set()
    for img in bpy.data.images:
        if img.source not in ("FILE", "SEQUENCE", "TILED") or not img.filepath:
            continue
        folder = os.path.join(os.path.dirname(os.path.abspath(bpy.path.abspath(img.filepath))), "blender_tx")
        if os.path.isdir(folder):
            found.update(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".tx"))
    return found


def _preview_memory_mb(sc, use_cache):
    """The largest Mem / Peak figure Cycles reports while rendering a 64 px, 1-sample CPU preview of the scene."""
    stats = []

    def grab(*args):
        stats.extend(a for a in args if isinstance(a, str))

    keep = [(sc.render, "engine"), (sc.render, "resolution_x"), (sc.render, "resolution_y"),
            (sc.render, "resolution_percentage"), (sc.render, "use_texture_cache")]
    keep = [(h, a, getattr(h, a)) for h, a in keep]
    keep_c = [(sc.cycles, a, getattr(sc.cycles, a)) for a in ("samples", "device") if hasattr(sc, "cycles")]
    bpy.app.handlers.render_stats.append(grab)
    try:
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 1
        sc.cycles.device = "CPU"
        sc.render.resolution_x = sc.render.resolution_y = 64
        sc.render.resolution_percentage = 100
        sc.render.use_texture_cache = use_cache
        bpy.ops.render.render()
    finally:
        bpy.app.handlers.render_stats.remove(grab)
        for h, a, v in keep + keep_c:
            setattr(h, a, v)
    best = None
    for line in stats:
        for m in re.finditer(r"(?:Mem|Peak):\s*([\d.]+)([KMG])", line):
            v = float(m.group(1)) * {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0}[m.group(2)]
            best = v if best is None else max(best, v)
    return best


def _run_texture_cache(sc, plan):
    action, mem = plan
    out = {"action": action}
    before_files = _tx_files()
    if mem:
        out["memoryMB"] = {"cacheOff": _preview_memory_mb(sc, False)}
    if action == "GENERATE":
        bpy.ops.render.generate_texture_cache()
    else:
        bpy.ops.render.clear_texture_cache()
    after_files = _tx_files()
    if mem:
        out["memoryMB"]["cacheOn"] = _preview_memory_mb(sc, True)
        out["memoryNote"] = ("the largest Mem/Peak Cycles reported while rendering a 64 px, 1-sample CPU preview, with "
                             "use_texture_cache off and then on; the render settings were put back, and Render Result "
                             "holds the last preview.")
    out["txFilesWritten"] = sorted(after_files - before_files)[:50]
    out["txFilesRemoved"] = sorted(before_files - after_files)[:50]
    out["txFilesNow"] = len(after_files)
    out["useTextureCache"] = bool(sc.render.use_texture_cache)
    if not sc.render.use_texture_cache:
        out["note"] = ("render.use_texture_cache is off, so a render does not read these files - render "
                       "{use_texture_cache: true}.")
    return out


def op_set_render_settings(params):
    """Configure the render, and report what the scene ACTUALLY holds afterwards."""
    reject_unknown(params, _SETTINGS_KEYS, "set_render_settings")
    sc = bpy.context.scene
    tx_plan = _texture_cache_plan(sc, params)
    before = {"engine": sc.render.engine,
              "resolution": [sc.render.resolution_x, sc.render.resolution_y],
              "percentage": sc.render.resolution_percentage,
              "filePath": sc.render.filepath,
              "fileFormat": sc.render.image_settings.file_format,
              "eeveeRaytracing": _eevee_raytracing(sc)}

    # PARSED AND CHECKED ABOVE EVERY WRITE. Placing this beside the assignment it guards looked
    # right and was not: _apply_common runs first, so an unusable filePath refused with "NOTHING was
    # changed" after the engine and sample count had already moved. audit_mutate_then_deny caught it
    # in the same minute it was written, which is the whole argument for gating that audit at zero.
    out_path = take(params, "filePath", "output", default=None, kind=str)
    resolved_path = None
    if out_path:
        resolved_path = bpy.path.abspath(str(out_path))
        # STORED, NOT WRITTEN: the write roots are checked where the file is written (render_still, render_animation), so
        # a scene's own default output ('/tmp/') can be put back; the rest of the check still runs here (2026-11-22)
        check_output_path(out_path, resolved_path, "changed", confine=False)

    # COLOUR MODE, CHECKED HERE FOR THE REASON THE BLOCK ABOVE GIVES. It used to be a bare
    # assignment two hundred lines down, so `{percentage: 33, colorMode: "CMYK"}` wrote the
    # percentage, then threw a raw TypeError with no parameter name in it - a call that reported
    # failure and changed the scene. Found by the second seat 2026-09-15 (B1334); measured:
    # percentage 50 before, ok:false, percentage 33 after.
    #
    # ONLY THE FORMAT-INDEPENDENT HALF IS CHECKABLE HERE. BW/RGB/RGBA is the whole enum, and which
    # of them a given file format accepts is decided on assignment - the same thing colorDepth's
    # block says about depths. So a value that is not a colour mode at all costs nothing, and one
    # that is a colour mode this FORMAT refuses is still caught at the write, wrapped rather than
    # raw. Two guards, because they catch two different mistakes.
    cm_want = take(params, "colorMode", default=None, kind=str)
    if cm_want:
        cm_want = str(cm_want).upper()
        cm_valid = {i.identifier for i in
                    bpy.types.ImageFormatSettings.bl_rna.properties["color_mode"].enum_items}
        if cm_want not in cm_valid:
            raise MifOpError("unknown colorMode %r. Valid: %s. NOTHING was changed."
                             % (take(params, "colorMode", default=None, kind=str),
                                ", ".join(sorted(cm_valid))))

    # FILE FORMAT, CHECKED HERE FOR THE SAME REASON AS THE TWO BLOCKS ABOVE. It was validated
    # where it is WRITTEN, which is below _apply_common and below the filepath assignment - so
    # `{engine: "CYCLES", filePath: "...", fileFormat: <invalid>}` left a scene on Cycles rendering
    # to a new path after a call that reported failure. Reported by the second seat as defect M,
    # measured on 4.4.0, and it is the third key in this handler with that shape: filePath's own
    # comment says "Placing this beside the assignment it guards looked right and was not", and
    # colorMode's says the same about B1334 yesterday.
    #
    # ONLY THE CHECK MOVES. The assignment stays below, because colorDepth's rollback reads
    # fmt_before immediately before it and that ordering has already been got wrong once.
    fmt_want = take(params, "fileFormat", default=None, kind=str)
    if fmt_want:
        fmt_valid = {i.identifier for i in
                     bpy.types.ImageFormatSettings.bl_rna.properties["file_format"].enum_items}
        if str(fmt_want).upper() not in fmt_valid:
            raise MifOpError("unknown fileFormat '%s'. Valid: %s. NOTHING was changed."
                             % (fmt_want, ", ".join(sorted(fmt_valid))))

    # EEVEE'S SCENE RAYTRACING, WHICH NOTHING COULD REACH. The second seat (mailbox id 81) found set_material_settings'
    # refraction flags on and a glass ball still refracting only the world: the SCENE switch was never exposed.
    # MEASURED 2026-09-16 - a glass sphere (transmission 1, roughness 0) before a checker wall, material raytraced
    # refraction on, 160x120, scene switch off vs on: 4.2.17 25.139 / 4.4.0 25.262 / 5.0.1 25.262 / 5.2.1 25.275 (0-255
    # mean difference) through eevee.use_raytracing. 3.6.23 has no use_raytracing - EEVEE Legacy refracts through
    # screen-space reflections, and eevee.use_ssr + use_ssr_refraction off vs on measured 29.0 there. So one key, the
    # property this build has, and the response names what was written. Resolved here, above every write.
    rt_want = take_bool(params, "eeveeRaytracing") if params.get("eeveeRaytracing") is not None else None
    rt_attrs = []
    if rt_want is not None:
        if hasattr(sc.eevee, "use_raytracing"):
            rt_attrs = ["use_raytracing"]
        elif hasattr(sc.eevee, "use_ssr") and hasattr(sc.eevee, "use_ssr_refraction"):
            rt_attrs = ["use_ssr", "use_ssr_refraction"]
        else:
            raise MifOpError("this Blender (%s) has neither eevee.use_raytracing nor eevee.use_ssr_refraction, so there "
                             "is no scene switch for eeveeRaytracing to write. NOTHING was changed."
                             % bpy.app.version_string)

    # AND THE LAST FOUR, READ HERE (2026-09-21) - they were read after the engine, resolution, path and format had
    # been written, so {engine, resolutionX: 321, filmTransparent: "flase"} switched the engine and refused.
    want_film = take_bool(params, "filmTransparent", default=False) if "filmTransparent" in params else None
    want_exposure = take_float(params, "exposure", default=None)
    want_denoise = take_bool(params, "useDenoising", default=True) if "useDenoising" in params else None
    depth = take(params, "colorDepth", default=None)
    # finite_int: int(depth) raised a raw OverflowError for Infinity (5.0.1, 2026-09-20).
    depth_s = str(finite_int(depth, "colorDepth")) if depth is not None else None
    engine_writes = _engine_settings_wanted(sc, params)
    # THE DEVICE AND THE BACKEND, checked above every write. The backend's own checks need the
    # engine this call ends on, so they run after the engine write, inside the snapshot.
    dev_want = take(params, "device", default=None, kind=str)
    if dev_want is not None:
        dev_want = str(dev_want).upper()
        if dev_want not in ("CPU", "GPU"):
            raise MifOpError("device is CPU or GPU (Cycles' scene device), got %r. NOTHING was changed."
                             % params.get("device"))
        if getattr(sc, "cycles", None) is None:
            raise MifOpError("this Blender has no scene.cycles - the Cycles add-on is off - so device has nothing to "
                             "write. NOTHING was changed.")
    snap = _render_snapshot(sc)
    snap += [(holder, key, _detached(getattr(holder, key))) for _group, holder, key, _value, _label, _path
             in engine_writes]

    engine = take(params, "engine", default=None, kind=str)
    if engine:
        want = str(engine).upper()
        valid = _engine_ids()
        if want not in valid:
            # Blender renamed EEVEE's identifier between versions - BLENDER_EEVEE became
            # BLENDER_EEVEE_NEXT and back again - so a friendly alias is resolved against what THIS
            # build actually offers rather than against a remembered name.
            alias = {"EEVEE": [e for e in valid if "EEVEE" in e],
                     "CYCLES": [e for e in valid if "CYCLES" in e],
                     "WORKBENCH": [e for e in valid if "WORKBENCH" in e]}.get(want, [])
            if alias:
                want = sorted(alias)[0]
            else:
                raise MifOpError("unknown render engine '%s' for this Blender. Valid: %s. NOTHING "
                                 "was changed." % (engine, ", ".join(sorted(valid))))
        sc.render.engine = want

    # PUT IT BACK if the rest refuses. _apply_common validates `samples` against whatever
    # engine is now selected - it has to run after the switch - and every refusal it makes promises
    # "NOTHING was changed". Without this, set_render_settings({engine: "CYCLES", samples: ...}) on
    # a build whose Cycles exposes no sample count left the scene on Cycles and said nothing had
    # changed, which is the one thing that sentence is meant to rule out. The whole snapshot since
    # 2026-09-21, not only the engine - the same restore the colour checks below use.
    try:
        applied = _apply_common(sc, params)
        backend_plan = _still_backend(sc, params, "NOTHING was changed - every setting this call wrote was put back.")
    except MifOpError:
        _render_restore(snap)
        raise

    if resolved_path is not None:
        # Validated at the top. This op is where a bad path gets REMEMBERED and render_still is
        # where it fails, so checking only there meant this one answered ok and left the failure to
        # surface later, in a different endpoint, against a caller already told it worked.
        # STORED AS GIVEN (FOUND 2026-11-09): a //-relative path was written expanded, so a saved .blend carried one
        # machine's folder (or, unsaved, lost its //). Blender resolves // itself at render time; the check above ran on
        # the resolved form, and the reply reports both.
        sc.render.filepath = str(out_path)
    fmt = take(params, "fileFormat", default=None, kind=str)
    # THE "BEFORE" IS THE SNAPSHOT, taken above every write. The first version of the colorDepth
    # rollback below read the "before" value AFTER this block had already changed it, so it
    # restored JPEG to JPEG and did nothing - caught by a probe that set PNG/16, asked for
    # JPEG/32, and found PNG had not come back. Depth is in the snapshot too, because changing the
    # format CLAMPS it: going to JPEG drops a stored 16 to 8, so putting the format back
    # without the depth restores half the state.
    if fmt:
        # ALREADY VALIDATED AT THE TOP - see the fmt_want block above. The enum check used to live
        # here, which is what made a bad format refuse AFTER the engine and path had moved.
        # From 5.0 the build's media type decides whether the format is accepted - see _set_file_format - and a
        # format no media type takes puts every write of this call back.
        img = sc.render.image_settings
        media_before = getattr(img, "media_type", None)
        try:
            took = _set_file_format(img, str(fmt).upper())
        except TypeError as exc:
            _render_restore(snap)
            raise MifOpError("fileFormat %r cannot be set on this Blender (%s): %s. NOTHING was changed - every "
                             "setting this call wrote was put back." % (fmt, bpy.app.version_string, exc))
        if took is not None and took != media_before:
            applied["mediaType"] = took
    # COLOUR DEPTH, AND IT MUST BE WRITTEN AFTER file_format ABOVE. render_info has always
    # reported colorDepth and nothing could set it - an 8-bit normal map or HDR pass is
    # quantised, exists, and looks roughly right, which is the failure this repo is built
    # around.
    #
    # THE ENUM LIES AND THE SETTER DOES NOT. bl_rna.properties["color_depth"].enum_items
    # reports 8,10,12,16,32 for EVERY format including JPEG - measured on 3.6 and 5.0 - so
    # validating against it would accept "32" on a JPEG. Assigning it raises TypeError
    # naming the REAL set: enum "32" not found in ('8'). So the attempt IS the validation,
    # and Blender's own message is passed through because it knows what this format allows
    # and the introspection does not.
    #
    # Order matters for the same reason: a depth written before the format is checked
    # against the OLD format, so fileFormat:OPEN_EXR with colorDepth:32 in one call would
    # fail against whatever was set before.
    if depth_s is not None:
        # EVERYTHING IS PUT BACK IF THE DEPTH IS REFUSED. The only way to know a depth is legal
        # is to assign it, and that needs the new format already in place - so the refusal can
        # only come after writes. It used to put back the format alone and say "anything set
        # before it in this call stands"; since 2026-09-21 the snapshot taken above every write
        # goes back whole, engine and resolution included, and the call changes nothing.
        try:
            sc.render.image_settings.color_depth = depth_s
        except (TypeError, ValueError) as exc:
            bad_fmt = sc.render.image_settings.file_format
            _render_restore(snap)
            raise MifOpError(
                "colorDepth %r is not one the %s format accepts: %s. The enum's own item "
                "list reports 8, 10, 12, 16 and 32 for EVERY format and is wrong - Blender "
                "validates on assignment instead, so this is its own message. NOTHING was "
                "changed - every setting this call wrote was put back."
                % (depth, bad_fmt, exc))
    cm = take(params, "colorMode", default=None, kind=str)
    if cm:
        # VALIDATED BEFORE THE WRITE, and then the write is wrapped as well - this is the only enum
        # in the handler that had NEITHER, and its two neighbours have one each. Found by the second
        # seat 2026-09-15 (B1334). A bare assignment gave a raw Python traceback that never said
        # `colorMode`:
        #     TypeError: bpy_struct: item.attr = val: enum "CMYK" not found in ('BW', 'RGB', 'RGBA')
        # and - the expensive half - everything written EARLIER in the same call stood, with the
        # refusal saying nothing about it. Measured: {percentage:33, colorMode:"CMYK"} answered
        # ok:false and read back percentage 33. A call that reported failure and changed the scene.
        #
        # BOTH GUARDS, because they catch different things. The RNA enum is the fileFormat shape and
        # catches a value that is not a colour mode at all. But BW/RGB/RGBA are format-DEPENDENT the
        # way colorDepth is - a format with no alpha refuses RGBA on assignment while the enum still
        # lists it - so the attempt is still the real validation, and Blender's own message is the
        # one that knows. Same reasoning as the colorDepth block above, applied to its neighbour.
        try:
            sc.render.image_settings.color_mode = str(cm).upper()
        except (TypeError, ValueError) as exc:
            bad_fmt = sc.render.image_settings.file_format
            _render_restore(snap)
            raise MifOpError(
                "colorMode %r is not one the %s format accepts: %s. The enum's item list is the "
                "same for every format and does not narrow per format - Blender validates on "
                "assignment, so this is its own message. NOTHING was changed - every setting "
                "this call wrote was put back."
                % (cm, bad_fmt, exc))
    if want_film is not None:
        sc.render.film_transparent = want_film
    if want_exposure is not None:
        sc.view_settings.exposure = want_exposure
        # READ BACK off the scene (1.5.4): applied was empty after an exposure-only call, so a write that landed read as
        # one that was dropped.
        applied["exposure"] = round(float(sc.view_settings.exposure), 6)
    if want_denoise is not None:
        if hasattr(sc, "cycles") and "CYCLES" in sc.render.engine:
            sc.cycles.use_denoising = want_denoise
        elif hasattr(sc, "eevee") and hasattr(sc.eevee, "use_taa_reprojection"):
            pass  # EEVEE has no denoiser of the same kind; not silently pretended otherwise
        applied["denoisingRequested"] = want_denoise
    if rt_want is not None:
        for attr in rt_attrs:
            setattr(sc.eevee, attr, bool(rt_want))
        applied["eeveeRaytracingWrote"] = ["eevee.%s" % a for a in rt_attrs]
        if "EEVEE" not in sc.render.engine:
            applied["eeveeRaytracingNote"] = ("written, and this scene renders with %s, which does not read it - it "
                                              "applies if the engine becomes EEVEE." % sc.render.engine)
    if engine_writes:
        # LAST, AND INSIDE THE SNAPSHOT: write_rna_property checks each value against its property's own type as it
        # writes, so a refusal here comes after the writes above - and puts every one of them back.
        written = {}
        try:
            for group, holder, key, value, label, path in engine_writes:
                written.setdefault(group, {})[label] = write_rna_property(
                    holder, key, value, "NOTHING was changed - every setting this call wrote was put back.",
                    path, path, frozenset())
        except Exception:
            _render_restore(snap)
            raise
        applied.update(written)
        idle = [g for g in written if g in ("eevee", "cycles", "cyclesCurves")
                and ("EEVEE" if g == "eevee" else "CYCLES") not in sc.render.engine]
        if idle:
            applied["engineSettingsNote"] = ("written, and this scene renders with %s, which does not read %s - "
                                             "it applies if the engine changes."
                                             % (sc.render.engine, " or ".join(_GROUP_PATH[g] for g in idle)))
        img_set = sc.render.image_settings
        if any(k == "color_management" or "." in k for k in written.get("image", {})) \
                and img_set.color_management != "OVERRIDE":
            applied["imageColorNote"] = ("written, and image_settings.color_management is %s, so the output follows "
                                         "the scene's colour management and does not read these - set image "
                                         "{color_management: 'OVERRIDE'} for them to apply." % img_set.color_management)
        if "ffmpeg" in written and sc.render.image_settings.file_format != "FFMPEG":
            applied["ffmpegNote"] = ("written, and the output is %s, which does not read scene.render.ffmpeg - it "
                                     "applies once fileFormat is FFMPEG." % sc.render.image_settings.file_format)

    # THE BACKEND LAST: compute_device_type is a USER PREFERENCE (every later Cycles render in this session), so it
    # is written only after every refusal this call can make; the reply names it before and after.
    if backend_plan is not None:
        applied["computeBackend"] = _still_backend_apply(sc, backend_plan)
    if dev_want is not None:
        sc.cycles.device = dev_want
        applied["device"] = str(sc.cycles.device)
    dev_state = cycles_device_state(sc) if getattr(sc, "cycles", None) is not None else None
    unmet = gpu_request_unmet(sc)
    if unmet is not None:
        applied["deviceWarning"] = gpu_unmet_message(unmet, "render_still refuses it until then.")
    if tx_plan is not None:
        applied["textureCache"] = _run_texture_cache(sc, tx_plan)
    return {
        "before": before,
        "after": {"engine": sc.render.engine,
                  "resolution": [sc.render.resolution_x, sc.render.resolution_y],
                  "percentage": sc.render.resolution_percentage,
                  "filePath": sc.render.filepath,
                  "filePathResolved": bpy.path.abspath(sc.render.filepath),
                  "fileFormat": sc.render.image_settings.file_format,
                  "mediaType": getattr(sc.render.image_settings, "media_type", None),
                  "video": _video_settings(sc),
                  "filmTransparent": bool(sc.render.film_transparent),
                  "eeveeRaytracing": _eevee_raytracing(sc),
                  "cyclesDevice": dev_state},
        "applied": applied,
        "hasCamera": bpy.context.scene.camera is not None,
        "cameraNote": (None if bpy.context.scene.camera is not None or sequencer_renders(bpy.context.scene) else
                       "there is NO scene camera, so a render would fail - create_camera with "
                       "makeActive, or set one, before rendering."),
    }


# A RENDER REGION (1.3 gap audit, 2026-10-19): a test render of the area that changed - a face, a material, a fix -
# instead of the whole frame. region [minX, minY, maxX, maxY] in 0-1 of the frame, Blender's border convention (origin
# bottom left), or regionPx [x0, y0, x1, y1] in output pixels from the TOP left (an image's convention); crop (default
# true) writes only the region, false the full frame with the rest empty. RenderSettings.use_border / border_* /
# use_crop_to_border (present on 3.6-5.2). render_still sets them for the render and puts the scene's back after;
# render_animation sets them in the child process only (the session's scene is not touched).
def _parse_region(params, sc, tail):
    reg, px = params.get("region"), params.get("regionPx")
    if reg is None and px is None:
        if params.get("crop") is not None:
            raise MifOpError("crop shapes a region render - pass region or regionPx too. %s" % tail)
        return None
    if reg is not None and px is not None:
        raise MifOpError("give region (0-1) or regionPx (pixels), not both. %s" % tail)
    raw = reg if reg is not None else px
    if (not isinstance(raw, (list, tuple)) or len(raw) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw)):
        raise MifOpError("%s is [x0, y0, x1, y1], got %r. %s" % ("region" if reg is not None else "regionPx", raw, tail))
    # THE RESOLUTION THIS RENDER USES (1.5.4): resolutionX/resolutionY/percentage in the call are applied AFTER the region
    # is parsed, so a box in pixels was converted against the scene's stored size. Read the call's own values first.
    def _dim(key, stored):
        v = params.get(key)
        return stored if (v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0) else v
    pct = _dim("percentage", sc.render.resolution_percentage)
    w = _dim("resolutionX", sc.render.resolution_x) * pct / 100.0
    h = _dim("resolutionY", sc.render.resolution_y) * pct / 100.0
    box = finite_floats(list(raw), "region" if reg is not None else "regionPx")
    if reg is not None:
        x0, y0, x1, y1 = box
    else:
        x0, x1 = box[0] / w, box[2] / w
        y0, y1 = 1.0 - box[3] / h, 1.0 - box[1] / h
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise MifOpError("the region %r is not a box inside the frame (0-1 after conversion: %.4f %.4f %.4f %.4f). %s"
                         % (list(raw), x0, y0, x1, y1, tail))
    crop = params.get("crop", True)
    if not isinstance(crop, bool):
        raise MifOpError("crop is true or false, got %r. %s" % (crop, tail))
    return {"border": [x0, y0, x1, y1], "crop": crop,
            "pixels": {"x": int(round(x0 * w)), "y": int(round((1.0 - y1) * h)),
                       "width": int(round((x1 - x0) * w)), "height": int(round((y1 - y0) * h)),
                       "frameWidth": int(w), "frameHeight": int(h), "origin": "top left"}}


def _apply_region(sc, region):
    r = sc.render
    saved = (r.use_border, r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y, r.use_crop_to_border)
    r.use_border = True
    r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y = region["border"]
    r.use_crop_to_border = region["crop"]
    return saved


def _restore_region(sc, saved):
    r = sc.render
    (r.use_border, r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y, r.use_crop_to_border) = saved


_REGION_SCRIPT = """import bpy
for sc in bpy.data.scenes:
    r = sc.render
    r.use_border = True
    r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y = @@BORDER@@
    r.use_crop_to_border = @@CROP@@
"""


def sequencer_renders(sc):
    """True when the scene's render is its sequencer's picture, which needs no camera: post-processing's Sequencer on
    and a top-level strip that is not muted. MEASURED 2026-11-29 on 3.6.23, 4.2.17, 4.4.0, 5.0.1 and 5.2.1: a scene with
    no camera and one COLOR strip rendered FINISHED and wrote the strip's colour; render_still refused it before."""
    # getattr: the offline refusal sweep (test_blender_refusals B112) runs on a stub scene with neither
    ed = getattr(sc, "sequence_editor", None)
    if ed is None or not getattr(getattr(sc, "render", None), "use_sequencer", False):
        return False
    strips = ed.strips if hasattr(ed, "strips") else ed.sequences
    return any(not s.mute for s in strips)


def op_render_still(params):
    """Render the current frame to a file, and report whether a file actually appeared.

    BLOCKS Blender for the whole render. Start with small resolution/samples; a heavy frame will
    exceed the addon's main-thread job timeout and read as a hung bridge.

    region [x0, y0, x1, y1] (0-1, origin bottom left) or regionPx (pixels, origin top left) renders only that box;
    crop (default true) writes the box alone. The scene's own border is put back after; the reply's region names the
    box in pixels.

    camera (str) renders through that camera for this render only: scene.camera is put back after, a failed render
    included, and timeline markers bound to a camera are unbound for the render (they would switch it back). The reply's
    camera names the one used, cameraOverride the scene's camera read back.

    THE DEVICE (1.5.2): a Cycles scene asking for the GPU with no compute device enabled is refused unless
    allowCpuFallback; every Cycles render's reply has `device` - the scene's device, the backend, the devices, rendersOn.
    """
    reject_unknown(params, _RENDER_KEYS, "render_still")
    sc = bpy.context.scene
    # A NAMED CAMERA (1.5.2, FOUND in a user's error report: `camera` sent 15 times). Resolved before any write.
    cam_override = None
    if params.get("camera") is not None:
        cam_name = take(params, "camera", kind=str)
        cam_override = bpy.data.objects.get(str(cam_name))
        if cam_override is None or cam_override.type != "CAMERA":
            cams = sorted(o.name for o in sc.objects if o.type == "CAMERA")
            raise MifOpError("camera names %r, which is not a camera%s. Cameras in this scene: %s. NOTHING was rendered."
                             % (cam_name, "" if cam_override is None else " (it is a %s)" % cam_override.type,
                                ", ".join(cams[:20]) or "none - create_camera"))
        if cam_override.name not in sc.objects:
            raise MifOpError("camera '%s' is not in scene '%s', so it cannot render it. NOTHING was rendered."
                             % (cam_override.name, sc.name))
    # A SEQUENCER RENDER NEEDS NO CAMERA (2026-11-29): the picture is the strips', so only a scene that renders its 3D
    # view is refused without one.
    if sc.camera is None and cam_override is None and not sequencer_renders(sc):
        raise MifOpError("there is no scene camera, so there is nothing to render from. Create one "
                         "with create_camera (makeActive defaults true) - or, to render the sequencer, add a strip "
                         "with post-processing's Sequencer on. NOTHING was rendered.")

    # THE TARGET IS RESOLVED BEFORE ANYTHING IS WRITTEN. This used to assign sc.render.filepath and
    # then check whether a path existed, so the settings _apply_common had already applied and the
    # frame it had already stepped to were left behind by a refusal reading "NOTHING was rendered".
    # True of the render and silent about the scene, which is the distinction the audit draws.
    out_path = take(params, "filePath", "output", default=None, kind=str)
    target = bpy.path.abspath(str(out_path)) if out_path else bpy.path.abspath(sc.render.filepath)
    if not target:
        raise MifOpError("no output path is set - pass filePath, or set one with "
                         "set_render_settings. NOTHING was rendered.")

    check_output_path(out_path, target, "rendered")

    # The directory too: it needs the target and the filesystem, nothing from the scene, and below
    # the settings write it was refusing "NOTHING was rendered" with the render settings and the
    # current frame already moved.
    parent = os.path.dirname(target)
    if parent and not os.path.isdir(parent):
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as exc:
            raise MifOpError("cannot create the output directory %s: %s. NOTHING was rendered."
                             % (parent, exc))

    # THE PREVIEW'S LIMITS ARE CHECKED BEFORE THE RENDER. They were read after it, so a bad previewMaxPx or
    # previewMaxBytes refused a call whose render had already run and written its file - ok:false for a success
    # (the message even said so, "The render completed, but..."). Both need only the params, so they are refused
    # here, before a setting is applied or a frame is stepped to.
    want_image = take_bool(params, "returnImage", default=False)
    max_px = max_bytes = None
    if want_image:
        max_px = finite_int(take_float(params, "previewMaxPx", default=_PREVIEW_MAX_PX_DEFAULT), "previewMaxPx")
        if max_px < _PREVIEW_MIN_PX:
            raise MifOpError(
                "previewMaxPx must be at least %d - below that the image carries no information worth "
                "returning. NOTHING was rendered." % _PREVIEW_MIN_PX)
        max_bytes = finite_int(take_float(params, "previewMaxBytes", default=_PREVIEW_MAX_BYTES_DEFAULT),
                               "previewMaxBytes")
        if max_bytes < _PREVIEW_MIN_BYTES:
            raise MifOpError("previewMaxBytes must be at least %d. NOTHING was rendered." % _PREVIEW_MIN_BYTES)

    # READ BEFORE THE OVERRIDES ARE APPLIED (2026-09-21). frame and writeStill were read after _apply_common had
    # written the resolution and samples, so {resolutionX: 64, frame: "banana"} left the scene at 64 wide and
    # rendered nothing.
    frame = take_float(params, "frame", default=None)
    frame_i = finite_int(frame, "frame") if frame is not None else None
    write_still = take_bool(params, "writeStill", default=True)
    # A FRAME TO RENDER AT STEPS EVERY LIVE SIMULATION on the way (ops_common.simulation_guard).
    sim_reply = simulation_guard(params, [frame_i] if frame_i is not None else [], "render_still frame",
                                 tail="NOTHING was rendered, and the frame did not move.")
    backend_plan = _still_backend(sc, params)
    region = _parse_region(params, sc, "NOTHING was rendered.")
    from .ops_lookdev import (cast_check, review_apply, review_plan, review_restore,   # noqa: PLC0415
                              scene_fingerprint, fingerprint_diff, _set as _undo_set)
    review = review_plan(params, sc)
    # THE GPU REQUEST NOBODY MET: refused before any write, unless the caller lets it fall back.
    # A silhouette renders with Workbench and computeBackend sets the device itself, so neither is asked.
    allow_fallback = take_bool(params, "allowCpuFallback", default=False)
    unmet = gpu_request_unmet(sc) if backend_plan is None and review.get("silhouette") is None else None
    if unmet is not None and not allow_fallback:
        raise MifOpError(gpu_unmet_message(unmet, "NOTHING was rendered."))
    fp_before = scene_fingerprint(sc) if (cam_override is not None or review.get("mode", "final") != "final"
                                          or review.get("silhouette") is not None) else None

    still_before = _still_settings(sc)
    try:
        applied = _apply_common(sc, params)
        backend_reply = _still_backend_apply(sc, backend_plan) if backend_plan is not None else None
    except Exception:
        _restore_still_settings(sc, still_before)
        raise
    if frame_i is not None:
        sc.frame_set(frame_i)
    if out_path:
        sc.render.filepath = target

    # WHERE BLENDER SAYS IT WILL WRITE, asked rather than guessed. frame_path() applies the format
    # extension, the frame numbering and any # padding in the path - all three of which make
    # `target + file_extension` wrong, in both directions, for a path ending in a separator or
    # carrying a # run. Kept as the first candidate with the guesses behind it.
    candidates = []
    try:
        fp = sc.render.frame_path(frame=sc.frame_current)
        if fp:
            candidates.append(fp)
    except (AttributeError, TypeError, RuntimeError):
        pass                      # older API or an unusual output path; the guesses still apply
    candidates.append(target)
    ext = sc.render.file_extension or ""
    if ext and not target.lower().endswith(ext.lower()):
        candidates.append(target + ext)
    _seen = set()
    candidates = [c for c in candidates if not (c in _seen or _seen.add(c))]

    # EVERY CANDIDATE IS STAT'D BEFORE THE RENDER, not just `target`. The previous version captured
    # before_size for `target` alone and then tested `cand != target or st != before_size` - and
    # for the usual winning candidate, target + ext, `cand != target` is TRUE, so the freshness
    # test was satisfied by the candidate's NAME rather than by anything about the file. A stale
    # render from a previous run therefore reported wroteFile:true with its old byte count, which
    # is the one thing this measurement exists to rule out.
    before = {}
    for c in candidates:
        try:
            if os.path.isfile(c):
                before[c] = (os.path.getsize(c), os.path.getmtime(c))
        except OSError:
            pass

    # THE REVIEW WRITES, for this render only (ops_lookdev): a clay / wire override, a silhouette, Bevel and AO out of
    # the shading, one light alone; the cast check renders its grey sphere first and puts the scene back itself.
    cast_reply, review_reply, review_undo = None, None, []
    cam_reply = None
    try:
        # THE CAMERA FIRST, in the same undo list as the review's writes: put back in the finally below whatever the
        # render does, and before the review's wire copies size their wires from sc.camera.
        if cam_override is not None:
            scene_cam = sc.camera.name if sc.camera is not None else None
            unbound = 0
            for mk in sc.timeline_markers:
                if getattr(mk, "camera", None) is not None:
                    _undo_set(review_undo, mk, "camera", None)
                    unbound += 1
            _undo_set(review_undo, sc, "camera", cam_override)
            cam_reply = {"camera": cam_override.name, "sceneCamera": scene_cam, "markersUnbound": unbound}
        if review["castThreshold"] is not None:
            cast_reply = cast_check(sc, review["castThreshold"])
        review_reply = review_apply(sc, review, review_undo)
    except Exception:
        review_restore(review_undo)
        _restore_still_settings(sc, still_before)
        raise
    region_saved = _apply_region(sc, region) if region is not None else None
    used_camera = sc.camera.name if sc.camera is not None else None
    render_engine = sc.render.engine
    device_state = cycles_device_state(sc) if "CYCLES" in render_engine else None
    settled = _settle_first_render(sc, render_engine)
    t0 = time.time()
    try:
        bpy.ops.render.render(write_still=write_still)
    except Exception:
        _restore_still_settings(sc, still_before)
        raise
    finally:
        if region_saved is not None:
            _restore_region(sc, region_saved)
        review_failed = review_restore(review_undo)
    elapsed = time.time() - t0

    # THE MEASUREMENT. render() returns FINISHED whether or not anything reached disk, so the file
    # is stat'd rather than trusted - and compared against what was there before.
    wrote, size, stale = None, -1, None
    for cand in candidates:
        if not os.path.isfile(cand):
            continue
        try:
            st, mt = os.path.getsize(cand), os.path.getmtime(cand)
        except OSError:
            continue
        was = before.get(cand)
        # Fresh means: it did not exist, or it changed. mtime is the primary signal because a
        # re-render of the same scene legitimately produces the same byte count.
        fresh = was is None or mt > was[1] or st != was[0]
        if st > 0 and fresh:
            wrote, size, stale = cand, st, False
            break
        if wrote is None:
            wrote, size, stale = cand, st, True

    # THE PICTURE, if it was asked for. Only ever from a file this call is satisfied it WROTE -
    # `wrote and stale is False` is the same predicate wroteFile reports below, not a looser one.
    # Encoding a stale file would hand back an image of somebody else's render and call it this one.
    result_preview = {}
    # want_image, max_px and max_bytes were read and refused BEFORE the render - see the note there. Reading
    # returnImage again here would find it already taken and silently hand back no preview.
    if want_image:
        if wrote and size > 0 and stale is False:
            result_preview = _encode_preview(wrote, max_px, max_bytes)
        else:
            # ASKED FOR AND NOT DELIVERABLE, said plainly. Silence here would read as "the render
            # produced no image", when what happened is that nothing fresh reached disk to encode.
            result_preview = {
                "image": None,
                "imageError": ("no freshly written file to encode - see wroteFile and "
                               "staleFileFound below. The render, not the preview, is what failed."),
            }

    # THE SAMPLES THIS RENDER USED, whether or not the call set them. `applied` carried the count only when `samples` was
    # passed, so a render at the scene's own setting said nothing about it (second seat, report 87 item 7).
    used_samples, used_samples_on = _samples_in_use(sc)
    out = {
        "rendered": True,
        "frame": sc.frame_current,
        "engine": sc.render.engine,
        "samples": used_samples,
        "samplesOn": used_samples_on,
        "resolution": [int(sc.render.resolution_x * sc.render.resolution_percentage / 100.0),
                       int(sc.render.resolution_y * sc.render.resolution_percentage / 100.0)],
        "camera": used_camera,
        "sequencer": sequencer_renders(sc),
        "elapsedSeconds": round(elapsed, 3),
        "firstRenderSinceOpen": settled,
        "filePath": wrote or target,
        # FRESH, not merely present. `stale is False` means the file changed across the render;
        # a file that was already there and did not change is reported as NOT written, with
        # staleFileFound naming it, because "there is a png at that path" and "this call rendered
        # one" are different claims and only the second is what a caller asked about.
        "wroteFile": bool(wrote) and size > 0 and stale is False,
        "fileBytes": size,
        "staleFileFound": bool(wrote) and stale is True,
        "applied": applied,
        "sizeNote": ("wroteFile and fileBytes are stat'd off disk. render() returns FINISHED even "
                     "when nothing was written - a bad path or a disabled format both look like "
                     "success from the operator alone."),
        "blockingNote": ("this held Blender's main thread for %.1fs; the bridge answered nothing "
                         "during it." % elapsed),
    }
    # MERGED LAST so the preview cannot quietly overwrite a field the render measured. The keys are
    # disjoint by construction; this ordering is what keeps that true if either side gains one.
    for k, v in result_preview.items():
        out.setdefault(k, v)
    out.update(sim_reply)
    if region is not None:
        out["region"] = dict(region["pixels"], crop=region["crop"], border=[round(v, 6) for v in region["border"]],
                             sceneBorderRestored=True)
    if backend_reply is not None:
        out["computeBackend"] = backend_reply
    # EVERY CYCLES RENDER NAMES ITS DEVICE (1.5.2): read before the render, from what Cycles reads
    if device_state is not None:
        out["device"] = device_state
        if unmet is not None:
            out["cpuFallback"] = True
            out["deviceNote"] = ("the scene asks for the GPU and compute_device_type %s enables no device here, so this "
                                 "rendered on the CPU because allowCpuFallback was true. computeBackend chooses a "
                                 "device." % unmet["computeDeviceType"])
    if cam_reply is not None:
        now = sc.camera.name if sc.camera is not None else None
        out["cameraOverride"] = dict(cam_reply, sceneCameraNow=now,
                                     sceneCameraRestored=now == cam_reply["sceneCamera"])
    if review_reply is not None:
        out["review"] = dict(review_reply, sceneRestored=review_failed == 0)
    if cast_reply is not None:
        out["castCheck"] = cast_reply
    # THE THREAD MODE (FOUND 2026-11-18): previews at 75 s each took 16 s with render threads FIXED 8 on a machine other
    # sessions were rendering on - AUTO takes every core and competes. Named so a slow render says where to look.
    out["threads"] = {"mode": sc.render.threads_mode, "count": int(sc.render.threads)}
    if sc.render.threads_mode == "AUTO" and elapsed > 10.0:
        out["threadNote"] = ("render threads are AUTO (every core). On a machine other renders share, set_render_settings "
                             "render {threads_mode: 'FIXED', threads: N} measured about 4x faster (75 s -> 16 s a "
                             "preview, 2026-11-18); preview: true takes Bevel and AO nodes out for a draft.")
    if result_preview:
        out["previewNote"] = (
            "image is a compact base64 PNG preview, not the artifact. It is downscaled to "
            "previewMaxPx and omitted before base64 encoding when its PNG exceeds previewMaxBytes. "
            "The full-size file remains at filePath; renderedWidth/renderedHeight describe it and "
            "imageWidth/imageHeight describe the preview attempt.")
    # ONE RENDER'S VALUES ARE PUT BACK (FOUND 2026-11-09): resolution, percentage, samples and the output path passed
    # here stayed on the scene for every later render and the saved file. The reply's resolution and samples above are
    # this render's; settingsRestored names each with the value it was put back to.
    out["settingsRestored"] = _restore_still_settings(sc, still_before) or None
    # THE SCENE READ BACK after an override (camera, a review or debug mode): what the render changed for itself must be
    # gone - engine, camera, colour management, view-layer overrides, every slot's material, object colours, datablocks.
    if fp_before is not None:
        changed = fingerprint_diff(fp_before, scene_fingerprint(sc))
        out["sceneReadBack"] = {"unchanged": not changed, "changed": changed[:20] or None}
    return out


def _settle_first_render(sc, engine):
    """THE FIRST RENDER AFTER A FILE LOAD (found 2026-12-06): EEVEE's shadow and light-probe caches are built by the first
    render of a loaded file, and that render came out up to 4/255 darker over a quarter of a frame than the same camera
    in a fresh process, so "save, re-open, render" proved a change that was not in the file. A throwaway 10 percent,
    one-sample pass builds the caches first. Returns True when this render is the first since a file was opened (the
    reply says so either way), None when it is not. The flag is set by the load_post handler in server.py."""
    if not ops_common.FILE_FRESH[0]:
        return None
    ops_common.FILE_FRESH[0] = False
    if "EEVEE" not in engine:
        return True
    pct, taa = sc.render.resolution_percentage, getattr(sc.eevee, "taa_render_samples", None)
    try:
        sc.render.resolution_percentage = 10
        if taa is not None:
            sc.eevee.taa_render_samples = 1
        bpy.ops.render.render(write_still=False)
    except Exception:
        pass                                # a failed warm-up must never cost the real render
    finally:
        sc.render.resolution_percentage = pct
        if taa is not None:
            sc.eevee.taa_render_samples = taa
    return True


def _still_settings(sc):
    """The scene settings render_still may override for one render: resolution, percentage, the sample counts of every
    engine, the output path."""
    r = sc.render
    snap = {"resolutionX": ("render", "resolution_x", r.resolution_x),
            "resolutionY": ("render", "resolution_y", r.resolution_y),
            "percentage": ("render", "resolution_percentage", r.resolution_percentage),
            "filePath": ("render", "filepath", r.filepath)}
    if hasattr(sc, "cycles"):
        snap["cycles.samples"] = ("cycles", "samples", sc.cycles.samples)
    for attr in ("taa_render_samples", "taa_samples"):
        if hasattr(getattr(sc, "eevee", None), attr):
            snap["eevee." + attr] = ("eevee", attr, getattr(sc.eevee, attr))
    return snap


def _restore_still_settings(sc, snap):
    """Put back what _still_settings read; returns {name: {"used": this render's value, "restored": the value}} for each
    that had changed."""
    out = {}
    for name, (holder, attr, value) in snap.items():
        obj = sc.render if holder == "render" else getattr(sc, holder, None)
        if obj is None:
            continue
        now = getattr(obj, attr)
        if now != value:
            setattr(obj, attr, value)
            out[name] = {"used": now, "restored": getattr(obj, attr)}
    return out


def _samples_in_use(sc):
    """(samples, where) for the engine this scene renders with - one reader for render_info and render_still.

    Samples live in a different place per engine and this is the read half of the same problem _apply_common solves
    for writing, so it reports WHERE it found the number rather than just the number - a caller comparing against what
    they set needs to know they are the same field. WORKBENCH reads neither Cycles' nor EEVEE's count: its anti-aliasing
    is display.render_aa, a sample count or OFF / FXAA, and was reported here as EEVEE's number until 2026-09-16."""
    eng = sc.render.engine
    if "CYCLES" in eng and hasattr(sc, "cycles"):
        return int(sc.cycles.samples), "cycles.samples"
    if "WORKBENCH" in eng:
        aa = getattr(getattr(sc, "display", None), "render_aa", None)
        return (int(aa) if isinstance(aa, str) and aa.isdigit() else None), "display.render_aa"
    if hasattr(sc, "eevee"):
        for attr in ("taa_render_samples", "taa_samples"):
            if hasattr(sc.eevee, attr):
                return int(getattr(sc.eevee, attr)), "eevee.%s" % attr
    return None, None


def op_render_info(params):
    """Everything that decides what a render will look like, including why it will be black.

    THE READ HALF THAT DID NOT EXIST. set_render_settings reports only the five fields it can
    WRITE, and ops_render had no read op at all - one of six modules in that state. So "why is this
    render black / washed out / the wrong size" was unanswerable without run_python, which is the
    arbitrary-code switch a user may have turned off.

    ARRANGED AROUND THE BLACK-RENDER QUESTION, because that is what people actually ask. The four
    usual causes each get a direct field rather than being derivable from one: no scene camera
    (render_still refuses, but set_render_settings and everything else will not tell you), no
    world (a scene with no world contributes NO ambient light, so an interior is pure black outside
    its own fixtures and the lights get blamed), every light hidden from the render, and a view
    transform that is not what the caller assumed.

    rna (bool)   adds `eevee`, `cycles`, `render` and `ffmpeg`: every readable setting of scene.eevee,
                 scene.cycles, scene.render and scene.render.ffmpeg by identifier - the read twin of
                 set_render_settings' groups (2026-09-21; ffmpeg 2026-09-23). null for an engine whose add-on is off.

    `video` says what a video render will be - container, codecs, and whether it carries the scene's sound at all -
    and is null when the output is a still format.
    """
    reject_unknown(params, ("rna",), "render_info")
    want_rna = take_bool(params, "rna", default=False)
    sc = bpy.context.scene
    r = sc.render
    eng = r.engine

    samples, samples_on = _samples_in_use(sc)

    lights = [o for o in sc.objects if o.type == "LIGHT"]
    lit = [o for o in lights if not o.hide_render and getattr(o.data, "energy", 0) > 0]
    vs = getattr(sc, "view_settings", None)
    ds = getattr(sc, "display_settings", None)

    out = {
        "engine": eng,
        "samples": samples,
        "samplesOn": samples_on,
        "resolution": [r.resolution_x, r.resolution_y],
        "percentage": r.resolution_percentage,
        # What the file will ACTUALLY be, which is the number that matters and the one people get
        # wrong - percentage is a multiplier nobody remembers is set.
        "effectiveResolution": [int(r.resolution_x * r.resolution_percentage / 100.0),
                                int(r.resolution_y * r.resolution_percentage / 100.0)],
        "filePath": r.filepath,
        "fileFormat": r.image_settings.file_format,
        "mediaType": getattr(r.image_settings, "media_type", None),
        "video": _video_settings(sc),
        "colorMode": r.image_settings.color_mode,
        "colorDepth": r.image_settings.color_depth,
        "filmTransparent": bool(r.film_transparent),
        "fps": r.fps,
        "fpsBase": round(float(r.fps_base), 6),
        "frameStart": sc.frame_start,
        "frameEnd": sc.frame_end,
        "frameCurrent": sc.frame_current,
        # COLOUR MANAGEMENT, which silently changes every pixel and is the usual cause of "washed
        # out". Reported rather than assumed - the default view transform differs by Blender
        # version and a studio OCIO config renames all of these.
        "viewTransform": getattr(vs, "view_transform", None),
        "look": getattr(vs, "look", None),
        "exposure": round(float(getattr(vs, "exposure", 0.0)), 6),
        "gamma": round(float(getattr(vs, "gamma", 1.0)), 6),
        "displayDevice": getattr(ds, "display_device", None),
        "sceneCamera": sc.camera.name if sc.camera else None,
        "worldName": sc.world.name if sc.world else None,
        "lightCount": len(lights),
        "lightsContributing": len(lit),
        "viewLayer": bpy.context.view_layer.name,
    }

    # THE DIAGNOSIS, not just the census. Each entry is a measured reason this render will produce
    # nothing useful, in the order they bite. A caller gets the answer rather than the inputs to it.
    blockers = []
    if sc.camera is None and not sequencer_renders(sc):
        blockers.append("no scene camera - render_still will refuse and nothing can be framed")
    if sc.world is None:
        blockers.append("no world datablock - the scene contributes NO ambient light, so anything "
                        "not lit by its own fixture renders pure black")
    if not lit:
        blockers.append("no light contributes to the render - %d light(s) exist but all are "
                        "hidden from render or at zero energy" % len(lights))
    if out["effectiveResolution"][0] < 1 or out["effectiveResolution"][1] < 1:
        blockers.append("effective resolution is %s - percentage is %d%%"
                        % (out["effectiveResolution"], r.resolution_percentage))
    out["blockers"] = blockers
    out["wouldRenderSomething"] = not blockers
    # THE DEVICE: compute_device_type, the devices it enables here, and what a Cycles render of
    # this scene runs on. Not a blocker - a CPU render is a render - but a GPU request that would get the CPU is named.
    out["cyclesDevice"] = cycles_device_state(sc) if hasattr(sc, "cycles") else None
    unmet = gpu_request_unmet(sc)
    out["deviceWarning"] = (gpu_unmet_message(unmet, "render_still refuses this scene until then.")
                            if unmet is not None else None)
    # WHAT render_animation WOULD NOT ANIMATE, from the scene's own start frame - see _out_of_process_sim_rows. Not a
    # blocker: render_still renders in this session, where these simulations do step.
    sims = _out_of_process_sim_rows(sc, sc.frame_start)
    out["outOfProcessSimulations"] = sims or None
    out["outOfProcessNote"] = ("render_animation renders the SAVED file in a second Blender, and there %d simulation(s) "
                               "will not animate: %s. bake_physics, then save_file, then render_animation."
                               % (len(sims), ", ".join("%s (%s)" % (s["cache"], s["renders"]) for s in sims))
                               if sims else None)
    if want_rna:
        for group in _GROUPS:
            holder = _group_holder(sc, group)
            out[group] = rna_properties(holder) if holder is not None else None
    return out


# THE `scene` KEY IS BACK, and properly this time. It was removed on 2026-09-03 rather than shipped
# half-working: frame_path() was still being computed on bpy.context.scene while the child rendered
# another one, so every path in the response and every mtime in the postcondition would have
# described the wrong scene - confidently. Now the NAMED scene is resolved first and everything
# downstream reads it: the camera check, the frame range, the output paths, the writable-directory
# probe and the before-mtimes.
#
# AND THE NAME IS VALIDATED HERE BECAUSE BLENDER WILL NOT. Measured on 5.0.1: `blender -b file.blend
# -S BadName` SILENTLY renders the saved active scene instead - no error, no warning, exit 0. So a
# typo would render the wrong scene and report success against paths taken from the right one,
# which is the exact failure the missing output override exists to prevent.
_ANIM_KEYS = {"frameStart", "frameEnd", "start", "end", "frameStep", "step", "scene", "gpu", "gpuBackend", "memoryLimitGB",
              "region", "regionPx", "crop"}
_GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")

# THE GPU, ASKED FOR BY NAME (2026-09-13). The spawned Blender starts with the user's preferences, where Cycles
# renders on the CPU unless a compute device was ever ticked - and on this machine none was: every Cycles clip so
# far rendered on the CPU (lightbox: 660 frames at 1080p / 8 samples in 5,194 s; the bunker preview ~16 s a frame
# at 960x540). This script runs in the spawned process before the frames: it tries the backends in order, keeps the
# first that lists a non-CPU device, ticks every device and sets the scene to GPU; with none it leaves the CPU, so
# gpu:true is safe to send from any machine. EEVEE ignores all of it.
_GPU_SCRIPT = """import bpy
p = bpy.context.preferences.addons['cycles'].preferences
chosen = None
for backend in @@BACKENDS@@:
    try:
        p.compute_device_type = backend
        p.get_devices()
        if any(d.type != 'CPU' for d in p.devices):
            chosen = backend
            break
    except Exception:
        continue
if chosen:
    for d in p.devices:
        d.use = True
    tuned = set()
    for sc in bpy.data.scenes:
        sc.cycles.device = 'GPU'
        # THE DENOISER TOO (2026-09-13 23:05, measured on an RTX 3080 at 1080p / 8 samples): OpenImageDenoise ran
        # on the CPU and cost about seven seconds a frame on top of a two-second render; the OptiX denoiser is
        # part of the same GPU pass. Only where OptiX is the backend - the others keep what the scene had.
        if chosen == 'OPTIX' and sc.cycles.use_denoising:
            sc.cycles.denoiser = 'OPTIX'
        # PERSISTENT DATA, AND OpenImageDenoise ON THE GPU FOR THE OTHER BACKENDS (2026-09-17, measured through
        # render_animation on an RTX 4080 SUPER, 5.2.1, CUDA, 960x540 / 48 samples / denoising, 12 frames): 18.5 s as
        # it was, 14.3 s with persistent data - frames byte-identical - and 4.1 s with the denoiser on the GPU as well,
        # 0.034 of 255 from the CPU denoiser's frames where adjacent frames differ 0.27-1.40. The second seat measured
        # the pair on an RTX 3080 at 1080p / 48: 12-13.5 s a frame to 4.6-6.2 s (mailbox id 169). denoising_use_gpu
        # does not exist on every build, hence the hasattr.
        sc.render.use_persistent_data = True
        tuned.add('persistent data')
        if chosen != 'OPTIX' and sc.cycles.use_denoising and hasattr(sc.cycles, 'denoising_use_gpu'):
            sc.cycles.denoising_use_gpu = True
            tuned.add('denoiser on the GPU')
    print('[MifBlender] render on the GPU through %s%s%s: %s' % (
        chosen, ', OptiX denoiser' if chosen == 'OPTIX' else '', ''.join(', ' + t for t in sorted(tuned)),
        ', '.join(d.name for d in p.devices if d.type != 'CPU')))
else:
    print('[MifBlender] no GPU backend of %s lists a device here - rendering on the CPU' % (@@BACKENDS@@,))
"""


# THE OPTIX KERNEL CAN FAIL WHERE OPTIX LISTS A DEVICE, and the GPU script cannot see it coming. Reported by the second
# seat (mailbox id 152), measured on its machine: Blender 5.2.2, an RTX 3080 on NVIDIA 560.94 - OptiX lists the card, so
# the script above chooses it, and the render then logs "Failed to load OptiX kernel ... OPTIX_ERROR_INTERNAL_COMPILER_ERROR"
# and "New backend is missing implementation for PTX intrinsic optix.ptx.copysign.f32" and renders 0 of 100 frames, where
# CUDA on the same card renders. The order is not changed - OptiX's denoiser saves about seven seconds a frame on this
# machine (see _GPU_SCRIPT) - so render_animation takes gpuBackend, and render_status names it when the log shows this.
_OPTIX_FAILURE_MARKERS = ("Failed to load OptiX kernel", "OPTIX_ERROR_")


def _gpu_log_note(log_text):
    """A sentence when a render log shows the OptiX kernel failing to load, else None."""
    if not any(m in (log_text or "") for m in _OPTIX_FAILURE_MARKERS):
        return None
    return ("the log shows the OptiX kernel failing to load, which renders no frames on this GPU driver even though "
            "OptiX lists the card. Start the render again with gpuBackend:'CUDA' (render_animation), which uses the same "
            "card without OptiX.")
_STATUS_KEYS = {"jobId", "job", "id", "logLines"}

# THE JOB TABLE. A render outlives the request that started it, which is the whole point of this
# pair, so the addon has to remember it somewhere. Module-level and therefore PROCESS-LOCAL: it does
# NOT survive a Blender restart, and render_status says "unknown job" rather than "not finished" for
# an id it has never seen. Those are different answers and conflating them is how a caller waits
# forever for something nobody is doing.
_JOBS = {}
_JOB_SEQ = [0]

# Formats that write ONE file for the whole range instead of a file per frame. For these the frame
# count inside the container is not visible from the filesystem, and any per-frame progress number
# would be invented. Named explicitly rather than guessed from the extension.
_CONTAINER_FORMATS = {"FFMPEG", "AVI_JPEG", "AVI_RAW"}


def _log_tail(path, lines):
    """Last `lines` lines of the job log, read defensively - the log may not exist yet."""
    try:
        with open(path, "rb") as fh:
            try:
                fh.seek(-65536, os.SEEK_END)
            except OSError:
                fh.seek(0)                       # log shorter than the window
            text = fh.read().decode("utf-8", "replace")
        return text.splitlines()[-lines:]
    except Exception:                            # noqa: BLE001 - a read: a log that will not read has no tail
        return []


# UNBAKED SIMULATIONS, OUT OF PROCESS. MEASURED 2026-09-16 on 3.6.23, 4.2.17, 4.4.0, 5.0.1 and 5.2.1: a saved
# file rendered by a second Blender with this op's own argv shape (-b file -s 1 -e 40 -j 1 -a), Workbench 64 px, frame 1
# against frame 40. An unbaked rigid body and an unbaked soft body read 0.0 - they do not move - where the same scenes
# baked moved 0.076-0.085. An unbaked cloth matched its bake when the render started at its cache start; rendered from
# frame 20, its frame 40 differed from the full run's by 0.0043-0.0047. Unbaked emitter particles matched their bake
# from frame 1 and from frame 20, so they are not named. A dynamic paint surface renders flat unless it is baked to disk
# beside a saved file (B54). None of this shows in the live session: render_still and every in-session guard step the
# simulation there, which is how the second seat's squash passed its guards and shipped frame 18 == frame 60.
def _out_of_process_sim_rows(sc, start):
    """The simulations a render of the saved file will not animate, as rows - an empty list when there are none."""
    from . import ops_physics                                   # runtime: the two modules stay independent at import
    rows = []
    rbw = sc.rigidbody_world
    for label, holder, kind in ops_physics._scene_cache_ranges(sc):
        if kind == "dynamic_paint":
            pc = getattr(holder, "point_cache", None)
            if not (pc is not None and pc.is_baked and getattr(pc, "use_disk_cache", False)):
                rows.append({"cache": label, "renders": "flat",
                             "why": "a dynamic paint surface renders only from a disk-cache bake beside a saved .blend"})
            continue
        if bool(getattr(holder, "is_baked", False)):
            continue
        if kind == "rigidbody":
            moving = (rbw is not None and rbw.enabled and rbw.collection is not None
                      and any(o.rigid_body is not None and o.rigid_body.type == "ACTIVE" and o.rigid_body.enabled
                              for o in rbw.collection.objects))
            if moving:
                rows.append({"cache": label, "renders": "frozen",
                             "why": "an unbaked rigid body world does not simulate in a render of the saved file"})
        elif kind == "modifier":
            mtype = label.rsplit(":", 1)[-1]
            if mtype == "soft_body":
                rows.append({"cache": label, "renders": "frozen",
                             "why": "an unbaked soft body does not simulate in a render of the saved file"})
            elif mtype == "cloth" and start > int(holder.frame_start):
                rows.append({"cache": label, "renders": "from rest",
                             "why": "an unbaked cloth simulates only from its cache start (frame %d), and this render "
                                    "starts at frame %d" % (int(holder.frame_start), start)})
    return rows


def op_render_animation(params):
    """Render a frame RANGE out of process, and return immediately with a job to poll.

    WHY THIS CANNOT BE AN IN-PROCESS OP, which is the whole reason it looks like this. Every op in
    this addon runs on Blender's main thread, and server.DEFAULT_JOB_TIMEOUT is 150s. An animation
    render therefore freezes the addon completely - the socket stops answering, bl_status included -
    and the MCP gives up while the render CARRIES ON. That is the worst possible failure: a caller
    told nothing happened, and a machine pinned for ten minutes doing exactly what they asked. The
    timeout ladder elsewhere is deliberately Blender-gives-up-first so a failure has a real error
    rather than an abandoned job, and a long render inverts it.

    So this spawns `blender -b <saved file> -a` as a separate process and hands back a jobId.

    IT RENDERS THE FILE ON DISK, NOT THIS SESSION, and every refusal here follows from that:

      * bpy.data.filepath must be set. There is nothing to render out of process otherwise. That is
        save_file {filepath, repointSession: true}: without repointSession save_file writes a COPY
        and the session stays unsaved, so this still refuses - and the refusal says so.
      * bpy.data.is_dirty must be False. A dirty session means the file on disk is NOT what you are
        looking at, so the render would silently produce the wrong scene - lit differently, framed
        differently, at a different resolution. Silently wrong is worse than refused.
      * THERE IS NO OUTPUT OVERRIDE, deliberately. The obvious `-o` flag would desynchronise the
        paths this op computes with scene.render.frame_path() from the paths the child actually
        writes, and the per-frame postcondition below is the only thing that makes a progress
        number real. Set the output with set_render_settings, save_file, then render here. Frame
        RANGE is safe to override and is accepted, because -s/-e change no path.

    THE POSTCONDITION IS PER-FRAME AND IS TAKEN BEFORE THE RENDER STARTS. Every expected frame path
    is enumerated and stat'd FIRST, recording what was already there. A frame counts as rendered
    only if its mtime is at or after the job start - a leftover file from a previous run passes any
    existence check, which is how a progress number reports 100% before a single pixel is drawn.

    FOR A CONTAINER FORMAT (FFMPEG, AVI) there is exactly ONE output path and the number of frames
    inside it is NOT knowable from the filesystem. render_status says so with framesVerifiable:false
    rather than reporting a count it never checked.

    params:
      frameStart / start (int)   default scene.frame_start
      frameEnd / end (int)       default scene.frame_end
      frameStep / step (int)     default scene.frame_step
      scene (str)                render a DIFFERENT scene in the same file. Default the active one.
                                 Validated here, because Blender's -S silently falls back to the
                                 saved active scene on a name it does not know.
      gpu (bool)                 render Cycles on the GPU, trying OPTIX, CUDA, HIP, METAL, ONEAPI in turn
      gpuBackend (str)           with gpu:true, only this backend - CUDA where the OptiX kernel fails to load
      memoryLimitGB (float)      end the render's process tree past this much memory (private commit on Windows,
                                 resident size elsewhere). Default MIF_CHILD_JOB_MEMORY_GB, else half of physical
                                 memory; 0 for none. render_status reports the peak and a kill.

    ONE HEAVY JOB AT A TIME (1.3, from use): parallel background renders and analysis jobs beside a working editor used
    up a 64 GB machine and crashed it. The render takes one of MIF_MAX_CHILD_JOBS (default 1) machine-wide slots - shared
    with the MCP server's builds, Insights exports and encodes (childproc.py) - and is refused, naming what holds them,
    when none is free. It starts with no console window (CREATE_NO_WINDOW on Windows).
    """
    reject_unknown(params, _ANIM_KEYS, "render_animation")
    mem_gb = params.get("memoryLimitGB")
    if mem_gb is not None and (isinstance(mem_gb, bool) or not isinstance(mem_gb, (int, float))
                               or not math.isfinite(mem_gb) or mem_gb < 0):
        raise MifOpError("memoryLimitGB is the render's memory ceiling in GB, 0 or more (0: none), not %r. NOTHING was "
                         "started." % (mem_gb,))
    # CHECKED FIRST, with the other shape errors, before the session is looked at.
    gpu_backend = take(params, "gpuBackend", default=None, kind=str)
    if gpu_backend is not None:
        gpu_backend = str(gpu_backend).upper()
        if gpu_backend not in _GPU_BACKENDS:
            raise MifOpError("gpuBackend must be one of %s, got '%s'. NOTHING was started."
                             % (", ".join(_GPU_BACKENDS), gpu_backend))
        if params.get("gpu") not in (True, 1, "true", "True", "1"):
            raise MifOpError("gpuBackend chooses the backend for gpu:true, and gpu is not true here - pass gpu:true with "
                             "it. NOTHING was started.")
    scene_name = take(params, "scene", kind=str)
    if scene_name:
        sc = bpy.data.scenes.get(str(scene_name))
        if sc is None:
            known = sorted(s.name for s in bpy.data.scenes)
            raise MifOpError("no scene named '%s' in this file. Present: %s. Blender's own -S flag "
                             "would SILENTLY render the saved active scene instead of failing, so "
                             "this is checked here. NOTHING was started."
                             % (scene_name, ", ".join(known)))
    else:
        sc = bpy.context.scene
    r = sc.render

    blend = bpy.data.filepath
    if not blend:
        # THE STEP IS NAMED WHOLE (FOUND 2026-11-26): a caller who ran save_file without repointSession got a copy on
        # disk, this session still unsaved, and the same refusal - the parenthesis did not say the plain save is a copy.
        raise MifOpError("this session has never been saved, so there is no file to render out of "
                         "process. Save it with save_file {filepath, repointSession: true} - without "
                         "repointSession save_file writes a copy and this session stays unsaved, so this "
                         "would refuse again. NOTHING was started.")
    # THE DIRTY GUARD CANNOT DO ITS JOB IN BACKGROUND MODE, so it does not pretend to.
    #
    # bpy.data.is_dirty is ALWAYS True under `blender -b` - measured on 4.4.0 and 5.0.1, where it
    # reads True before a save, immediately AFTER save_as_mainfile, after an edit, and after a
    # second save_mainfile. It never clears. So refusing on it in background mode refuses ALWAYS,
    # and this op - whose whole purpose is spawning a background render - was unusable from a
    # headless bridge, which is a legitimate way to run this addon.
    #
    # In a GUI session the flag works and the guard is worth having, because rendering a stale file
    # silently produces the wrong frames. So it is enforced there and DOWNGRADED TO A WARNING here,
    # with the risk stated rather than an unverifiable claim of safety. Suppressing the refusal
    # while saying nothing would be the worse of the three options.
    # NOW CHECKED IN BOTH (FOUND 2026-11-09): the bridge counts every call that can change the scene since the file
    # was loaded or saved to itself (ops_undo.bridge_writes), and in a background session every change comes through
    # it. So the guard is real there too, from that count; a GUI session also reads Blender's flag, since a person can
    # edit by hand - and on 5.2 the flag misses the bridge's own writes, which the count catches.
    try:
        from . import ops_undo                                  # noqa: PLC0415
        writes = ops_undo.bridge_writes()
    except Exception:                                           # noqa: BLE001 - an offline stand-in has no undo module
        writes = 0
    dirty_checkable = True
    native = bool(bpy.data.is_dirty) and not bpy.app.background
    if native or writes > 0:
        raise MifOpError("the session has unsaved changes (%s), so the file on disk is NOT the scene you "
                         "are looking at - rendering it would silently produce the wrong frames. "
                         "Save first with save_file {filepath, repointSession: true} - without "
                         "repointSession save_file writes a copy and leaves these changes unsaved here. "
                         "NOTHING was started."
                         % "; ".join(x for x in ("Blender marks the file modified" if native else "",
                                                 "%d bridge call(s) that can change the scene since it was saved"
                                                 % writes if writes else "") if x))
    if not os.path.isfile(blend):
        raise MifOpError("bpy.data.filepath is '%s' but no file is there - it was moved or deleted "
                         "since the last save. NOTHING was started." % blend)
    if sc.camera is None and not sequencer_renders(sc):
        raise MifOpError("scene '%s' has no camera, so every frame would fail. Set one with "
                         "set_camera. NOTHING was started." % sc.name)

    start = take_int(params, "frameStart", "start", default=sc.frame_start)
    end = take_int(params, "frameEnd", "end", default=sc.frame_end)
    step = take_int(params, "frameStep", "step", default=sc.frame_step)
    if step < 1:
        raise MifOpError("frameStep must be at least 1, got %d. NOTHING was started." % step)
    if end < start:
        raise MifOpError("frameEnd %d is before frameStart %d - that range renders nothing. "
                         "NOTHING was started." % (end, start))

    # THE OUTPUT DIRECTORY IS CHECKED BY WRITING TO IT, not by asking os.access. On Windows access()
    # reports the DACL and not the effective permission, so it says yes for directories a write then
    # fails on. Minutes of render are the thing being protected here; one probe file is cheap.
    frames = list(range(start, end + 1, step))
    container = r.image_settings.file_format in _CONTAINER_FORMATS
    if container:
        paths = [bpy.path.abspath(r.frame_path(frame=start))]
    else:
        paths = [bpy.path.abspath(r.frame_path(frame=f)) for f in frames]
    # check_writable_dir, shared with export_scene - see it for why the probe's name is no longer fixed.
    outdir = os.path.dirname(paths[0])
    try:
        check_writable_dir(outdir)
    except Exception as exc:                     # noqa: BLE001
        raise MifOpError("the output directory '%s' cannot be written (%s). The render would run "
                         "for minutes and produce nothing. NOTHING was started." % (outdir, exc))

    # WHAT WAS ALREADY THERE, recorded before a single frame is drawn. Without this a progress
    # number counts files somebody else made.
    before = {}
    for p in paths:
        try:
            before[p] = os.path.getmtime(p)
        except OSError:
            before[p] = None

    exe = bpy.app.binary_path
    if not exe or not os.path.isfile(exe):
        raise MifOpError("bpy.app.binary_path is '%s', which is not a file - this Blender cannot "
                         "spawn a copy of itself to render with. NOTHING was started." % exe)

    _JOB_SEQ[0] += 1
    job_id = "ranim%d_%d" % (os.getpid(), _JOB_SEQ[0])
    log_path = os.path.join(outdir, "%s.log" % job_id)
    # -S BEFORE -a, and only when a scene was named. Blender applies these left to right and -a
    # starts the render, so anything after it is ignored.
    argv = [exe, "-b", blend]
    if scene_name:
        argv += ["-S", sc.name]
    gpu = params.get("gpu") in (True, 1, "true", "True", "1")
    gpu_script = None
    if gpu:
        gpu_script = os.path.join(outdir, "%s_gpu.py" % job_id)
        with open(gpu_script, "w", encoding="utf-8") as fh:
            fh.write(_GPU_SCRIPT.replace("@@BACKENDS@@", repr((gpu_backend,) if gpu_backend else _GPU_BACKENDS)))
        argv += ["--python", gpu_script]            # runs after the file loads, before the frames
    region = _parse_region(params, sc, "NOTHING was started.")
    if region is not None:
        region_script = os.path.join(outdir, "%s_region.py" % job_id)
        with open(region_script, "w", encoding="utf-8") as fh:
            fh.write(_REGION_SCRIPT.replace("@@BORDER@@", repr(tuple(region["border"])))
                     .replace("@@CROP@@", repr(region["crop"])))
        argv += ["--python", region_script]
    argv += ["-s", str(start), "-e", str(end), "-j", str(step), "-a"]

    started = time.time()
    sid, held = childproc.acquire("blender render", os.path.basename(blend))
    if sid is None:
        raise MifOpError(childproc.busy_message("render_animation", held) + " NOTHING was started.")
    try:
        log_fh = open(log_path, "wb")
        popen = subprocess.Popen(argv, **childproc.hidden(dict(stdout=log_fh, stderr=subprocess.STDOUT,
                                                               stdin=subprocess.DEVNULL, cwd=outdir)))
    except Exception as exc:                     # noqa: BLE001
        childproc.release(sid)
        raise MifOpError("could not start '%s' (%s). NOTHING was started." % (exe, exc))
    watch = childproc.watch(popen, sid, None if mem_gb is None else childproc.memory_limit_bytes(float(mem_gb)),
                            "blender render")

    _JOBS[job_id] = {
        "popen": popen, "watch": watch, "logHandle": log_fh, "log": log_path, "paths": paths,
        "frames": frames, "before": before, "started": started, "blend": blend,
        "container": container, "argv": argv,
    }

    # render_info's OTHER diagnoses are carried as warnings rather than refusals. A black render is
    # not the same failure as a render that cannot run, and refusing on "no world" would block the
    # legitimate case of a scene lit entirely by emissive materials.
    warnings = [b for b in op_render_info({})["blockers"] if "no scene camera" not in b]
    # THE DEVICE (1.5.2, SD28): the second Blender reads the SAVED preferences, where a GPU request with no device
    # enabled renders on the CPU in silence. gpu true picks a device there; without it, this session's preference is the
    # best reading of what it will get, and a GPU request it would not meet is warned.
    anim_device = None
    if "CYCLES" in r.engine:
        st = cycles_device_state(sc)
        anim_device = {"sceneDevice": st["sceneDevice"], "gpuRequested": gpu, "gpuBackend": gpu_backend,
                       "sessionPreference": st["computeDeviceType"], "sessionEnabledDevices": st["enabledDevices"],
                       "note": ("gpu true: the second Blender picks a backend that lists a device and the log names it "
                                "(or says it rendered on the CPU)") if gpu else
                       ("the second Blender reads the saved preferences; this session's say %s" % st["rendersOn"])}
        if not gpu and st["sceneDevice"] == "GPU" and st["rendersOn"] == "CPU":
            warnings.append("the scene asks Cycles for the GPU and no compute device is enabled (compute_device_type "
                            "%s), so the render will most likely run on the CPU in silence - pass gpu true."
                            % st["computeDeviceType"])
    # AND THE SIMULATIONS THIS RENDER WILL NOT ANIMATE - see _out_of_process_sim_rows. A warning, not a refusal, for the
    # reason the blockers above are: a caller may render a sim that is meant to hold still.
    sims = _out_of_process_sim_rows(sc, start)
    if sims:
        warnings.append("%d simulation(s) will not animate in this render of the saved file: %s. bake_physics, then "
                        "save_file, then render_animation." % (len(sims), ", ".join("%s (%s)" % (s["cache"], s["renders"])
                                                                                 for s in sims)))

    return {
        "ok": True,
        "jobId": job_id,
        "pid": popen.pid,
        "memoryLimitBytes": watch.limit or None,
        "gpuBackendRequested": gpu_backend,
        "device": anim_device,
        "blendFile": blend,
        "scene": sc.name,
        "sceneWasNamed": bool(scene_name),
        # SAID, NOT ASSUMED. In background mode the staleness of the file on disk is UNKNOWN to
        # this op, and a caller relying on it deserves to be told rather than reassured.
        "unsavedChangesChecked": dirty_checkable,
        "unsavedChangesWarning": None,
        "frameStart": start, "frameEnd": end, "frameStep": step,
        "framesExpected": len(frames),
        "outputDir": outdir,
        # A SAMPLE, AND THE NAME SAYS SO. This was outputPaths plus an outputPathsTruncated
        # boolean, and the boolean was a claim about the response that no suite could check -
        # reaching it needs a live Blender, past every refusal and a spawn. Rather than ship an
        # unverifiable flag, the truth moved into the field name: compare its length against
        # framesExpected. One fewer thing that can be wrong without anybody noticing.
        "outputPathsSample": paths if len(paths) <= 8 else paths[:8],
        "fileFormat": r.image_settings.file_format,
        "containerFormat": container,
        # STATED, not implied. For a movie container there is one file and the frames inside it
        # cannot be counted from outside, so render_status will never report per-frame progress.
        "framesVerifiable": not container,
        "existingFramesOverwritten": sorted(p for p, m in before.items() if m is not None),
        "log": log_path,
        "unbakedSimulations": sims or None,
        "region": (dict(region["pixels"], crop=region["crop"], border=[round(v, 6) for v in region["border"]],
                        setIn="the child process only") if region is not None else None),
        "warnings": warnings,
        "note": ("started out of process on the SAVED file - this session's unsaved state is not "
                 "part of it. Poll with render_status(jobId). The job is process-local and is "
                 "forgotten if Blender restarts."),
    }


def op_render_status(params):
    """How far has an out-of-process render actually got - measured on disk, not asked of anyone.

    THREE ANSWERS THAT MUST STAY DISTINCT, because collapsing any two of them strands a caller:

      unknown job    this Blender has never heard of that id. It was never started here, or Blender
                     restarted and the table went with it. NOT "still running" - a caller told that
                     waits forever for a process nobody is running.
      running        the child is alive. framesRendered is what is ON DISK with an mtime at or after
                     the job start, never what the child claims.
      finished       the child exited. exitCode is reported RAW, and finished does NOT mean complete:
                     a render killed halfway exits non-zero with real frames on disk, and both facts
                     are reported rather than one being turned into a verdict.

    Called with no jobId it lists the jobs this Blender knows about.

    params:
      jobId / job / id (str)  which job. Omit to list all known jobs.
      logLines (int)          how much log tail to return, 1 to 2000. Default 20.
    """
    reject_unknown(params, _STATUS_KEYS, "render_status")
    job_id = take(params, "jobId", "job", "id", kind=str)
    lines = take_int(params, "logLines", default=20)
    # RANGE-CHECKED: the tail is text.splitlines()[-lines:], so 0 answered every line of the 64 KB window and a negative
    # number dropped lines from the front (found 2026-10-25).
    if not 1 <= lines <= 2000:
        raise MifOpError("logLines is how many lines of the log's tail to return, 1 to 2000 - got %d." % lines)

    if not job_id:
        return {
            "ok": True,
            "jobs": [{"jobId": k, "pid": j["popen"].pid, "running": j["popen"].poll() is None,
                      "framesExpected": len(j["frames"]), "blendFile": j["blend"]}
                     for k, j in sorted(_JOBS.items())],
            "note": ("jobs are process-local. An id started before a Blender restart is not here "
                     "and reports unknownJob, which is not the same as unfinished."),
        }

    job = _JOBS.get(job_id)
    if job is None:
        return {
            "ok": True,
            "unknownJob": True,
            "jobId": job_id,
            "knownJobs": sorted(_JOBS),
            "error": ("no job '%s' in this Blender. It was never started here, or Blender has "
                      "restarted since - the table does not survive that. This is NOT a report "
                      "that the render is unfinished." % job_id),
        }

    code = job["popen"].poll()
    running = code is None

    # THE MEASUREMENT. A frame counts only if it exists AND its mtime is at or after the job start.
    # Existence alone counts leftovers from a previous run, which is how a progress bar reads 100%
    # before anything has been drawn - the same rule render_still needed and for the same reason.
    rendered, stale = [], []
    for p in job["paths"]:
        try:
            mtime = os.path.getmtime(p)
        except OSError:
            continue
        (rendered if mtime >= job["started"] else stale).append(p)

    out = {
        "ok": True,
        "jobId": job_id,
        "pid": job["popen"].pid,
        "running": running,
        "exitCode": code,
        "elapsedSeconds": round(time.time() - job["started"], 1),
        "framesExpected": len(job["frames"]),
        "blendFile": job["blend"],
        "outputDir": os.path.dirname(job["paths"][0]),
        "logTail": _log_tail(job["log"], lines),
        "log": job["log"],
        "gpuNote": _gpu_log_note("\n".join(_log_tail(job["log"], 400))),
    }
    if job.get("watch") is not None:
        out["job"] = job["watch"].report()       # the tree's peak memory, the ceiling, and a kill past it
    if job["container"]:
        # ONE FILE, and the frames inside it are not countable from here. Saying so is the honest
        # answer; a count derived from the frame range would be a restatement of the request.
        out["framesVerifiable"] = False
        out["containerWritten"] = bool(rendered)
        out["containerPath"] = job["paths"][0]
        out["note"] = ("a movie container was requested, so there is one output file and the frame "
                       "count inside it cannot be verified from the filesystem. containerWritten "
                       "says only that the file was touched by this job.")
    else:
        out["framesVerifiable"] = True
        out["framesRendered"] = len(rendered)
        out["framesRemaining"] = len(job["frames"]) - len(rendered)
        out["staleFramesIgnored"] = len(stale)
        if stale:
            out["staleNote"] = ("%d expected path(s) exist but predate this job and are NOT counted "
                                "- they are leftovers from an earlier render" % len(stale))
    if not running:
        _close_log(job)
        out["complete"] = (code == 0 and (out.get("containerWritten")
                                          if job["container"] else not out["framesRemaining"]))
        if code != 0:
            out["error"] = ("the render process exited with code %s. Frames already on disk are "
                            "still reported above - a killed render leaves real output." % code)
        killed = (out.get("job") or {}).get("killedForMemory")
        if killed:
            out["error"] = ("the render's process tree was ENDED at %.1f GB, past its memory ceiling of %.1f GB "
                            "(memoryLimitGB / MIF_CHILD_JOB_MEMORY_GB). Frames already on disk are reported above."
                            % (killed["bytes"] / float(1 << 30), killed["limit"] / float(1 << 30)))
    return out


def _close_log(job):
    """Release the log handle once the child is gone, so the file is not held open forever."""
    fh = job.pop("logHandle", None)
    if fh is not None:
        try:
            fh.close()
        except Exception:                        # noqa: BLE001 - closing a handle the finished child no longer needs
            pass


_CM_KEYS = {"viewTransform", "look", "exposure", "gamma", "displayDevice",
            "sequencerColorspace", "useCurveMapping", "workingSpace", "convertColors"}


def enum_ids(holder, prop):
    """The identifiers an enum ACTUALLY offers on this holder, or None if there is no such property.

    READ FROM THE INSTANCE, NOT THE TYPE, and that is the whole point for colour management.
    Everywhere else in this addon an enum is validated against bpy.types.X.bl_rna - light type,
    camera type, constraint type - because those sets are fixed by the build. Colour management is
    not: the OCIO config populates view_transform, look and display_device at runtime, so
    bpy.types.ColorManagedViewSettings.bl_rna gives the DEFAULT set while the scene in front of you
    may offer something else entirely. A studio config renames all of them, and Blender's own set
    changed under us - Filmic through 3.x, AgX from 4.0, with Khronos PBR Neutral added later.

    So a remembered list would be wrong on any config that is not stock, and wrong on stock Blender
    of a different version. The instance knows.
    """
    try:
        return {i.identifier for i in holder.bl_rna.properties[prop].enum_items}
    except (KeyError, AttributeError, TypeError):
        return None


def enum_is_trustworthy(holder, prop, ids):
    """Does this enum's item list actually describe what the property accepts?

    THE DOCSTRING ABOVE WAS WRONG ABOUT THE ONE PROPERTY IT WAS WRITTEN FOR. It reasons that reading
    enum_items off the INSTANCE gives what the loaded OCIO config offers. It does not: OCIO
    populates view_transform through a runtime callback, and the RNA item list is a static
    placeholder. Measured on 4.4.0, stock config:

        enum_items                     ['NONE']
        enum_items_static              ['NONE']
        scene.view_settings.view_transform   'AgX'
        setting it to 'Standard'       works

    So every real transform was refused with "Available: NONE", the value the scene was ALREADY
    using was absent from its own available list, and 'NONE' - the one identifier that IS listed -
    passed validation and then raised a raw bpy TypeError through to the caller.

    THE TELL IS SELF-EVIDENT AND NEEDS NO VERSION TABLE: a list that does not contain the value the
    property CURRENTLY HOLDS is not a list of what that property allows. That is the check, and it
    stays correct on a studio config, on a future Blender, and on the properties where the list IS
    honest - display_device and sequencer_colorspace behave the same way, which is why this is a
    helper rather than a special case for view_transform.
    """
    if not ids:
        return False
    try:
        current = getattr(holder, prop, None)
    except Exception:  # noqa: BLE001 - probe: a property that will not read is not trusted
        return False
    return current is None or current in ids


def _pick_enum(holder, prop, value, label, verb):
    ids = enum_ids(holder, prop)
    if ids is None:
        raise MifOpError("this Blender has no '%s' property for %s, so it cannot be set here. "
                         "NOTHING was changed." % (prop, label))
    # ONLY VALIDATE AGAINST A LIST THAT DESCRIBES REALITY. See enum_is_trustworthy: for the OCIO
    # properties the RNA list is a static ['NONE'] placeholder, so pre-validating against it
    # refused every real value and admitted the one value that cannot be set.
    if enum_is_trustworthy(holder, prop, ids):
        if value not in ids:
            raise MifOpError("'%s' is not a %s this configuration offers. Available: %s. This list "
                             "comes from the OCIO config actually loaded, not a remembered one - a "
                             "studio config renames all of them. NOTHING was changed."
                             % (value, label, ", ".join(sorted(ids))))
        return value

    # UNTRUSTWORTHY LIST: let BLENDER decide, and turn its TypeError into a refusal in this addon's
    # own voice. Blender's message names the values that actually work, which is more than the RNA
    # list could tell us - so the caller ends up better informed than the old check left them.
    try:
        setattr(holder, prop, value)
    except Exception as exc:                                       # noqa: BLE001
        raise MifOpError("'%s' is not a %s this configuration offers - Blender refused it and named "
                         "what it does offer: %s. (The RNA item list for this property is a static "
                         "placeholder, so it cannot be checked in advance - see enum_is_trustworthy.) "
                         "NOTHING was changed." % (value, label, exc))
    return value


def op_set_color_management(params):
    """View transform, look, exposure and gamma - the settings that change every pixel silently. Called with no
    arguments it changes nothing and reads them back (readOnly true), with the lists this config offers.

    THE LAST OF THE FIVE Tier 1 gaps, and the one behind "why does this look washed out". Colour
    management is applied to every render and every saved image, it is invisible in the scene data,
    and its default has CHANGED under this addon's supported range: Filmic through 3.x, AgX from
    4.0, with more added since. Nothing here could set it and only render_info could read it.

    EVERY ENUM IS VALIDATED AGAINST WHAT THIS BUILD WILL ACTUALLY ACCEPT - which is NOT the same as
    reading the RNA item list, and that distinction cost this op its entire usefulness for a while.
    Corrected 2026-09-07: for the OCIO-driven properties the RNA list is a static placeholder.
    Measured on 4.4.0 stock, enum_items for view_transform is ['NONE'] while the scene is USING
    'AgX' - a list that does not contain the value the property currently holds. So "Standard" was
    refused with "Available: NONE" and 'NONE', the one listed identifier, passed validation and
    raised a raw bpy TypeError. The check is now that self-evident test (enum_is_trustworthy), and
    where the list fails it Blender decides and its refusal is translated - which tells a caller MORE
    than the RNA ever could, because Blender's message names the real values.

    THE ORIGINAL REASONING BELOW IS STILL WHY THE LIST IS NOT HARD-CODED HERE, and it was right
    about that: a studio OCIO config renames every view transform and
    look, so a hard-coded set would refuse the only values that work and accept none of them.

    THE LOOK IS NAMESPACED BY THE VIEW TRANSFORM, which is why the order here matters. In 4.x a
    look reads as "AgX - Punchy", so a look valid under one transform is not offered under another,
    and setting both at once against the OLD transform's list would refuse a legal combination. So
    the transform is applied FIRST and the look is then validated against what the NEW transform
    offers - the same rule set_light already follows for per-type keys, validating against the type
    the light will BE rather than the one it was.

    params:
      viewTransform (str)        e.g. AgX, Filmic, Standard - whatever this config offers
      look (str)                 validated against the view transform in force AFTER this call
      exposure (float)           stops, applied before the transform
      gamma (float)
      displayDevice (str)        sRGB, Rec.1886, ... from the config
      sequencerColorspace (str)
      useCurveMapping (bool)
      workingSpace (str)         5.0+: the scene-linear working space (Linear Rec.709, Linear Rec.2020, ACEScg),
                                 through wm.set_working_color_space; refused by name on older builds (2026-10-06)
      convertColors (bool)       with workingSpace: convert the file's colours into the new space (default true,
                                 Blender's own default) or leave the numbers as they are
    """
    reject_unknown(params, _CM_KEYS, "set_color_management", {
        "ocio": "the OCIO config is chosen by the OCIO environment variable before Blender starts, "
                "not through the API. This op sets what the LOADED config offers, and a refusal "
                "lists those - which is also how you find out which config you have.",
        "ocioConfig": "see 'ocio'.",
        "lut": "there is no LUT slot in colour management. A `look` is the LUT-shaped control here, "
               "and it is validated against the view transform in force AFTER this call, because "
               "Blender resets the look when the transform changes under it.",
        "colorspace": "spelt sequencerColorspace for the strip one, or displayDevice for the "
                      "display. A bare 'colorspace' does not say which, and they are different "
                      "settings with different enums.",
    })
    sc = bpy.context.scene
    vs = getattr(sc, "view_settings", None)
    ds = getattr(sc, "display_settings", None)
    if vs is None:
        raise MifOpError("this scene has no view_settings, so colour management cannot be set. "
                         "NOTHING was changed.")

    before = {
        "viewTransform": getattr(vs, "view_transform", None),
        "look": getattr(vs, "look", None),
        "exposure": round(float(getattr(vs, "exposure", 0.0)), 6),
        "gamma": round(float(getattr(vs, "gamma", 1.0)), 6),
        "displayDevice": getattr(ds, "display_device", None) if ds else None,
    }

    vt = take(params, "viewTransform", kind=str)
    look = take(params, "look", kind=str)
    dev = take(params, "displayDevice", kind=str)
    seq = take(params, "sequencerColorspace", kind=str)
    exposure = take_float(params, "exposure", default=None)
    gamma = take_float(params, "gamma", default=None)
    curve = params.get("useCurveMapping")
    working = take(params, "workingSpace", kind=str)
    convert = take_bool(params, "convertColors", default=True) if params.get("convertColors") is not None else None
    if convert is not None and working is None:
        raise MifOpError("convertColors goes with workingSpace. NOTHING was changed.")
    if working is not None and getattr(getattr(bpy.data, "colorspace", None), "working_space", None) is None:
        raise MifOpError("workingSpace needs Blender 5.0 or later (bpy.data.colorspace.working_space); this is %s. "
                         "NOTHING was changed." % bpy.app.version_string)
    working_before = getattr(getattr(bpy.data, "colorspace", None), "working_space", None)
    # NO ARGUMENTS IS A READ (FOUND 2026-11-10): it used to refuse "nothing to do", so a caller needed render_info for
    # the values this op sets. Nothing below writes when every key is None, and the reply is the same read-back,
    # marked readOnly.
    read_only = not any(v is not None for v in (vt, look, dev, seq, exposure, gamma, curve, working))

    # READ AND CHECKED BEFORE THE FIRST WRITE (2026-09-21): useCurveMapping and the sequencer colour space were
    # checked after exposure and gamma had been written - "Everything else requested was applied".
    want_curve = take_bool(params, "useCurveMapping", default=False) if curve is not None else None
    scs = getattr(sc, "sequencer_colorspace_settings", None)
    if seq is not None:
        if scs is None:
            raise MifOpError("this Blender has no sequencer_colorspace_settings, so sequencerColorspace cannot be "
                             "set. NOTHING was changed.")
        ids = enum_ids(scs, "name")
        # TRUST-CHECKED like the other OCIO-driven lists: this enum can expose a static placeholder list, and a check
        # against it refuses a real colour space (found 2026-10-25). Untrusted, the read-back below decides.
        if ids is not None and enum_is_trustworthy(scs, "name", ids) and str(seq) not in ids:
            raise MifOpError("sequencerColorspace '%s' is not a colour space this configuration offers. Available: "
                             "%s. NOTHING was changed." % (seq, ", ".join(sorted(ids))))

    # EVERYTHING THIS OP CAN WRITE, AND PUT BACK IN THIS ORDER on any refusal (2026-09-21). The device, then the
    # transform, then the LOOK: Blender resets the look whenever the transform changes, so the restore below used to
    # put the transform back and lose the caller's look all the same - {viewTransform: Standard, look: <none of
    # Standard's>} on an AgX scene with "AgX - Punchy" set came back AgX with look None.
    device_before = ds.display_device if ds is not None else None
    transform_before = vs.view_transform
    look_before = vs.look
    rest_before = [(vs, a, getattr(vs, a)) for a in ("exposure", "gamma", "use_curve_mapping") if hasattr(vs, a)]
    seq_before = scs.name if scs is not None else None

    order = []
    if ds is not None and device_before is not None:
        order.append((ds, "display_device", device_before))
    order += [(vs, "view_transform", transform_before), (vs, "look", look_before)] + rest_before
    if scs is not None and seq_before is not None:
        order.append((scs, "name", seq_before))

    def restore_snapshot():
        for holder, attr, value in order:
            try:
                setattr(holder, attr, value)
            except (TypeError, ValueError, AttributeError):   # noqa: PERF203 - put back what can be
                pass

    # THE DISPLAY DEVICE GOES FIRST because it can re-populate the view transform list: the
    # transforms on offer are those the config defines FOR THAT DISPLAY. Validating a transform
    # against the old device's set would refuse a value that is about to become legal.
    try:
        if dev is not None:
            if ds is None:
                raise MifOpError("this scene has no display_settings, so displayDevice cannot be "
                                 "set. NOTHING was changed.")
            ds.display_device = _pick_enum(ds, "display_device", str(dev), "display device",
                                           "set_color_management")
        if vt is not None:
            vs.view_transform = _pick_enum(vs, "view_transform", str(vt), "view transform",
                                           "set_color_management")
        if look is not None:
            # VALIDATED AFTER the transform was applied, against what it NOW offers - see the
            # docstring - which is exactly why the device has to be PUT BACK if it refuses.
            vs.look = _pick_enum(vs, "look", str(look), "look", "set_color_management")
    except MifOpError:
        # The ordering above is deliberate and cannot change: the device decides which transforms
        # exist, so it must be written before a transform can be validated. That left a refused call
        # having switched the display device while promising "NOTHING was changed" - true of the
        # transform, false of the scene. Undone here rather than by reordering, because the order is
        # the thing that makes the validation correct. The TRANSFORM is put back for the same
        # reason one step further down: `look` is validated against what the transform now offers,
        # so a refused look had already moved the transform - and the look goes back after it.
        restore_snapshot()
        raise
    if exposure is not None:
        vs.exposure = exposure
    if gamma is not None:
        vs.gamma = gamma
    if want_curve is not None and hasattr(vs, "use_curve_mapping"):
        vs.use_curve_mapping = want_curve
    if seq is not None:
        # GUARDED, now that an untrustworthy enum list is not checked against above: a name Blender refuses raises
        # TypeError here, and everything written so far goes back.
        try:
            scs.name = str(seq)
        except TypeError as exc:
            restore_snapshot()
            raise MifOpError("sequencerColorspace '%s' is not a colour space this configuration offers: %s. NOTHING "
                             "was changed." % (seq, str(exc).split(":", 1)[-1].strip()))
    if working is not None and working != working_before:
        # LAST, because the operator decides what it accepts (its enum is generated) and converts colours as it goes:
        # a name it refuses puts everything above back.
        try:
            bpy.ops.wm.set_working_color_space(working_space=str(working),
                                               convert_colors=True if convert is None else convert)
        except TypeError as exc:
            restore_snapshot()
            raise MifOpError("workingSpace %r is not one this config offers: %s. NOTHING was changed."
                             % (working, str(exc).split(":", 1)[-1].strip()))

    after = {
        "viewTransform": getattr(vs, "view_transform", None),
        "look": getattr(vs, "look", None),
        "exposure": round(float(getattr(vs, "exposure", 0.0)), 6),
        "gamma": round(float(getattr(vs, "gamma", 1.0)), 6),
        "displayDevice": getattr(ds, "display_device", None) if ds else None,
        "sequencerColorspace": getattr(getattr(sc, "sequencer_colorspace_settings", None),
                                       "name", None),
        "useCurveMapping": bool(getattr(vs, "use_curve_mapping", False)),
        "workingSpace": getattr(getattr(bpy.data, "colorspace", None), "working_space", None),
    }
    # EACH REQUESTED WRITE VERIFIED. Blender SILENTLY RESETS look to 'None' when the view transform
    # changes out from under it, so a call that set both could apply the transform, drop the look,
    # and report a success.
    #
    # WHAT THIS ADDS, MEASURED RATHER THAN ASSUMED. `after` is read from the scene, so the response
    # is honest with or without the check below - deleting it alone changed nothing in B117, which
    # was established by planting exactly that. What it adds is turning a silently WRONG outcome
    # into a loud one: with the ordering also broken, the op would return look:'None' to a caller
    # who asked for something else, ok:true and all. The two together are caught by B117; this
    # guard on its own is defence in depth, and saying so is more useful than implying a plant
    # proved it.
    wrong = {}
    _vt_ids = enum_ids(vs, "view_transform")
    _look_ids = enum_ids(vs, "look")
    _dd_ids = enum_ids(ds, "display_device") or []
    for key, want in (("viewTransform", vt), ("look", look), ("displayDevice", dev),
                      ("sequencerColorspace", seq)):
        if want is not None and after.get(key) != str(want):
            wrong[key] = (str(want), after.get(key))
    if wrong:
        restore_snapshot()
        # THE WORKING SPACE TOO, which restore_snapshot does not hold: it is file-wide and changed through an operator
        # that converts colours as it goes, so it is put back the same way, converting them back (found 2026-10-25).
        if working is not None and working_before is not None and after["workingSpace"] != working_before:
            try:
                bpy.ops.wm.set_working_color_space(working_space=str(working_before),
                                                   convert_colors=True if convert is None else convert)
            except (TypeError, RuntimeError):
                pass
        raise MifOpError("wrote %s but the scene reads back %s afterwards. Blender resets `look` "
                         "when the view transform changes, so a look must be one the NEW transform "
                         "offers. Everything this call wrote was put back."
                         % ({k: v[0] for k, v in wrong.items()},
                            {k: v[1] for k, v in wrong.items()}))
    return {
        "ok": True,
        "scene": sc.name,
        "readOnly": read_only,
        "before": before,
        # None RATHER THAN A WRONG LIST. Reporting ['NONE'] as the available transforms - which is
        # what the RNA gives - tells a caller something false in a field they would act on. An
        # absent answer is worse than a right one and far better than a confident wrong one.
        "availableViewTransforms": (sorted(_vt_ids) if enum_is_trustworthy(vs, "view_transform",
                                                                          _vt_ids) else None),
        "availableLooks": (sorted(_look_ids) if enum_is_trustworthy(vs, "look", _look_ids)
                           else None),
        "availableListsNote": (None if enum_is_trustworthy(vs, "view_transform", _vt_ids) else
                               "null means this Blender's RNA does not expose the real list for "
                               "these OCIO-driven properties - it reports a static placeholder that "
                               "does not even contain the value in use. Pass a value and Blender "
                               "will name the alternatives if it is wrong."),
        # THE SAME GUARD AS THE TWO ABOVE, and this field did not have it. enum_is_trustworthy's own
        # docstring names display_device as one of the properties that behaves this way - "which is
        # why this is a helper rather than a special case for view_transform" - and then this line
        # called enum_ids directly and published the placeholder.
        #
        # MEASURED 2026-09-15 on 4.2.17 LTS and 5.2.1 LTS: availableDisplayDevices came back
        # ["NONE"] on both, while Blender's own refusal for a bad value names
        # ('sRGB', 'Display P3', 'Rec.2020', ...) and the scene was sitting on 'sRGB' - a value
        # absent from its own available list, which is exactly the tell the helper tests for.
        # A caller picking "a device that is not the current one" from that list picks NONE, the one
        # identifier that is listed and the one value that is refused.
        "availableDisplayDevices": (sorted(_dd_ids) if enum_is_trustworthy(ds, "display_device",
                                                                          _dd_ids) else None),
        "note": ("these lists come from the OCIO config actually loaded, not from a remembered "
                 "set - the defaults changed from Filmic to AgX in 4.0 and a studio config renames "
                 "all of them."),
        **after,
    }

# ---------------------------------------------------------------------------------------------------------------
# compose_atlas - rendered frames tiled into one flipbook sheet
# ---------------------------------------------------------------------------------------------------------------
# WHY AN OP AND NOT A SCRIPT. A particle flipbook is N rendered frames in a columns x rows grid, read by Unreal's
# SubUV left-to-right, top-to-bottom; nothing in the add-on could put two images into one. The tiling needs the
# pixels, and Blender already holds an image reader, a PNG writer and numpy - so it happens here, on the frames
# render_animation wrote, with no dependency the caller has to install.
#
# ALPHA IS A DECISION, not a copy (alphaMode):
#   film       the rendered alpha - right for absorbing subjects on a transparent film (smoke, dust).
#   luminance  alpha = clamp(max(R,G,B) x alphaGain) of the LINEAR colour, and the colour divided by it - right for
#              emissive subjects rendered over black (fire, flashes, glows), whose film alpha is ~0 because emission
#              absorbs nothing. Dividing is what makes a translucent material's Emissive x Opacity give back exactly
#              the rendered emission, so the sprite reads as the render did.
#   hybrid     BOTH, from two renders of the same frames: `frames` over black with an opaque film (the light) and
#              `alphaFrames` on a transparent film (the absorbing smoke's coverage). alpha = max(the film's alpha, the
#              light's luminance alpha) and the colour is the light divided by it - so a fireball's flame AND the dark
#              smoke it turns into are one sheet. Luminance alone cannot hold dark smoke (it has no light, so no
#              alpha); film alone loses the flame (emission absorbs nothing). Measured on 5.2.1:
#              a burst sheet whose fire cooled into dark grey smoke visible on a grey sky.
# All arithmetic is in linear light (PNG values are sRGB-decoded first and encoded again on the way out).
#
# loopBlend K crossfades the last K cells with the K frames rendered before the first cell, so a looping flipbook
# has no pop at the wrap. It needs columns x rows + K frames.
#
# normalOutput writes a second sheet: a tangent-space normal (DirectX / Unreal green-down) derived per cell from the
# alpha's gradient - a soft-body normal for lit smoke, not a render pass.
#
# alphaFloor is the black point: alpha = (a - floor) / (1 - floor), clamped. A volume render is never exactly empty -
# EEVEE's sampling leaves a faint haze over the whole frame (measured on a 5.2.1 fire sheet: 3% of all pixels at
# alpha 0-0.01 in areas that hold nothing), which a sprite would draw as a dirty square. And a colour is written only
# where the stored 8-bit alpha is not 0: dividing by a tiny alpha had left saturated noise under alpha 0 (RGB up to
# 0.84 there), which block compression and mip maps would bleed into the flame's edge.
#
# motionOutput writes a third sheet: each cell's MOTION toward the next cell, as optical flow between the two frames
# (2026-10-11). A material that knows it can blend two cells by moving each toward the other instead of crossfading
# them, which is what makes a flipbook of few frames play smoothly. The flow is computed here, from the frames, and not
# taken from a render pass: a fluid domain is a static box, so a renderer's vector pass holds the box's motion (none),
# never the gas's - the pass is for moving surfaces. Pyramidal Lucas-Kanade on each cell's coverage (alpha), three
# levels, warped and refined; RG = 0.5 + flow / (2 x motionScale) in pixels of the cell, green DOWN (a uv's v grows
# downward, so the flow reads straight into Unreal's uv), B 0, A 1. The last cell's motion is toward the first when
# loopBlend makes the sheet loop, else 0. motionResidual says, per cell, how much of the difference to the next cell the
# flow explains: |next warped back - this| over |next - this|, under 1 when the motion is real.
_ATLAS_KEYS = {"frames", "columns", "rows", "output", "overwrite", "alphaMode", "alphaGain", "alphaFloor",
               "loopBlend", "normalOutput", "normalStrength", "alphaFrames", "motionOutput", "motionScale"}


def _blur(np, img, sigma):
    """Separable Gaussian blur of a 2-D array (edges clamped) - numpy only; Blender ships no scipy."""
    r = max(1, int(round(sigma * 2.5)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1, dtype=np.float32) / float(sigma)) ** 2)
    k /= k.sum()
    out = img
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for i, w in enumerate(k):
            acc += w * (p[i:i + n, :] if axis == 0 else p[:, i:i + n])
        out = acc
    return out


def _warp(np, img, fx, fy):
    """img sampled at (x + fx, y + fy), bilinear, edges clamped."""
    h, w = img.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    x = np.clip(xs + fx, 0.0, w - 1.001)
    y = np.clip(ys + fy, 0.0, h - 1.001)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    tx, ty = x - x0, y - y0
    a = img[y0, x0] * (1 - tx) + img[y0, x0 + 1] * tx
    b = img[y0 + 1, x0] * (1 - tx) + img[y0 + 1, x0 + 1] * tx
    return a * (1 - ty) + b * ty


def _optical_flow(np, a, b, levels=3, iters=4, window=2.0):
    """Per-pixel (fx, fy) in pixels with a(p) ~ b(p + f): pyramidal Lucas-Kanade, coarse to fine."""
    pa, pb = [a], [b]
    for _ in range(levels - 1):
        if min(pa[-1].shape) < 16:
            break
        pa.append(_blur(np, pa[-1], 1.0)[::2, ::2])
        pb.append(_blur(np, pb[-1], 1.0)[::2, ::2])
    fx = np.zeros_like(pa[-1])
    fy = np.zeros_like(pa[-1])
    for lvl in range(len(pa) - 1, -1, -1):
        A, B = pa[lvl], pb[lvl]
        if fx.shape != A.shape:
            fx = 2.0 * np.repeat(np.repeat(fx, 2, 0), 2, 1)[:A.shape[0], :A.shape[1]]
            fy = 2.0 * np.repeat(np.repeat(fy, 2, 0), 2, 1)[:A.shape[0], :A.shape[1]]
        for _ in range(iters):
            Bw = _warp(np, B, fx, fy)
            m = 0.5 * (A + Bw)
            ix = np.zeros_like(m)
            iy = np.zeros_like(m)
            ix[:, 1:-1] = (m[:, 2:] - m[:, :-2]) * 0.5
            iy[1:-1, :] = (m[2:, :] - m[:-2, :]) * 0.5
            it = Bw - A
            sxx, syy, sxy = _blur(np, ix * ix, window), _blur(np, iy * iy, window), _blur(np, ix * iy, window)
            sxt, syt = _blur(np, ix * it, window), _blur(np, iy * it, window)
            det = sxx * syy - sxy * sxy
            ok = det > 1e-7
            safe = np.where(ok, det, 1.0)
            fx = fx + np.where(ok, -(syy * sxt - sxy * syt) / safe, 0.0)
            fy = fy + np.where(ok, -(sxx * syt - sxy * sxt) / safe, 0.0)
    return fx, fy
_ATLAS_ALPHA_MODES = ("film", "luminance", "hybrid")
_ATLAS_MAX_EDGE = 8192
_ATLAS_MAX_CELLS = 256


def _srgb_to_linear(np, c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(np, c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _load_frame(np, path):
    """(h, w, 4) float32, TOP row first, straight alpha as the file stores it - and the datablock gone again."""
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            raise MifOpError("'%s' loaded with a zero dimension (%dx%d)" % (path, w, h))
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape(h, w, 4)[::-1].copy()
    finally:
        try:
            bpy.data.images.remove(img)
        except Exception:  # noqa: BLE001 - a temporary image left behind has no users and is not saved with the file
            pass


def _write_sheet(np, rgba_top_first, path, is_data):
    """Write (H, W, 4) values in [0, 1] as an 8-bit RGBA PNG, and measure the file rather than trust the save."""
    h, w = int(rgba_top_first.shape[0]), int(rgba_top_first.shape[1])
    path = abs_output_path(path)                    # Image.save() writes nothing to a relative path (abs_output_path)
    img = bpy.data.images.new(os.path.splitext(os.path.basename(path))[0], width=w, height=h, alpha=True,
                              float_buffer=False, is_data=bool(is_data))
    try:
        img.alpha_mode = "STRAIGHT"
        img.pixels.foreach_set(np.ascontiguousarray(rgba_top_first[::-1], dtype=np.float32).ravel())
        img.filepath_raw = path
        img.file_format = "PNG"
        before = os.path.getmtime(path) if os.path.isfile(path) else None
        img.save()
    finally:
        try:
            bpy.data.images.remove(img)
        except Exception:  # noqa: BLE001 - a temporary image left behind has no users and is not saved with the file
            pass
    size = os.path.getsize(path) if os.path.isfile(path) else -1
    fresh = size > 0 and (before is None or os.path.getmtime(path) > before)
    return {"path": path, "wroteFile": fresh, "fileBytes": size, "width": w, "height": h}


def op_compose_atlas(params):
    """Tile rendered frames into one flipbook atlas (left-to-right, top-to-bottom), with an alpha rule, an optional
    loop crossfade and an optional derived normal sheet. Writes PNG files; adds nothing to the scene.

    params:
      frames (list of str, required)  image files in playback order - columns x rows + loopBlend of them
      columns, rows (int, required)   the grid; the atlas is columns x cellWidth by rows x cellHeight
      output (str, required)          the atlas PNG path
      overwrite (bool)                replace an existing output file (default false - refused)
      alphaMode (str)                 film | luminance | hybrid (default film) - see the block comment above
      alphaFrames (list of str)       hybrid only, and required there: the same frames rendered on a transparent
                                      film, one per frame, in the same order
      alphaGain (float)               luminance alpha = clamp(max(RGB) x gain); default 1.5
      alphaFloor (float)              black point below which alpha is 0; default 0.01, 0 to keep every value
      loopBlend (int)                 frames of crossfade at the wrap; default 0
      normalOutput (str)              also write a derived normal sheet here
      normalStrength (float)          slope of that normal; default 2.0
      motionOutput (str)              also write a motion-vector sheet here: each cell's optical flow to the next
      motionScale (float)             the flow in pixels that RG 0 / 1 encode; default: the sheet's own largest
                                      motion (99th percentile, at least 1) - the reply says which
    """
    reject_unknown(params, _ATLAS_KEYS, "compose_atlas", notes={
        "cellSize": "cells are the frames' own size - render at the cell size you want (set_render_settings "
                    "resolutionX/resolutionY); this op never resamples a frame",
        "directory": "pass `frames` as an explicit ordered list - a directory listing's order is not the playback "
                     "order, and a stray file in it would become a frame",
        "fps": "an atlas has no frame rate - the Niagara SubUV module or material decides playback speed"})
    frames = take(params, "frames", required=True, kind=list)
    cols = finite_int(take_float(params, "columns", required=True), "columns")
    rows = finite_int(take_float(params, "rows", required=True), "rows")
    out_raw = str(take(params, "output", required=True, kind=str))
    out_path = bpy.path.abspath(out_raw)
    overwrite = take_bool(params, "overwrite", default=False)
    mode = str(take(params, "alphaMode", default="film", kind=str)).strip().lower()
    alpha_frames = take(params, "alphaFrames", default=None, kind=list)
    gain = finite_float(take_float(params, "alphaGain", default=1.5), "alphaGain")
    floor = finite_float(take_float(params, "alphaFloor", default=0.01), "alphaFloor")
    blend = finite_int(take_float(params, "loopBlend", default=0), "loopBlend")
    n_raw = take(params, "normalOutput", default=None, kind=str)
    n_path = bpy.path.abspath(str(n_raw)) if n_raw else None
    n_strength = finite_float(take_float(params, "normalStrength", default=2.0), "normalStrength")
    m_raw = take(params, "motionOutput", default=None, kind=str)
    m_path = bpy.path.abspath(str(m_raw)) if m_raw else None
    m_scale = take_float(params, "motionScale", default=None)
    if m_scale is not None:
        m_scale = finite_float(m_scale, "motionScale")
        if not m_path:
            raise MifOpError("motionScale goes with motionOutput - it encodes the motion sheet. NOTHING was written.")
        if not (0.0 < m_scale <= 1024.0):
            raise MifOpError("motionScale must be above 0 and at most 1024 pixels, got %r. NOTHING was written."
                             % m_scale)

    if cols < 1 or rows < 1 or cols * rows > _ATLAS_MAX_CELLS:
        raise MifOpError("columns x rows must be between 1 and %d cells, got %d x %d. NOTHING was written."
                         % (_ATLAS_MAX_CELLS, cols, rows))
    if mode not in _ATLAS_ALPHA_MODES:
        raise MifOpError("alphaMode must be one of %s, got %r. NOTHING was written."
                         % (", ".join(_ATLAS_ALPHA_MODES), mode))
    if mode == "hybrid" and not alpha_frames:
        raise MifOpError("alphaMode hybrid needs alphaFrames - the same frames rendered on a transparent film, which "
                         "give the smoke its coverage. NOTHING was written.")
    if alpha_frames and mode != "hybrid":
        raise MifOpError("alphaFrames is read by alphaMode hybrid only; with %s it would be ignored. NOTHING was "
                         "written." % mode)
    if not (0.0 < gain <= 1000.0):
        raise MifOpError("alphaGain must be above 0 and at most 1000, got %r. NOTHING was written." % gain)
    if not (0.0 <= floor < 0.5):
        raise MifOpError("alphaFloor must be at least 0 and below 0.5, got %r. NOTHING was written." % floor)
    if blend < 0 or blend >= cols * rows:
        raise MifOpError("loopBlend must be between 0 and cells - 1 (%d), got %d. NOTHING was written."
                         % (cols * rows - 1, blend))
    if not (0.0 < n_strength <= 100.0):
        raise MifOpError("normalStrength must be above 0 and at most 100, got %r. NOTHING was written." % n_strength)
    want = cols * rows + blend
    if len(frames) != want:
        raise MifOpError("a %d x %d atlas with loopBlend %d needs exactly %d frames, got %d. NOTHING was written."
                         % (cols, rows, blend, want, len(frames)))
    paths = []
    for i, f in enumerate(frames):
        if not isinstance(f, str) or not f:
            raise MifOpError("frames[%d] must be a file path, got %r. NOTHING was written." % (i, f))
        paths.append(bpy.path.abspath(f))
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise MifOpError("%d of the %d frames do not exist, first %s - a render that has not finished, or a "
                         "different naming. NOTHING was written." % (len(missing), len(paths), missing[0]))
    alpha_paths = []
    if alpha_frames:
        if len(alpha_frames) != len(paths):
            raise MifOpError("alphaFrames needs one file per frame (%d), got %d. NOTHING was written."
                             % (len(paths), len(alpha_frames)))
        for i, f in enumerate(alpha_frames):
            if not isinstance(f, str) or not f:
                raise MifOpError("alphaFrames[%d] must be a file path, got %r. NOTHING was written." % (i, f))
            alpha_paths.append(bpy.path.abspath(f))
        missing = [p for p in alpha_paths if not os.path.isfile(p)]
        if missing:
            raise MifOpError("%d of the %d alphaFrames do not exist, first %s - the transparent-film pass has not "
                             "finished, or a different naming. NOTHING was written."
                             % (len(missing), len(alpha_paths), missing[0]))
        paths_all = paths + alpha_paths
    else:
        paths_all = paths
    for label, target, raw in (("output", out_path, out_raw), ("normalOutput", n_path, n_raw),
                               ("motionOutput", m_path, m_raw)):
        if target is None:
            continue
        check_output_path(raw, target, "written")
        if not target.lower().endswith(".png"):
            raise MifOpError("%s must be a .png path - the sheet is written as an 8-bit RGBA PNG, got '%s'. "
                             "NOTHING was written." % (label, target))
        if os.path.isfile(target) and not overwrite:
            raise MifOpError("%s '%s' already exists - pass overwrite:true to replace it. NOTHING was written."
                             % (label, target))
        if os.path.normcase(target) in {os.path.normcase(p) for p in paths_all}:
            raise MifOpError("%s '%s' is also one of the frames - writing it would destroy an input. NOTHING was "
                             "written." % (label, target))
    if n_path and os.path.normcase(n_path) == os.path.normcase(out_path):
        raise MifOpError("normalOutput and output are the same file. NOTHING was written.")
    if m_path and os.path.normcase(m_path) in {os.path.normcase(out_path), os.path.normcase(n_path or "")}:
        raise MifOpError("motionOutput is the same file as output or normalOutput. NOTHING was written.")
    for target in [out_path] + ([n_path] if n_path else []) + ([m_path] if m_path else []):
        parent = os.path.dirname(target)
        try:
            check_writable_dir(parent or ".")
        except OSError as exc:
            raise MifOpError("cannot write in '%s' (%s). NOTHING was written." % (parent, exc))
    try:
        import numpy as np
    except ImportError:
        raise MifOpError("this Blender's Python has no numpy, which the tiling needs. NOTHING was written.")

    t0 = time.time()
    first = _load_frame(np, paths[0])
    ch, cw = int(first.shape[0]), int(first.shape[1])
    if cw * cols > _ATLAS_MAX_EDGE or ch * rows > _ATLAS_MAX_EDGE:
        raise MifOpError("the atlas would be %d x %d pixels; the limit is %d on either edge - render smaller "
                         "cells. NOTHING was written." % (cw * cols, ch * rows, _ATLAS_MAX_EDGE))
    # PREMULTIPLIED LINEAR, so a crossfade blends light rather than straight-alpha colour.
    pre = np.empty((want, ch, cw, 4), dtype=np.float32)
    for i, p in enumerate(paths):
        px = first if i == 0 else _load_frame(np, p)
        if px.shape[0] != ch or px.shape[1] != cw:
            raise MifOpError("frame %d is %dx%d and frame 0 is %dx%d - every cell must be the same size. NOTHING "
                             "was written." % (i, px.shape[1], px.shape[0], cw, ch))
        lin = _srgb_to_linear(np, px[..., :3])
        film = px[..., 3:4]
        if mode == "film":
            a = film
            rgb = lin * a
        elif mode == "hybrid":
            # the opaque-black pass is the premultiplied light; the transparent pass says where the smoke covers
            fp = _load_frame(np, alpha_paths[i])
            if fp.shape[0] != ch or fp.shape[1] != cw:
                raise MifOpError("alphaFrames[%d] is %dx%d and the frames are %dx%d - the two passes must be the "
                                 "same size. NOTHING was written." % (i, fp.shape[1], fp.shape[0], cw, ch))
            a = np.maximum(fp[..., 3:4], np.clip(np.max(lin, axis=2, keepdims=True) * gain, 0.0, 1.0))
            rgb = lin
        else:
            # rendered over black, so the colour already IS the premultiplied emission
            a = np.clip(np.max(lin, axis=2, keepdims=True) * gain, 0.0, 1.0)
            rgb = lin
        pre[i, ..., :3] = rgb
        pre[i, ..., 3:4] = a
    cells = pre[blend:].copy()
    for j in range(blend):
        w = float(j + 1) / float(blend + 1)
        k = cols * rows - blend + j
        cells[k] = (1.0 - w) * pre[blend + k] + w * pre[j]
    atlas = np.zeros((ch * rows, cw * cols, 4), dtype=np.float32)
    normals = np.zeros_like(atlas) if n_path else None
    coverage = []
    alphas = []
    for idx in range(cols * rows):
        r, c = divmod(idx, cols)
        cell = cells[idx]
        raw = np.clip(cell[..., 3:4], 0.0, 1.0)
        a = np.clip((raw - floor) / (1.0 - floor), 0.0, 1.0)
        # the colour against the ORIGINAL alpha (it is what the premultiplied light was divided by), and none at all
        # where the stored 8-bit alpha will be 0
        straight = np.where(a >= 0.5 / 255.0, cell[..., :3] / np.maximum(raw, 1e-4), 0.0)
        atlas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw, :3] = _linear_to_srgb(np, straight)
        atlas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw, 3:4] = a
        coverage.append(round(float(np.mean(a > 0.02)), 4))
        if m_path:
            alphas.append(a[..., 0].astype(np.float32))
        if normals is not None:
            h2 = a[..., 0]
            gx = np.zeros_like(h2)
            gy = np.zeros_like(h2)
            gx[:, 1:-1] = (h2[:, 2:] - h2[:, :-2]) * 0.5
            gy[1:-1, :] = (h2[2:, :] - h2[:-2, :]) * 0.5
            n = np.stack([-gx * n_strength * cw / 64.0, -gy * n_strength * ch / 64.0, np.ones_like(h2)], axis=2)
            n /= np.linalg.norm(n, axis=2, keepdims=True)
            normals[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw, :3] = n * 0.5 + 0.5
            normals[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw, 3] = 1.0
    motion = None
    if m_path:
        n_cells = cols * rows
        flows, residual = [], []
        for idx in range(n_cells):
            nxt = idx + 1 if idx + 1 < n_cells else (0 if blend > 0 else None)
            if nxt is None or (alphas[idx].max() < 0.02 and alphas[nxt].max() < 0.02):
                flows.append((np.zeros((ch, cw), np.float32), np.zeros((ch, cw), np.float32)))
                residual.append(None)
                continue
            fx, fy = _optical_flow(np, alphas[idx], alphas[nxt])
            # only where there is something to move: outside both frames' coverage the flow is noise
            mask = _blur(np, np.maximum(alphas[idx], alphas[nxt]), 1.5) > 0.02
            fx, fy = np.where(mask, fx, 0.0), np.where(mask, fy, 0.0)
            # no motion larger than a quarter of the cell - LK past that is a wrong match, not a motion
            lim = 0.25 * max(cw, ch)
            mag = np.sqrt(fx * fx + fy * fy)
            k = np.where(mag > lim, lim / np.maximum(mag, 1e-6), 1.0)
            fx, fy = (fx * k).astype(np.float32), (fy * k).astype(np.float32)
            flows.append((fx, fy))
            before = float(np.mean(np.abs(alphas[nxt] - alphas[idx])))
            after = float(np.mean(np.abs(_warp(np, alphas[nxt], fx, fy) - alphas[idx])))
            residual.append(round(after / before, 3) if before > 1e-6 else None)
        mags = np.concatenate([np.sqrt(fx * fx + fy * fy)[np.sqrt(fx * fx + fy * fy) > 0].ravel() for fx, fy in flows]
                              or [np.zeros(1, np.float32)])
        auto = m_scale is None
        if auto:
            m_scale = max(1.0, float(np.ceil(np.percentile(mags, 99)))) if mags.size else 1.0
        msheet = np.zeros_like(atlas)
        for idx, (fx, fy) in enumerate(flows):
            r, c = divmod(idx, cols)
            msheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw, 0] = np.clip(0.5 + fx / (2.0 * m_scale), 0.0, 1.0)
            msheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw, 1] = np.clip(0.5 + fy / (2.0 * m_scale), 0.0, 1.0)
            msheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw, 3] = 1.0
        motion = _write_sheet(np, msheet, m_path, is_data=True)
        meas = [x for x in residual if x is not None]
        motion.update({
            "motionScalePx": m_scale, "motionScaleAuto": auto,
            # what a material multiplies the decoded (RG x 2 - 1) by to move the ATLAS uv
            "motionStrengthUV": [round(m_scale / float(cw * cols), 6), round(m_scale / float(ch * rows), 6)],
            "maxMotionPx": round(float(mags.max()), 3) if mags.size else 0.0,
            "meanMotionPx": round(float(mags.mean()), 3) if mags.size else 0.0,
            "residual": residual,
            "meanResidual": round(sum(meas) / len(meas), 3) if meas else None,
            "lastCell": "toward the first cell (the sheet loops)" if blend > 0 else "0 - a one-shot does not wrap",
            "encoding": "RG = 0.5 + flow / (2 x motionScalePx), in pixels of the cell, green down (uv's v); B 0, A 1"})
    sheet = _write_sheet(np, atlas, out_path, is_data=False)
    normal_sheet = _write_sheet(np, normals, n_path, is_data=True) if n_path else None
    empty = [i for i, v in enumerate(coverage) if v < 0.001]
    # A CELL IDENTICAL TO THE ONE BEFORE IT is a frame the render did not advance. Measured on 5.0.1: EEVEE's
    # out-of-process animation render drew a baked fluid frozen at its first frame, 16 cells pixel-identical, while
    # the same file rendered in Cycles moved - a sheet that looks fine until it plays.
    repeated = [i for i in range(1, cols * rows) if np.array_equal(cells[i], cells[i - 1])]
    out = {
        "atlas": sheet["path"], "wroteFile": sheet["wroteFile"], "fileBytes": sheet["fileBytes"],
        "width": sheet["width"], "height": sheet["height"], "columns": cols, "rows": rows,
        "cellWidth": cw, "cellHeight": ch, "frames": cols * rows, "framesRead": want, "loopBlend": blend,
        "alphaMode": mode, "alphaGain": gain if mode != "film" else None, "alphaFloor": floor,
        "coverage": coverage, "emptyCells": empty, "repeatedCells": repeated,
        "meanCoverage": round(sum(coverage) / float(len(coverage)), 4),
        "frameOrder": "left-to-right, top-to-bottom - the order Unreal's SubUV reads a Sub Image Size grid",
        "elapsedSeconds": round(time.time() - t0, 3),
        "sizeNote": "wroteFile and fileBytes are stat'd off disk after the save, not taken from it.",
    }
    if alpha_paths:
        out["alphaFramesRead"] = len(alpha_paths)      # the transparent-film pass a hybrid sheet took its coverage from
    if normal_sheet:
        out["normalAtlas"] = normal_sheet
        out["normalNote"] = ("tangent-space normal derived from each cell's alpha gradient, green-down (DirectX, "
                             "Unreal's convention); import it with sRGB off and normal-map compression")
    if motion:
        out["motionAtlas"] = motion
        out["motionNote"] = ("optical flow of each cell toward the next; import it with sRGB off and no mipmaps, and "
                             "give a material motionStrengthUV (create_particle_material motion_flipbook)")
    if empty:
        out["emptyCellsNote"] = ("%d cell(s) hold nothing (coverage under 0.1%%) - an effect that had not started "
                                 "or had left the frame; a SubUV sprite shows a blank frame there" % len(empty))
    if cols * rows > 1 and len(repeated) == cols * rows - 1:
        out["frozenNote"] = ("every cell is the same image - the frames did not change, so the sheet will not "
                             "animate. For a simulation this is a render that did not advance it (an unbaked or "
                             "unread cache, or an engine that did not refresh the volume between frames)")
    elif repeated:
        out["repeatedCellsNote"] = ("%d cell(s) are pixel-identical to the cell before them - a held frame, or a "
                                    "render that did not advance there" % len(repeated))
    return out


_PREVIEW_KEYS = {"object", "name", "textures", "hdri", "hdriStrength", "views", "elevation", "resolution", "samples",
                 "outputDir", "prefix", "backfaceCulling", "filmTransparent"}
_PREVIEW_VIEWS = {"FRONT": 0.0, "RIGHT": 90.0, "BACK": 180.0, "LEFT": 270.0}
_PREVIEW_HDRIS = ("city", "courtyard", "forest", "interior", "night", "studio", "sunrise", "sunset")


def _preview_hdri(raw):
    """(path, label) for a bundled studio-light world name or an image file, else a refusal."""
    word = str(raw).strip()
    if word.lower() in _PREVIEW_HDRIS:
        base = bpy.utils.system_resource("DATAFILES", path="studiolights/world")
        path = os.path.join(base or "", word.lower() + ".exr")
        if not os.path.isfile(path):
            raise MifOpError("this Blender (%s) ships no %s.exr in %s. NOTHING was rendered."
                             % (bpy.app.version_string, word.lower(), base))
        return path, word.lower()
    if not os.path.isfile(word):
        raise MifOpError("hdri must be a bundled world (%s) or an image file; %r is neither. NOTHING was rendered."
                         % (", ".join(_PREVIEW_HDRIS), raw))
    return word, os.path.basename(word)


def _preview_views(raw):
    """[(label, azimuth degrees)] from names FRONT/RIGHT/BACK/LEFT or numbers (0 = from -Y, 90 = from +X)."""
    if raw is None:
        raw = ["FRONT", "BACK"]
    if not isinstance(raw, list) or not raw or len(raw) > 8:
        raise MifOpError("views must be a list of 1-8 entries, each FRONT, RIGHT, BACK, LEFT or an azimuth in degrees. "
                         "NOTHING was rendered.")
    out = []
    for v in raw:
        if isinstance(v, str) and v.upper() in _PREVIEW_VIEWS:
            out.append((v.upper(), _PREVIEW_VIEWS[v.upper()]))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out.append(("AZ%03d" % (int(round(v)) % 360), float(v)))
        else:
            raise MifOpError("views entry %r is not FRONT, RIGHT, BACK, LEFT or an azimuth in degrees. NOTHING was "
                             "rendered." % (v,))
    azs = [round(az % 360.0, 3) for _, az in out]
    if len(set(azs)) != len(azs):
        raise MifOpError("views names one azimuth twice (%s; FRONT is 0, RIGHT 90, BACK 180, LEFT 270). NOTHING was "
                         "rendered." % ", ".join(str(v) for v in raw))
    return out


def _preview_texture(textures, key, existing):
    """An image for textures[key] - an image already in the file by name, or a file to load. (image, loaded?)."""
    raw = textures.get(key)
    if raw is None:
        return None, False
    if not isinstance(raw, str) or not raw:
        raise MifOpError("textures.%s must be an image name or a file path. NOTHING was rendered." % key)
    if raw in existing:
        return bpy.data.images[raw], False
    if not os.path.isfile(raw):
        raise MifOpError("textures.%s %r is neither an image in this file nor a file on disk. NOTHING was rendered."
                         % (key, raw))
    return None, True


def _preview_material(name, imgs, uv_name):
    """Principled with base color x ORM red (AO), ORM green to roughness, ORM blue to metallic, normal through a
    Normal Map. Returns (material, wiring rows). The images' color spaces are the caller's business."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    wiring = []

    def tex(img, y):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = img
        n.location = (-700, y)
        if uv_name:
            uv = nt.nodes.new("ShaderNodeUVMap")
            uv.uv_map = uv_name
            uv.location = (-900, y)
            nt.links.new(uv.outputs[0], n.inputs[0])
        return n

    bc = tex(imgs["baseColor"], 300) if imgs.get("baseColor") else None
    orm = tex(imgs["orm"], 0) if imgs.get("orm") else None
    sep = None
    if orm is not None:
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-450, 0)
        nt.links.new(orm.outputs["Color"], sep.inputs[0])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        wiring += ["orm.G -> Roughness", "orm.B -> Metallic"]
    if bc is not None and sep is not None:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.location = (-250, 300)
        mix.inputs["Factor"].default_value = 1.0
        a = next(s for s in mix.inputs if s.identifier == "A_Color")
        b = next(s for s in mix.inputs if s.identifier == "B_Color")
        nt.links.new(bc.outputs["Color"], a)
        nt.links.new(sep.outputs["Red"], b)
        nt.links.new(next(s for s in mix.outputs if s.identifier == "Result_Color"), bsdf.inputs["Base Color"])
        wiring.append("baseColor x orm.R (AO) -> Base Color")
    elif bc is not None:
        nt.links.new(bc.outputs["Color"], bsdf.inputs["Base Color"])
        wiring.append("baseColor -> Base Color")
    if imgs.get("normal"):
        nrm = tex(imgs["normal"], -300)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (-250, -300)
        if uv_name:
            nm.uv_map = uv_name
        nt.links.new(nrm.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        wiring.append("normal -> Normal Map -> Normal")
    return mat, wiring


def op_preview_garment(params):
    """Render a garment alone the way an asset viewer lights it: EEVEE, an HDRI world, backface culling, its textures.

    WHY (2026-10-06). Judging a texture change on a thumbnail with no sky light shipped a wrong hood lift. The check
    that worked was EEVEE, an HDRI world, backface culling, the garment alone, and a material that multiplies base
    color by the ORM's AO and wires ORM blue to metallic. Cycles is not a substitute: it ignores backface culling,
    so a garment's inside shows through where a game engine culls it.

    NOTHING IN THE FILE CHANGES. The garment is copied AS IT EVALUATES NOW (modifiers, shape keys, pose - and a cloth
    modifier's current state, without stepping any simulation) into a temporary scene with only a camera and the HDRI
    world; every datablock made for the preview is removed afterwards and leftBehind counts what was not.

    params:
      object (str, required)        the garment (a mesh, or anything that evaluates to one)
      textures {baseColor, normal, orm}  image names in the file or files; orm is R = AO, G = roughness, B = metallic.
                                    Without textures the object's own materials are rendered, copied, culling on.
      hdri (str)                    a bundled world - city, courtyard, forest, interior, night, studio (default),
                                    sunrise, sunset - or an image file; hdriStrength (default 1)
      views [..]                    FRONT, RIGHT, BACK, LEFT or azimuths in degrees (0 looks from -Y, 90 from +X);
                                    default [FRONT, BACK]; elevation degrees (default 10)
      resolution (int)              square, 64-2048, default 512; samples (EEVEE TAA, default 16, 1-256)
      outputDir (str, required), prefix (default the object name): files <prefix>_<view>.png
      backfaceCulling (default true), filmTransparent (default true; coverage is the alpha share)
    """
    reject_unknown(params, _PREVIEW_KEYS, "preview_garment", {
        "engine": "this preview is EEVEE by design - Cycles ignores backface culling, which is the point of it.",
        "camera": "the camera frames the object from each view; set views and elevation.",
    })
    tail = "NOTHING was rendered."
    src = get_object(take(params, "object", "name", required=True))
    if src.type not in ("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES"):
        raise MifOpError("'%s' is a %s and does not evaluate to a mesh. %s" % (src.name, src.type, tail))
    textures = params.get("textures")
    if textures is not None and (not isinstance(textures, dict) or not textures
                                 or set(textures) - {"baseColor", "normal", "orm"}):
        raise MifOpError("textures is {baseColor, normal, orm} (image names or files), got %r. %s" % (textures, tail))
    textures = textures or {}
    if textures and "baseColor" not in textures:
        raise MifOpError("textures needs baseColor - the material is built from it. %s" % tail)
    hdri_path, hdri_label = _preview_hdri(take(params, "hdri", default="studio", kind=str))
    strength = take_float(params, "hdriStrength", default=1.0)
    if not (math.isfinite(strength) and 0 < strength <= 100):
        raise MifOpError("hdriStrength must be above 0 and at most 100. %s" % tail)
    views = _preview_views(params.get("views"))
    elev = take_float(params, "elevation", default=10.0)
    if not (math.isfinite(elev) and -89 <= elev <= 89):
        raise MifOpError("elevation must be between -89 and 89 degrees. %s" % tail)
    res = take_int(params, "resolution", default=512)
    samples = take_int(params, "samples", default=16)
    if not 64 <= res <= 2048 or not 1 <= samples <= 256:
        raise MifOpError("resolution must be 64-2048 and samples 1-256. %s" % tail)
    outdir = take(params, "outputDir", default=None, kind=str)
    if not outdir:
        raise MifOpError("outputDir is required - the views are written there as <prefix>_<view>.png. %s" % tail)
    prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", take(params, "prefix", default=src.name, kind=str)) or "garment"
    cull = take_bool(params, "backfaceCulling", default=True)
    transparent = take_bool(params, "filmTransparent", default=True)
    existing_imgs = set(bpy.data.images.keys())
    imgs, to_load = {}, {}
    for key in ("baseColor", "normal", "orm"):
        img, load = _preview_texture(textures, key, existing_imgs)
        if img is not None:
            imgs[key] = img
        elif load:
            to_load[key] = textures[key]
    outdir = os.path.abspath(bpy.path.abspath(outdir))
    for label, _ in views:
        check_output_path(outdir, os.path.join(outdir, "%s_%s.png" % (prefix, label)), "rendered")
    # _engine_ids() assigns a bogus engine to read Blender's own list and puts the engine back - after every check
    # that can refuse.
    eevee = sorted(e for e in _engine_ids() if "EEVEE" in e)
    if not eevee:
        raise MifOpError("this Blender offers no EEVEE engine (%s). %s" % (sorted(_engine_ids()), tail))
    try:
        check_writable_dir(outdir)
    except OSError as exc:
        raise MifOpError("cannot write to outputDir %s: %s. %s" % (outdir, exc, tail))

    counts_before = {k: len(getattr(bpy.data, k)) for k in ("objects", "meshes", "materials", "images", "worlds",
                                                             "cameras", "scenes")}
    made = {"objects": [], "meshes": [], "materials": [], "images": [], "worlds": [], "cameras": [], "scenes": []}
    rows, warnings = [], []
    wiring = tex_info = view_transform = None
    t0 = time.perf_counter()
    try:
        for key, path in to_load.items():
            img = bpy.data.images.load(path, check_existing=False)
            made["images"].append(img)
            if key != "baseColor":
                try:
                    set_data_colorspace(img.colorspace_settings)
                except TypeError:
                    pass
            imgs[key] = img
        # AN IMAGE ALREADY IN THE FILE KEEPS ITS COLOUR SPACE: setting it on a generated or painted image reloads the
        # buffer and throws the pixels away (measured 2026-10-06 on 5.2.1: a painted ORM lost its AO half). A data map
        # read as sRGB is said instead.
        for key in ("normal", "orm"):
            img = imgs.get(key)
            if img is not None and img not in made["images"] and img.colorspace_settings.name != "Non-Color":
                warnings.append("textures.%s '%s' is in color space %s, so its values are read as color, not data; "
                                "set it to Non-Color to judge AO, roughness and metallic as the engine will."
                                % (key, img.name, img.colorspace_settings.name))
        tex_info = {k: (v.filepath or v.name) for k, v in imgs.items()} if imgs else None
        deps = bpy.context.evaluated_depsgraph_get()
        mesh = bpy.data.meshes.new_from_object(src.evaluated_get(deps), preserve_all_data_layers=True,
                                               depsgraph=deps)
        made["meshes"].append(mesh)
        mesh.transform(src.matrix_world)
        scene = bpy.data.scenes.new("MifGarmentPreview")
        made["scenes"].append(scene)
        obj = bpy.data.objects.new(prefix + "_preview", mesh)
        made["objects"].append(obj)
        scene.collection.objects.link(obj)
        if imgs:
            uv = mesh.uv_layers.active.name if mesh.uv_layers.active else None
            mat, wiring = _preview_material("MifGarmentPreview", imgs, uv)
            made["materials"].append(mat)
            mesh.materials.clear()
            mesh.materials.append(mat)
            for p in mesh.polygons:
                p.material_index = 0
        else:
            for i, m in enumerate(mesh.materials):
                if m is not None:
                    cp = m.copy()
                    made["materials"].append(cp)
                    mesh.materials[i] = cp
        for m in made["materials"]:
            m.use_backface_culling = cull
        world = bpy.data.worlds.new("MifGarmentPreview")
        made["worlds"].append(world)
        world.use_nodes = True
        wn = world.node_tree
        bg = next(n for n in wn.nodes if n.type == "BACKGROUND")
        env = wn.nodes.new("ShaderNodeTexEnvironment")
        env_img = bpy.data.images.load(hdri_path, check_existing=False)
        made["images"].append(env_img)
        env.image = env_img
        wn.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = strength
        scene.world = world
        r = scene.render
        r.engine = eevee[0]
        r.resolution_x = r.resolution_y = res
        r.resolution_percentage = 100
        r.film_transparent = transparent
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGBA"
        scene.eevee.taa_render_samples = samples
        view_transform = scene.view_settings.view_transform
        cam_data = bpy.data.cameras.new("MifGarmentPreview")
        made["cameras"].append(cam_data)
        cam = bpy.data.objects.new("MifGarmentPreviewCam", cam_data)
        made["objects"].append(cam)
        scene.collection.objects.link(cam)
        scene.camera = cam
        pts = [Vector(v.co) for v in mesh.vertices]
        if not pts:
            raise MifOpError("'%s' evaluates to a mesh with no vertices. %s" % (src.name, tail))
        lo = Vector([min(p[i] for p in pts) for i in range(3)])
        hi = Vector([max(p[i] for p in pts) for i in range(3)])
        center, radius = (lo + hi) / 2, max((hi - lo).length / 2, 1e-3)
        dist = radius / math.sin(cam_data.angle / 2) * 1.05
        cam_data.clip_start = max(dist - radius * 2, 1e-3) * 0.5
        cam_data.clip_end = dist + radius * 2
        e = math.radians(elev)
        for label, az in views:
            a = math.radians(az)
            pos = center + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
            cam.location = pos
            cam.rotation_euler = (center - pos).to_track_quat("-Z", "Y").to_euler()
            path = os.path.join(outdir, "%s_%s.png" % (prefix, label))
            r.filepath = path
            bpy.ops.render.render(write_still=True, scene=scene.name)
            if not os.path.isfile(path):
                raise MifOpError("the %s view rendered no file at %s." % (label, path))
            shot = bpy.data.images.load(path, check_existing=False)
            try:
                px = list(shot.pixels)
            finally:
                bpy.data.images.remove(shot)
            n = len(px) // 4
            cov = [i for i in range(n) if px[i * 4 + 3] > 0.5]
            lum = (sum(0.2126 * px[i * 4] + 0.7152 * px[i * 4 + 1] + 0.0722 * px[i * 4 + 2] for i in cov) / len(cov)
                   if cov else None)
            rows.append({"view": label, "azimuth": az, "file": path, "coverage": round(len(cov) / float(n), 5),
                         "meanLuminance": round(lum, 5) if lum is not None else None})
    finally:
        for kind in ("scenes", "objects", "cameras", "meshes", "materials", "worlds", "images"):
            coll = getattr(bpy.data, kind)
            for idb in made[kind]:
                try:
                    coll.remove(idb)
                except (ReferenceError, RuntimeError):
                    pass
    left = {k: len(getattr(bpy.data, k)) - v for k, v in counts_before.items() if len(getattr(bpy.data, k)) != v}
    return {"object": src.name, "engine": eevee[0], "hdri": hdri_label, "hdriStrength": strength,
            "backfaceCulling": cull, "material": wiring if wiring is not None else "the object's own materials, copied",
            "textures": tex_info,
            "views": rows, "viewTransform": view_transform, "resolution": res, "samples": samples, "seconds": round(time.perf_counter() - t0, 3),
            "leftBehind": left, "warnings": warnings}


_STEREO_KEYS = ("enabled", "viewsFormat", "output", "displayMode", "camera", "convergenceMode", "interocularDistance",
                "convergenceDistance", "pivot", "views")


def _enum_of(holder, prop):
    return [i.identifier for i in holder.bl_rna.properties[prop].enum_items]


def _stereo_state(sc, cam):
    r = sc.render
    im = r.image_settings
    out = {"enabled": bool(r.use_multiview), "viewsFormat": r.views_format,
           "views": [{"name": v.name, "use": bool(v.use), "suffix": v.file_suffix} for v in r.views],
           "output": im.views_format, "displayMode": im.stereo_3d_format.display_mode}
    if cam is not None:
        st = cam.data.stereo
        out["camera"] = {"name": cam.name, "convergenceMode": st.convergence_mode,
                         "interocularDistance": round(st.interocular_distance, 6),
                         "convergenceDistance": round(st.convergence_distance, 6), "pivot": st.pivot}
    return out


def op_set_stereo(params):
    """Stereoscopic and multiview rendering: on or off, the views format, how the views are written, and the camera's
    stereo convergence, interocular distance and pivot - read back.

    WHY (second 1.3 audit, 2026-10-25): a VR 180 / 360 deliverable needs two eyes, and set_camera_panorama made only the
    equirectangular camera. RenderSettings.use_multiview / views_format and Camera.stereo (5.2
    bl_ui/properties_output.py:340, :687) are plain data, so nothing here needs an editor.

    params:
      enabled (bool)              RenderSettings.use_multiview
      viewsFormat                 STEREO_3D (left and right) or MULTIVIEW (the views list)
      views {name: bool}          which render views are on (MULTIVIEW; STEREO_3D uses left and right)
      output                      INDIVIDUAL (a file per view) or STEREO_3D (one file, displayMode)
      displayMode                 ANAGLYPH, INTERLACE, SIDEBYSIDE or TOPBOTTOM - this build's list
      camera (str)                the camera whose stereo is set (default the scene camera)
      convergenceMode             OFFAXIS, PARALLEL or TOE; interocularDistance (m), convergenceDistance (m)
      pivot                       LEFT, RIGHT or CENTER
    With nothing to set it reads. Every enum is checked against this build's own list before anything is written.
    """
    reject_unknown(params, _STEREO_KEYS, "set_stereo")
    tail = "NOTHING was changed."
    sc = bpy.context.scene
    cam_name = take(params, "camera", kind=str)
    cam = get_object(cam_name) if cam_name else sc.camera
    if cam is not None and cam.type != "CAMERA":
        raise MifOpError("'%s' is a %s, not a camera. %s" % (cam.name, cam.type, tail))
    r = sc.render
    im = r.image_settings
    plan = []
    for key, holder, prop in (("viewsFormat", r, "views_format"), ("output", im, "views_format"),
                              ("displayMode", im.stereo_3d_format, "display_mode")):
        if params.get(key) is not None:
            val = str(params[key]).upper()
            ok = _enum_of(holder, prop)
            if val not in ok:
                raise MifOpError("%s is one of %s on this build, got %r. %s" % (key, ", ".join(ok), params[key], tail))
            plan.append((holder, prop, val))
    cam_keys = [k for k in ("convergenceMode", "interocularDistance", "convergenceDistance", "pivot")
                if params.get(k) is not None]
    if cam_keys and cam is None:
        raise MifOpError("%s set a camera's stereo, and the scene has no camera - pass camera. %s"
                         % (", ".join(cam_keys), tail))
    if cam is not None:
        st = cam.data.stereo
        for key, prop in (("convergenceMode", "convergence_mode"), ("pivot", "pivot")):
            if params.get(key) is not None:
                val = str(params[key]).upper()
                ok = _enum_of(st, prop)
                if val not in ok:
                    raise MifOpError("%s is one of %s, got %r. %s" % (key, ", ".join(ok), params[key], tail))
                plan.append((st, prop, val))
        for key, prop in (("interocularDistance", "interocular_distance"), ("convergenceDistance", "convergence_distance")):
            if params.get(key) is not None:
                v = finite_float(params[key], key)
                if v < 0:
                    raise MifOpError("%s is 0 or more metres, got %g. %s" % (key, v, tail))
                plan.append((st, prop, v))
    views = params.get("views")
    if views is not None:
        if not isinstance(views, dict) or not views or not all(isinstance(v, bool) for v in views.values()):
            raise MifOpError("views is {view name: true | false}. %s" % tail)
        missing = [n for n in views if r.views.get(n) is None]
        if missing:
            raise MifOpError("no render view %s (the scene has %s). %s"
                             % (missing, [v.name for v in r.views], tail))
    enabled = take_bool(params, "enabled") if params.get("enabled") is not None else None
    before = _stereo_state(sc, cam)
    if enabled is not None:
        r.use_multiview = enabled
    for holder, prop, val in plan:
        setattr(holder, prop, val)
    for n, use in (views or {}).items():
        r.views[n].use = use
    after = _stereo_state(sc, cam)
    out = {"before": before, "after": after, "wrote": len(plan) > 0 or views is not None or enabled is not None}
    if after["enabled"] and after["viewsFormat"] == "STEREO_3D" and not all(
            v["use"] for v in after["views"] if v["name"] in ("left", "right")):
        out["warning"] = "STEREO_3D renders the left and right views, and one of them is off"
    return out


# --------------------------------------------------------------------------------------------- map_review_marks

_MRM_KEYS = ("image", "camera", "render", "color", "tolerance", "stride", "crop", "margin", "limit")


def op_map_review_marks(params):
    """Say which objects, materials and vertex groups a reviewer's marks on a render cover.

    THE GAP (2026-12-02; FOUND in an eye-region review where twice a change went to the wrong part - the eye white was
    widened when the mark sat beside it, on the skin inside the socket rim): image is the marked-up render (a .png the
    camera made, the marks in one colour), camera the camera that rendered it. Every marked pixel (color, default
    [1, 0, 0] pure red, 0-1, each channel within tolerance, default 0.15; every stride-th pixel, default 1) is cast
    into the scene through the camera - perspective or orthographic, the frame as the scene's render settings make it
    - and the first surface it meets counted: per object, per material (the face's slot) and per vertex group holding
    a vertex of that face (only when the evaluated mesh keeps the base faces). crop (a .png path) writes the region
    under the marks (their box plus margin px, default 8) cut from render, the unmarked render of the same size, or
    else from the marked image. Reply: markedPixels, sampled, hits, misses (sky), objects, materials and vertexGroups
    [{..., pixels, share}] most first (limit rows, default 20), box [x0, y0, x1, y1] (top-left origin), crop. Refused:
    no pixel of the mark colour, an image whose aspect is not the camera frame's (the marks would land elsewhere), a
    render of another size, a camera that is not a camera.
    """
    import numpy as np   # noqa: PLC0415
    reject_unknown(params, _MRM_KEYS, "map_review_marks")
    tail = "NOTHING was written."
    path = take(params, "image", required=True, kind=str)
    cam = get_object(take(params, "camera", required=True, kind=str))
    if cam.type != "CAMERA":
        raise MifOpError("'%s' is a %s, not a CAMERA. %s" % (cam.name, cam.type, tail))
    col = finite_floats(list(params.get("color", [1.0, 0.0, 0.0])), "color")
    tol = take_float(params, "tolerance", default=0.15)
    stride = take_int(params, "stride", default=1)
    margin = take_int(params, "margin", default=8)
    limit = take_int(params, "limit", default=20)
    if len(col) != 3 or not (0 < tol < 1) or not 1 <= stride <= 64 or not 0 <= margin <= 4096 or limit < 1:
        raise MifOpError("color is [r, g, b] 0-1, tolerance above 0 under 1, stride 1-64, margin 0-4096, limit 1 or "
                         "more. %s" % tail)
    if not os.path.isfile(path):
        raise MifOpError("image %r is not a file. %s" % (path, tail))
    # the crop path is checked before any image is loaded: _load_scaled makes and removes a datablock, and a refusal
    # after it should not be the first word on a path the caller could have been told about up front
    crop = take(params, "crop", kind=str)
    out_path, src = None, None
    if crop is not None:
        if not crop.lower().endswith(".png"):
            raise MifOpError("crop is a .png path. %s" % tail)
        out_path = abs_output_path(crop)
        check_output_path(crop, out_path, "cropped")
    rgba, w, h = _load_scaled(path, 1 << 20)
    rgb = rgba[..., :3]
    mask = np.all(np.abs(rgb - np.array(col)) <= tol, axis=2)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise MifOpError("no pixel of %s within %g lies in the image - check color and the mark. %s"
                         % (col, tol, tail))
    sc = bpy.context.scene
    frame = cam.data.view_frame(scene=sc)
    tr, br, bl, tl = (Vector(c) for c in frame)
    fw, fh = (br - bl).length, (tl - bl).length
    if fh <= 0 or abs((fw / fh) / (w / h) - 1.0) > 0.02:
        raise MifOpError("the image is %dx%d (aspect %.4f) and the camera's frame %.4f - render resolution and the "
                         "image do not match, so the marks would land elsewhere. %s" % (w, h, w / h, fw / fh, tail))
    if crop is not None:
        rp = take(params, "render", kind=str)
        if rp is not None:
            if not os.path.isfile(rp):
                raise MifOpError("render %r is not a file. %s" % (rp, tail))
            src, rw, rh = _load_scaled(rp, 1 << 20)
            if (rw, rh) != (w, h):
                raise MifOpError("render is %dx%d and the marked image %dx%d - they are not the same shot. %s"
                                 % (rw, rh, w, h, tail))
        else:
            src = rgba
    mw = cam.matrix_world
    rot = mw.to_3x3()
    ortho = cam.data.type == "ORTHO"
    origin0 = mw.translation.copy()
    dg = bpy.context.evaluated_depsgraph_get()
    pick = [(x, y) for x, y in zip(xs.tolist(), ys.tolist()) if x % stride == 0 and y % stride == 0]
    objs, mats, groups = {}, {}, {}
    misses = 0
    cache = {}
    for x, y in pick:
        u, v = (x + 0.5) / w, (y + 0.5) / h          # y counts from the bottom row, as Blender stores pixels
        loc = bl + (br - bl) * u + (tl - bl) * v
        if ortho:
            o = mw @ Vector((loc.x, loc.y, 0.0))
            d = rot @ Vector((0.0, 0.0, -1.0))
        else:
            o = origin0
            d = rot @ loc
        hit, _p, _n, idx, ob, _m = sc.ray_cast(dg, o, d.normalized())
        if not hit or ob is None:
            misses += 1
            continue
        objs[ob.name] = objs.get(ob.name, 0) + 1
        if ob.type != "MESH":
            continue
        if ob.name not in cache:
            ev = ob.evaluated_get(dg)
            same = len(ev.data.polygons) == len(ob.data.polygons)
            gnames = {g.index: g.name for g in ob.vertex_groups}
            cache[ob.name] = (ev.data, same, gnames)
        evd, same, gnames = cache[ob.name]
        if 0 <= idx < len(evd.polygons):
            mi = evd.polygons[idx].material_index
            slot = ob.material_slots[mi] if mi < len(ob.material_slots) else None
            mname = slot.material.name if slot is not None and slot.material is not None else "(none)"
            mats[(ob.name, mname)] = mats.get((ob.name, mname), 0) + 1
            if same and gnames:
                seen = set()
                for vi in ob.data.polygons[idx].vertices:
                    for ge in ob.data.vertices[vi].groups:
                        if ge.weight > 0 and ge.group in gnames:
                            seen.add(gnames[ge.group])
                for g in seen:
                    groups[(ob.name, g)] = groups.get((ob.name, g), 0) + 1
    hits = len(pick) - misses

    def table(d, keys):
        rows = sorted(d.items(), key=lambda kv: -kv[1])[:limit]
        return [dict(zip(keys, k if isinstance(k, tuple) else (k,)), pixels=n,
                     share=round(n / hits, 4) if hits else 0.0) for k, n in rows]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    out = {"image": path, "camera": cam.name, "size": [w, h], "markedPixels": int(len(xs)), "sampled": len(pick),
           "hits": hits, "misses": misses, "objects": table(objs, ("object",)),
           "materials": table(mats, ("object", "material")), "vertexGroups": table(groups, ("object", "group")),
           "box": [x0, h - 1 - y1, x1, h - 1 - y0]}
    if out_path is not None:
        cx0, cx1 = max(0, x0 - margin), min(w - 1, x1 + margin)
        cy0, cy1 = max(0, y0 - margin), min(h - 1, y1 + margin)
        part = np.ascontiguousarray(src[cy0:cy1 + 1, cx0:cx1 + 1, :], dtype=np.float32)
        img = bpy.data.images.new("mif_review_crop", cx1 - cx0 + 1, cy1 - cy0 + 1, alpha=True)
        try:
            img.pixels.foreach_set(part.ravel())
            img.filepath_raw = out_path
            img.file_format = "PNG"
            parent = os.path.dirname(out_path)
            if parent and not os.path.isdir(parent):
                os.makedirs(parent, exist_ok=True)
            img.save()
        finally:
            bpy.data.images.remove(img)
        out["crop"] = {"path": out_path, "box": [cx0, h - 1 - cy1, cx1, h - 1 - cy0],
                       "from": "render" if params.get("render") else "image"}
    return out


# --------------------------------------------------------------------------------------------- warp_to_reference

_WR_KEYS = ("object", "points", "views", "radius", "kernel", "symmetry", "mask", "tolerance", "shapeKey", "dryRun")
_WR_POINT_KEYS = ("name", "vertex", "group", "point", "mark", "target", "pixel", "view", "pixels")
_WR_VIEW_KEYS = ("name", "camera", "reference", "size")
_WR_MAX_HANDLES = 512


def _wr_frame(cam, sc, size=None):
    """The camera's frame corners (camera space): tr, br, bl, tl, on the plane z = -1.

    With `size` [w, h] the frame is the one the camera has at THAT picture size - its sensor fit, shift, lens and orthographic
    scale applied to that aspect (1.5.4: the camera's own projection matrix at w x h, square pixels), the scene's render
    resolution never read or touched. Without it, the scene's render settings make it (view_frame)."""
    if size is None:
        return [Vector(c) for c in cam.data.view_frame(scene=sc)]
    dg = bpy.context.evaluated_depsgraph_get()
    inv = cam.evaluated_get(dg).calc_matrix_camera(dg, x=int(size[0]), y=int(size[1]), scale_x=1.0, scale_y=1.0).inverted()
    out = []
    for nx, ny in ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)):
        v = inv @ Vector((nx, ny, -1.0, 1.0))
        p = v.xyz / v.w
        out.append(p * (1.0 / -p.z) if cam.data.type != "ORTHO" else Vector((p.x, p.y, -1.0)))
    return out


def _wr_ray(view, px):
    """World origin and unit direction of the ray through pixel px ([x, y] from the top-left, the pixel's centre)."""
    cam, (w, h), (_tr, br, bl, tl) = view["cam"], view["size"], view["frame"]
    u, v = (px[0] + 0.5) / w, 1.0 - (px[1] + 0.5) / h
    loc = bl + (br - bl) * u + (tl - bl) * v
    mw = cam.matrix_world
    rot = mw.to_3x3()
    if cam.data.type == "ORTHO":
        return mw @ Vector((loc.x, loc.y, 0.0)), (rot @ Vector((0.0, 0.0, -1.0))).normalized()
    return mw.translation.copy(), (rot @ loc).normalized()


def _wr_project(view, p_world):
    """Pixel [x, y] (top-left origin, pixel-index units) where a world point lands in the view, or None behind it."""
    cam, (w, h), (_tr, br, bl, tl) = view["cam"], view["size"], view["frame"]
    pc = cam.matrix_world.inverted() @ Vector(p_world)
    if cam.data.type != "ORTHO":
        if pc.z >= -1e-9:
            return None
        pc = pc * (bl.z / pc.z)
    u = (pc.x - bl.x) / (br.x - bl.x)
    v = (pc.y - bl.y) / (tl.y - bl.y)
    return [u * w - 0.5, (1.0 - v) * h - 0.5]


def _wr_kernel(kind, r, radius):
    """phi(r) for the field: Wendland C2 (compact, zero beyond radius) or the 3D thin-plate (biharmonic) r."""
    import numpy as np   # noqa: PLC0415
    if kind == "wendland":
        q = np.clip(r / radius, 0.0, 1.0)
        return (1.0 - q) ** 4 * (4.0 * q + 1.0)
    return r


def op_warp_to_reference(params):
    """Move a mesh so marked points land where a drawing (or a 3D target) puts them, with a smooth falloff.

    THE GAP (2026-12-06; found on a realistic animal head sculpt, where a chin and mouth change asked for about ten times
    with drawn corrections never landed): solve_camera_from_reference lines a camera up with the drawing,
    compare_to_reference scores the silhouette and map_review_marks says which part a mark covers, but nothing moved
    the surface to the drawing. An outside thin-plate-spline script did it by hand.

    params:
      object (str)        the mesh to move
      points (list)       1-64 pairs. The SOURCE is one of vertex (index), group (a vertex group: every vertex in it
                          a handle, moved by its weight so the weighted centre lands on the target), point ([x, y, z]
                          world) or mark ({view, pixel}: the first surface of the object under that pixel). The TARGET
                          is target ([x, y, z] world), pixel ([x, y] from the top-left) with view, or pixels
                          ([{view, pixel}, ...] in two or more views, triangulated). A pixel in one view moves the
                          source within the plane through it facing that camera, keeping its depth.
      views (list)        [{name, camera, reference | size}]: a solved view (solve_camera_from_reference apply) and
                          the picture its pixels count in, or its [w, h]
      radius (float)      the falloff, world units (default a quarter of the object's bounding diagonal): a vertex
                          farther than this from every handle does not move
      kernel              "wendland" (default; compact radial basis) or "thinPlate" (3D thin-plate spline r with an
                          affine part, faded to nothing at radius)
      symmetry            null, "X", "Y" or "Z" (object axis): every handle off the plane gets a mirrored twin, a
                          handle on it keeps that axis still, and the mirror pairs are measured after
      mask (str)          a vertex group: each vertex's move scales by its weight (outside it nothing moves)
      tolerance (float)   mm a vertex outside the falloff may move before outsideMoved.withinTolerance is false (0.01)
      shapeKey (str)      write into this shape key (made from the basis if missing) instead of the mesh; required
                          when the mesh has shape keys
      dryRun (bool)       report the predicted errors and moves, change nothing
    """
    reject_unknown(params, _WR_KEYS, "warp_to_reference")
    tail = "NOTHING was moved."
    obj = get_object(take(params, "object", required=True, kind=str))
    if obj.type != "MESH":
        raise MifOpError("'%s' is a %s, not a MESH. %s" % (obj.name, obj.type, tail))
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        raise MifOpError("'%s' has no vertices. %s" % (obj.name, tail))
    import numpy as np   # noqa: PLC0415
    from mathutils.kdtree import KDTree   # noqa: PLC0415
    sc = bpy.context.scene
    mpu = float(getattr(sc.unit_settings, "scale_length", 1.0) or 1.0)
    mm = mpu * 1000.0
    kernel = take(params, "kernel", default="wendland", kind=str)
    if kernel not in ("wendland", "thinPlate"):
        raise MifOpError("kernel is 'wendland' or 'thinPlate', got %r. %s" % (kernel, tail))
    sym = params.get("symmetry")
    if sym is not None and sym not in ("X", "Y", "Z"):
        raise MifOpError("symmetry is null, 'X', 'Y' or 'Z' (an object axis), got %r. %s" % (sym, tail))
    axis = "XYZ".index(sym) if sym else None
    tol_mm = take_float(params, "tolerance", default=0.01)
    if not tol_mm >= 0:
        raise MifOpError("tolerance is mm, 0 or more. %s" % tail)
    dry = take_bool(params, "dryRun", default=False)
    key_name = take(params, "shapeKey", kind=str)
    keys = me.shape_keys.key_blocks if me.shape_keys else None
    if keys and key_name is None:
        raise MifOpError("'%s' has shape keys (%s), so the base mesh is not what shows - pass shapeKey to write into "
                         "one. %s" % (obj.name, ", ".join(k.name for k in keys), tail))
    key = keys.get(key_name) if (keys and key_name) else None
    co = np.empty(n * 3, dtype=np.float64)
    (key.data if key is not None else me.vertices).foreach_get("co", co)
    co = co.reshape(n, 3)
    mw = obj.matrix_world
    M = np.array(mw, dtype=np.float64)
    Minv = np.array(mw.inverted(), dtype=np.float64)

    def to_world(p):
        return M[:3, :3] @ p + M[:3, 3]

    def to_local(p):
        return Minv[:3, :3] @ p + Minv[:3, 3]

    lo, hi = co.min(axis=0), co.max(axis=0)
    diag_local = float(np.linalg.norm(hi - lo)) or 1.0
    scale = float(np.cbrt(abs(np.linalg.det(M[:3, :3])))) or 1.0       # world units per local unit (uniform part)
    radius_w = take_float(params, "radius", default=None)
    if radius_w is None:
        radius_w = diag_local * scale / 4.0
    if not radius_w > 0:
        raise MifOpError("radius is a world distance above 0. %s" % tail)
    radius = radius_w / scale

    # ---- views
    views = {}
    raw_views = params.get("views") or []
    if not isinstance(raw_views, list) or len(raw_views) > 12:
        raise MifOpError("views is a list of up to 12 {name, camera, reference | size}. %s" % tail)
    for i, v in enumerate(raw_views):
        if not isinstance(v, dict):
            raise MifOpError("views[%d] is {name, camera, reference | size}. %s" % (i, tail))
        extra = sorted(k for k in v if k not in _WR_VIEW_KEYS)
        if extra:
            raise MifOpError("views[%d] takes %s; %s is not one. %s" % (i, ", ".join(_WR_VIEW_KEYS), ", ".join(extra),
                                                                       tail))
        name = str(v.get("name") or v.get("camera") or "view%d" % i)
        cam = bpy.data.objects.get(str(v.get("camera") or ""))
        if cam is None or cam.type != "CAMERA":
            raise MifOpError("views[%d].camera %r is not a camera in the file - solve one with "
                             "solve_camera_from_reference apply. %s" % (i, v.get("camera"), tail))
        if v.get("size") is not None:
            sz = finite_floats(list(v["size"]), "size")
            if len(sz) != 2 or min(sz) < 1:
                raise MifOpError("views[%d].size is [w, h] pixels. %s" % (i, tail))
            w, h = int(sz[0]), int(sz[1])
        elif isinstance(v.get("reference"), str):
            p = bpy.path.abspath(v["reference"])
            if not os.path.isfile(p):
                raise MifOpError("views[%d].reference '%s' does not exist. %s" % (i, p, tail))
            img = bpy.data.images.load(p)
            try:
                w, h = int(img.size[0]), int(img.size[1])
            finally:
                bpy.data.images.remove(img)
        else:
            raise MifOpError("views[%d] needs reference (the picture its pixels count in) or size [w, h]. %s"
                             % (i, tail))
        # EACH VIEW'S FRAME IS COMPUTED FROM ITS OWN PICTURE (1.5.4): a model sheet's views have different aspects (front
        # 216x305, side 171x339) and the one scene resolution refused every pair of them. The scene is not read or touched.
        if w <= 0 or h <= 0:
            raise MifOpError("view %s is %dx%d - a picture has pixels. %s" % (name, w, h, tail))
        frame = _wr_frame(cam, sc, (w, h))
        views[name] = {"name": name, "cam": cam, "size": (w, h), "frame": frame}

    def view_of(label, vname):
        if vname not in views:
            raise MifOpError("%s names view %r; views holds %s. %s" % (label, vname, sorted(views) or "none", tail))
        return views[vname]

    def pix(label, val):
        p = finite_floats(list(val), label) if isinstance(val, (list, tuple)) else []
        if len(p) != 2:
            raise MifOpError("%s is [x, y] pixels from the top-left. %s" % (label, tail))
        return p

    # ---- mask
    weights = np.ones(n)
    mask_name = take(params, "mask", kind=str)
    gmap = {g.name: g.index for g in obj.vertex_groups}

    def group_weights(gname, label):
        if gname not in gmap:
            raise MifOpError("%s %r is not a vertex group of %s (%s). %s" % (label, gname, obj.name,
                                                                           ", ".join(sorted(gmap)) or "none", tail))
        gi = gmap[gname]
        wts = np.zeros(n)
        for vtx in me.vertices:
            for ge in vtx.groups:
                if ge.group == gi:
                    wts[vtx.index] = ge.weight
        return wts
    if mask_name is not None:
        weights = group_weights(mask_name, "mask")

    # ---- points
    pts = params.get("points")
    if not isinstance(pts, list) or not 1 <= len(pts) <= 64:
        raise MifOpError("points is a list of 1-64 {vertex | group | point | mark, target | pixel+view | pixels}. %s"
                         % tail)
    dg = bpy.context.evaluated_depsgraph_get()
    rows = []
    for i, pt in enumerate(pts):
        lab = "points[%d]" % i
        if not isinstance(pt, dict):
            raise MifOpError("%s is a {source, target} dict. %s" % (lab, tail))
        extra = sorted(k for k in pt if k not in _WR_POINT_KEYS)
        if extra:
            raise MifOpError("%s takes %s; %s is not one. %s" % (lab, ", ".join(_WR_POINT_KEYS), ", ".join(extra),
                                                                tail))
        srcs = [k for k in ("vertex", "group", "point", "mark") if pt.get(k) is not None]
        tgts = [k for k in ("target", "pixel", "pixels") if pt.get(k) is not None]
        if len(srcs) != 1 or len(tgts) != 1:
            raise MifOpError("%s needs exactly one source (vertex, group, point or mark) and one target (target, "
                             "pixel with view, or pixels); it has %s and %s. %s"
                             % (lab, srcs or "no source", tgts or "no target", tail))
        row = {"name": str(pt.get("name") or "p%d" % i), "source": srcs[0]}
        if srcs[0] == "vertex":
            vi = finite_int(pt["vertex"], "vertex")
            if not 0 <= vi < n:
                raise MifOpError("%s vertex %d is not in 0-%d. %s" % (lab, vi, n - 1, tail))
            row["idx"], row["w"], row["c"] = np.array([vi]), np.array([1.0]), co[vi].copy()
        elif srcs[0] == "group":
            gw = group_weights(str(pt["group"]), lab + " group")
            idx = np.nonzero(gw > 0)[0]
            if not len(idx):
                raise MifOpError("%s group %r holds no vertex with weight. %s" % (lab, pt["group"], tail))
            if len(idx) > _WR_MAX_HANDLES // 2:
                raise MifOpError("%s group %r holds %d vertices; a group handle takes at most %d - pass a smaller "
                                 "group, or a vertex or point at its centre. %s"
                                 % (lab, pt["group"], len(idx), _WR_MAX_HANDLES // 2, tail))
            wv = gw[idx]
            row["idx"], row["w"] = idx, wv
            row["c"] = (co[idx] * wv[:, None]).sum(axis=0) / wv.sum()
        elif srcs[0] == "point":
            p = finite_floats(list(pt["point"]), "point")
            if len(p) != 3:
                raise MifOpError("%s point is [x, y, z] world. %s" % (lab, tail))
            row["idx"], row["c"] = None, to_local(np.array(p))
        else:
            mk = pt["mark"]
            if not isinstance(mk, dict) or set(mk) - {"view", "pixel"}:
                raise MifOpError("%s mark is {view, pixel}. %s" % (lab, tail))
            vw = view_of(lab + " mark", mk.get("view"))
            o, d = _wr_ray(vw, pix(lab + " mark.pixel", mk.get("pixel")))
            ol, dl = mw.inverted() @ o, (mw.inverted().to_3x3() @ d).normalized()
            hit, loc, _nrm, _fi = obj.ray_cast(ol, dl, depsgraph=dg)
            if not hit:
                raise MifOpError("%s mark %s in view %s misses %s. %s" % (lab, mk.get("pixel"), vw["name"],
                                                                       obj.name, tail))
            row["idx"], row["c"] = None, np.array(loc[:])
        c_w = to_world(row["c"])
        # target, world
        if tgts[0] == "target":
            t = finite_floats(list(pt["target"]), "target")
            if len(t) != 3:
                raise MifOpError("%s target is [x, y, z] world. %s" % (lab, tail))
            row["t_w"], row["obs"] = np.array(t), []
        else:
            obs = ([{"view": pt.get("view"), "pixel": pt["pixel"]}] if tgts[0] == "pixel" else pt["pixels"])
            if not isinstance(obs, list) or not obs or (tgts[0] == "pixels" and len(obs) < 2):
                raise MifOpError("%s pixels is [{view, pixel}, ...] in two or more views (one view is pixel with "
                                 "view). %s" % (lab, tail))
            row["obs"] = []
            A, b = np.zeros((3, 3)), np.zeros(3)
            for j, ob in enumerate(obs):
                if not isinstance(ob, dict) or set(ob) - {"view", "pixel"}:
                    raise MifOpError("%s pixels[%d] is {view, pixel}. %s" % (lab, j, tail))
                vw = view_of(lab, ob.get("view"))
                px = pix(lab + " pixel", ob.get("pixel"))
                o, d = _wr_ray(vw, px)
                o, d = np.array(o[:]), np.array(d[:])
                row["obs"].append((vw, px, o, d))
                P = np.eye(3) - np.outer(d, d)
                A += P
                b += P @ o
            on_sym = axis is not None and abs(row["c"][axis]) <= 1e-5 * diag_local
            if len(obs) == 1:
                vw, px, o, d = row["obs"][0]
                fwd = np.array((vw["cam"].matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0)))[:])
                cons = [(fwd, float(fwd @ c_w))]                    # the plane through the source facing the camera
                if on_sym:
                    nrm = Minv[axis, :3]
                    nn = nrm / (np.linalg.norm(nrm) or 1.0)
                    if abs(float(nn @ fwd)) > 0.999:
                        cons = []                                   # looking along the axis: the plane sets the depth
                    cons.append((nrm, -float(Minv[axis, 3])))
                    row["onSymmetryPlane"] = True
                K_ = np.zeros((3 + len(cons), 3 + len(cons)))
                K_[:3, :3] = A
                rhs_ = np.zeros(3 + len(cons))
                rhs_[:3] = b
                for ci, (nv, val) in enumerate(cons):
                    K_[:3, 3 + ci], K_[3 + ci, :3], rhs_[3 + ci] = nv, nv, val
                row["t_w"] = np.linalg.solve(K_, rhs_)[:3]
            else:
                if np.linalg.cond(A) > 1e8:
                    raise MifOpError("%s views look along one line, so they cannot place the target in depth - use "
                                     "views from different sides. %s" % (lab, tail))
                if on_sym:
                    # A POINT ON THE SYMMETRY PLANE IS TRIANGULATED ON IT (FOUND 2026-12-06): solved cameras a fraction
                    # of a degree apart put the free answer ~1 mm off the plane, and dropping that afterwards cost
                    # the chin a pixel in each view. The least-squares point WITH the plane as a constraint costs the
                    # fewest pixels symmetry allows.
                    nrm, off = Minv[axis, :3], Minv[axis, 3]
                    K_ = np.zeros((4, 4))
                    K_[:3, :3], K_[:3, 3], K_[3, :3] = A, nrm, nrm
                    row["t_w"] = np.linalg.solve(K_, np.append(b, -off))[:3]
                    row["onSymmetryPlane"] = True
                else:
                    row["t_w"] = np.linalg.solve(A, b)
        row["t"] = to_local(row["t_w"])
        row["u"] = row["t"] - row["c"]
        rows.append(row)

    # ---- handles (local): position, displacement
    hc, hu, owner = [], [], []
    clamped = []
    for k, row in enumerate(rows):
        u = row["u"].copy()
        on_plane = axis is not None and abs(row["c"][axis]) <= 1e-5 * diag_local
        if on_plane and abs(u[axis]) > 1e-9 * diag_local:
            clamped.append({"point": row["name"], "axisMoveDroppedMm": round(float(u[axis]) * scale * mm, 4)})
            u[axis] = 0.0
            row["u"] = u
        if row["idx"] is not None:
            wv = row["w"]
            gain = wv.sum() / (wv * wv).sum()
            for vi, wt in zip(row["idx"], wv):
                hc.append(co[vi])
                hu.append(u * wt * gain)
                owner.append(k)
        else:
            hc.append(row["c"])
            hu.append(u)
            owner.append(k)
    hc, hu = np.array(hc), np.array(hu)
    mirrored = 0
    if axis is not None:
        flip = np.ones(3)
        flip[axis] = -1.0
        mc, mu = [], []
        for c, u in zip(hc, hu):
            if abs(c[axis]) <= 1e-5 * diag_local:
                continue
            c2 = c * flip
            if len(hc) and np.min(np.linalg.norm(hc - c2, axis=1)) <= 1e-5 * diag_local:
                continue                                            # the caller gave this side too
            mc.append(c2)
            mu.append(u * flip)
        if mc:
            hc, hu = np.vstack([hc, mc]), np.vstack([hu, mu])
            mirrored = len(mc)
    if len(hc) > _WR_MAX_HANDLES:
        raise MifOpError("%d handles (mirrored twins included) is over %d - use smaller groups. %s"
                         % (len(hc), _WR_MAX_HANDLES, tail))

    # ---- the field
    m = len(hc)
    rr = np.linalg.norm(hc[:, None, :] - hc[None, :, :], axis=2)
    K = _wr_kernel(kernel, rr, radius)
    if kernel == "thinPlate":
        Pm = np.hstack([np.ones((m, 1)), hc])
        A = np.zeros((m + 4, m + 4))
        A[:m, :m], A[:m, m:], A[m:, :m] = K, Pm, Pm.T
        rhs = np.vstack([hu, np.zeros((4, 3))])
    else:
        A, rhs = K + np.eye(m) * 1e-12, hu
    try:
        coef = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(A, rhs, rcond=None)[0]

    def field(X):
        out = np.zeros_like(X)
        dmin = np.full(len(X), np.inf)
        for s in range(0, len(X), 8192):
            Xs = X[s:s + 8192]
            r = np.linalg.norm(Xs[:, None, :] - hc[None, :, :], axis=2)
            dmin[s:s + 8192] = r.min(axis=1)
            if kernel == "thinPlate":
                d = _wr_kernel(kernel, r, radius) @ coef[:m] + np.hstack([np.ones((len(Xs), 1)), Xs]) @ coef[m:]
                q = np.clip(r.min(axis=1) / radius, 0.0, 1.0)
                d *= ((1.0 - q * q) ** 3)[:, None]                  # 1 at a handle, 0 at the radius, smooth
            else:
                d = _wr_kernel(kernel, r, radius) @ coef
            out[s:s + 8192] = d
        return out, dmin

    disp, dmin = field(co)
    disp *= weights[:, None]
    new = co + disp

    # ---- per-point error, before and after
    vtree = None
    report = []
    for row in rows:
        before_l = row["c"]
        if row["idx"] is not None:
            wv = row["w"]
            after_l = (new[row["idx"]] * wv[:, None]).sum(axis=0) / wv.sum()
        else:
            wt = 1.0
            if mask_name is not None:
                if vtree is None:
                    vtree = KDTree(n)
                    for i_, c in enumerate(co):
                        vtree.insert(c, i_)
                    vtree.balance()
                wt = float(weights[vtree.find(before_l)[1]])        # a point moves as the mask at its nearest vertex
            after_l = before_l + field(before_l[None, :])[0][0] * wt
        bw, aw = to_world(before_l), to_world(after_l)
        e = {"name": row["name"], "source": row["source"], **({"triangulatedOnSymmetryPlane": True}
                                                               if row.get("onSymmetryPlane") else {}),
             "sourceWorld": [round(float(x), 6) for x in bw], "targetWorld": [round(float(x), 6) for x in row["t_w"]],
             "errorMmBefore": round(float(np.linalg.norm(bw - row["t_w"])) * mm, 4),
             "errorMmAfter": round(float(np.linalg.norm(aw - row["t_w"])) * mm, 4)}
        if row["obs"]:
            pv = []
            for vw, px, _o, _d in row["obs"]:
                pb, pa, pt_ = _wr_project(vw, bw), _wr_project(vw, aw), _wr_project(vw, row["t_w"])
                pv.append({"view": vw["name"], "pixel": px,
                           "targetResidualPx": round(math.hypot(pt_[0] - px[0], pt_[1] - px[1]), 3) if pt_ else None,
                           "pxBefore": round(math.hypot(pb[0] - px[0], pb[1] - px[1]), 3) if pb else None,
                           "pxAfter": round(math.hypot(pa[0] - px[0], pa[1] - px[1]), 3) if pa else None,
                           "landedAt": [round(pa[0], 2), round(pa[1], 2)] if pa else None})
            e["views"] = pv
        report.append(e)

    move = np.linalg.norm(disp, axis=1) * scale * mm
    outside = dmin > radius
    out_move = move[outside]
    out_max = float(out_move.max()) if len(out_move) else 0.0
    inside = move > 1e-9
    res = {"object": obj.name, "kernel": kernel, "radius": round(radius_w, 6), "symmetry": sym,
           "handles": int(m), "mirroredHandles": mirrored, "mask": mask_name, "points": report,
           "maxErrorMmBefore": max(r["errorMmBefore"] for r in report),
           "maxErrorMmAfter": max(r["errorMmAfter"] for r in report),
           "moved": {"vertices": int(inside.sum()), "maxMm": round(float(move.max()), 4),
                     "meanMm": round(float(move[inside].mean()), 4) if inside.any() else 0.0},
           "outsideFalloff": {"vertices": int(outside.sum()), "maxMovedMm": round(out_max, 6),
                              "toleranceMm": tol_mm, "withinTolerance": out_max <= tol_mm},
           "mmPerUnit": mm, "dryRun": dry}
    pxs = [v["pxAfter"] for r in report for v in r.get("views", []) if v["pxAfter"] is not None]
    if pxs:
        res["maxPxAfter"] = round(max(pxs), 3)
        res["maxPxBefore"] = round(max(v["pxBefore"] for r in report for v in r.get("views", [])
                                       if v["pxBefore"] is not None), 3)
    resid = [(r["name"], v["view"], v["targetResidualPx"]) for r in report for v in r.get("views", [])
             if v.get("targetResidualPx") is not None]
    if resid:
        worst = max(resid, key=lambda t: t[2])
        res["maxTargetResidualPx"] = worst[2]
        if worst[2] > 2.0:
            res["viewsDisagree"] = (
                "the views' rays for %s miss each other: the nearest point to them all still sits %.1f px off its "
                "pixel in %s, so no move can land it in every view. The solved cameras disagree - re-solve them "
                "(solve_camera_from_reference views, a level sheet with searchDegrees [a, 0]) or move it by one "
                "view's pixel" % (worst[0], worst[2], worst[1]))
    if clamped:
        res["symmetryClamped"] = clamped
        res["symmetryNote"] = ("these points sit on the symmetry plane, so their move along %s was dropped to keep the "
                               "two sides matched" % sym)
    # mirror pairs measured after
    if axis is not None or n <= 200000:
        ax = axis if axis is not None else 0
        flip = np.ones(3)
        flip[ax] = -1.0
        tree = KDTree(n)
        for i_, c in enumerate(co):
            tree.insert(c, i_)
        tree.balance()
        eps = 1e-4 * diag_local
        pairs = []
        for i_, c in enumerate(co):
            _p, j, dist = tree.find(c * flip)
            if j is not None and dist <= eps:
                pairs.append((i_, j))
        if pairs:
            pi = np.array(pairs)
            err = np.linalg.norm(new[pi[:, 0]] * flip - new[pi[:, 1]], axis=1) * scale * mm
            sym_row = {"axis": "XYZ"[ax], "pairs": len(pairs), "unmatched": n - len(pairs),
                       "maxMirrorErrorMm": round(float(err.max()), 6)}
            if axis is not None:
                res["symmetryCheck"] = sym_row
            elif len(pairs) >= 0.95 * n and float(err.max()) > 0.01:
                res["symmetryWarning"] = ("%d of %d vertices mirror on X and this move breaks that by %.3f mm - pass "
                                          "symmetry 'X' to keep the sides matched" % (len(pairs), n, float(err.max())))
    if not dry:
        flat = new.astype(np.float32).ravel()
        if key_name is not None:
            if key is None:
                if not me.shape_keys:
                    obj.shape_key_add(name="Basis", from_mix=False)
                key = obj.shape_key_add(name=key_name, from_mix=False)
                res["shapeKeyCreated"] = True
            key.data.foreach_set("co", flat)
            res["shapeKey"] = key.name
        else:
            me.vertices.foreach_set("co", flat)
        me.update()
        back = np.empty(n * 3, dtype=np.float64)
        (key.data if key is not None else me.vertices).foreach_get("co", back)
        res["readBackMaxErrorMm"] = round(float(np.abs(back.reshape(n, 3) - new).max()) * scale * mm, 6)
        res["readBack"] = {"maxErrorMm": res["readBackMaxErrorMm"], "from": "shape key" if key is not None else "mesh"}
    res["wrote"] = not dry
    return res


OPS = {
    "solve_camera_from_reference": op_solve_camera_from_reference,
    "set_stereo": op_set_stereo,
    "preview_garment": op_preview_garment,
    "set_render_settings": op_set_render_settings,
    "render_still": op_render_still,
    "compare_to_reference": op_compare_to_reference,
    "map_review_marks": op_map_review_marks,
    "warp_to_reference": op_warp_to_reference,
    "render_info": op_render_info,
    "render_animation": op_render_animation,
    "render_status": op_render_status,
    "set_color_management": op_set_color_management,
    "compose_atlas": op_compose_atlas,
}
