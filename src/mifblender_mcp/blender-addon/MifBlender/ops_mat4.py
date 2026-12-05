"""Images edited as images, UDIM tiles, a node tree cleaned up, and Line Art and Freestyle line styles set (2026-11-29).

WHAT THIS IS FOR. An image could be made, loaded, packed, resized, baked into and measured, and none of the edits an
image editor makes between those steps had a typed call: an existing image's colour space, alpha mode, file or
generated size changed without wiring it into a material; levels, a hue shift or a blur; a flip, a turn, a crop or a
tile; a texture made tileable; its dominant colours read; a UDIM tile added to an image that already exists. Beside
them: a node tree cleaned of what never reaches its output, and the two line renderers' per-datablock settings - Line
Art's usage and masks on objects, materials and collections, and a Freestyle line style's modifiers.

UNITS. Pixels: an image's texels, (0, 0) bottom left, the order Image.pixels stores them; sizes are [width, height].
Colours as Image.pixels stores them: an 8-bit sRGB image holds its encoded 0-1 values, a float or Non-Color image its
linear ones. image_adjust and image_transform work on the stored values (what an image editor's levels and flips work
on, said in `workedOn`); image_make_seamless blends in linear light (an 8-bit sRGB image decoded and encoded back),
as bake_mip_chain averages, because a blend of encoded values darkens the seam. A Palette's colours are display (sRGB)
values: a float or linear image's colours are encoded before they go in.

THE DATA PATH. Pixels are read and written with foreach_get / foreach_set in numpy through ops_bakeplus' accessors
(_get_image, _pixels, _put_pixels: the one image reader the bake tools share), and every write is read back off the
image. An edit goes into the image itself unless imageName asks for a new one (a float buffer when the source is
float, its colour space copied, kept by a fake user). An image with a file that is edited in place is dirty in memory:
save_image writes it, reload_image would discard it. UDIM tiles are Image.tiles; a new tile's pixels come from
Blender's own Fill Tile (image.tile_fill under a context override naming the image), the one way a tile is given a
buffer. A node tree is reached through ops_nodes._tree - the address every node op takes. Line Art and line style
settings are written by their RNA names through ops_common.write_rna_property, every value snapshotted first and put
back on any refusal.
"""
import math

import bpy

from .ops_common import (colorspace_interop_ids, colorspace_names, colorspace_interop, colorspace_match, MifOpError, finite_float, finite_floats, finite_int, get_object, reject_unknown, rna_properties, rnd,
                         take, take_bool, take_float, take_int)


def _bp():
    from . import ops_bakeplus                                      # noqa: PLC0415 - op modules do not import each other at load
    return ops_bakeplus


def _np():
    import numpy as np                                               # noqa: PLC0415 - Blender ships numpy
    return np


def _r(x, n=6):
    return round(float(x), n)


_MAX_SIDE = 16384                       # design choice: create_image's own ceiling
_LETTERS = "RGBA"


def _sub_keys(raw, accepted, where, tail):
    """A nested dict's keys checked against its own list - the op's one reject_unknown reads its top-level keys."""
    bad = sorted(k for k in raw if k not in accepted)
    if bad:
        raise MifOpError("%s: unknown key(s) %s. Accepted: %s. %s" % (where, ", ".join(bad), ", ".join(accepted), tail))


def _channel_means(px):
    return {c: _r(float(px[..., k].mean()), 6) for k, c in enumerate(_LETTERS)}


def _new_name(params, src, suffix, tail):
    """imageName, checked (a new image is made) - or None (the edit goes into the source)."""
    raw = take(params, "imageName", default=None, kind=str)
    if raw is None:
        return None
    if not raw.strip():
        raise MifOpError("imageName is empty - leave it out to edit '%s' itself. %s" % (src.name, tail))
    if len(raw) > 63:
        raise MifOpError("imageName is %d characters; Blender keeps 63. %s" % (len(raw), tail))
    return raw


def _write_result(src, px, new_name):
    """Put px (h, w, 4) into src (resized when the size changed) or into a new image named new_name; read it back.
    Returns (image, reply fields)."""
    np = _np()
    h, w = px.shape[:2]
    out = {}
    if new_name is None:
        img = src
        if tuple(img.size) != (w, h):
            img.scale(w, h)
        out["image"] = img.name
        out["inPlace"] = True
    else:
        img = bpy.data.images.new(new_name, w, h, alpha=True, float_buffer=bool(src.is_float))
        try:
            img.colorspace_settings.name = src.colorspace_settings.name
        except TypeError:
            pass
        img.use_fake_user = True
        out.update({"image": img.name, "requestedName": new_name, "nameWasSuffixed": img.name != new_name,
                    "inPlace": False, "source": src.name})
    _bp()._put_pixels(img, px.astype(np.float32))
    back = _bp()._pixels(img)
    out["size"] = [int(img.size[0]), int(img.size[1])]
    out["meanAfter"] = _channel_means(back)
    out["dirty"] = bool(getattr(img, "is_dirty", False))
    return img, back, out


def _file_note(img, in_place):
    if in_place and img.source == "FILE" and img.filepath:
        return ("'%s' has a file: the edit is in memory until save_image writes it, and reload_image would discard it"
                % img.name)
    return "in memory; save_image writes it"


# ============================================================================== set_image_properties
SET_IMAGE_PROPERTIES_PARAMS = ("image", "colorspace", "alphaMode", "filepath", "generated", "displayAspect",
                               "halfFloat", "fakeUser", "viewAsRender", "discardUnsaved")
_GEN_KEYS = ("width", "height", "type", "color", "float")


def _image_row(img):
    row = {"image": img.name, "source": img.source, "size": [int(img.size[0]), int(img.size[1])],
           "colorSpace": img.colorspace_settings.name,
           "colorSpaceInteropId": colorspace_interop(img.colorspace_settings), "alphaMode": img.alpha_mode, "isFloat": bool(img.is_float),
           "filepath": img.filepath or None, "packed": bool(img.packed_file),
           "displayAspect": rnd(list(img.display_aspect)), "halfFloat": bool(img.use_half_precision),
           "fakeUser": bool(img.use_fake_user), "viewAsRender": bool(img.use_view_as_render), "users": int(img.users),
           "dirty": bool(getattr(img, "is_dirty", False))}
    if img.source == "GENERATED":
        row["generated"] = {"width": int(img.generated_width), "height": int(img.generated_height),
                            "type": img.generated_type, "color": rnd(list(img.generated_color)),
                            "float": bool(img.use_generated_float)}
    return row


def _enum_items(struct, prop):
    return [e.identifier for e in struct.bl_rna.properties[prop].enum_items]


def op_set_image_properties(params):
    """Change an existing image's settings - colour space, alpha mode, file, generated size and fill, display aspect,
    half float, fake user - without wiring it into a material, and read every one back.

    params:
      image (str)              required: an image in the file (list_images lists them)
      colorspace (str)         one of this build's colour spaces (sRGB, Non-Color, Linear ...)
      alphaMode (str)          STRAIGHT | PREMUL | CHANNEL_PACKED | NONE (this build's list)
      filepath (str)           point a FILE image at another file and reload it ('//' is relative to the .blend). The
                               file must exist and load; a packed image is refused (unpack it first)
      generated {width, height, type, color, float}   a GENERATED image's own settings: Blender regenerates its
                               pixels from them, so an image painted in memory needs discardUnsaved
      displayAspect [x, y]     the editor's pixel aspect, each 0.1-5000
      halfFloat (bool)         use_half_precision: a float image saved 16-bit
      fakeUser (bool)          kept with no users, by a purge and by a save of the .blend
      viewAsRender (bool)      draw it through the scene's view transform
      discardUnsaved (bool)    allow a generated change or a relink that throws away unsaved edits in memory
    Every value is checked before the first write. Reply: before and after (the image's settings read back), changed
    (the keys whose value moved).
    """
    reject_unknown(params, SET_IMAGE_PROPERTIES_PARAMS, "set_image_properties")
    tail = "NOTHING was changed."
    name = take(params, "image", required=True, kind=str)
    img = bpy.data.images.get(name)
    if img is None:
        known = sorted(i.name for i in bpy.data.images)[:25]
        raise MifOpError("no image named %r (images: %s). %s" % (name, ", ".join(known) or "none", tail))
    if img.type in ("RENDER_RESULT", "COMPOSITING"):
        raise MifOpError("'%s' is a %s image - Blender owns its settings. %s" % (img.name, img.type, tail))
    keys = [k for k in SET_IMAGE_PROPERTIES_PARAMS[1:-1] if params.get(k) is not None]
    if not keys:
        raise MifOpError("nothing to change - pass at least one of %s. %s"
                         % (", ".join(SET_IMAGE_PROPERTIES_PARAMS[1:-1]), tail))
    discard = take_bool(params, "discardUnsaved", default=False)
    plan = {}
    cs = take(params, "colorspace", default=None, kind=str)
    if cs is not None:
        # a name in any case, or (5.3+) an interop id such as 'data' or 'srgb_rec709_scene' (ops_common.colorspace_match)
        hit = colorspace_match(img.colorspace_settings, cs)
        if hit is None:
            ids = colorspace_interop_ids(img.colorspace_settings)
            raise MifOpError("'%s' is not a colour space on this Blender. Available: %s%s. %s"
                             % (cs, ", ".join(colorspace_names(img.colorspace_settings)),
                                "; or an interop id: %s" % ", ".join(ids) if ids else "", tail))
        plan["colorspace"] = hit
    am = take(params, "alphaMode", default=None, kind=str)
    if am is not None:
        modes = _enum_items(bpy.types.Image, "alpha_mode")
        want = {"PREMULTIPLIED": "PREMUL"}.get(am.upper(), am.upper())
        if want not in modes:
            raise MifOpError("alphaMode is one of %s, got %r. %s" % (", ".join(modes), am, tail))
        plan["alphaMode"] = want
    fp = take(params, "filepath", default=None, kind=str)
    if fp is not None:
        import os                                                   # noqa: PLC0415
        if img.source not in ("FILE", "SEQUENCE", "MOVIE"):
            raise MifOpError("'%s' is a %s image, not one read from a file - its pixels are not on disk to relink. %s"
                             % (img.name, img.source, tail))
        if img.packed_file:
            raise MifOpError("'%s' is packed into the .blend, so it reads the packed copy, not a file - unpack it "
                             "(manage_external_data UNPACK) before pointing it elsewhere. %s" % (img.name, tail))
        full = os.path.abspath(bpy.path.abspath(fp))
        if not fp.strip() or not os.path.isfile(full):
            raise MifOpError("no file at %r (read as %s). %s" % (fp, full, tail))
        if getattr(img, "is_dirty", False) and not discard:
            raise MifOpError("'%s' has unsaved edits in memory, which a relink throws away - save_image first, or pass "
                             "discardUnsaved: true. %s" % (img.name, tail))
        plan["filepath"] = fp
    gen = params.get("generated")
    if gen is not None:
        if not isinstance(gen, dict) or not gen:
            raise MifOpError("generated is {width, height, type, color, float}. %s" % tail)
        _sub_keys(gen, _GEN_KEYS, "generated", tail)
        if img.source != "GENERATED":
            raise MifOpError("'%s' is a %s image; generated settings belong to a GENERATED one (create_image makes "
                             "them). %s" % (img.name, img.source, tail))
        if getattr(img, "is_dirty", False) and not discard:
            raise MifOpError("'%s' has been painted or written in memory, and a change to its generated settings "
                             "regenerates every pixel - pass discardUnsaved: true to allow it. %s" % (img.name, tail))
        g = {}
        for k, attr in (("width", "generated_width"), ("height", "generated_height")):
            if gen.get(k) is not None:
                v = take_int(gen, k)
                if not 1 <= v <= _MAX_SIDE:
                    raise MifOpError("generated.%s is 1-%d pixels, got %r. %s" % (k, _MAX_SIDE, v, tail))
                g[attr] = v
        if gen.get("type") is not None:
            types = _enum_items(bpy.types.Image, "generated_type")
            t = str(gen["type"]).upper()
            if t not in types:
                raise MifOpError("generated.type is one of %s, got %r. %s" % (", ".join(types), gen["type"], tail))
            g["generated_type"] = t
        if gen.get("color") is not None:
            c = gen["color"]
            if not isinstance(c, (list, tuple)) or len(c) not in (3, 4) or any(isinstance(x, bool) for x in c):
                raise MifOpError("generated.color is [r, g, b] or [r, g, b, a], got %r. %s" % (c, tail))
            c = finite_floats(list(c), "generated.color")
            g["generated_color"] = c + [1.0] if len(c) == 3 else c
        if gen.get("float") is not None:
            g["use_generated_float"] = take_bool(gen, "float")
        plan["generated"] = g
    da = params.get("displayAspect")
    if da is not None:
        if not isinstance(da, (list, tuple)) or len(da) != 2:
            raise MifOpError("displayAspect is [x, y], got %r. %s" % (da, tail))
        da = finite_floats(list(da), "displayAspect")
        if any(not 0.1 <= v <= 5000.0 for v in da):
            raise MifOpError("displayAspect values are 0.1-5000, got %r. %s" % (da, tail))
        plan["displayAspect"] = da
    for key in ("halfFloat", "fakeUser", "viewAsRender"):
        if params.get(key) is not None:
            plan[key] = take_bool(params, key)

    before = _image_row(img)
    if "colorspace" in plan:
        img.colorspace_settings.name = plan["colorspace"]
    if "alphaMode" in plan:
        img.alpha_mode = plan["alphaMode"]
    if "displayAspect" in plan:
        img.display_aspect = plan["displayAspect"]
    if "halfFloat" in plan:
        img.use_half_precision = plan["halfFloat"]
    if "fakeUser" in plan:
        img.use_fake_user = plan["fakeUser"]
    if "viewAsRender" in plan:
        img.use_view_as_render = plan["viewAsRender"]
    for attr, v in (plan.get("generated") or {}).items():
        setattr(img, attr, v)
    relink = None
    if "filepath" in plan:
        old = img.filepath
        img.filepath = plan["filepath"]
        img.reload()
        w, h = img.size
        if w < 1 or h < 1:
            img.filepath = old
            img.reload()
            relink = {"loaded": False, "keptPath": old}
        else:
            relink = {"loaded": True, "size": [int(w), int(h)]}
    after = _image_row(img)
    changed = sorted(k for k in after if after[k] != before.get(k))
    out = {"image": img.name, "before": before, "after": after, "changed": changed, "asked": sorted(plan)}
    if relink is not None:
        out["relink"] = relink
        if not relink["loaded"]:
            out["relinkNote"] = ("Blender read no pixels from %r, so the image was pointed back at %r and reloaded"
                                 % (plan["filepath"], relink["keptPath"]))
    if "colorspace" in plan and img.users > 1:
        out["colorspaceNote"] = ("'%s' has %d users - the colour space applies everywhere it is used"
                                 % (img.name, img.users))
    return out


# ============================================================================== image_adjust
IMAGE_ADJUST_PARAMS = ("image", "imageName", "channels", "levels", "hsv", "invert", "threshold", "blur", "sharpen",
                       "wrap")
_LEVELS_KEYS = ("inBlack", "inWhite", "gamma", "outBlack", "outWhite")
_HSV_KEYS = ("hue", "saturation", "value")


def _rgb_to_hsv(np, rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.max(rgb, axis=-1)
    mn = np.min(rgb, axis=-1)
    d = mx - mn
    s = np.where(mx > 0.0, d / np.where(mx > 0.0, mx, 1.0), 0.0)
    safe = np.where(d > 0.0, d, 1.0)
    rc, gc, bc = (mx - r) / safe, (mx - g) / safe, (mx - b) / safe
    h = np.where(r == mx, bc - gc, np.where(g == mx, 2.0 + rc - bc, 4.0 + gc - rc))
    h = np.where(d > 0.0, (h / 6.0) % 1.0, 0.0)
    return h, s, mx


def _hsv_to_rgb(np, h, s, v):
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f))
    i = i.astype(int) % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def _gauss(np, a, sigma, wrap):
    """Separable Gaussian blur of (h, w, c) by sigma pixels, the edges wrapped (a tiling map) or clamped."""
    rad = max(1, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= k.sum()
    mode = "wrap" if wrap else "edge"
    out = a
    for axis in (0, 1):
        pad = [(0, 0)] * 3
        pad[axis] = (rad, rad)
        p = np.pad(out, pad, mode=mode)
        n = out.shape[axis]
        acc = np.zeros_like(out)
        for j, wgt in enumerate(k):
            sl = [slice(None)] * 3
            sl[axis] = slice(j, j + n)
            acc += wgt * p[tuple(sl)]
        out = acc
    return out


def op_image_adjust(params):
    """Adjust an image's pixels - levels and gamma, hue / saturation / value, invert, threshold, blur and sharpen - in
    place or into a new image, and read the result back.

    params:
      image (str)            required: an image in the file, not tiled
      imageName (str)        write a new image of that name instead of changing `image`
      channels (str)         which channels levels, invert, threshold, blur and sharpen touch: letters of RGBA
                             (default RGB). hsv always works on R, G and B together
      levels {inBlack, inWhite, gamma, outBlack, outWhite}   out = outBlack + (outWhite - outBlack) x
                             clamp((v - inBlack) / (inWhite - inBlack))^(1 / gamma); defaults 0, 1, 1, 0, 1
      hsv {hue, saturation, value}   hue a turn in degrees (-180 to 180), saturation and value factors (0-10)
      invert (bool)          1 - v
      threshold (float)      0-1: v at or above it becomes 1, below it 0
      blur (float)           a Gaussian blur, sigma in pixels (0.1-32)
      sharpen (float)        unsharp mask amount 0-10: v + amount x (v - a 1-pixel blur of v)
      wrap (bool)            blur and sharpen wrap across the edges (a tiling texture) instead of clamping
    Applied in that order: levels, hsv, invert, threshold, blur, sharpen. Works on the stored values (an 8-bit sRGB
    image's encoded ones), clamped to 0-1 on an 8-bit image and at 0 on a float one. Reply: meanBefore, meanAfter (read
    back), changedTexels, steps, workedOn.
    """
    reject_unknown(params, IMAGE_ADJUST_PARAMS, "image_adjust")
    tail = "NOTHING was changed."
    np = _np()
    src = _bp()._get_image(take(params, "image", required=True, kind=str), tail)
    new_name = _new_name(params, src, "adjust", tail)
    chans = str(take(params, "channels", default="RGB", kind=str)).upper()
    if not chans or any(c not in _LETTERS for c in chans) or len(set(chans)) != len(chans):
        raise MifOpError("channels is letters of RGBA, each once (RGB, A, RGBA ...), got %r. %s"
                         % (params.get("channels"), tail))
    idx = [_LETTERS.index(c) for c in chans]
    steps = []
    lv = params.get("levels")
    if lv is not None:
        if not isinstance(lv, dict) or not lv:
            raise MifOpError("levels is {inBlack, inWhite, gamma, outBlack, outWhite}. %s" % tail)
        _sub_keys(lv, _LEVELS_KEYS, "levels", tail)
        ib = take_float(lv, "inBlack", default=0.0)
        iw = take_float(lv, "inWhite", default=1.0)
        gm = take_float(lv, "gamma", default=1.0)
        ob = take_float(lv, "outBlack", default=0.0)
        ow = take_float(lv, "outWhite", default=1.0)
        if not iw > ib:
            raise MifOpError("levels inWhite (%g) must be above inBlack (%g). %s" % (iw, ib, tail))
        if not 0.01 <= gm <= 10.0:
            raise MifOpError("levels gamma is 0.01-10, got %g. %s" % (gm, tail))
        steps.append(("levels", (ib, iw, gm, ob, ow)))
    hsv = params.get("hsv")
    if hsv is not None:
        if not isinstance(hsv, dict) or not hsv:
            raise MifOpError("hsv is {hue, saturation, value}. %s" % tail)
        _sub_keys(hsv, _HSV_KEYS, "hsv", tail)
        hue = take_float(hsv, "hue", default=0.0)
        sat = take_float(hsv, "saturation", default=1.0)
        val = take_float(hsv, "value", default=1.0)
        if not -180.0 <= hue <= 180.0:
            raise MifOpError("hsv hue is a turn in degrees, -180 to 180, got %g. %s" % (hue, tail))
        for k, v in (("saturation", sat), ("value", val)):
            if not 0.0 <= v <= 10.0:
                raise MifOpError("hsv %s is a factor 0-10, got %g. %s" % (k, v, tail))
        steps.append(("hsv", (hue, sat, val)))
    if take_bool(params, "invert", default=False):
        steps.append(("invert", None))
    th = take_float(params, "threshold", default=None)
    if th is not None:
        if not 0.0 <= th <= 1.0:
            raise MifOpError("threshold is 0-1, got %g. %s" % (th, tail))
        steps.append(("threshold", th))
    bl = take_float(params, "blur", default=None)
    if bl is not None:
        if not 0.1 <= bl <= 32.0:
            raise MifOpError("blur is a sigma in pixels, 0.1-32, got %g. %s" % (bl, tail))
        steps.append(("blur", bl))
    sh = take_float(params, "sharpen", default=None)
    if sh is not None:
        if not 0.0 < sh <= 10.0:
            raise MifOpError("sharpen is an amount above 0, up to 10, got %g. %s" % (sh, tail))
        steps.append(("sharpen", sh))
    wrap = take_bool(params, "wrap", default=False)
    if not steps:
        raise MifOpError("nothing to do - pass levels, hsv, invert (true), threshold, blur or sharpen. %s" % tail)

    px = _bp()._pixels(src).astype(np.float64)
    before = px.copy()
    for kind, arg in steps:
        if kind == "levels":
            ib, iw, gm, ob, ow = arg
            v = np.clip((px[..., idx] - ib) / (iw - ib), 0.0, 1.0) ** (1.0 / gm)
            px[..., idx] = ob + (ow - ob) * v
        elif kind == "hsv":
            hue, sat, val = arg
            h, s, v = _rgb_to_hsv(np, np.clip(px[..., :3], 0.0, None))
            h = (h + hue / 360.0) % 1.0
            px[..., :3] = _hsv_to_rgb(np, h, np.clip(s * sat, 0.0, 1.0), v * val)
        elif kind == "invert":
            px[..., idx] = 1.0 - px[..., idx]
        elif kind == "threshold":
            px[..., idx] = np.where(px[..., idx] >= arg, 1.0, 0.0)
        elif kind == "blur":
            px[..., idx] = _gauss(np, px[..., idx], arg, wrap)
        elif kind == "sharpen":
            soft = _gauss(np, px[..., idx], 1.0, wrap)
            px[..., idx] = px[..., idx] + arg * (px[..., idx] - soft)
    px = np.clip(px, 0.0, None) if src.is_float else np.clip(px, 0.0, 1.0)
    img, back, out = _write_result(src, px, new_name)
    step = 1e-6 if img.is_float else 0.5 / 255.0
    changed = int(np.any(np.abs(back.astype(np.float64) - before) > step, axis=-1).sum())
    out.update({"meanBefore": _channel_means(before), "changedTexels": changed,
                "texels": int(before.shape[0] * before.shape[1]), "channels": chans,
                "steps": [k for k, _a in steps], "wrap": wrap if any(k in ("blur", "sharpen") for k, _a in steps) else None,
                "workedOn": "the stored values (8-bit sRGB images as encoded)" if _bp()._encoded_srgb(src)
                else "the stored values (linear)", "note": _file_note(img, out["inPlace"])})
    return out


# ============================================================================== image_transform
IMAGE_TRANSFORM_PARAMS = ("image", "imageName", "crop", "rotate", "flipX", "flipY", "offset", "tile")


def _int_list(raw, n, key, tail):
    if not isinstance(raw, (list, tuple)) or len(raw) != n or any(isinstance(v, bool) for v in raw):
        raise MifOpError("%s takes %d whole numbers, got %r. %s" % (key, n, raw, tail))
    out = []
    for v in raw:
        f = finite_float(v, key)
        if not float(f).is_integer():
            raise MifOpError("%s takes whole pixels, got %r. %s" % (key, raw, tail))
        out.append(int(f))
    return out


def op_image_transform(params):
    """Flip, turn, crop, offset with wrap-around or tile-repeat an image, in place or into a new image.

    params:
      image (str)        required: an image in the file, not tiled
      imageName (str)    write a new image of that name instead of changing `image`
      crop [x, y, w, h]  keep the w x h pixels from (x, y), bottom left - inside the image
      rotate (int)       90, 180 or 270 degrees counter-clockwise as the image is viewed (90 and 270 swap the sides)
      flipX (bool)       mirror left to right
      flipY (bool)       mirror top to bottom
      offset [dx, dy]    move the pixels right by dx and up by dy, wrapping round (an image's tiling seam moved into
                         view)
      tile [nx, ny]      repeat it nx times across and ny up (each 1-16), the result nx x ny times the size
    Applied in that order: crop, rotate, flipX, flipY, offset, tile; at least one. The result is at most 16384 a side.
    Pixels are moved as stored, never resampled. Reply: sizeBefore, size, steps, meanBefore and meanAfter (equal but
    for crop and tile), corners: where each corner pixel of the result came from in the source.
    """
    reject_unknown(params, IMAGE_TRANSFORM_PARAMS, "image_transform")
    tail = "NOTHING was changed."
    np = _np()
    src = _bp()._get_image(take(params, "image", required=True, kind=str), tail)
    new_name = _new_name(params, src, "transform", tail)
    w, h = int(src.size[0]), int(src.size[1])
    steps = []
    cw, ch = w, h
    if params.get("crop") is not None:
        x, y, ww, hh = _int_list(params["crop"], 4, "crop", tail)
        if ww < 1 or hh < 1 or x < 0 or y < 0 or x + ww > w or y + hh > h:
            raise MifOpError("crop [%d, %d, %d, %d] is not inside the %d x %d image. %s" % (x, y, ww, hh, w, h, tail))
        steps.append(("crop", (x, y, ww, hh)))
        cw, ch = ww, hh
    if params.get("rotate") is not None:
        rot = take_int(params, "rotate")
        if rot not in (90, 180, 270):
            raise MifOpError("rotate is 90, 180 or 270 (degrees counter-clockwise), got %r. %s" % (rot, tail))
        steps.append(("rotate", rot))
        if rot != 180:
            cw, ch = ch, cw
    for key in ("flipX", "flipY"):
        if take_bool(params, key, default=False):
            steps.append((key, None))
    if params.get("offset") is not None:
        dx, dy = _int_list(params["offset"], 2, "offset", tail)
        steps.append(("offset", (dx, dy)))
    if params.get("tile") is not None:
        nx, ny = _int_list(params["tile"], 2, "tile", tail)
        if not (1 <= nx <= 16 and 1 <= ny <= 16):
            raise MifOpError("tile is [nx, ny], each 1-16, got %r. %s" % (params["tile"], tail))
        steps.append(("tile", (nx, ny)))
        cw, ch = cw * nx, ch * ny
    if not steps:
        raise MifOpError("nothing to do - pass crop, rotate, flipX, flipY, offset or tile. %s" % tail)
    if cw > _MAX_SIDE or ch > _MAX_SIDE:
        raise MifOpError("the result would be %d x %d; the most is %d a side. %s" % (cw, ch, _MAX_SIDE, tail))

    px = _bp()._pixels(src)
    before = px
    # the source coordinate of every result pixel, carried through the same steps - the corners' provenance
    ys, xs = np.mgrid[0:h, 0:w]
    coord = np.stack([xs, ys], axis=-1)
    for kind, arg in steps:
        if kind == "crop":
            x, y, ww, hh = arg
            px, coord = px[y:y + hh, x:x + ww], coord[y:y + hh, x:x + ww]
        elif kind == "rotate":
            # counter-clockwise as viewed (row 0 is the bottom): new[y', x'] = old[H - 1 - x', y'] for 90
            k = arg // 90
            for _i in range(k):
                px = px.transpose(1, 0, 2)[:, ::-1]
                coord = coord.transpose(1, 0, 2)[:, ::-1]
        elif kind == "flipX":
            px, coord = px[:, ::-1], coord[:, ::-1]
        elif kind == "flipY":
            px, coord = px[::-1], coord[::-1]
        elif kind == "offset":
            dx, dy = arg
            px, coord = np.roll(px, (dy, dx), axis=(0, 1)), np.roll(coord, (dy, dx), axis=(0, 1))
        elif kind == "tile":
            nx, ny = arg
            px, coord = np.tile(px, (ny, nx, 1)), np.tile(coord, (ny, nx, 1))
    px = np.ascontiguousarray(px)
    img, back, out = _write_result(src, px, new_name)
    rh, rw = px.shape[:2]
    corners = {name: [int(v) for v in coord[cy, cx]] for name, (cx, cy) in
               (("bottomLeft", (0, 0)), ("bottomRight", (rw - 1, 0)), ("topLeft", (0, rh - 1)),
                ("topRight", (rw - 1, rh - 1)))}
    out.update({"sizeBefore": [w, h], "steps": [k for k, _a in steps], "meanBefore": _channel_means(before),
                "corners": corners, "cornersNote": "each result corner's source pixel [x, y], (0, 0) bottom left",
                "note": _file_note(img, out["inPlace"])})
    return out


# ============================================================================== image_make_seamless
IMAGE_MAKE_SEAMLESS_PARAMS = ("image", "imageName", "method", "blend")


def _tiling(np, a):
    c3 = a[:, :, :3]
    wx = float(np.mean(np.abs(c3[:, -1] - c3[:, 0])))
    ix = float(np.mean(np.abs(c3[:, 1:] - c3[:, :-1])))
    wy = float(np.mean(np.abs(c3[-1] - c3[0])))
    iy = float(np.mean(np.abs(c3[1:] - c3[:-1])))
    rx = wx / ix if ix > 1e-9 else (0.0 if wx < 1e-9 else None)
    ry = wy / iy if iy > 1e-9 else (0.0 if wy < 1e-9 else None)
    return {"wrapDiffX": _r(wx), "insideDiffX": _r(ix), "wrapDiffY": _r(wy), "insideDiffY": _r(iy),
            "ratioX": _r(rx, 4) if rx is not None else None, "ratioY": _r(ry, 4) if ry is not None else None,
            "tilesX": rx is not None and rx <= 2.0, "tilesY": ry is not None and ry <= 2.0}


def _smoothstep(np, e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def op_image_make_seamless(params):
    """Make a texture tile without a seam - its half-offset copy blended in toward the edges, or mirrored into a 2 x 2
    sheet - and measure the seam before and after.

    params:
      image (str)        required: an image in the file, not tiled, at least 4 x 4
      imageName (str)    write a new image of that name instead of changing `image`
      method (str)       OFFSET_BLEND (default): along each axis in turn the image is blended with itself moved by
                         half its size, the moved copy weighted 1 at the edges falling to 0 by `blend` of the way to
                         the centre (smoothstep), so the edges are the copy's interior and meet across the wrap.
                         MIRROR: the image beside its mirror images, a 2 x 2 sheet twice the size that tiles exactly
      blend (float)      OFFSET_BLEND: 0.05-1, how far from the edges toward the centre the blend reaches (default
                         0.5)
    Blended in linear light (an 8-bit sRGB image decoded and encoded back). Reply: tilingBefore and tilingAfter (the
    mean step across the wrap beside the mean step between neighbours, per axis, and their ratio - image_stats'
    tiling check, about 1 tiles), size, method.
    """
    reject_unknown(params, IMAGE_MAKE_SEAMLESS_PARAMS, "image_make_seamless")
    tail = "NOTHING was changed."
    np = _np()
    bp = _bp()
    src = bp._get_image(take(params, "image", required=True, kind=str), tail)
    new_name = _new_name(params, src, "seamless", tail)
    w, h = int(src.size[0]), int(src.size[1])
    if w < 4 or h < 4:
        raise MifOpError("'%s' is %d x %d; a seam needs at least 4 x 4 pixels. %s" % (src.name, w, h, tail))
    method = str(take(params, "method", default="OFFSET_BLEND", kind=str)).upper()
    if method not in ("OFFSET_BLEND", "MIRROR"):
        raise MifOpError("method is OFFSET_BLEND or MIRROR, got %r. %s" % (params.get("method"), tail))
    blend = take_float(params, "blend", default=None)
    if blend is not None and method != "OFFSET_BLEND":
        raise MifOpError("blend is OFFSET_BLEND's - MIRROR has no blend. %s" % tail)
    blend = 0.5 if blend is None else blend
    if not 0.05 <= blend <= 1.0:
        raise MifOpError("blend is 0.05-1, got %g. %s" % (blend, tail))
    if method == "MIRROR" and (2 * w > _MAX_SIDE or 2 * h > _MAX_SIDE):
        raise MifOpError("MIRROR doubles the size to %d x %d; the most is %d a side. %s"
                         % (2 * w, 2 * h, _MAX_SIDE, tail))
    enc = bp._encoded_srgb(src)
    px = bp._pixels(src).astype(np.float64)
    t_before = _tiling(np, px)
    lin = px.copy()
    if enc:
        lin[..., :3] = bp._srgb_to_linear(np, lin[..., :3])
    if method == "MIRROR":
        top = np.concatenate([lin, lin[:, ::-1]], axis=1)
        res = np.concatenate([top, top[::-1]], axis=0)
    else:
        res = lin
        for axis, n in ((1, w), (0, h)):
            moved = np.roll(res, n // 2, axis=axis)
            pos = np.arange(n, dtype=np.float64)
            half = (n - 1) / 2.0
            d = np.abs(pos - half) / half                            # 1 at both edges, 0 at the centre
            wgt = _smoothstep(np, 1.0 - blend, 1.0, d)
            shape = [1, 1, 1]
            shape[axis] = n
            wgt = wgt.reshape(shape)
            res = res * (1.0 - wgt) + moved * wgt
    if enc:
        res[..., :3] = bp._linear_to_srgb(np, res[..., :3])
    res = np.clip(res, 0.0, None) if src.is_float else np.clip(res, 0.0, 1.0)
    img, back, out = _write_result(src, res, new_name)
    out.update({"method": method, "blend": blend if method == "OFFSET_BLEND" else None, "sizeBefore": [w, h],
                "tilingBefore": t_before, "tilingAfter": _tiling(np, back.astype(np.float64)),
                "blendedIn": "linear light (8-bit sRGB decoded, encoded back)" if enc else "the stored values",
                "note": _file_note(img, out["inPlace"])})
    return out


# ============================================================================== image_palette
IMAGE_PALETTE_PARAMS = ("image", "count", "sample", "minAlpha", "palette")


def _kmeans(np, data, k, iters=24):
    """Lloyd's k-means from a k-means++ start with a fixed seed (the same image gives the same colours every call)."""
    rng = np.random.RandomState(0)
    n = data.shape[0]
    centres = [data[rng.randint(n)]]
    d2 = ((data - centres[0]) ** 2).sum(axis=1)
    for _i in range(1, k):
        tot = d2.sum()
        if tot <= 0.0:
            break
        nxt = data[rng.choice(n, p=d2 / tot)]
        centres.append(nxt)
        d2 = np.minimum(d2, ((data - nxt) ** 2).sum(axis=1))
    c = np.array(centres)
    lab = np.zeros(n, dtype=int)
    for _i in range(iters):
        dist = ((data[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        lab = dist.argmin(axis=1)
        newc = np.array([data[lab == j].mean(axis=0) if np.any(lab == j) else c[j] for j in range(len(c))])
        if np.allclose(newc, c, atol=1e-7):
            break
        c = newc
    return c, lab


def op_image_palette(params):
    """Read an image's dominant colours (k-means) and its average, and optionally fill a Palette datablock with them.

    params:
      image (str)        required: an image in the file, not tiled
      count (int)        how many colours, 1-32 (default 5)
      sample (int)       texels used at most, 256-262144 (default 65536), taken on an even stride
      minAlpha (float)   texels whose alpha is below this are left out (default 0.5; 0 keeps every texel)
      palette (str)      write the colours, most common first, into this Palette (made when there is none; an existing
                         one's colours are replaced), in display sRGB
    Reply: colors [{color (as stored, RGB), srgb, hex, share}] most common first, average (RGB as stored and its hex),
    sampled, texels, and with palette the Palette's colours read back.
    """
    reject_unknown(params, IMAGE_PALETTE_PARAMS, "image_palette")
    tail = "NOTHING was changed."
    np = _np()
    bp = _bp()
    src = bp._get_image(take(params, "image", required=True, kind=str), tail)
    k = take_int(params, "count", default=5)
    if not 1 <= k <= 32:
        raise MifOpError("count is 1-32 colours, got %r. %s" % (k, tail))
    cap = take_int(params, "sample", default=65536)
    if not 256 <= cap <= 262144:
        raise MifOpError("sample is 256-262144 texels, got %r. %s" % (cap, tail))
    min_a = take_float(params, "minAlpha", default=0.5)
    if not 0.0 <= min_a <= 1.0:
        raise MifOpError("minAlpha is 0-1, got %g. %s" % (min_a, tail))
    pal_name = take(params, "palette", default=None, kind=str)
    if pal_name is not None and (not pal_name.strip() or len(pal_name) > 63):
        raise MifOpError("palette is a Palette name of 1-63 characters, got %r. %s" % (pal_name, tail))
    px = bp._pixels(src).astype(np.float64).reshape(-1, 4)
    texels = px.shape[0]
    keep = px[:, 3] >= min_a if min_a > 0.0 else np.ones(texels, dtype=bool)
    data = px[keep][:, :3]
    if data.shape[0] == 0:
        raise MifOpError("every texel of '%s' has alpha under %g - nothing to read. Lower minAlpha. %s"
                         % (src.name, min_a, tail))
    stride = max(1, int(math.ceil(data.shape[0] / float(cap))))
    data = data[::stride]
    enc = bp._encoded_srgb(src)
    data_space = (src.colorspace_settings.name or "").lower() in ("non-color", "raw", "linear", "generic data")
    kk = min(k, int(len(np.unique(np.round(data, 6), axis=0))))
    cents, lab = _kmeans(np, data, kk)
    counts = np.bincount(lab, minlength=len(cents))
    order = np.argsort(-counts)

    def disp(c):
        c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
        if enc or data_space:
            return c
        return bp._linear_to_srgb(np, c)

    def hexof(c):
        return "#%02X%02X%02X" % tuple(int(round(v * 255.0)) for v in disp(c))

    rows = [{"color": rnd(list(cents[j]), 5), "srgb": rnd(list(disp(cents[j])), 5), "hex": hexof(cents[j]),
             "share": _r(counts[j] / float(len(lab)), 4)} for j in order if counts[j] > 0]
    avg = data.mean(axis=0)
    out = {"image": src.name, "colors": rows, "colorCount": len(rows), "asked": k,
           "average": {"color": rnd(list(avg), 5), "hex": hexof(avg)}, "sampled": int(data.shape[0]),
           "texels": texels, "leftOutByAlpha": int(texels - int(keep.sum())), "stride": stride,
           "storedAs": ("8-bit sRGB (encoded)" if enc else
                        "data values (not a colour space)" if data_space else "linear")}
    if kk < k:
        out["countNote"] = "the image holds %d distinct colours, so %d were found" % (kk, kk)
    if pal_name is not None:
        pal = bpy.data.palettes.get(pal_name)
        made = pal is None
        if made:
            pal = bpy.data.palettes.new(pal_name)
        pal.colors.clear()
        for r in rows:
            pc = pal.colors.new()
            pc.color = r["srgb"]
        pal.use_fake_user = True
        out["palette"] = {"name": pal.name, "requestedName": pal_name, "nameWasSuffixed": pal.name != pal_name,
                          "created": made, "colors": [rnd(list(c.color), 5) for c in pal.colors],
                          "colorCount": len(pal.colors)}
    return out


# ============================================================================== image_set_tiles
IMAGE_SET_TILES_PARAMS = ("image", "add", "remove", "labels", "makeTiled")
_ADD_KEYS = ("tile", "label", "color", "width", "height", "float", "alpha", "generatedType")


def _tile_rows(img):
    return [{"tile": int(t.number), "label": t.label, "size": [int(t.size[0]), int(t.size[1])],
             "channels": int(getattr(t, "channels", 0) or 0)} for t in img.tiles]


def _tile_num(raw, where, tail):
    try:
        num = finite_int(finite_float(raw, where), where)
    except (MifOpError, ValueError):
        num = None
    if isinstance(raw, bool) or num is None or not 1001 <= num <= 2000:
        raise MifOpError("%s %r is not a UDIM tile number (1001-2000). %s" % (where, raw, tail))
    return num


def op_image_set_tiles(params):
    """Add, remove, fill and label the UDIM tiles of an existing image - or make a generated image tiled - and read
    every tile back.

    params:
      image (str)        required: a TILED image (create_udim_image makes one from files), or a GENERATED one with
                         makeTiled
      makeTiled (bool)   turn a GENERATED single image into a TILED one first: its pixels become tile 1001
      add [{tile, label, color, width, height, float, alpha, generatedType}]   new tiles, each filled by Blender's own
                         Fill Tile: color [r, g, b(, a)] (default black, opaque), width / height (default the first
                         tile's size, 1-16384), float, alpha (default true), generatedType BLANK | UV_GRID | COLOR_GRID
      remove [tile, ...] tile numbers to remove (never every tile)
      labels {tile: label}  rename tiles (each label up to 63 characters)
    Every number is checked before the first change. Reply: tiles [{tile, label, size, channels}] before and after,
    added, removed, relabelled. A tiled image's file tiles are saved by save_image; new tiles live in memory until then.
    """
    reject_unknown(params, IMAGE_SET_TILES_PARAMS, "image_set_tiles")
    tail = "NOTHING was changed."
    name = take(params, "image", required=True, kind=str)
    img = bpy.data.images.get(name)
    if img is None:
        known = sorted(i.name for i in bpy.data.images)[:25]
        raise MifOpError("no image named %r (images: %s). %s" % (name, ", ".join(known) or "none", tail))
    make = take_bool(params, "makeTiled", default=False)
    if img.source != "TILED":
        if not make:
            raise MifOpError("'%s' is a %s image, not a tiled one - pass makeTiled: true to make a generated image "
                             "tiled (its pixels become tile 1001), or create_udim_image for tiles from files. %s"
                             % (img.name, img.source, tail))
        if img.source != "GENERATED":
            raise MifOpError("makeTiled turns a GENERATED image into a tiled one; '%s' is %s - its pixels come from a "
                             "file pattern (create_udim_image loads tiles from files). %s" % (img.name, img.source, tail))
    elif make:
        raise MifOpError("'%s' is already tiled - drop makeTiled. %s" % (img.name, tail))
    have = [int(t.number) for t in img.tiles] if img.source == "TILED" else [1001]
    first_size = (int(img.tiles[0].size[0]), int(img.tiles[0].size[1])) if img.source == "TILED" and len(img.tiles) \
        else (int(img.size[0]), int(img.size[1]))
    adds = params.get("add")
    plan_add = []
    if adds is not None:
        if not isinstance(adds, list) or not adds:
            raise MifOpError("add is a list of {tile, label, color, ...}. %s" % tail)
        gtypes = _enum_items(bpy.types.Image, "generated_type")
        seen = set()
        for i, a in enumerate(adds):
            if not isinstance(a, dict) or a.get("tile") is None:
                raise MifOpError("add[%d] is {tile, label, color, width, height, float, alpha, generatedType} with a tile "
                                 "number. %s" % (i, tail))
            _sub_keys(a, _ADD_KEYS, "add[%d]" % i, tail)
            num = _tile_num(a["tile"], "add[%d].tile" % i, tail)
            if num in have or num in seen:
                raise MifOpError("tile %d is already on '%s' (tiles %s) - add makes new tiles; fill an existing one by "
                                 "removing and adding it. %s" % (num, img.name, have, tail))
            seen.add(num)
            lab = a.get("label")
            if lab is not None and (not isinstance(lab, str) or len(lab) > 63):
                raise MifOpError("add[%d].label is a string of up to 63 characters. %s" % (i, tail))
            col = a.get("color")
            if col is not None:
                if not isinstance(col, (list, tuple)) or len(col) not in (3, 4) or any(isinstance(c, bool) for c in col):
                    raise MifOpError("add[%d].color is [r, g, b] or [r, g, b, a], got %r. %s" % (i, col, tail))
                col = finite_floats(list(col), "add[%d].color" % i)
                col = col + [1.0] if len(col) == 3 else col
            else:
                col = [0.0, 0.0, 0.0, 1.0]
            size = []
            for k, dflt in (("width", first_size[0]), ("height", first_size[1])):
                v = take_int(a, k, default=dflt)
                if not 1 <= v <= _MAX_SIDE:
                    raise MifOpError("add[%d].%s is 1-%d pixels, got %r. %s" % (i, k, _MAX_SIDE, v, tail))
                size.append(v)
            gt = str(a.get("generatedType") or "BLANK").upper()
            if gt not in gtypes:
                raise MifOpError("add[%d].generatedType is one of %s, got %r. %s" % (i, ", ".join(gtypes), gt, tail))
            plan_add.append({"tile": num, "label": lab, "color": col, "width": size[0], "height": size[1],
                             "float": take_bool(a, "float", default=False), "alpha": take_bool(a, "alpha", default=True),
                             "generatedType": gt})
    rem = params.get("remove")
    plan_rem = []
    if rem is not None:
        if not isinstance(rem, list) or not rem:
            raise MifOpError("remove is a list of tile numbers. %s" % tail)
        for i, r in enumerate(rem):
            num = _tile_num(r, "remove[%d]" % i, tail)
            if num not in have:
                raise MifOpError("'%s' has no tile %d (tiles %s). %s" % (img.name, num, have, tail))
            if num in plan_rem:
                raise MifOpError("remove names tile %d twice. %s" % (num, tail))
            plan_rem.append(num)
        if len(set(have) - set(plan_rem)) + len(plan_add) < 1:
            raise MifOpError("remove would take every tile off '%s' - an image keeps at least one. %s" % (img.name, tail))
        if set(plan_rem) & {p["tile"] for p in plan_add}:
            raise MifOpError("a tile cannot be removed and added in one call. %s" % tail)
    labs = params.get("labels")
    plan_lab = {}
    if labs is not None:
        if not isinstance(labs, dict) or not labs:
            raise MifOpError("labels is {tile number: label}. %s" % tail)
        for key, lab in labs.items():
            num = _tile_num(key, "labels key", tail)
            if num not in have or num in plan_rem:
                raise MifOpError("labels names tile %d, which '%s' %s. %s"
                                 % (num, img.name, "is removing" if num in plan_rem else "does not have", tail))
            if not isinstance(lab, str) or not lab or len(lab) > 63:
                raise MifOpError("labels[%d] is a label of 1-63 characters, got %r. %s" % (num, lab, tail))
            plan_lab[num] = lab
    if not (make or plan_add or plan_rem or plan_lab):
        raise MifOpError("nothing to do - pass add, remove, labels or makeTiled. %s" % tail)

    before = _tile_rows(img) if img.source == "TILED" else None
    if make:
        img.source = "TILED"
    fills = []
    for p in plan_add:
        t = img.tiles.new(tile_number=p["tile"], label=p["label"] or "")
        if t is None:
            raise MifOpError("Blender would not add tile %d to '%s' (Image.tiles.new returned nothing); the tiles "
                             "now are %s." % (p["tile"], img.name, [r["tile"] for r in _tile_rows(img)]))
        img.tiles.active_index = [int(x.number) for x in img.tiles].index(p["tile"])
        with bpy.context.temp_override(edit_image=img):
            res = bpy.ops.image.tile_fill(color=p["color"], generated_type=p["generatedType"], width=p["width"],
                                          height=p["height"], float=p["float"], alpha=p["alpha"])
        fills.append({"tile": p["tile"], "result": sorted(res)})
    for num in plan_rem:
        t = next(x for x in img.tiles if int(x.number) == num)
        img.tiles.remove(t)
    for num, lab in plan_lab.items():
        next(x for x in img.tiles if int(x.number) == num).label = lab
    after = _tile_rows(img)
    unfilled = [f["tile"] for f in fills if "FINISHED" not in f["result"]]
    out = {"image": img.name, "source": img.source, "madeTiled": make, "tilesBefore": before, "tiles": after,
           "tileCount": len(after), "added": [p["tile"] for p in plan_add], "removed": plan_rem,
           "relabelled": sorted(plan_lab), "fills": fills or None,
           "note": "new tiles are in memory until save_image writes the image (a <UDIM> filepath)"}
    if unfilled:
        out["fillNote"] = "Fill Tile did not finish on tile(s) %s: they have no pixels yet" % unfilled
    return out


# ============================================================================== node_tree_cleanup
NODE_TREE_CLEANUP_PARAMS = ("tree", "group", "removeUnreachable", "mergeDuplicateImages", "collapseReroutes", "dryRun")
_KEEP_ALWAYS = ("NodeGroupInput", "NodeGroupOutput", "ShaderNodeOutputMaterial", "ShaderNodeOutputWorld",
                "ShaderNodeOutputLight", "ShaderNodeOutputAOV", "ShaderNodeOutputLineStyle", "CompositorNodeComposite",
                "CompositorNodeViewer", "CompositorNodeOutputFile", "GeometryNodeViewer", "NodeFrame")
_IMAGE_NODES = ("ShaderNodeTexImage", "ShaderNodeTexEnvironment")
_IMAGE_SETTINGS = ("interpolation", "projection", "projection_blend", "extension")


def _sock_ident(s):
    return s.identifier


def _paired_inputs(tree):
    """{zone output node name: [its input nodes]} - a zone's input is kept with its output."""
    out = {}
    for n in tree.nodes:
        po = getattr(n, "paired_output", None)
        if po is not None:
            out.setdefault(po.name, []).append(n.name)
    return out


def _reachable(tree):
    """Names of the nodes a terminal (an output node, a viewer, a file output) reads through links, terminals
    included; zone inputs kept with their outputs."""
    pairs = _paired_inputs(tree)
    seen = set()
    stack = [n.name for n in tree.nodes if n.bl_idname in _KEEP_ALWAYS and n.bl_idname != "NodeFrame"]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        node = tree.nodes.get(cur)
        if node is None:
            continue
        for sock in node.inputs:
            for link in sock.links:
                stack.append(link.from_node.name)
        stack.extend(pairs.get(cur, []))
    return seen


def _image_key(tree, node):
    vec = node.inputs.get("Vector") if node.inputs else None
    src = None
    if vec is not None and vec.is_linked:
        lk = vec.links[0]
        src = (lk.from_node.name, lk.from_socket.identifier)
    return (node.bl_idname, node.image.name if node.image else None,
            tuple(getattr(node, a, None) for a in _IMAGE_SETTINGS), src,
            getattr(getattr(node, "image_user", None), "frame_offset", None))


def op_node_tree_cleanup(params):
    """Clean a node tree: fold reroute chains into direct links, merge Image Texture nodes that read the same image the
    same way, and remove the nodes that never reach an output - with a dry run that lists each first.

    params:
      tree / group (str)        required: a group name, 'material:<name>', 'world:<name>', 'light:<name>',
                                'scene:compositor' or 'scene:world' - the address every node op takes
      collapseReroutes (bool)   default true: each reroute's source linked straight to what it fed, the reroutes
                                removed (a reroute with no source is kept: what it feeds reads nothing either way)
      mergeDuplicateImages (bool)  default true: Image / Environment Texture nodes with the same image, interpolation,
                                projection, extension and the same Vector source are one node - the first by name kept,
                                every link of the others moved to it
      removeUnreachable (bool)  default true: nodes no output node, viewer or file output reads through links are
                                removed. Group Input and Output, outputs, viewers and frames are never removed; a
                                zone's input stays with its output
      dryRun (bool)             list what would change and change nothing
    Run in that order. Reply: per step the nodes removed (or that would be), linksAdded, nodesBefore / nodesAfter and
    linksBefore / linksAfter read off the tree, invalidLinks after.
    """
    reject_unknown(params, NODE_TREE_CLEANUP_PARAMS, "node_tree_cleanup")
    tail = "NOTHING was changed."
    from .ops_nodes import _tree                                    # noqa: PLC0415 - op modules do not import each other at load
    tree = _tree(take(params, "tree", "group", required=True, kind=str))
    do_rr = take_bool(params, "collapseReroutes", default=True)
    do_img = take_bool(params, "mergeDuplicateImages", default=True)
    do_un = take_bool(params, "removeUnreachable", default=True)
    dry = take_bool(params, "dryRun", default=False)
    if not (do_rr or do_img or do_un):
        raise MifOpError("every step is off - turn on collapseReroutes, mergeDuplicateImages or removeUnreachable. %s"
                         % tail)
    if getattr(tree, "library", None) is not None and not getattr(tree, "override_library", None):
        raise MifOpError("'%s' is linked from a library and cannot be edited here. %s" % (tree.name, tail))
    nodes_before, links_before = len(tree.nodes), len(tree.links)
    # ---- the plan, read entirely before any change
    rr_plan, rr_kept = [], []
    if do_rr:
        def source_of(sock):
            seen = set()
            while sock.is_linked:
                lk = sock.links[0]
                n = lk.from_node
                if n.bl_idname != "NodeReroute":
                    return (n.name, lk.from_socket.identifier)
                if n.name in seen:
                    return None
                seen.add(n.name)
                sock = n.inputs[0]
            return None
        for n in tree.nodes:
            if n.bl_idname != "NodeReroute":
                continue
            src = source_of(n.inputs[0]) if n.inputs else None
            if src is None:
                rr_kept.append(n.name)
                continue
            dests = [(lk.to_node.name, lk.to_socket.identifier) for lk in n.outputs[0].links
                     if lk.to_node.bl_idname != "NodeReroute"]
            rr_plan.append({"reroute": n.name, "source": src, "targets": dests})
    rr_names = {p["reroute"] for p in rr_plan}
    img_plan = []
    if do_img:
        groups = {}
        for n in sorted(tree.nodes, key=lambda x: x.name):
            if n.bl_idname in _IMAGE_NODES and getattr(n, "image", None) is not None:
                groups.setdefault(_image_key(tree, n), []).append(n.name)
        for names in groups.values():
            if len(names) > 1:
                img_plan.append({"kept": names[0], "removed": names[1:]})
    img_removed = {x for p in img_plan for x in p["removed"]}
    un_plan = []
    if do_un:
        # what reaches an output once the first two steps are done: a removed duplicate's readers read the kept one
        reach = _reachable(tree)
        kept_of = {x: p["kept"] for p in img_plan for x in p["removed"]}
        for x, k in kept_of.items():
            if x in reach:
                reach.add(k)
        for n in sorted(tree.nodes, key=lambda x: x.name):
            if n.name in reach or n.bl_idname in _KEEP_ALWAYS or n.name in rr_names or n.name in img_removed:
                continue
            un_plan.append(n.name)
    plan = {"reroutes": [p["reroute"] for p in rr_plan], "reroutesKept": rr_kept or None,
            "duplicateImages": img_plan, "unreachable": un_plan}
    if dry:
        return {"tree": tree.name, "treeType": tree.bl_idname, "dryRun": True, "wouldRemove": plan,
                "wouldRemoveCount": len(rr_plan) + len(img_removed) + len(un_plan),
                "nodesBefore": nodes_before, "linksBefore": links_before, "note": "a dry run; NOTHING was changed"}

    added = 0
    for p in rr_plan:
        fn = tree.nodes[p["source"][0]]
        fs = next(s for s in fn.outputs if s.identifier == p["source"][1])
        for tn, ti in p["targets"]:
            tsock = next(s for s in tree.nodes[tn].inputs if s.identifier == ti)
            tree.links.new(fs, tsock)
            added += 1
    for p in rr_plan:
        n = tree.nodes.get(p["reroute"])
        if n is not None:
            tree.nodes.remove(n)
    for p in img_plan:
        keep = tree.nodes[p["kept"]]
        for name in p["removed"]:
            dup = tree.nodes[name]
            moves = [(lk.from_socket.identifier, lk.to_node.name, lk.to_socket.identifier)
                     for o in dup.outputs for lk in o.links]
            for fident, tn, ti in moves:
                fs = next(s for s in keep.outputs if s.identifier == fident)
                tsock = next(s for s in tree.nodes[tn].inputs if s.identifier == ti)
                tree.links.new(fs, tsock)
                added += 1
            tree.nodes.remove(dup)
    for name in un_plan:
        n = tree.nodes.get(name)
        if n is not None:
            tree.nodes.remove(n)
    names_now = {n.name for n in tree.nodes}
    gone = [x for x in plan["reroutes"] + sorted(img_removed) + un_plan if x not in names_now]
    return {"tree": tree.name, "treeType": tree.bl_idname, "dryRun": False, "removed": plan,
            "removedCount": len(gone), "linksAdded": added, "nodesBefore": nodes_before, "nodesAfter": len(tree.nodes),
            "linksBefore": links_before, "linksAfter": len(tree.links),
            "invalidLinks": sum(1 for lk in tree.links if not lk.is_valid),
            "stillReachingOutput": len(_reachable(tree))}


# ============================================================================== set_lineart
SET_LINEART_PARAMS = ("object", "material", "collection", "settings")


def _lineart_target(params, tail):
    sel = [k for k in ("object", "material", "collection") if params.get(k) is not None]
    if len(sel) != 1:
        raise MifOpError("give one target - object, material or collection - not %s. %s" % (", ".join(sel) or "none",
                                                                                          tail))
    kind = sel[0]
    name = take(params, kind, kind=str)
    if kind == "object":
        obj = get_object(name)
        return kind, obj.name, obj.lineart, None
    if kind == "material":
        mat = bpy.data.materials.get(name)
        if mat is None:
            raise MifOpError("no material named %r. %s" % (name, tail))
        return kind, mat.name, mat.lineart, None
    col = bpy.data.collections.get(name)
    if col is None:
        raise MifOpError("no collection named %r. %s" % (name, tail))
    return kind, col.name, col, "lineart"


def _settings_row(holder, prefix):
    allp = rna_properties(holder)
    return {k: v for k, v in allp.items() if prefix is None or prefix in k}


def _check_and_write(holder, settings, keys_ok, who, tail):
    """Check every key is a writable property of holder in keys_ok, then write them all through write_rna_property,
    every old value snapshotted and put back if one refuses. Returns (before, written)."""
    from .ops_common import write_rna_property                      # noqa: PLC0415
    for key in settings:
        rna = holder.bl_rna.properties.get(key)
        if rna is None or key not in keys_ok:
            raise MifOpError("%s has no setting '%s'. It has: %s. %s" % (who, key, ", ".join(sorted(keys_ok)), tail))
        if rna.is_readonly:
            raise MifOpError("'%s' on %s is read-only. %s" % (key, who, tail))
    before, undo = {}, []
    try:
        for key, value in settings.items():
            old = getattr(holder, key)
            old = old if not hasattr(old, "__len__") or isinstance(old, str) else list(old)
            undo.append((key, old))
            before[key] = old
            write_rna_property(holder, key, value, tail, who, who, ())
    except MifOpError:
        for key, old in reversed(undo):
            try:
                setattr(holder, key, old)
            except (TypeError, ValueError, AttributeError):
                pass
        raise
    written = {}
    for key in settings:
        v = getattr(holder, key)
        written[key] = _r(v, 6) if isinstance(v, float) else (list(v) if hasattr(v, "__len__")
                                                               and not isinstance(v, str) else v)
    return before, written


def op_set_lineart(params):
    """Read or set Line Art's settings on one object, material or collection - usage, crease override, intersection
    priority, material mask bits and occlusion, collection masks - by their Blender names.

    params:
      object | material | collection (str)   one target
      settings {name: value}   the target's Line Art settings by RNA name, each validated by its own type:
                       an object's (Object.lineart): usage INHERIT | INCLUDE | OCCLUSION_ONLY | EXCLUDE |
                       INTERSECTION_ONLY | NO_INTERSECTION | FORCE_INTERSECTION, use_crease_override,
                       crease_threshold, use_intersection_priority_override, intersection_priority;
                       a material's (Material.lineart): use_material_mask, use_material_mask_bits [8 bools],
                       mat_occlusion, use_intersection_priority_override, intersection_priority;
                       a collection's: lineart_usage, lineart_use_intersection_mask, lineart_intersection_mask
                       [8 bools], use_lineart_intersection_priority, lineart_intersection_priority
                       Omitted: a read of the target's settings.
    Every key is checked before the first write; any refusal puts the earlier ones back. The Line Art modifier on a
    Grease Pencil object reads these (add_modifier LINEART, bake_grease_pencil). Reply: lineart (every setting read
    back), before, written, changed.
    """
    reject_unknown(params, SET_LINEART_PARAMS, "set_lineart")
    tail = "NOTHING was changed."
    kind, name, holder, prefix = _lineart_target(params, tail)
    keys_ok = sorted(_settings_row(holder, prefix))
    settings = params.get("settings")
    out = {"target": kind, "name": name}
    if settings is None:
        out.update({"lineart": _settings_row(holder, prefix), "read": True})
        return out
    if not isinstance(settings, dict) or not settings:
        raise MifOpError("settings is {name: value}, e.g. {\"usage\": \"EXCLUDE\"}. %s" % tail)
    before, written = _check_and_write(holder, settings, keys_ok, "%s '%s' Line Art" % (kind, name), tail)
    out.update({"lineart": _settings_row(holder, prefix), "before": before, "written": written,
                "changed": sorted(k for k in written if written[k] != before.get(k)), "read": False})
    return out


# ============================================================================== set_linestyle_modifiers
SET_LINESTYLE_MODIFIERS_PARAMS = ("lineStyle", "lineSet", "viewLayer", "settings", "add", "edit", "remove")
_LS_KINDS = {"COLOR": "color_modifiers", "ALPHA": "alpha_modifiers", "THICKNESS": "thickness_modifiers",
             "GEOMETRY": "geometry_modifiers"}
_MOD_KEYS = ("kind", "type", "name", "settings", "ramp")


def _linestyle(params, tail):
    ls_name = take(params, "lineStyle", default=None, kind=str)
    set_name = take(params, "lineSet", default=None, kind=str)
    if (ls_name is None) == (set_name is None):
        raise MifOpError("give lineStyle (a line style's name) or lineSet (a Freestyle line set of the view layer, "
                         "set_freestyle makes them), one of them. %s" % tail)
    if ls_name is not None:
        if params.get("viewLayer") is not None:
            raise MifOpError("viewLayer goes with lineSet. %s" % tail)
        st = bpy.data.linestyles.get(ls_name)
        if st is None:
            have = sorted(s.name for s in bpy.data.linestyles)[:20]
            raise MifOpError("no line style named %r (line styles: %s). %s" % (ls_name, ", ".join(have) or "none", tail))
        return st
    sc = bpy.context.scene
    vl_name = take(params, "viewLayer", default=None, kind=str)
    vl = sc.view_layers.get(vl_name) if vl_name else bpy.context.view_layer
    if vl is None:
        raise MifOpError("scene '%s' has no view layer %r. %s" % (sc.name, vl_name, tail))
    ls = vl.freestyle_settings.linesets.get(set_name)
    if ls is None:
        raise MifOpError("view layer '%s' has no line set %r (line sets: %s) - set_freestyle lineSets makes one. %s"
                         % (vl.name, set_name, ", ".join(x.name for x in vl.freestyle_settings.linesets) or "none",
                            tail))
    if ls.linestyle is None:
        raise MifOpError("line set %r has no line style. %s" % (set_name, tail))
    return ls.linestyle


def _mod_rows(st):
    from .ops_nodes import color_ramp_stops                         # noqa: PLC0415
    rows = {}
    for kind, coll in _LS_KINDS.items():
        rows[kind] = [dict({"name": m.name, "type": m.type, "settings": {k: v for k, v in rna_properties(m).items()
                                                                          if k not in ("name", "type")}},
                           **({"ramp": color_ramp_stops(m)} if getattr(m, "color_ramp", None) is not None else {}))
                      for m in getattr(st, coll)]
    return rows


def _mod_type_items(st, kind):
    fn = getattr(st, _LS_KINDS[kind]).bl_rna.functions["new"]
    return [e.identifier for e in fn.parameters["type"].enum_items]


def op_set_linestyle_modifiers(params):
    """Add, edit and remove a Freestyle line style's colour, alpha, thickness and geometry modifiers, and set the line
    style's own settings (caps, chaining, dashes, thickness position), by their Blender names.

    params:
      lineStyle (str) | lineSet (str) + viewLayer (str)   the line style, by name or as a line set's (default the
                       active view layer)
      settings {name: value}   the line style's own settings (FreestyleLineStyle: caps, chaining, use_dashed_line,
                       dash1, gap1, thickness_position, use_length_min ...)
      add [{kind, type, name, settings, ramp}]   kind COLOR | ALPHA | THICKNESS | GEOMETRY, type one of that kind's
                       (ALONG_STROKE, DISTANCE_FROM_CAMERA, MATERIAL, NOISE, ... ; GEOMETRY: SAMPLING,
                       SINUS_DISPLACEMENT, 2D_OFFSET, ...), name (default Blender's), settings by RNA name, ramp
                       [{position, color}] for a modifier with a colour ramp (set_color_ramp's stops)
      edit [{kind, name, settings, ramp}]   an existing modifier's settings
      remove [{kind, name}]   modifiers to remove
    Everything is checked before the first change; a refusal while writing puts earlier settings back and removes the
    modifiers this call added. Reply: lineStyle, modifiers per kind (name, type, every setting, the ramp) read back,
    added, edited, removed, styleWritten.
    """
    reject_unknown(params, SET_LINESTYLE_MODIFIERS_PARAMS, "set_linestyle_modifiers")
    tail = "NOTHING was changed."
    from .ops_material import _check_ramp_stops, _write_ramp_stops   # noqa: PLC0415
    st = _linestyle(params, tail)
    settings = params.get("settings")
    if settings is not None and (not isinstance(settings, dict) or not settings):
        raise MifOpError("settings is {name: value} of the line style's own settings. %s" % tail)
    style_keys = sorted(k for k, p in ((p.identifier, p) for p in st.bl_rna.properties)
                        if p.type != "COLLECTION" and k not in ("rna_type", "name"))
    lists = {}
    for key in ("add", "edit", "remove"):
        raw = params.get(key)
        if raw is not None and (not isinstance(raw, list) or not raw):
            raise MifOpError("%s is a list of {kind, ...}. %s" % (key, tail))
        lists[key] = raw or []
    if settings is None and not any(lists.values()):
        raise MifOpError("nothing to do - pass settings, add, edit or remove. %s" % tail)
    adds, edits, rems = [], [], []
    for i, a in enumerate(lists["add"]):
        if not isinstance(a, dict):
            raise MifOpError("add[%d] is {kind, type, name, settings, ramp}. %s" % (i, tail))
        _sub_keys(a, _MOD_KEYS, "add[%d]" % i, tail)
        kind = str(a.get("kind") or "").upper()
        if kind not in _LS_KINDS:
            raise MifOpError("add[%d].kind is COLOR, ALPHA, THICKNESS or GEOMETRY, got %r. %s" % (i, a.get("kind"), tail))
        types = _mod_type_items(st, kind)
        typ = str(a.get("type") or "").upper()
        if typ not in types:
            raise MifOpError("add[%d].type for %s is one of %s, got %r. %s" % (i, kind, ", ".join(types), a.get("type"),
                                                                           tail))
        nm = a.get("name")
        if nm is not None and (not isinstance(nm, str) or not nm.strip() or len(nm) > 63):
            raise MifOpError("add[%d].name is 1-63 characters. %s" % (i, tail))
        if a.get("settings") is not None and (not isinstance(a["settings"], dict) or not a["settings"]):
            raise MifOpError("add[%d].settings is {name: value}. %s" % (i, tail))
        ramp = _check_ramp_stops(a["ramp"], tail) if a.get("ramp") is not None else None
        if ramp is not None and kind != "COLOR":
            raise MifOpError("add[%d].ramp: only COLOR modifiers carry a colour ramp. %s" % (i, tail))
        adds.append({"kind": kind, "type": typ, "name": nm or typ.replace("_", " ").title(),
                     "settings": a.get("settings") or {}, "ramp": ramp})
    for i, e in enumerate(lists["edit"]):
        if not isinstance(e, dict):
            raise MifOpError("edit[%d] is {kind, name, settings, ramp}. %s" % (i, tail))
        _sub_keys(e, ("kind", "name", "settings", "ramp"), "edit[%d]" % i, tail)
        kind = str(e.get("kind") or "").upper()
        if kind not in _LS_KINDS:
            raise MifOpError("edit[%d].kind is COLOR, ALPHA, THICKNESS or GEOMETRY. %s" % (i, tail))
        mod = getattr(st, _LS_KINDS[kind]).get(str(e.get("name") or ""))
        if mod is None:
            raise MifOpError("line style '%s' has no %s modifier %r (it has %s). %s"
                             % (st.name, kind, e.get("name"),
                                ", ".join(m.name for m in getattr(st, _LS_KINDS[kind])) or "none", tail))
        if e.get("settings") is None and e.get("ramp") is None:
            raise MifOpError("edit[%d] changes nothing - give settings or ramp. %s" % (i, tail))
        if e.get("settings") is not None and (not isinstance(e["settings"], dict) or not e["settings"]):
            raise MifOpError("edit[%d].settings is {name: value}. %s" % (i, tail))
        ramp = _check_ramp_stops(e["ramp"], tail) if e.get("ramp") is not None else None
        if ramp is not None and getattr(mod, "color_ramp", None) is None:
            raise MifOpError("edit[%d].ramp: modifier %r has no colour ramp. %s" % (i, mod.name, tail))
        _mod_keys_check(mod, e.get("settings") or {}, "%s modifier %r" % (kind, mod.name), tail)
        edits.append({"kind": kind, "name": mod.name, "settings": e.get("settings") or {}, "ramp": ramp})
    for i, r in enumerate(lists["remove"]):
        if not isinstance(r, dict):
            raise MifOpError("remove[%d] is {kind, name}. %s" % (i, tail))
        _sub_keys(r, ("kind", "name"), "remove[%d]" % i, tail)
        kind = str(r.get("kind") or "").upper()
        if kind not in _LS_KINDS:
            raise MifOpError("remove[%d].kind is COLOR, ALPHA, THICKNESS or GEOMETRY. %s" % (i, tail))
        mod = getattr(st, _LS_KINDS[kind]).get(str(r.get("name") or ""))
        if mod is None:
            raise MifOpError("line style '%s' has no %s modifier %r. %s" % (st.name, kind, r.get("name"), tail))
        if any(x["kind"] == kind and x["name"] == mod.name for x in edits):
            raise MifOpError("%s modifier %r is both edited and removed. %s" % (kind, mod.name, tail))
        rems.append({"kind": kind, "name": mod.name})
    if settings is not None:
        bad = sorted(k for k in settings if k not in style_keys)
        if bad:
            raise MifOpError("line style '%s' has no setting %s. It has: %s. %s" % (st.name, ", ".join(bad),
                                                                                  ", ".join(style_keys), tail))

    made = []
    style_before = style_written = None
    try:
        if settings is not None:
            style_before, style_written = _check_and_write(st, settings, style_keys, "line style '%s'" % st.name, tail)
        for a in adds:
            mod = getattr(st, _LS_KINDS[a["kind"]]).new(name=a["name"], type=a["type"])
            made.append((a["kind"], mod))
            a["madeName"] = mod.name
            if a["settings"]:
                _mod_keys_check(mod, a["settings"], "%s modifier %r" % (a["kind"], mod.name), tail)
                _check_and_write(mod, a["settings"], sorted(_mod_settable(mod)), "%s modifier %r" % (a["kind"],
                                                                                                    mod.name), tail)
            if a["ramp"] is not None:
                _write_ramp_stops(mod.color_ramp, a["ramp"])
        for e in edits:
            mod = getattr(st, _LS_KINDS[e["kind"]])[e["name"]]
            if e["settings"]:
                _check_and_write(mod, e["settings"], sorted(_mod_settable(mod)), "%s modifier %r" % (e["kind"],
                                                                                                    mod.name), tail)
            if e["ramp"] is not None:
                _write_ramp_stops(mod.color_ramp, e["ramp"])
    except MifOpError as exc:
        for kind, mod in reversed(made):
            getattr(st, _LS_KINDS[kind]).remove(mod)
        if style_before:
            for k, v in style_before.items():
                try:
                    setattr(st, k, v)
                except (TypeError, ValueError, AttributeError):
                    pass
        raise MifOpError("%s (the modifiers this call added were removed and the line style's settings put back)"
                         % str(exc).rstrip("."))
    for r in rems:
        coll = getattr(st, _LS_KINDS[r["kind"]])
        coll.remove(coll[r["name"]])
    return {"lineStyle": st.name, "modifiers": _mod_rows(st),
            "added": [{"kind": a["kind"], "type": a["type"], "name": a["madeName"], "requestedName": a["name"],
                       "nameWasSuffixed": a["madeName"] != a["name"]} for a in adds],
            "edited": [{"kind": e["kind"], "name": e["name"]} for e in edits], "removed": rems,
            "styleBefore": style_before, "styleWritten": style_written}


def _mod_settable(mod):
    return {p.identifier for p in mod.bl_rna.properties
            if p.identifier not in ("rna_type", "name", "type") and p.type != "COLLECTION"
            and not (p.type == "POINTER" and p.identifier == "color_ramp")}


def _mod_keys_check(mod, settings, who, tail):
    ok = _mod_settable(mod)
    bad = sorted(k for k in settings if k not in ok)
    if bad:
        raise MifOpError("%s has no setting %s. It has: %s. %s" % (who, ", ".join(bad), ", ".join(sorted(ok)), tail))


OPS = {
    "set_image_properties": op_set_image_properties,
    "image_adjust": op_image_adjust,
    "image_transform": op_image_transform,
    "image_make_seamless": op_image_make_seamless,
    "image_palette": op_image_palette,
    "image_set_tiles": op_image_set_tiles,
    "node_tree_cleanup": op_node_tree_cleanup,
    "set_lineart": op_set_lineart,
    "set_linestyle_modifiers": op_set_linestyle_modifiers,
}
