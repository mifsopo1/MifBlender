"""Texture baking around the bake: an image sampled into a color attribute, a baked image's margin dilated past its UV
islands, a baked image denoised (2026-11-29); and, wave 3 (2026-11-29), any compositor node group run on an image, an
image's mip chain, and a gradient mask baked through the UVs or into a color attribute.

WHAT THIS IS FOR. bake_texture bakes what a material renders (and, as type VERTEX_COLOR, a color attribute into the
image). Three jobs sit beside it that a bake pipeline meets every time and had no typed call: a texture wanted on the
vertices (an engine, a LOD or a mask that reads vertex color only), and the two clean-ups a baked image gets before it
ships - its margin grown past the UV islands so mip maps do not bleed the background into the seams, and the sampling
noise of a low-sample AO or lighting bake taken out.

UNITS. Pixels: an image's texels, (0, 0) bottom left, the order Image.pixels stores them. UVs in tile units, a texel
centre at ((x + 0.5) / w, (y + 0.5) / h). Colors as Image.pixels stores them: an 8-bit sRGB image holds its encoded
0-1 values, a float or Non-Color image its linear ones; a color attribute's `color` is always linear, so a value crosses
between the two through the sRGB transfer function (IEC 61966-2-1), named in each reply as `transfer`.

THE DATA PATH. Pixels and attributes are read and written with foreach_get / foreach_set in numpy, in object mode, and
every write is read back. The inside of a baked image is bake_texture's own UV raster (ops_detailbake._uv_raster): the
texels whose centres a UV triangle holds. The denoise is Blender's compositor Denoise node, run in a scratch scene that is
removed after - the one scratch compositor (`_scratch_composite`) the denoise and comp_apply_to_image share. A mip level
is a 2 x 2 box filter in linear light; a gradient's surface point per texel is interpolated over the UV raster's
triangle (ops_detailbake._uv_raster loop_values).
"""
import os
import tempfile

import bpy

from .ops_common import (set_data_colorspace, MifOpError, finite_float, finite_int, get_object, reject_unknown, require_editable,
                         shared_data_note, take, take_bool, take_float, take_int)
from .ops_common import remove_objects


def _np():
    import numpy as np                                                   # noqa: PLC0415 - Blender ships numpy
    return np


def _r(x, n=6):
    return round(float(x), n)


def _srgb_to_linear(np, c):
    c = np.clip(c, 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(np, c):
    c = np.clip(c, 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _encoded_srgb(image):
    """True when the image's pixels hold sRGB-encoded values: an 8-bit image in an sRGB colour space. A float buffer
    holds linear values whatever its colour space says (Blender converts on load), and a data space is not encoded."""
    name = (image.colorspace_settings.name or "").lower()
    return (not image.is_float) and "srgb" in name


def _get_image(name, tail):
    if not isinstance(name, str) or not name:
        raise MifOpError("image is the name of an image in this file (list_images lists them). %s" % tail)
    img = bpy.data.images.get(name)
    if img is None:
        known = [i.name for i in bpy.data.images][:20]
        raise MifOpError("no image named %r (images: %s). %s" % (name, ", ".join(known) or "none", tail))
    if img.source == "TILED":
        raise MifOpError("'%s' is a tiled (UDIM) image; Image.pixels reaches its first tile only. %s" % (img.name, tail))
    if img.type in ("RENDER_RESULT", "COMPOSITING"):
        raise MifOpError("'%s' is a %s image, which has no pixels of its own. %s" % (img.name, img.type, tail))
    w, h = img.size
    if w < 1 or h < 1 or len(img.pixels) != w * h * img.channels:
        raise MifOpError("'%s' has no pixels loaded (size %d x %d) - its file may be missing. %s" % (img.name, w, h, tail))
    return img


def _pixels(image):
    np = _np()
    w, h = image.size
    px = np.empty(w * h * image.channels, dtype=np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, image.channels)
    if image.channels == 4:
        return px
    out = np.ones((h, w, 4), dtype=np.float32)
    out[..., :image.channels] = px[..., :image.channels]
    if image.channels == 1:
        out[..., 1] = out[..., 2] = px[..., 0]
    return out


def _put_pixels(image, px):
    np = _np()
    if image.channels != 4:
        px = px[..., :image.channels]
    image.pixels.foreach_set(np.ascontiguousarray(px, dtype=np.float32).ravel())
    image.update()


def _island_ids(obj, uv_name, w, h):
    """(island id per texel, -1 outside every UV triangle) of a mesh at w x h - bake_texture's own raster
    (ops_detailbake._uv_raster), the texels whose centres a UV triangle holds."""
    from .ops_detailbake import _uv_raster                               # noqa: PLC0415
    return _uv_raster(obj, uv_name, w, h)[0]


def _uv_name(obj, raw, tail):
    me = obj.data
    if not me.uv_layers:
        raise MifOpError("'%s' has no UV layer - unwrap it first (uv_unwrap). %s" % (obj.name, tail))
    if raw is not None:
        if raw not in [u.name for u in me.uv_layers]:
            raise MifOpError("'%s' has no UV layer %r (it has %s). %s"
                             % (obj.name, raw, ", ".join(u.name for u in me.uv_layers), tail))
        return raw
    return (me.uv_layers.active or me.uv_layers[0]).name


# ============================================================================== bake_texture_to_vertex_color
BAKE_TEXTURE_TO_VERTEX_COLOR_PARAMS = ("object", "name", "image", "uvLayer", "colorAttribute", "dataType", "domain",
                                       "sample", "makeActive")


def op_bake_texture_to_vertex_color(params):
    """Sample an image at each face corner's UV into a color attribute - a texture carried onto the vertices for an
    engine, a LOD or a mask that reads vertex color only.

    params:
      object (str), image (str), uvLayer (str, default the active one)
      colorAttribute (str)   default <image> with any extension dropped; an existing one must match dataType and domain
      dataType BYTE_COLOR (default) | FLOAT_COLOR
      domain CORNER (default: each corner its own sample, so a UV seam keeps both sides) | POINT (the mean of the
             vertex's corners - a vertex on a UV seam averages two places of the image; seamVerticesAveraged counts them)
      sample BILINEAR (default: the four texels round the UV, wrapping at the tile edge) | NEAREST (the texel the UV is in)
      makeActive (bool, default true)   make it the active color attribute
    An 8-bit sRGB image's encoded values are decoded to linear for the attribute (which stores linear color), so the
    attribute renders as the image does; a float or data image's values go as they are (transfer in the reply). UVs
    outside 0-1 wrap, as a repeating texture does. Reply: corners sampled, readBack {mean, min, max} per channel off the
    attribute, maxWriteError (8-bit storage quantizes), attribute, created.
    """
    reject_unknown(params, BAKE_TEXTURE_TO_VERTEX_COLOR_PARAMS, "bake_texture_to_vertex_color")
    tail = "NOTHING was changed."
    np = _np()
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "write a color attribute on")
    me = obj.data
    if not me.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    uv = _uv_name(obj, take(params, "uvLayer", default=None, kind=str), tail)
    image = _get_image(take(params, "image", required=True, kind=str), tail)
    data_type = str(take(params, "dataType", default="BYTE_COLOR", kind=str)).upper()
    if data_type not in ("BYTE_COLOR", "FLOAT_COLOR"):
        raise MifOpError("dataType is BYTE_COLOR or FLOAT_COLOR, got %r. %s" % (params.get("dataType"), tail))
    domain = str(take(params, "domain", default="CORNER", kind=str)).upper()
    if domain not in ("CORNER", "POINT"):
        raise MifOpError("domain is CORNER or POINT, got %r. %s" % (params.get("domain"), tail))
    mode = str(take(params, "sample", default="BILINEAR", kind=str)).upper()
    if mode not in ("BILINEAR", "NEAREST"):
        raise MifOpError("sample is BILINEAR or NEAREST, got %r. %s" % (params.get("sample"), tail))
    make_active = take_bool(params, "makeActive", default=True)
    name = take(params, "colorAttribute", default=None, kind=str) or os.path.splitext(image.name)[0]
    if len(name) > 63 or name.startswith("."):
        raise MifOpError("colorAttribute is a name of 1-63 characters not starting with a dot, got %r. %s" % (name, tail))
    existing = me.color_attributes.get(name)
    if existing is None and me.attributes.get(name) is not None:
        raise MifOpError("'%s' has a non-color attribute named %r. %s" % (obj.name, name, tail))
    if existing is not None and (existing.data_type != data_type or existing.domain != domain):
        raise MifOpError("'%s' already has color attribute %r as %s on %s; this writes %s on %s - pick another name or "
                         "remove it (remove_mesh_attributes). %s" % (obj.name, name, existing.data_type,
                                                                     existing.domain, data_type, domain, tail))
    px = _pixels(image)
    h, w = px.shape[:2]
    uvs = np.empty(len(me.loops) * 2, dtype=np.float64)
    me.uv_layers[uv].data.foreach_get("uv", uvs)
    uvs = uvs.reshape(-1, 2)
    if mode == "NEAREST":
        xi = np.floor(np.mod(uvs[:, 0], 1.0) * w).astype(np.int64) % w
        yi = np.floor(np.mod(uvs[:, 1], 1.0) * h).astype(np.int64) % h
        samp = px[yi, xi].astype(np.float64)
    else:
        fx = np.mod(uvs[:, 0], 1.0) * w - 0.5
        fy = np.mod(uvs[:, 1], 1.0) * h - 0.5
        x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        tx, ty = (fx - x0)[:, None], (fy - y0)[:, None]
        x0m, x1m, y0m, y1m = x0 % w, (x0 + 1) % w, y0 % h, (y0 + 1) % h
        samp = ((px[y0m, x0m] * (1 - tx) + px[y0m, x1m] * tx) * (1 - ty)
                + (px[y1m, x0m] * (1 - tx) + px[y1m, x1m] * tx) * ty).astype(np.float64)
    enc = _encoded_srgb(image)
    if enc:
        samp[:, :3] = _srgb_to_linear(np, samp[:, :3])
    seam = 0
    if domain == "POINT":
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lv)
        nv = len(me.vertices)
        acc = np.zeros((nv, 4))
        cnt = np.zeros(nv)
        np.add.at(acc, lv, samp)
        np.add.at(cnt, lv, 1)
        lo = np.full((nv, 4), np.inf)
        hi = np.full((nv, 4), -np.inf)
        np.minimum.at(lo, lv, samp)
        np.maximum.at(hi, lv, samp)
        used = cnt > 0
        seam = int(((hi - lo).max(axis=1)[used] > 1.0 / 255.0).sum())
        vals = np.zeros((nv, 4))
        vals[used] = acc[used] / cnt[used, None]
        vals[~used] = (0.0, 0.0, 0.0, 1.0)
    else:
        vals = samp
    if bpy.context.object is not None and obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    created = existing is None
    attr = me.color_attributes.new(name, data_type, domain) if created else existing
    if attr is None:
        raise MifOpError("color_attributes.new returned nothing for %r (a name Blender would not take). %s" % (name, tail))
    flat = np.ascontiguousarray(vals, dtype=np.float32).ravel()
    attr.data.foreach_set("color", flat)
    if make_active:
        me.color_attributes.active_color = attr
    me.update()
    back = np.empty(len(flat), dtype=np.float32)
    me.color_attributes[name].data.foreach_get("color", back)
    back = back.reshape(-1, 4)
    out = {"object": obj.name, "image": image.name, "imageSize": [w, h], "uvLayer": uv, "attribute": name,
           "created": created, "dataType": data_type, "domain": domain, "sample": mode,
           "corners": len(me.loops), "elementsWritten": len(vals),
           "transfer": "sRGB decoded to linear (8-bit sRGB image)" if enc else "none (the image's values as stored)",
           "seamVerticesAveraged": seam if domain == "POINT" else None,
           "readBack": {c: {"min": _r(back[:, k].min()), "max": _r(back[:, k].max()), "mean": _r(back[:, k].mean())}
                        for k, c in enumerate("RGBA")},
           "maxWriteError": _r(float(np.abs(back - flat.reshape(-1, 4)).max()), 6),
           "activeColor": me.color_attributes.active_color.name if me.color_attributes.active_color else None}
    if data_type == "BYTE_COLOR":
        out["quantizedNote"] = "BYTE_COLOR stores 8 bits per channel in sRGB, so maxWriteError is the rounding"
    out.update(shared_data_note(obj))
    return out


# ======================================================================================== bake_dilate_margin
BAKE_DILATE_MARGIN_PARAMS = ("image", "object", "name", "uvLayer", "pixels")
_NEIGH8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _shifted(np, a, dy, dx, fill):
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


def dilate_from(px, inside, pixels):
    """(pixels grown, texels reached, passes): every pass gives each texel outside `inside` with an inside or already
    reached neighbour (8-connected) the mean of those neighbours, alpha included - Blender's EXTEND margin in numpy.
    Shared by bake_dilate_margin and bake_texture's coverage TEXEL_CENTRE."""
    np = _np()
    h, w = inside.shape
    filled = inside.copy()
    cur = px.copy()
    passes = 0
    for _ in range(pixels):
        acc = np.zeros_like(cur)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in _NEIGH8:
            m = _shifted(np, filled, dy, dx, False)
            acc += _shifted(np, cur, dy, dx, 0.0) * m[..., None]
            cnt += m
        grow = (~filled) & (cnt > 0)
        if not grow.any():
            break
        cur[grow] = acc[grow] / cnt[grow][:, None]
        filled |= grow
        passes += 1
    return cur, filled, passes


def op_bake_dilate_margin(params):
    """Grow a baked image's colors past its UV islands by a number of texels - the bake margin, run again on an image
    that has one too small or none (a painted, composed or resized map).

    params:
      image (str)        an image in this file (changed in memory; save_image writes it)
      object (str)       the mesh whose UV islands (uvLayer, default the active one) are the inside: texels whose
                         centres a UV triangle holds, as a bake writes them. Without object the inside is every texel
                         with alpha above 0 - an image baked with a transparent background
      pixels (int)       how far to grow, 1-256 (default 16, Blender's bake margin default)
    Each pass gives every outside texel that has an inside or already-filled neighbour (8-connected) the mean of those
    neighbours, alpha included - Blender's EXTEND margin, done in numpy on every build. Reply: texelsInside,
    texelsFilled, passes, insideChanged (texels inside that changed: 0, read back), beyondUnchanged (texels further than
    pixels left as they were), coverageBefore / coverageAfter (inside plus filled, a share of the image).
    """
    reject_unknown(params, BAKE_DILATE_MARGIN_PARAMS, "bake_dilate_margin")
    tail = "NOTHING was changed."
    np = _np()
    image = _get_image(take(params, "image", required=True, kind=str), tail)
    obj_name = take(params, "object", "name", default=None, kind=str)
    uv_raw = take(params, "uvLayer", default=None, kind=str)
    pixels = take_int(params, "pixels", default=16)
    if not 1 <= pixels <= 256:
        raise MifOpError("pixels is 1-256, got %r. %s" % (pixels, tail))
    if uv_raw is not None and obj_name is None:
        raise MifOpError("uvLayer picks the islands of object's UVs - pass object too. %s" % tail)
    px = _pixels(image)
    h, w = px.shape[:2]
    uv = None
    obj = None
    if obj_name is not None:
        obj = get_object(obj_name, want_mesh=True)
        if not obj.data.polygons:
            raise MifOpError("'%s' has no faces, so it has no UV islands. %s" % (obj.name, tail))
        uv = _uv_name(obj, uv_raw, tail)
        inside = _island_ids(obj, uv, w, h) >= 0
        source = "the UV islands of '%s' (%s)" % (obj.name, uv)
    else:
        inside = px[..., 3] > 0.0
        source = "alpha above 0"
    n_in = int(inside.sum())
    if not n_in:
        raise MifOpError("no texel of '%s' is inside (%s) - nothing to grow from. %s" % (image.name, source, tail))
    if n_in == w * h:
        raise MifOpError("every texel of '%s' is inside (%s) - there is no margin to fill. %s" % (image.name, source,
                                                                                                tail))
    before = px.copy()
    cur, filled, passes = dilate_from(px, inside, pixels)
    _put_pixels(image, cur)
    back = _pixels(image)
    tol = 1.0 / 512.0 if not image.is_float else 1e-6
    new = filled & ~inside
    out = {"image": image.name, "size": [w, h], "inside": source, "object": obj.name if obj else None,
           "uvLayer": uv, "pixels": pixels, "passes": passes, "texelsInside": n_in,
           "texelsFilled": int(new.sum()),
           "insideChanged": int((np.abs(back - before).max(axis=2) > tol)[inside].sum()),
           "beyondUnchanged": int((np.abs(back - before).max(axis=2) <= tol)[~filled].sum()),
           "texelsBeyond": int((~filled).sum()),
           "coverageBefore": _r(n_in / float(w * h), 4), "coverageAfter": _r(filled.sum() / float(w * h), 4),
           "note": "changed in memory; save_image writes it to disk"}
    if passes < pixels:
        out["stoppedNote"] = "every texel was reached after %d pass(es), before the %d asked" % (passes, pixels)
    return out


# ======================================================================================== the scratch compositor
# ONE SCRATCH COMPOSITOR for every op here that runs an image through compositor nodes (bake_denoise_image,
# comp_apply_to_image): a scene made for the call, the image in an Image node, the caller's nodes wired after it, the
# output rendered by Workbench at the image's size into a float EXR, read back and every piece removed.
#
# 3.6-4.4 TOO, MEASURED (2026-11-29, a probe in a factory background Blender of each build): an Image node into the
# Composite node of a bpy.data.scenes.new scene returned the image exactly (a float 0.25 / 0.5 / 0.75 read back as such
# on 3.6.23, 4.4.0 and 5.0.1; with Render Layers kept, with Cycles, and through Denoise and Invert on 3.6.23, 4.2.17,
# 4.4.0 and 5.0.1). An earlier version refused 3.6-4.4 after a black render seen once on 4.4.0; rather than trust either
# reading, the first use in a session renders a known 4 x 4 image through the same path and checks it
# (_compositor_returns_images), and the op refuses by name when it does not come back.
_COMPOSITOR_CHECK = {}


def _scratch_composite(src, wire, what, tail):
    """Run image `src` through compositor nodes in a scratch scene -> ((h, w, 4) float pixels as rendered - linear, the
    compositor's working space, from a linear copy of the source - and the compositor API used). wire(tree, image_output_socket) adds the nodes and
    returns the socket that reaches the output. Everything made is removed in the finally, the EXR included."""
    from .ops_nodes import _group_output_image, compositor_era          # noqa: PLC0415
    np = _np()
    w, h = src.size
    # THE COMPOSITOR READS A COPY: the source's pixels, decoded to linear when they are sRGB-encoded, in a float Non-Color
    # image made for the call - so every node sees linear float values whatever the source's depth and color space, and
    # the result is encoded back only for an 8-bit sRGB source.
    feed = _pixels(src).astype(np.float32)
    if _encoded_srgb(src):
        feed[..., :3] = _srgb_to_linear(np, feed[..., :3])
    proxy = bpy.data.images.new("MifScratchCompSrc", w, h, alpha=True, float_buffer=True)
    try:
        set_data_colorspace(proxy.colorspace_settings)
    except TypeError:
        pass
    _put_pixels(proxy, feed)
    sc = bpy.data.scenes.new("MifScratchComp")
    cam_data = bpy.data.cameras.new("MifScratchCompCam")
    cam = bpy.data.objects.new("MifScratchCompCam", cam_data)
    group = None
    path = os.path.join(tempfile.gettempdir(), "mif_scratchcomp_%d_%s.exr" % (os.getpid(),
                                                                            abs(hash(src.name)) % 10 ** 8))
    loaded = None
    try:
        sc.collection.objects.link(cam)
        sc.camera = cam
        sc.render.engine = "BLENDER_WORKBENCH"
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
        sc.render.use_compositing = True
        sc.render.film_transparent = True
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.look = "None"
        sc.view_settings.exposure = 0.0
        sc.view_settings.gamma = 1.0
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_depth = "32"
        sc.render.image_settings.color_mode = "RGBA"
        sc.render.filepath = path
        era, _attr = compositor_era(sc)
        if era == "new":
            group = bpy.data.node_groups.new("MifScratchComp", "CompositorNodeTree")
            sc.compositing_node_group = group
            tree = group
        else:
            sc.use_nodes = True
            tree = sc.node_tree
            for n in list(tree.nodes):
                tree.nodes.remove(n)
        img_node = tree.nodes.new("CompositorNodeImage")
        img_node.image = proxy
        last = wire(tree, img_node.outputs["Image"])
        if era == "new":
            outn = tree.nodes.new("NodeGroupOutput")
            tree.links.new(last, _group_output_image(tree, outn))
        else:
            outn = tree.nodes.new("CompositorNodeComposite")
            tree.links.new(last, outn.inputs["Image"])
        bpy.ops.render.render(write_still=True, scene=sc.name)
        if not os.path.isfile(path):
            raise MifOpError("the compositor render wrote no file - %s did not run. %s" % (what, tail))
        loaded = bpy.data.images.load(path, check_existing=False)
        got = _pixels(loaded)
    finally:
        if loaded is not None:
            bpy.data.images.remove(loaded)
        bpy.data.images.remove(proxy)
        bpy.data.scenes.remove(sc)
        remove_objects([cam])
        bpy.data.cameras.remove(cam_data)
        if group is not None:
            bpy.data.node_groups.remove(group)
        try:
            os.remove(path)
        except OSError:
            pass
    if got.shape[:2] != (h, w):
        raise MifOpError("the compositor returned %d x %d for a %d x %d image. %s" % (got.shape[1], got.shape[0], w, h,
                                                                                   tail))
    return got, ("scene.compositing_node_group" if group is not None else "scene.node_tree")


def _compositor_returns_images(tail):
    """Refuse, by name, when this session's scratch compositor does not give an image back: a 4 x 4 float image of
    (0.25, 0.5, 0.75, 1) is rendered through the same path once per session and must read back within 1e-3."""
    key = bpy.app.version_string
    if key not in _COMPOSITOR_CHECK:
        np = _np()
        probe = bpy.data.images.new("MifCompositorCheck", 4, 4, alpha=True, float_buffer=True)
        try:
            px = np.tile(np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float32), (4, 4, 1))
            _put_pixels(probe, px)
            try:
                got, _api = _scratch_composite(probe, lambda tree, out: out, "the compositor", tail)
                _COMPOSITOR_CHECK[key] = float(np.abs(got - px).max())
            except MifOpError:
                _COMPOSITOR_CHECK[key] = None
        finally:
            bpy.data.images.remove(probe)
    err = _COMPOSITOR_CHECK[key]
    if err is None or err > 1e-3:
        raise MifOpError("this Blender %s's compositor did not return a known 4 x 4 image rendered through a scratch "
                         "scene (%s), so a compositor result here cannot be trusted. %s"
                         % (key, "no file written" if err is None else "off by %.4f" % err, tail))
    return err


# ======================================================================================== bake_denoise_image
BAKE_DENOISE_IMAGE_PARAMS = ("image", "imageName", "object", "name", "uvLayer", "prefilter")


def _hf_energy(np, px, mask):
    """The mean absolute 4-neighbour Laplacian of the image's luminance over mask - its high-frequency content, what
    sampling noise adds and a denoise takes out (a design choice of measure, the same on both sides of the call)."""
    lum = px[..., 0] * 0.2126 + px[..., 1] * 0.7152 + px[..., 2] * 0.0722
    lap = np.abs(4 * lum[1:-1, 1:-1] - lum[:-2, 1:-1] - lum[2:, 1:-1] - lum[1:-1, :-2] - lum[1:-1, 2:])
    m = mask[1:-1, 1:-1]
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        m = m & mask[1 + dy:mask.shape[0] - 1 + dy, 1 + dx:mask.shape[1] - 1 + dx]
    return float(lap[m].mean()) if m.any() else None, lum


def op_bake_denoise_image(params):
    """Denoise a baked image with Blender's compositor Denoise node (OpenImageDenoise) - the sampling noise of a
    low-sample AO, shadow or lighting bake - into a new image, and measure the noise before and after.

    params:
      image (str)          the baked image (8-bit or float; not tiled)
      imageName (str)      the new image, default <image>_denoised (Blender suffixes a taken name)
      object (str)         a mesh whose UV islands (uvLayer, default active) are where the noise is measured and the only
                           texels the result takes; outside them the source's texels are kept (the bake's background
                           and margin are not part of the map)
      prefilter ACCURATE (default) | FAST | NONE   the Denoise node's prefilter
    The compositor runs in a scratch scene (a camera, the source in an Image node, Denoise, the output, rendered by
    Workbench at the image's size into a float EXR in the temp folder), removed after with its file; 5.0 and later build
    the compositor as a node group (scene.compositing_node_group), 3.6-4.4 use scene.node_tree. The first compositor
    call of a session checks the path on a known image and refuses by name if it does not come back. The output is
    refused when its mean is off the source's by a tenth or more. Reply:
    noiseBefore / noiseAfter (mean absolute Laplacian of the luminance over the measured texels), noiseRatio, meanBefore
    / meanAfter (luminance, what a denoise must keep), the new image, texelsKept (outside the islands).
    """
    reject_unknown(params, BAKE_DENOISE_IMAGE_PARAMS, "bake_denoise_image")
    tail = "NOTHING was made."
    np = _np()
    src = _get_image(take(params, "image", required=True, kind=str), tail)
    new_name = take(params, "imageName", default=None, kind=str) or "%s_denoised" % os.path.splitext(src.name)[0]
    if len(new_name) > 63:
        raise MifOpError("imageName is at most 63 characters. %s" % tail)
    prefilter = str(take(params, "prefilter", default="ACCURATE", kind=str)).upper()
    if prefilter not in ("ACCURATE", "FAST", "NONE"):
        raise MifOpError("prefilter is ACCURATE, FAST or NONE, got %r. %s" % (params.get("prefilter"), tail))
    obj_name = take(params, "object", "name", default=None, kind=str)
    uv_raw = take(params, "uvLayer", default=None, kind=str)
    if uv_raw is not None and obj_name is None:
        raise MifOpError("uvLayer picks the islands of object's UVs - pass object too. %s" % tail)
    w, h = src.size
    if w < 3 or h < 3:
        raise MifOpError("'%s' is %d x %d; the noise measure needs 3 x 3 texels or more. %s" % (src.name, w, h, tail))
    mask = np.ones((h, w), dtype=bool)
    uv = None
    if obj_name is not None:
        obj = get_object(obj_name, want_mesh=True)
        if not obj.data.polygons:
            raise MifOpError("'%s' has no faces, so it has no UV islands. %s" % (obj.name, tail))
        uv = _uv_name(obj, uv_raw, tail)
        mask = _island_ids(obj, uv, w, h) >= 0
        if not mask.any():
            raise MifOpError("no texel of '%s' lies in the UV islands of '%s' (%s). %s" % (src.name, obj.name, uv, tail))
    if not hasattr(bpy.types, "CompositorNodeDenoise"):
        raise MifOpError("this Blender %s was built without the Denoise compositor node (OpenImageDenoise). %s"
                         % (bpy.app.version_string, tail))
    _compositor_returns_images(tail)
    before = _pixels(src)
    enc = _encoded_srgb(src)

    def wire(tree, image_out):
        den = tree.nodes.new("CompositorNodeDenoise")
        if hasattr(den, "prefilter"):
            den.prefilter = prefilter
        # HDR ON, ALWAYS: the node reads the scratch copy's linear float values. use_hdr was set from the source's
        # is_float, and on 3.6.23, 4.2.17 and 4.4.0 an 8-bit AO through Denoise with use_hdr off came back near white
        # (mean 0.995 against 0.798 - measured 2026-11-29), wherever the node has the switch.
        if hasattr(den, "use_hdr"):
            den.use_hdr = True
        tree.links.new(image_out, den.inputs["Image"])
        return den.outputs["Image"]

    got, api = _scratch_composite(src, wire, "the Denoise node", tail)
    if enc:
        got[..., :3] = _linear_to_srgb(np, got[..., :3])
    # THE COMPOSITOR'S ANSWER IS CHECKED, NOT TRUSTED: a denoise keeps the image's mean, so an output whose mean over the
    # measured texels is off by more than a tenth of the range is a compositor that did not read the image - refused,
    # nothing made (a design threshold: the denoises measured moved the mean by 0.016 at most). It was a quarter, which
    # let through a near-white result from a source of mean 0.80 on 3.6-4.4 (measured 2026-11-29, the Denoise node's
    # use_hdr off).
    lum_in = (before[..., :3] * (0.2126, 0.7152, 0.0722)).sum(axis=2)[mask].mean()
    lum_out = (got[..., :3] * (0.2126, 0.7152, 0.0722)).sum(axis=2)[mask].mean()
    if abs(float(lum_out) - float(lum_in)) > 0.1 * max(1.0, abs(float(lum_in))):
        raise MifOpError("the compositor returned an image whose mean luminance is %.4f against the source's %.4f - it "
                         "did not denoise this image. %s" % (lum_out, lum_in, tail))
    if not src.is_float:
        got = np.clip(got, 0.0, 1.0)
    got[..., 3] = before[..., 3]
    got[~mask] = before[~mask]
    out_img = bpy.data.images.new(new_name, w, h, alpha=True, float_buffer=bool(src.is_float))
    try:
        out_img.colorspace_settings.name = src.colorspace_settings.name
    except TypeError:
        pass
    out_img.use_fake_user = True
    _put_pixels(out_img, got)
    back = _pixels(out_img)
    nb, lum_b = _hf_energy(np, before, mask)
    na, lum_a = _hf_energy(np, back, mask)
    return {"image": src.name, "denoised": out_img.name, "requestedName": new_name,
            "nameWasSuffixed": out_img.name != new_name, "size": [w, h], "prefilter": prefilter,
            "measuredOn": ("the UV islands of '%s' (%s)" % (obj_name, uv)) if obj_name else "every texel",
            "texelsMeasured": int(mask.sum()), "texelsKept": int((~mask).sum()),
            "noiseBefore": _r(nb, 6) if nb is not None else None, "noiseAfter": _r(na, 6) if na is not None else None,
            "noiseRatio": _r(na / nb, 4) if nb and na is not None else None,
            "meanBefore": _r(float(lum_b[mask].mean()), 5), "meanAfter": _r(float(lum_a[mask].mean()), 5),
            "colorSpace": out_img.colorspace_settings.name, "isFloat": bool(out_img.is_float),
            "transfer": "linear from the compositor, encoded to sRGB for an 8-bit sRGB image" if enc else "none",
            "compositorApi": api,
            "note": "the new image is in memory, kept by a fake user; save_image writes it"}

# ======================================================================================== comp_apply_to_image
COMP_APPLY_TO_IMAGE_PARAMS = ("image", "group", "imageName", "imageInput", "output", "inputs")
_GROUP_VALUE_SOCKETS = {"NodeSocketFloat": 1, "NodeSocketFloatFactor": 1, "NodeSocketFloatPercentage": 1,
                        "NodeSocketFloatAngle": 1, "NodeSocketFloatDistance": 1, "NodeSocketFloatUnsigned": 1,
                        "NodeSocketInt": 1, "NodeSocketIntFactor": 1, "NodeSocketBool": 1, "NodeSocketColor": 4,
                        "NodeSocketVector": 3, "NodeSocketVectorXYZ": 3, "NodeSocketVectorTranslation": 3,
                        "NodeSocketVectorEuler": 3, "NodeSocketMenu": 0}


def _group_iface(group, in_out):
    """[(name, identifier, socket type)] of a node group's inputs or outputs: tree.interface from 4.0, tree.inputs /
    tree.outputs on 3.6."""
    rows = []
    if hasattr(group, "interface"):
        for it in group.interface.items_tree:
            if getattr(it, "item_type", "SOCKET") == "SOCKET" and it.in_out == in_out:
                rows.append((it.name, it.identifier, getattr(it, "socket_type", "") or getattr(it, "bl_socket_idname", "")))
    else:
        for s in (group.inputs if in_out == "INPUT" else group.outputs):
            rows.append((s.name, s.identifier, getattr(s, "bl_socket_idname", "")))
    return rows


def _pick_socket(rows, want, role, group, tail):
    """The interface row named `want` (by name or identifier), or the one named Image, or the first color socket."""
    if want is not None:
        hit = [r for r in rows if r[0] == want or r[1] == want]
        if len(hit) != 1:
            raise MifOpError("group '%s' has %s %s %r (its %ss: %s). %s"
                             % (group.name, "no" if not hit else "more than one", role, want, role,
                                ", ".join(r[0] for r in rows) or "none", tail))
        return hit[0]
    named = [r for r in rows if r[0] == "Image"]
    if len(named) == 1:
        return named[0]
    colors = [r for r in rows if r[2] == "NodeSocketColor"]
    if not colors:
        raise MifOpError("group '%s' has no color %s for the image (its %ss: %s) - name one with %s. %s"
                         % (group.name, role, role, ", ".join("%s (%s)" % (r[0], r[2]) for r in rows) or "none",
                            "imageInput" if role == "input" else "output", tail))
    return colors[0]


def op_comp_apply_to_image(params):
    """Run an image through a compositor node group - a grade, a blur, a glare, a vignette built once as a group or
    appended from an asset library - and keep the result as a new image.

    params:
      image (str)        the source image (8-bit or float; not tiled)
      group (str)        a compositor node group in this file (bpy.data.node_groups, a CompositorNodeTree): made with
                         create_node_group type CompositorNodeTree, or brought in by add_group_node library
      imageName (str)    the new image, default <image>_<group> (Blender suffixes a taken name; requestedName says)
      imageInput (str)   the group input that takes the image, by name or identifier; default the one named Image,
                         else the first color input
      output (str)       the group output that is kept; default the one named Image, else the first color output
      inputs {name: value}   the group's other inputs for this run: a number, a bool, [r, g, b(, a)] for a color,
                         [x, y, z] for a vector, a string for a menu - each checked against its socket type first
    The group runs in the scratch compositor bake_denoise_image uses: a scene made for the call, the image in an Image
    node, the group after it, rendered by Workbench at the image's size into a float EXR, every piece removed after; the
    first compositor call of a session checks that path on a known image. Values come out linear and are encoded back
    to sRGB for an 8-bit sRGB image (transfer). Reply: the new image, meanBefore / meanAfter (luminance) and the mean of
    each channel read back off the new image, texelsChanged (more than 1/255 from the source), inputsApplied.
    """
    reject_unknown(params, COMP_APPLY_TO_IMAGE_PARAMS, "comp_apply_to_image")
    tail = "NOTHING was made."
    np = _np()
    src = _get_image(take(params, "image", required=True, kind=str), tail)
    gname = take(params, "group", required=True, kind=str)
    group = bpy.data.node_groups.get(gname)
    if group is None:
        comp = sorted(g.name for g in bpy.data.node_groups if g.bl_idname == "CompositorNodeTree")
        raise MifOpError("no node group named %r (compositor groups here: %s). %s"
                         % (gname, ", ".join(comp[:20]) or "none", tail))
    if group.bl_idname != "CompositorNodeTree":
        raise MifOpError("'%s' is a %s; this runs a compositor node group (CompositorNodeTree). %s"
                         % (group.name, group.bl_idname, tail))
    new_name = take(params, "imageName", default=None, kind=str) or "%s_%s" % (os.path.splitext(src.name)[0],
                                                                                group.name)
    if len(new_name) > 63:
        raise MifOpError("imageName is at most 63 characters (got %d). %s" % (len(new_name), tail))
    ins = _group_iface(group, "INPUT")
    outs = _group_iface(group, "OUTPUT")
    img_in = _pick_socket(ins, take(params, "imageInput", default=None, kind=str), "input", group, tail)
    out_row = _pick_socket(outs, take(params, "output", default=None, kind=str), "output", group, tail)
    # THE GROUP MUST CARRY SOMETHING TO ITS OUTPUT. A group with no Group Output node, or with the kept output
    # unconnected inside it, renders its socket's default - and on 4.4.0 a group holding no Group Input / Output nodes
    # took the whole Blender down mid-render (measured 2026-11-29 building this). So it is refused before anything is made.
    g_outs = [n for n in group.nodes if n.bl_idname == "NodeGroupOutput"]
    fed = [n for n in g_outs if any(s.identifier == out_row[1] and s.is_linked for s in n.inputs)]
    if not fed:
        raise MifOpError("group '%s' %s - its output %r would carry nothing. Link a node into it (link_group_nodes). %s"
                         % (group.name, "has no Group Output node" if not g_outs else
                            "has nothing linked into its Group Output's %r" % out_row[0], out_row[0], tail))
    g_ins = [n for n in group.nodes if n.bl_idname == "NodeGroupInput"]
    if not any(s.identifier == img_in[1] and s.is_linked for n in g_ins for s in n.outputs):
        raise MifOpError("group '%s' never reads its input %r - the image would not reach a node. Link the Group Input's "
                         "%r inside it. %s" % (group.name, img_in[0], img_in[0], tail))
    raw_inputs = params.get("inputs")
    plan = []
    if raw_inputs is not None:
        if not isinstance(raw_inputs, dict):
            raise MifOpError("inputs is {group input name: value}, got %r. %s" % (raw_inputs, tail))
        for key, val in raw_inputs.items():
            hit = [r for r in ins if r[0] == key or r[1] == key]
            if len(hit) != 1:
                raise MifOpError("group '%s' has %s input %r (inputs: %s). %s"
                                 % (group.name, "no" if not hit else "more than one", key,
                                    ", ".join(r[0] for r in ins) or "none", tail))
            row = hit[0]
            if row[1] == img_in[1]:
                raise MifOpError("input %r takes the image; inputs sets the others. %s" % (key, tail))
            width = _GROUP_VALUE_SOCKETS.get(row[2])
            if width is None:
                raise MifOpError("input %r is a %s, which inputs cannot set (numbers, bools, colors, vectors and "
                                 "menus). %s" % (key, row[2], tail))
            if width == 0:
                if not isinstance(val, str) or not val:
                    raise MifOpError("input %r is a menu: pass the item's name as a string, got %r. %s"
                                     % (key, val, tail))
                plan.append((row, val))
            elif width == 1:
                if row[2] == "NodeSocketBool":
                    if not isinstance(val, bool):
                        raise MifOpError("input %r is a bool, got %r. %s" % (key, val, tail))
                    plan.append((row, val))
                elif row[2].startswith("NodeSocketInt"):
                    plan.append((row, finite_int(val, "inputs.%s" % key)))
                else:
                    plan.append((row, finite_float(val, "inputs.%s" % key)))
            else:
                if not isinstance(val, (list, tuple)) or len(val) not in ((3, 4) if width == 4 else (3,)):
                    raise MifOpError("input %r is a %s: pass %s, got %r. %s"
                                     % (key, row[2], "[r, g, b] or [r, g, b, a]" if width == 4 else "[x, y, z]", val,
                                        tail))
                vals = [finite_float(v, "inputs.%s" % key) for v in val]
                if width == 4 and len(vals) == 3:
                    vals.append(1.0)
                plan.append((row, vals))
    _compositor_returns_images(tail)
    before = _pixels(src)
    enc = _encoded_srgb(src)
    applied = {}

    def wire(tree, image_out):
        node = tree.nodes.new("CompositorNodeGroup")
        node.node_tree = group
        sock_in = next(s for s in node.inputs if s.identifier == img_in[1])
        tree.links.new(image_out, sock_in)
        for row, val in plan:
            sock = next(s for s in node.inputs if s.identifier == row[1])
            try:
                sock.default_value = val
            except (TypeError, ValueError) as exc:
                raise MifOpError("input %r would not take %r: %s. %s" % (row[0], val, exc, tail))
            got_v = sock.default_value
            applied[row[0]] = (got_v if isinstance(got_v, (str, bool, int, float))
                               else [_r(v) for v in got_v])
        return next(s for s in node.outputs if s.identifier == out_row[1])

    got, api = _scratch_composite(src, wire, "group '%s'" % group.name, tail)
    if enc:
        got[..., :3] = _linear_to_srgb(np, got[..., :3])
    if not src.is_float:
        got = np.clip(got, 0.0, 1.0)
    h, w = before.shape[:2]
    out_img = bpy.data.images.new(new_name, w, h, alpha=True, float_buffer=bool(src.is_float))
    try:
        out_img.colorspace_settings.name = src.colorspace_settings.name
    except TypeError:
        pass
    out_img.use_fake_user = True
    _put_pixels(out_img, got)
    back = _pixels(out_img)
    lum = (0.2126, 0.7152, 0.0722)
    return {"image": src.name, "group": group.name, "result": out_img.name, "requestedName": new_name,
            "nameWasSuffixed": out_img.name != new_name, "size": [w, h],
            "imageInput": img_in[0], "output": out_row[0], "inputsApplied": applied,
            "meanBefore": _r(float((before[..., :3] * lum).sum(axis=2).mean()), 5),
            "meanAfter": _r(float((back[..., :3] * lum).sum(axis=2).mean()), 5),
            "channelMeans": {c: _r(float(back[..., k].mean()), 5) for k, c in enumerate("RGBA")},
            "texelsChanged": int((np.abs(back - before).max(axis=2) > 1.0 / 255.0).sum()),
            "colorSpace": out_img.colorspace_settings.name, "isFloat": bool(out_img.is_float),
            "transfer": "linear from the compositor, encoded to sRGB for an 8-bit sRGB image" if enc else "none",
            "compositorApi": api, "note": "the new image is in memory, kept by a fake user; save_image writes it"}


# ======================================================================================== bake_mip_chain
BAKE_MIP_CHAIN_PARAMS = ("image", "levels", "imageName", "normalMap", "alphaCutoff")


def _coverage(np, alpha, cutoff):
    return float((alpha > cutoff).mean())


def op_bake_mip_chain(params):
    """Make an image's mip chain as images - each level half the last, box filtered in linear light - with a normal
    map's vectors renormalized and an alpha-tested map's coverage kept, so the small levels read as the engine's will.

    params:
      image (str)          the source (level 0): both sides powers of two (the mip rule this follows: each level
                           max(1, side / 2)), not tiled
      levels (int)         how many levels below the source to make, 1 up to the full chain (default: down to 1 x 1)
      imageName (str)      a pattern with {level}, default <image>_mip{level}
      normalMap (bool)     the image is a tangent-space normal map: each 2 x 2 average is taken of the decoded vectors
                           (2 x rgb - 1) and set back to unit length - an average shortens them, which flattens the
                           small levels. Needs a data (Non-Color) or float image
      alphaCutoff (float)  0-1 exclusive: the map is alpha tested at this cutoff; each level's alpha is scaled so the
                           share of texels above it matches the source's (an average blurs alpha, and a tested map
                           thins out at a distance without this). Default none: alpha averaged like the rest
    An 8-bit sRGB image is decoded to linear before each average and encoded back (transfer); a float or data image is
    averaged as stored. Reply: per level its image, requestedName, size, the mean of each channel read back, and with
    alphaCutoff the coverage before and after the scale; meanDrift (the largest change of a channel mean from the source,
    0 for a box filter but for 8-bit rounding).
    """
    reject_unknown(params, BAKE_MIP_CHAIN_PARAMS, "bake_mip_chain")
    tail = "NOTHING was made."
    np = _np()
    src = _get_image(take(params, "image", required=True, kind=str), tail)
    w, h = src.size
    for side in (w, h):
        if side & (side - 1):
            raise MifOpError("'%s' is %d x %d; a mip chain here needs both sides powers of two (each level halves them "
                             "exactly) - resize_image to the nearest power first. %s" % (src.name, w, h, tail))
    full = int(max(w, h)).bit_length() - 1
    if full < 1:
        raise MifOpError("'%s' is 1 x 1 - it has no smaller level. %s" % (src.name, tail))
    levels = take_int(params, "levels", default=full)
    if not 1 <= levels <= full:
        raise MifOpError("levels is 1-%d for a %d x %d image, got %r. %s" % (full, w, h, levels, tail))
    pattern = take(params, "imageName", default=None, kind=str) or "%s_mip{level}" % os.path.splitext(src.name)[0]
    if "{level}" not in pattern:
        raise MifOpError("imageName is a pattern with {level} in it (one image per level), got %r. %s" % (pattern, tail))
    if len(pattern.replace("{level}", str(full))) > 63:
        raise MifOpError("imageName makes names over 63 characters. %s" % tail)
    normal = take_bool(params, "normalMap", default=False)
    cutoff = take_float(params, "alphaCutoff", default=None)
    if cutoff is not None and not 0.0 < cutoff < 1.0:
        raise MifOpError("alphaCutoff is between 0 and 1 (exclusive), got %r. %s" % (cutoff, tail))
    enc = _encoded_srgb(src)
    if normal and enc:
        raise MifOpError("'%s' is an 8-bit image in %s, an encoded color space - a normal map is data (Non-Color), "
                         "and its vectors would be decoded as colors. Set its color space first. %s"
                         % (src.name, src.colorspace_settings.name, tail))
    px = _pixels(src).astype(np.float64)
    if enc:
        px[..., :3] = _srgb_to_linear(np, px[..., :3])
    cov0 = _coverage(np, px[..., 3], cutoff) if cutoff is not None else None
    mean0 = px.reshape(-1, 4).mean(axis=0)
    rows, made = [], []
    cur = px
    for lvl in range(1, levels + 1):
        ch, cw = cur.shape[:2]
        nh, nw = max(1, ch // 2), max(1, cw // 2)
        nxt = cur.reshape(nh, ch // nh, nw, cw // nw, 4).mean(axis=(1, 3))
        if normal:
            v = nxt[..., :3] * 2.0 - 1.0
            ln = np.linalg.norm(v, axis=2)
            ok = ln > 1e-8
            v[ok] /= ln[ok][:, None]
            v[~ok] = (0.0, 0.0, 1.0)
            nxt[..., :3] = v * 0.5 + 0.5
        row = {"level": lvl, "size": [nw, nh]}
        if cutoff is not None:
            a = nxt[..., 3].copy()
            row["coverageBefore"] = _r(_coverage(np, a, cutoff), 4)
            # THE ACHIEVABLE COVERAGE NEAREST THE SOURCE'S. Texels sharing one alpha pass the cutoff together, so the
            # candidates are: for each distinct alpha v (high to low), every texel at v or above passing, at a scale
            # just over cutoff / v; and the level as averaged (scale 1). Just over by 1/255 on an 8-bit image and 1e-5
            # on a float one, so the stored value still passes - a scale found by bisection sat on the boundary and lost
            # it to float32 (measured 2026-11-29: coverage unchanged on every level), and one picked by texel count
            # pulled a whole tie in and overshot (16 x 16 level: 0.238 against the source's 0.205).
            vals, counts = np.unique(a.ravel(), return_counts=True)
            vals, counts = vals[::-1], counts[::-1]
            n_all = float(a.size)
            margin = 1e-5 if src.is_float else 1.0 / 255.0
            off = np.abs(np.cumsum(counts) / n_all - cov0)
            off[vals <= 0.0] = np.inf
            i = int(np.argmin(off))
            scale = (cutoff + margin) / float(vals[i]) if off[i] < abs(_coverage(np, a, cutoff) - cov0) else 1.0
            nxt[..., 3] = np.clip(a * scale, 0.0, 1.0)
            row["alphaScale"] = _r(scale, 4)
        cur = nxt
        out_px = cur.copy()
        if enc:
            out_px[..., :3] = _linear_to_srgb(np, out_px[..., :3])
        want = pattern.replace("{level}", str(lvl))
        img = bpy.data.images.new(want, nw, nh, alpha=True, float_buffer=bool(src.is_float))
        made.append(img)
        try:
            img.colorspace_settings.name = src.colorspace_settings.name
        except TypeError:
            pass
        img.use_fake_user = True
        _put_pixels(img, out_px.astype(np.float32))
        back = _pixels(img).astype(np.float64)
        if enc:
            back[..., :3] = _srgb_to_linear(np, back[..., :3])
        row.update({"image": img.name, "requestedName": want, "nameWasSuffixed": img.name != want,
                    "mean": {c: _r(float(back[..., k].mean()), 5) for k, c in enumerate("RGBA")}})
        if cutoff is not None:
            row["coverageAfter"] = _r(_coverage(np, back[..., 3], cutoff), 4)
        if normal:
            ln = np.linalg.norm(back[..., :3] * 2.0 - 1.0, axis=2)
            row["meanVectorLength"] = _r(float(ln.mean()), 4)
        rows.append(row)
    drift = max(abs(r["mean"][c] - float(mean0[k])) for r in rows for k, c in enumerate("RGB" + ("" if cutoff is not None
                                                                                                 else "A")))
    return {"image": src.name, "size": [w, h], "levels": rows, "levelCount": len(rows),
            "fullChain": levels == full, "normalMap": normal, "alphaCutoff": cutoff,
            "coverageSource": _r(cov0, 4) if cov0 is not None else None,
            "sourceMean": {c: _r(float(mean0[k]), 5) for k, c in enumerate("RGBA")},
            "meanDrift": _r(drift, 5),
            "averagedIn": "linear light (8-bit sRGB decoded, encoded back)" if enc else "the stored values",
            "note": "the levels are in memory, each kept by a fake user; save_image writes them"}


# ======================================================================================== bake_gradient_mask
BAKE_GRADIENT_MASK_PARAMS = ("object", "name", "mode", "start", "end", "space", "falloff", "invert", "target",
                             "imageName", "width", "height", "floatBuffer", "uvLayer", "colorAttribute")


def _vec3(params, key, tail):
    raw = params.get(key)
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("%s is [x, y, z], got %r. %s" % (key, raw, tail))
    return [finite_float(v, key) for v in raw]


def op_bake_gradient_mask(params):
    """Bake a gradient mask over a mesh - along a direction or out from a point, in world or object space - into an
    image through the UVs or into a color attribute: the dust-from-above, wet-at-the-base or fade-from-a-point mask a
    material mixes by.

    params:
      object (str)       the mesh
      mode LINEAR (default: 0 at start rising to 1 at end, measured along end - start) | RADIAL (0 at start rising to 1
                         at the distance |end - start|)
      start, end ([x, y, z], required)   in metres, in space
      space WORLD (default) | OBJECT (the mesh's own coordinates, so the mask moves with it)
      falloff LINEAR (default) | SMOOTH (smoothstep, 3t^2 - 2t^3)
      invert (bool)      1 - the value
      target IMAGE (default) | COLOR_ATTRIBUTE
      IMAGE: imageName (default <object>_gradient; a new image, Non-Color, suffixed when taken), width / height
             (1-8192, default 512), floatBuffer (bool), uvLayer (default the active one). Each texel whose centre a UV
             triangle holds gets the gradient at the surface point there (bake_texture's own UV raster, the position
             interpolated over the triangle); the rest are (0, 0, 0, 0), so bake_dilate_margin grows it.
      COLOR_ATTRIBUTE: colorAttribute (default Gradient), FLOAT_COLOR on POINT, one value per vertex; an existing one
             must be FLOAT_COLOR on POINT.
    Values are clamped to 0-1 and written gray, alpha 1. Reply: elementsWritten (texels or vertices), readBack
    {min, max, mean} off what was written, the gradient's length in metres and its direction.
    """
    reject_unknown(params, BAKE_GRADIENT_MASK_PARAMS, "bake_gradient_mask")
    tail = "NOTHING was changed."
    np = _np()
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    if not me.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    mode = str(take(params, "mode", default="LINEAR", kind=str)).upper()
    if mode not in ("LINEAR", "RADIAL"):
        raise MifOpError("mode is LINEAR or RADIAL, got %r. %s" % (params.get("mode"), tail))
    start = np.array(_vec3(params, "start", tail))
    end = np.array(_vec3(params, "end", tail))
    span = end - start
    length = float(np.linalg.norm(span))
    if length < 1e-9:
        raise MifOpError("start and end are the same point - the gradient has no length. %s" % tail)
    space = str(take(params, "space", default="WORLD", kind=str)).upper()
    if space not in ("WORLD", "OBJECT"):
        raise MifOpError("space is WORLD or OBJECT, got %r. %s" % (params.get("space"), tail))
    falloff = str(take(params, "falloff", default="LINEAR", kind=str)).upper()
    if falloff not in ("LINEAR", "SMOOTH"):
        raise MifOpError("falloff is LINEAR or SMOOTH, got %r. %s" % (params.get("falloff"), tail))
    invert = take_bool(params, "invert", default=False)
    target = str(take(params, "target", default="IMAGE", kind=str)).upper()
    if target not in ("IMAGE", "COLOR_ATTRIBUTE"):
        raise MifOpError("target is IMAGE or COLOR_ATTRIBUTE, got %r. %s" % (params.get("target"), tail))
    image_keys = [k for k in ("imageName", "width", "height", "floatBuffer", "uvLayer") if params.get(k) is not None]
    if target == "COLOR_ATTRIBUTE" and image_keys:
        raise MifOpError("%s describe the IMAGE target; target is COLOR_ATTRIBUTE. %s" % (", ".join(image_keys), tail))
    if target == "IMAGE" and params.get("colorAttribute") is not None:
        raise MifOpError("colorAttribute names the COLOR_ATTRIBUTE target; target is IMAGE. %s" % tail)

    def value(points):
        if mode == "LINEAR":
            t = (points - start) @ span / (length * length)
        else:
            t = np.linalg.norm(points - start, axis=-1) / length
        t = np.clip(t, 0.0, 1.0)
        if falloff == "SMOOTH":
            t = t * t * (3.0 - 2.0 * t)
        return 1.0 - t if invert else t

    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    if space == "WORLD":
        mw = np.array(obj.matrix_world, dtype=np.float64)
        co = co @ mw[:3, :3].T + mw[:3, 3]
    out = {"object": obj.name, "mode": mode, "space": space, "falloff": falloff, "invert": invert, "target": target,
           "lengthM": _r(length, 6), "direction": [_r(v) for v in span / length]}
    if target == "IMAGE":
        w = take_int(params, "width", default=512)
        h = take_int(params, "height", default=512)
        if not (1 <= w <= 8192 and 1 <= h <= 8192):
            raise MifOpError("width and height are 1-8192, got %r x %r. %s" % (w, h, tail))
        uv = _uv_name(obj, take(params, "uvLayer", default=None, kind=str), tail)
        want = take(params, "imageName", default=None, kind=str) or "%s_gradient" % obj.name
        if len(want) > 63:
            raise MifOpError("imageName is at most 63 characters. %s" % tail)
        fb = take_bool(params, "floatBuffer", default=False)
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lv)
        from .ops_detailbake import _uv_raster                           # noqa: PLC0415
        field = np.zeros((h, w, 3), dtype=np.float64)
        ids = _uv_raster(obj, uv, w, h, loop_values=co[lv], into=field)[0]
        inside = ids >= 0
        if not inside.any():
            raise MifOpError("no texel centre of a %d x %d image lies in a UV triangle of '%s' (%s). %s"
                             % (w, h, obj.name, uv, tail))
        px = np.zeros((h, w, 4), dtype=np.float32)
        vals = value(field[inside])
        px[inside] = np.stack([vals, vals, vals, np.ones_like(vals)], axis=1)
        img = bpy.data.images.new(want, w, h, alpha=True, float_buffer=fb)
        try:
            set_data_colorspace(img.colorspace_settings)
        except TypeError:
            pass
        img.use_fake_user = True
        _put_pixels(img, px)
        back = _pixels(img)[..., 0][inside]
        out.update({"image": img.name, "requestedName": want, "nameWasSuffixed": img.name != want, "size": [w, h],
                    "uvLayer": uv, "elementsWritten": int(inside.sum()),
                    "coverage": _r(inside.mean(), 4), "colorSpace": img.colorspace_settings.name,
                    "isFloat": bool(img.is_float),
                    "readBack": {"min": _r(back.min()), "max": _r(back.max()), "mean": _r(back.mean())},
                    "maxWriteError": _r(np.abs(back - vals).max().item(), 6),
                    "note": "the image is in memory, kept by a fake user; save_image writes it"})
        return out
    require_editable(obj, "write a color attribute on")
    name = take(params, "colorAttribute", default="Gradient", kind=str)
    if not name or len(name) > 63 or name.startswith("."):
        raise MifOpError("colorAttribute is a name of 1-63 characters not starting with a dot, got %r. %s" % (name, tail))
    existing = me.color_attributes.get(name)
    if existing is None and me.attributes.get(name) is not None:
        raise MifOpError("'%s' has a non-color attribute named %r. %s" % (obj.name, name, tail))
    if existing is not None and (existing.data_type != "FLOAT_COLOR" or existing.domain != "POINT"):
        raise MifOpError("'%s' already has color attribute %r as %s on %s; this writes FLOAT_COLOR on POINT. %s"
                         % (obj.name, name, existing.data_type, existing.domain, tail))
    vals = value(co)
    if bpy.context.object is not None and obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    created = existing is None
    attr = me.color_attributes.new(name, "FLOAT_COLOR", "POINT") if created else existing
    if attr is None:
        raise MifOpError("color_attributes.new returned nothing for %r. %s" % (name, tail))
    flat = np.stack([vals, vals, vals, np.ones_like(vals)], axis=1).astype(np.float32).ravel()
    attr.data.foreach_set("color", flat)
    me.update()
    back = np.empty(len(flat), dtype=np.float32)
    me.color_attributes[name].data.foreach_get("color", back)
    back = back.reshape(-1, 4)[:, 0]
    out.update({"attribute": name, "created": created, "dataType": "FLOAT_COLOR", "domain": "POINT",
                "elementsWritten": len(vals),
                "readBack": {"min": _r(back.min()), "max": _r(back.max()), "mean": _r(back.mean())},
                "maxWriteError": _r(np.abs(back - vals).max().item(), 6)})
    out.update(shared_data_note(obj))
    return out


OPS = {
    "bake_texture_to_vertex_color": op_bake_texture_to_vertex_color,
    "bake_dilate_margin": op_bake_dilate_margin,
    "bake_denoise_image": op_bake_denoise_image,
    "comp_apply_to_image": op_comp_apply_to_image,
    "bake_mip_chain": op_bake_mip_chain,
    "bake_gradient_mask": op_bake_gradient_mask,
}
