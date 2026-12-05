"""Material checks - PBR values a renderer or an engine will read wrong, and the texture files behind them (2026-11-29).

WHAT THIS IS FOR. A material can describe and render without an error and still be wrong for a physically based
renderer or a game engine: a base color darker than charcoal or brighter than snow, a metallic value half way between
metal and not, a roughness map decoded through the sRGB curve, a normal map wired straight into Normal with no Normal
Map node, alpha that EEVEE throws away. describe_material reports what a material holds; these two ops JUDGE it, each
finding with what was measured, the limit, and the call that fixes it.

  material_pbr_check      the Principled BSDF's values, and the texels of an image wired straight into one, against
                          the usual physically based ranges (every range is a parameter, its default a design choice)
  material_texture_audit  every Image Texture node: the role its output plays (color, data, normal) traced through the
                          graph to the socket that decides it, the color space against that role, pixels present,
                          the file on disk, power-of-two and size, and images no material reads
  material_complexity_report  how heavy each graph is: nodes with nested groups expanded, nodes
                          reaching no output, the longest chain, distinct images and their decoded memory
  material_uv_usage       the UV maps a material reads against the UV maps of each mesh using it
  material_preview_render one material rendered on a sphere, cube or plane in a scene of its own and read back

THE DATA PATH. Materials are read from bpy.data.materials (named, or the ones the named objects' slots hold, or every
material with a user). The Principled BSDF is found by node TYPE (BSDF_PRINCIPLED), never by name, and its inputs
through ops_material's alias table, so 3.6's "Emission" and 4.0's "Emission Color" are one input. Node groups are
followed into. The checks are read-only; material_preview_render renders in a scene it makes and removes again,
and proves every bpy.data collection's count unchanged.

UNITS. Base color values are linear in Blender; they are judged here as 8-bit sRGB (0-255), the scale the usual ranges
are quoted in, by the sRGB transfer curve (IEC 61966-2-1). An image's texels are read as stored: a byte image tagged
sRGB holds sRGB values, a float image holds linear ones and is converted.

BLENDER VERSIONS. From 4.2 a material's render method is surface_render_method (DITHERED honours alpha); before it,
EEVEE's blend_method OPAQUE drops alpha entirely - so the alpha finding branches on the property, not the version
string. Principled inputs moved in 4.0 (Emission Color, Specular IOR Level, Coat Weight); the alias table resolves both.
"""
import math
import os

import bpy

from .ops_common import colorspace_interop, MifOpError, get_object, reject_unknown, rnd, take, take_bool, take_float, take_int
from .ops_material import _resolve_input

# ------------------------------------------------------------------------------------------------- shared helpers

_SAMPLE_CAP = 262144            # design choice: texels read per image (a 4096 map is sampled every 8th texel)
_TEXEL_SHARE = 0.05             # design choice: a texture fails a range when more than 5% of its texels are outside it
_METAL_GREY_SHARE = 0.25        # design choice: a metallic map is "in between" when over 25% of texels are 0.1-0.9
_PASS_THROUGH = {"REROUTE"}
_DEPTH = 24


def srgb8(linear):
    """A linear value 0-1 -> 8-bit sRGB (IEC 61966-2-1's transfer curve)."""
    c = min(1.0, max(0.0, float(linear)))
    s = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055
    return round(s * 255.0, 2)


def materials_for(params, tail):
    """(materials, how they were chosen) from materials | objects | object, default every material with a user."""
    if params.get("materials") is not None and (params.get("objects") is not None or params.get("object") is not None):
        raise MifOpError("pass materials OR objects, not both. %s" % tail)
    mats = []
    if params.get("materials") is not None:
        raw = params["materials"]
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list) or not raw or not all(isinstance(n, str) for n in raw):
            raise MifOpError("materials is a list of material names. %s" % tail)
        for n in dict.fromkeys(raw):
            m = bpy.data.materials.get(n)
            if m is None:
                have = sorted(x.name for x in bpy.data.materials)[:25]
                raise MifOpError("no material named '%s'. This file has: %s. %s" % (n, ", ".join(have) or "(none)",
                                                                                     tail))
            mats.append(m)
        return mats, "materials"
    raw = params.get("objects", params.get("object"))
    if raw is not None:
        names = [raw] if isinstance(raw, str) else raw
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise MifOpError("objects is a list of object names. %s" % tail)
        for n in names:
            for s in get_object(n).material_slots:
                if s.material is not None and s.material not in mats:
                    mats.append(s.material)
        if not mats:
            raise MifOpError("%s hold no material in any slot - there is nothing to check. %s" % (names, tail))
        return mats, "objects"
    mats = [m for m in bpy.data.materials if m.users > 0 and not getattr(m, "is_grease_pencil", False)]
    if not mats:
        raise MifOpError("this file has no material with a user - there is nothing to check (an empty check is not a "
                         "pass). %s" % tail)
    return mats, "every material with a user"


def _trees(mat):
    """The material's node tree and every group tree inside it, each once."""
    if not mat.use_nodes or mat.node_tree is None:
        return []
    out, stack, seen = [], [mat.node_tree], set()
    while stack:
        t = stack.pop()
        if t.as_pointer() in seen:
            continue
        seen.add(t.as_pointer())
        out.append(t)
        for n in t.nodes:
            if n.type == "GROUP" and getattr(n, "node_tree", None) is not None:
                stack.append(n.node_tree)
    return out


def _source_of(sock, depth=0):
    """The node feeding an input socket, past reroutes - (node, output socket) or (None, None)."""
    if not sock.is_linked or depth > _DEPTH:
        return None, None
    link = sock.links[0]
    if link.from_node.type in _PASS_THROUGH:
        return _source_of(link.from_node.inputs[0], depth + 1)
    return link.from_node, link.from_socket


def _image_stats(img, kind):
    """Texel statistics of an image, sampled to _SAMPLE_CAP: for kind 'color' the share of texels whose brightest
    channel (8-bit sRGB) is under lo / over hi is computed by the caller from the returned array; returns
    (values, how) where values is a numpy array of the brightest channel in 8-bit sRGB ('color') or channel R as 0-1
    ('data'), or (None, why)."""
    import numpy as np                                          # noqa: PLC0415 - Blender ships numpy
    try:
        w, h, ch = int(img.size[0]), int(img.size[1]), int(img.channels)
    except (AttributeError, RuntimeError):
        return None, "the image cannot be read"
    if w * h == 0 or ch < 1:
        return None, "the image has no pixels (0 x 0)"
    px = np.empty(w * h * ch, dtype=np.float32)
    try:
        img.pixels.foreach_get(px)
    except (RuntimeError, ValueError):
        return None, "the image's pixels cannot be read"
    px = px.reshape(-1, ch)
    step = max(1, int(math.ceil((w * h) / float(_SAMPLE_CAP))))
    px = px[::step]
    if kind == "color":
        rgb = px[:, :3] if ch >= 3 else np.repeat(px[:, :1], 3, axis=1)
        if img.is_float or img.colorspace_settings.is_data:
            c = np.clip(rgb, 0.0, 1.0)
            rgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
        return np.clip(rgb.max(axis=1), 0.0, 1.0) * 255.0, "brightest channel, 8-bit sRGB, every %d texel(s)" % step
    return np.clip(px[:, 0], 0.0, 1.0), "channel R, 0-1, every %d texel(s)" % step


def _principled_nodes(mat):
    return [n for t in _trees(mat) for n in t.nodes if n.type == "BSDF_PRINCIPLED"]


# ------------------------------------------------------------------------------------------------ material_pbr_check

MATERIAL_PBR_CHECK_PARAMS = ("materials", "objects", "object", "albedoMinSrgb", "albedoMaxSrgb", "metalMinSrgb",
                             "sampleTextures")


def _finding(rows, check, severity, inp, measured, limit, why, fix):
    rows.append({"check": check, "severity": severity, "input": inp, "measured": measured, "limit": limit,
                 "why": why, "fix": fix})


def _check_principled(mat, bsdf, lims, sample, findings, judged, not_judged):
    lo, hi, metal_lo = lims

    def sock(prop):
        return _resolve_input(bsdf, prop)

    def value(prop):
        s = sock(prop)
        if s is None or s.is_linked:
            return None
        v = s.default_value
        return list(v) if hasattr(v, "__len__") else float(v)

    m_sock = sock("metallic")
    metallic = value("metallic")
    # ---- metallic
    if metallic is not None:
        judged.append("metallic")
        if 0.1 < metallic < 0.9:
            _finding(findings, "partialMetal", "warn", "metallic", round(metallic, 4), "0-0.1 or 0.9-1",
                     "a surface is a metal or it is not: a value between blends two materials, which reads as a dusty "
                     "or plastic-coated metal in every renderer",
                     "set_material_properties metallic 0 or 1 (or a mask texture where two materials meet)")
    elif m_sock is not None and m_sock.is_linked:
        node, out = _source_of(m_sock)
        if sample and node is not None and node.type == "TEX_IMAGE" and node.image is not None and out.name == "Color":
            texels, how = _image_stats(node.image, "data")
            if texels is not None:
                judged.append("metallic (texture)")
                share = float(((texels > 0.1) & (texels < 0.9)).mean())
                if share > _METAL_GREY_SHARE:
                    _finding(findings, "partialMetalTexture", "warn", "metallic",
                             {"image": node.image.name, "shareBetween": round(share, 4), "sampled": how},
                             "under %g of texels between 0.1 and 0.9" % _METAL_GREY_SHARE,
                             "a metallic map is a mask - mostly 0 or 1; grey over much of it blends metal and non-metal",
                             "repaint the mask toward 0 and 1, or check the image is the metallic map and not roughness")
            else:
                not_judged.append({"input": "metallic", "why": how})
        else:
            not_judged.append({"input": "metallic", "why": "driven by a node chain, not an image wired straight in"})

    # ---- base color
    bc_sock = sock("baseColor")
    metal = metallic is not None and metallic >= 0.5
    bc = value("baseColor")
    if bc is not None:
        judged.append("baseColor")
        s8 = [srgb8(c) for c in bc[:3]]
        top = max(s8)
        if metal:
            if top < metal_lo:
                _finding(findings, "metalTooDark", "warn", "baseColor", {"srgb8": s8}, "brightest channel >= %g" %
                         metal_lo, "a metal's base color is its reflectance, 70-100%% for raw metals - under %g sRGB "
                         "reads as a dark plastic" % metal_lo, "set_material_properties baseColor brighter")
        else:
            if top < lo:
                _finding(findings, "albedoTooDark", "warn", "baseColor", {"srgb8": s8}, "brightest channel >= %g" % lo,
                         "no common non-metal is darker than about %g sRGB (charcoal); a darker albedo makes lighting "
                         "read wrong and an engine's GI too dark" % lo, "set_material_properties baseColor brighter")
            if top > hi:
                _finding(findings, "albedoTooBright", "warn", "baseColor", {"srgb8": s8},
                         "brightest channel <= %g" % hi,
                         "no common non-metal reflects more than about %g sRGB (fresh snow); brighter bounces more "
                         "light than it receives in a GI bake" % hi, "set_material_properties baseColor darker")
    elif bc_sock is not None and bc_sock.is_linked:
        node, out = _source_of(bc_sock)
        if sample and node is not None and node.type == "TEX_IMAGE" and node.image is not None and out.name == "Color":
            vals, how = _image_stats(node.image, "color")
            if vals is not None and metallic is None and m_sock is not None and m_sock.is_linked:
                not_judged.append({"input": "baseColor (texture)",
                                   "why": "metallic is driven by a map, so which texels are metal is not known here"})
            elif vals is not None:
                judged.append("baseColor (texture)")
                if metal:
                    share = float((vals < metal_lo).mean())
                    if share > _TEXEL_SHARE:
                        _finding(findings, "metalTooDarkTexture", "warn", "baseColor",
                                 {"image": node.image.name, "shareUnder": round(share, 4), "sampled": how},
                                 "at most %g of texels under %g" % (_TEXEL_SHARE, metal_lo),
                                 "a metal's base color is its reflectance; dark texels read as dark plastic",
                                 "brighten the map's metal areas")
                else:
                    dark = float((vals < lo).mean())
                    bright = float((vals > hi).mean())
                    if dark > _TEXEL_SHARE:
                        _finding(findings, "albedoTooDarkTexture", "warn", "baseColor",
                                 {"image": node.image.name, "shareUnder": round(dark, 4), "sampled": how},
                                 "at most %g of texels under %g" % (_TEXEL_SHARE, lo),
                                 "texels darker than about %g sRGB are darker than any common non-metal - often baked "
                                 "shadow or AO left in an albedo" % lo, "lift the map's darks, or remove baked shading")
                    if bright > _TEXEL_SHARE:
                        _finding(findings, "albedoTooBrightTexture", "warn", "baseColor",
                                 {"image": node.image.name, "shareOver": round(bright, 4), "sampled": how},
                                 "at most %g of texels over %g" % (_TEXEL_SHARE, hi),
                                 "texels brighter than about %g sRGB reflect more than any common non-metal - often a "
                                 "baked highlight" % hi, "bring the map's brights down")
            else:
                not_judged.append({"input": "baseColor", "why": how})
        else:
            not_judged.append({"input": "baseColor", "why": "driven by a node chain, not an image wired straight in"})

    # ---- roughness
    rough = value("roughness")
    if rough is not None:
        judged.append("roughness")
        if rough < 0.02:
            _finding(findings, "mirrorRoughness", "info", "roughness", round(rough, 4), ">= 0.02",
                     "roughness under 0.02 is a perfect mirror; few real surfaces are, and it aliases as sparkle at a "
                     "distance in an engine", "set_material_properties roughness (0.05 and up for polished surfaces)")

    # ---- alpha against the render method
    a_sock = sock("alpha")
    alpha = value("alpha")
    uses_alpha = (alpha is not None and alpha < 1.0) or (a_sock is not None and a_sock.is_linked)
    if a_sock is not None:
        judged.append("alpha")
    if uses_alpha and "surface_render_method" not in mat.bl_rna.properties \
            and getattr(mat, "blend_method", None) == "OPAQUE":
        _finding(findings, "alphaIgnored", "fail", "alpha",
                 {"alpha": round(alpha, 4) if alpha is not None else "linked", "blendMethod": "OPAQUE"},
                 "blend method CLIP, HASHED or BLEND",
                 "on Blender %s EEVEE draws a material with blend method OPAQUE fully opaque, whatever its alpha"
                 % bpy.app.version_string, "set_material_settings blendMethod HASHED (or CLIP, or BLEND)")

    # ---- the normal input
    n_sock = bsdf.inputs.get("Normal")
    if n_sock is not None and n_sock.is_linked:
        judged.append("normal")
        node, out = _source_of(n_sock)
        if node is not None and node.type == "TEX_IMAGE":
            _finding(findings, "normalWithoutNormalMap", "fail", "normal", {"image": getattr(node.image, "name", None),
                                                                            "output": out.name},
                     "Image Texture -> Normal Map -> Normal",
                     "an image wired straight into Normal is read as a world-space direction: a tangent-space map's "
                     "0.5 grey means 'tilted' and the surface shades as if lit from one side",
                     "set_material_texture role normal (it puts a Normal Map node between)")
        elif node is not None and node.type == "NORMAL_MAP":
            st = node.inputs.get("Strength")
            if st is not None and not st.is_linked and float(st.default_value) <= 0.0:
                _finding(findings, "normalMapOff", "warn", "normal", round(float(st.default_value), 4), "> 0",
                         "the Normal Map node's strength is 0, so the map does nothing", "set its Strength to 1")


def op_material_pbr_check(params):
    """Judge materials' Principled BSDF values - and the texels of an image wired straight into an input - against the
    usual physically based ranges; every finding has what was measured, the limit, why and the fix.

    params:
      materials (list[str])   these materials; or
      objects / object        the materials these objects' slots hold; default every material with a user
      albedoMinSrgb (float)   the darkest non-metal base color, 8-bit sRGB on its brightest channel, default 30 (about
                              charcoal) - a design choice from the usual PBR authoring range; pass your own
      albedoMaxSrgb (float)   the brightest non-metal, default 240 (about fresh snow)
      metalMinSrgb (float)    the darkest raw metal, default 180 (reflectance about 70%)
      sampleTextures (bool)   read the texels of an image wired straight into Base Color or Metallic, default true
    replies materials [{material, principled (count), findings [{check, severity fail|warn|info, input, measured,
    limit, why, fix}], judged, notJudged [{input, why}], follows}], counts, and failing / warning material names.
    Read-only.
    """
    reject_unknown(params, MATERIAL_PBR_CHECK_PARAMS, "material_pbr_check")
    tail = "NOTHING was measured."
    lo = take_float(params, "albedoMinSrgb", default=30.0)
    hi = take_float(params, "albedoMaxSrgb", default=240.0)
    metal_lo = take_float(params, "metalMinSrgb", default=180.0)
    for key, v in (("albedoMinSrgb", lo), ("albedoMaxSrgb", hi), ("metalMinSrgb", metal_lo)):
        if not (math.isfinite(v) and 0.0 <= v <= 255.0):
            raise MifOpError("%s is an 8-bit sRGB level, 0 to 255, not %r. %s" % (key, v, tail))
    if lo >= hi:
        raise MifOpError("albedoMinSrgb (%g) must be under albedoMaxSrgb (%g). %s" % (lo, hi, tail))
    sample = take_bool(params, "sampleTextures", default=True)
    mats, chosen = materials_for(params, tail)
    rows = []
    for mat in mats:
        findings, judged, not_judged = [], [], []
        bsdfs = _principled_nodes(mat)
        row = {"material": mat.name, "principled": len(bsdfs)}
        if not bsdfs:
            row.update({"findings": [], "judged": [], "follows": None,
                        "notJudged": [{"input": "*", "why": ("no node tree (use_nodes off)" if not mat.use_nodes
                                                             else "no Principled BSDF node - nothing to hold to the "
                                                                  "ranges")}]})
            rows.append(row)
            continue
        for bsdf in bsdfs:
            _check_principled(mat, bsdf, (lo, hi, metal_lo), sample, findings, judged, not_judged)
        if len(bsdfs) > 1:
            for f in findings:
                f["note"] = "this material has %d Principled BSDF nodes; each was checked" % len(bsdfs)
        row.update({"findings": findings, "judged": sorted(set(judged)), "notJudged": not_judged,
                    "follows": not any(f["severity"] in ("fail", "warn") for f in findings)})
        rows.append(row)
    failing = [r["material"] for r in rows if any(f["severity"] == "fail" for f in r["findings"])]
    warning = [r["material"] for r in rows if r["material"] not in failing
               and any(f["severity"] == "warn" for f in r["findings"])]
    unjudged = [r["material"] for r in rows if not r["principled"]]
    out = {"chosenBy": chosen, "materialsChecked": len(rows), "materials": rows, "failing": failing,
           "warning": warning, "noPrincipled": unjudged,
           "follows": not failing and not warning and len(unjudged) < len(rows),
           "limits": {"albedoMinSrgb": lo, "albedoMaxSrgb": hi, "metalMinSrgb": metal_lo,
                      "texelShare": _TEXEL_SHARE, "metalGreyShare": _METAL_GREY_SHARE},
           "rule": ("base color judged as 8-bit sRGB on its brightest channel; a material with metallic 0.5 or more is "
                    "held to the metal range. Ranges are the usual PBR authoring guidance and parameters, not a "
                    "renderer's law")}
    if len(unjudged) == len(rows):
        out["note"] = "none of these materials has a Principled BSDF - nothing was held to a range"
    return out


# ------------------------------------------------------------------------------------------- material_texture_audit

MATERIAL_TEXTURE_AUDIT_PARAMS = ("materials", "objects", "object", "maxSize", "unread")

# Inputs of nodes that decide a role on their own (by node type -> {input name: role})
_ROLE_INPUTS = {
    "NORMAL_MAP": {"Color": "normal"},
    "BUMP": {"Height": "data", "Distance": "data", "Strength": "data"},
    "DISPLACEMENT": {"Height": "data", "Midlevel": "data", "Scale": "data"},
    "VECTOR_DISPLACEMENT": {"Vector": "data"},
}
_SEPARATE = {"SEPARATE_COLOR", "SEPRGB", "SEPHSV", "SEPXYZ", "RGBTOBW"}


def _tree_paths(mat, cap=64):
    """[(tree, outer)] - the material's tree with outer (), and each group tree once per chain of group nodes that
    reaches it from the material's tree (outer = those group nodes, outermost first), at most `cap` chains."""
    if not mat.use_nodes or mat.node_tree is None:
        return []
    out, stack = [], [(mat.node_tree, ())]
    while stack and len(out) < cap:
        t, outer = stack.pop()
        out.append((t, outer))
        if len(outer) >= _DEPTH:
            continue
        for n in t.nodes:
            nt = getattr(n, "node_tree", None) if n.type == "GROUP" else None
            if nt is not None and all(g.node_tree is not nt for g in outer) and nt is not mat.node_tree:
                stack.append((nt, outer + (n,)))
    return out


def _roles(out_sock, path, depth=0, outer=()):
    """Every role the output socket's links end in: (role, where) pairs. A role is decided by the first socket that
    can decide it: a Normal Map node's Color is 'normal'; a Bump or Displacement height is 'data'; a separate-channel
    node or any VALUE input (a Fac, a Math input) is 'data'; a shader's color input is 'color', its value input
    'data', a vector input named like Normal is 'normal-direct'. A color input of any other node passes on.

    THROUGH NODE GROUPS (EXTENDED 2026-12-02): a link into a group node's input carries on from the matching Group
    Input socket inside the group (matched by socket identifier, every Group Input node), and a link into a Group
    Output inside a group carries on from the matching output of the group node it was entered through (`outer`, the
    chain of group nodes, outermost first). It was 'unknown (a group socket)', so an albedo read through a group
    never met the colour-space check. A group input nothing inside reads is 'unused'."""
    found = []
    if depth > _DEPTH:
        return [("unknown", path + " (too deep)")]
    for link in out_sock.links:
        if not link.is_valid or getattr(link, "is_muted", False):
            continue
        node, sock = link.to_node, link.to_socket
        where = "%s.%s" % (node.name, sock.name)
        if node.type in _PASS_THROUGH:
            found += _roles(node.outputs[0], path, depth + 1, outer)
            continue
        if node.type == "GROUP" and getattr(node, "node_tree", None) is not None:
            inner = [o for gi in node.node_tree.nodes if gi.type == "GROUP_INPUT"
                     for o in gi.outputs if o.identifier == sock.identifier]
            got = []
            for o in inner:
                got += _roles(o, "%s>%s" % (where, node.node_tree.name), depth + 1, outer + (node,))
            found += got or [("unused", where + " (the group does not read it)")]
            continue
        if node.type == "GROUP_OUTPUT" and outer:
            g = outer[-1]
            outs = [o for o in g.outputs if o.identifier == sock.identifier]
            got = []
            for o in outs:
                got += _roles(o, "%s<%s" % (where, g.name), depth + 1, outer[:-1])
            found += got or [("unused", where + " (the group's output feeds nothing)")]
            continue
        decided = _ROLE_INPUTS.get(node.type, {}).get(sock.name)
        if decided:
            found.append((decided, where))
            continue
        if node.type in _SEPARATE:
            found.append(("data", where))
            continue
        if node.type in ("OUTPUT_MATERIAL", "OUTPUT_WORLD", "OUTPUT_LIGHT"):
            found.append(("data" if sock.name == "Displacement" else "unknown", where))
            continue
        if node.type == "GROUP" or node.type == "GROUP_OUTPUT":
            found.append(("unknown", where + " (a group socket)"))
            continue
        is_shader = any(o.type == "SHADER" for o in node.outputs)
        if sock.type == "VALUE":
            found.append(("data", where))
        elif sock.type == "VECTOR":
            if "normal" in sock.name.lower() or "tangent" in sock.name.lower():
                found.append(("normal-direct", where))
            else:
                found.append(("data", where))
        elif sock.type == "RGBA":
            if is_shader:
                found.append(("color", where))
            else:
                passed = []
                for o in node.outputs:
                    if o.is_linked and o.type in ("RGBA", "VALUE", "VECTOR"):
                        passed += _roles(o, where, depth + 1)
                found += passed or [("unused", where)]
        else:
            found.append(("unknown", where))
    return found


def _pow2(n):
    return n > 0 and n & (n - 1) == 0


def op_material_texture_audit(params):
    """Audit every Image Texture node of materials: the role its output plays traced to the socket that decides it,
    the color space against that role, pixels, the file on disk, power-of-two and size - and images no material reads.

    params:
      materials (list[str])   these materials; or
      objects / object        the materials these objects' slots hold; default every material with a user
      maxSize (int)           the largest side a texture may have, default 4096 - a design choice (engines take up to
                              16384); pass your target's
      unread (bool)           also list images in the file that no material's node tree reads, default true
    replies textures [{material, node, image, role, roles, colorSpace, isData, sizePx, file, fileExists, packed,
    findings}], findings by check, per material, imagesUnread. Read-only.
    """
    reject_unknown(params, MATERIAL_TEXTURE_AUDIT_PARAMS, "material_texture_audit")
    tail = "NOTHING was measured."
    max_size = take_int(params, "maxSize", default=4096)
    if not 1 <= max_size <= 65536:
        raise MifOpError("maxSize is a side in pixels from 1 to 65536, not %r. %s" % (max_size, tail))
    want_unread = take_bool(params, "unread", default=True)
    mats, chosen = materials_for(params, tail)
    rows, findings = [], []
    image_roles = {}
    per_material = []

    def flag(row, check, severity, measured, limit, why, fix):
        f = {"check": check, "severity": severity, "material": row["material"], "node": row["node"],
             "image": row["image"], "measured": measured, "limit": limit, "why": why, "fix": fix}
        row["findings"].append(check)
        findings.append(f)

    for mat in mats:
        mrows = []
        paths = {}
        for tree, outer in _tree_paths(mat):
            paths.setdefault(tree.as_pointer(), (tree, []))[1].append(outer)
        for tree, outers in paths.values():
            for n in tree.nodes:
                if n.type != "TEX_IMAGE":
                    continue
                img = n.image
                roles = []
                if "Color" in n.outputs:     # an image inside a group: traced out through each chain reaching it
                    for outer in outers:
                        for rw in _roles(n.outputs["Color"], n.name, 0, outer):
                            if rw not in roles:
                                roles.append(rw)
                kinds = sorted({r for r, _w in roles if r not in ("unused", "unknown")})
                alpha_used = "Alpha" in n.outputs and n.outputs["Alpha"].is_linked
                row = {"material": mat.name, "node": n.name, "tree": tree.name if tree is not mat.node_tree else None,
                       "image": img.name if img is not None else None,
                       "role": kinds[0] if len(kinds) == 1 else ("mixed" if kinds else None),
                       "roles": [{"role": r, "at": w} for r, w in roles], "alphaUsed": alpha_used, "findings": []}
                mrows.append(row)
                if img is None:
                    flag(row, "noImage", "fail", None, "an image", "the node has no image, so it renders magenta",
                         "set_material_texture, or delete the node")
                    continue
                size = [int(img.size[0]), int(img.size[1])]
                cs = img.colorspace_settings
                src = bpy.path.abspath(img.filepath) if img.filepath else ""
                row.update({"colorSpace": cs.name, "colorSpaceInteropId": colorspace_interop(cs), "isData": bool(cs.is_data), "sizePx": size, "source": img.source,
                            "file": src or None, "packed": img.packed_file is not None,
                            "fileExists": bool(src) and os.path.isfile(src)})
                if not roles and not alpha_used:
                    flag(row, "unconnected", "info", None, "linked", "the node feeds nothing: loaded and unused",
                         "wire it, or delete the node")
                if img.source in ("FILE", "SEQUENCE", "TILED") and not row["packed"] and not row["fileExists"]:
                    flag(row, "fileMissing", "fail", src or None, "a file on disk, or packed",
                         "the image's file is not on disk and it is not packed: another machine or a reopen renders "
                         "magenta", "manage_external_data FIND_MISSING, or PACK_ALL")
                if size == [0, 0]:
                    flag(row, "noPixels", "fail", size, "pixels", "the image has no pixels - its source did not "
                         "resolve", "reload_image, or manage_external_data FIND_MISSING")
                    continue
                for r, w in roles:
                    image_roles.setdefault(img.name, set()).add(r)
                    if r in ("data", "normal") and not cs.is_data:
                        flag(row, "colorSpaceForRole", "fail", {"colorSpace": cs.name, "role": r, "at": w},
                             "Non-Color (a data color space)",
                             "a %s map decoded through the %s curve hands the shader wrong values - mid grey 0.5 "
                             "reads as 0.21" % (r, cs.name), "image colorspace Non-Color (set_material_texture sets "
                             "it by role)")
                    elif r == "color" and cs.is_data:
                        flag(row, "colorSpaceForRole", "warn", {"colorSpace": cs.name, "role": r, "at": w},
                             "a color space (sRGB)", "a color map read as data skips the sRGB decode, so it renders "
                             "washed out", "image colorspace sRGB")
                    elif r == "normal-direct":
                        flag(row, "normalWithoutNormalMap", "fail", {"at": w}, "Image -> Normal Map -> Normal",
                             "an image wired straight into a normal input is read as a world-space direction",
                             "set_material_texture role normal (it adds the Normal Map node)")
                if "color" in kinds and ("data" in kinds or "normal" in kinds):
                    flag(row, "roleConflict", "fail", kinds, "one role per image node",
                         "one output feeds both a color and a data input, and one color space cannot be right for "
                         "both", "split the image into two nodes, or pack the data channels in their own map")
                if not (_pow2(size[0]) and _pow2(size[1])):
                    flag(row, "notPowerOfTwo", "warn", size, "both sides a power of two",
                         "engines build no mip chain for it (Unreal) or rescale it on import, and it cannot stream",
                         "resize_image to a power of two")
                if max(size) > max_size:
                    flag(row, "overMaxSize", "warn", size, "<= %d" % max_size,
                         "larger than the side you set for this target", "resize_image")
        sizes = {tuple(r["sizePx"]) for r in mrows if r.get("sizePx") and r["sizePx"] != [0, 0]}
        entry = {"material": mat.name, "imageNodes": len(mrows),
                 "findings": sum(len(r["findings"]) for r in mrows)}
        if len(sizes) > 1:
            entry["sizes"] = sorted([list(s) for s in sizes])
            entry["sizeNote"] = ("this material's maps are %d different sizes - texel density differs per map, a "
                                 "baked set is usually one size" % len(sizes))
        per_material.append(entry)
        rows.extend(mrows)
    # one image read with two roles across nodes
    for name, rs in sorted(image_roles.items()):
        rs = {r for r in rs if r not in ("unused", "unknown")}
        if "color" in rs and rs & {"data", "normal"}:
            findings.append({"check": "imageRoleConflict", "severity": "fail", "material": None, "node": None,
                             "image": name, "measured": sorted(rs), "limit": "one role per image",
                             "why": "the image is read as color in one place and as data in another; its one color "
                                    "space is wrong for one of them", "fix": "load the file twice, one per role"})
    read = set()
    for m in bpy.data.materials:
        for t in _trees(m):
            for n in t.nodes:
                if n.type == "TEX_IMAGE" and n.image is not None:
                    read.add(n.image.name)
    unread = None
    if want_unread:
        unread = [{"image": i.name, "users": i.users, "fakeUser": i.use_fake_user, "source": i.source}
                  for i in bpy.data.images if i.name not in read and i.type not in ("RENDER_RESULT", "COMPOSITING")
                  and i.source in ("FILE", "GENERATED", "SEQUENCE", "TILED", "MOVIE")]
    if not rows:
        raise MifOpError("%s hold no Image Texture node - there is nothing to audit (an empty audit is not a pass). "
                         "%s" % ([m.name for m in mats][:25], tail))
    by_check = {}
    for f in findings:
        by_check[f["check"]] = by_check.get(f["check"], 0) + 1
    out = {"chosenBy": chosen, "materialsChecked": len(mats), "imageNodes": len(rows), "textures": rows,
           "findings": findings, "findingCounts": by_check, "perMaterial": per_material, "maxSize": max_size,
           "follows": not any(f["severity"] in ("fail", "warn") for f in findings),
           "rule": ("a role is decided by the first socket that can decide it: a Normal Map node's Color is normal, a "
                    "Bump or Displacement height, a channel split or any value input is data, a shader's color input "
                    "is color; data and normal maps must be in a data color space (Non-Color)")}
    if unread is not None:
        out["imagesUnread"] = unread
    return out


# ------------------------------------------------------------------------------------- material_complexity_report

MATERIAL_COMPLEXITY_REPORT_PARAMS = ("materials", "objects", "object", "maxNodes", "maxTextures", "maxTextureMb")
_TERMINAL_TYPES = ("OUTPUT_MATERIAL",)
_BYTES_FLOAT = 4                   # a float image holds 4 bytes a channel in memory
_BYTES_BYTE = 1                    # a byte image 1


def _active_output(tree):
    outs = [n for n in tree.nodes if n.type in _TERMINAL_TYPES]
    act = [n for n in outs if getattr(n, "is_active_output", False)]
    return (act or outs or [None])[0], outs


def _reach_back(tree, start):
    seen, todo = set(), [start.name] if start is not None else []
    back = {}
    for lk in tree.links:
        if lk.is_valid and not getattr(lk, "is_muted", False):
            back.setdefault(lk.to_node.name, []).append(lk.from_node.name)
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        todo.extend(back.get(n, ()))
    return seen


def _chain(tree, start):
    """The longest run of nodes, in links, from any node to `start` (the output counted)."""
    back = {}
    for lk in tree.links:
        if lk.is_valid and not getattr(lk, "is_muted", False):
            back.setdefault(lk.to_node.name, set()).add(lk.from_node.name)
    memo = {}

    def depth(n, trail=()):
        if n in memo:
            return memo[n]
        if n in trail or len(trail) > 256:
            return 0
        memo[n] = 1 + max([depth(m, trail + (n,)) for m in back.get(n, ())] or [0])
        return memo[n]
    return depth(start.name) if start is not None else 0


def op_material_complexity_report(params):
    """Measure how heavy each material's node graph is - nodes with nested groups expanded, the nodes that reach no
    output, the longest chain, image textures and their decoded memory - against limits you set.

    params:
      materials (list[str]) / objects / object   as material_pbr_check; default every material with a user
      maxNodes (int)        nodes (nested groups expanded) above which a material is flagged, default 150
      maxTextures (int)     distinct images, default 8
      maxTextureMb (float)  decoded image memory (width x height x channels x 1 byte, or 4 for a float image), default
                            128 MB
    Every limit is a design choice (a PBR set is 3-5 maps), not a renderer's. Per material: nodes, nodesExpanded, groups
    and their nesting depth, deadNodes (reaching no active Material Output, frames and the output aside), longestChain,
    imageNodes, images [{image, size, channels, float, bytes}], textureBytes, outputs and which is active, and findings.
    Read-only.
    """
    reject_unknown(params, MATERIAL_COMPLEXITY_REPORT_PARAMS, "material_complexity_report")
    tail = "NOTHING was measured."
    max_nodes = take_int(params, "maxNodes", default=150)
    max_tex = take_int(params, "maxTextures", default=8)
    max_mb = take_float(params, "maxTextureMb", default=128.0)
    if not (1 <= max_nodes <= 100000 and 1 <= max_tex <= 10000 and math.isfinite(max_mb) and max_mb > 0):
        raise MifOpError("maxNodes 1-100000, maxTextures 1-10000 and maxTextureMb above 0, got %r, %r, %r. %s"
                         % (max_nodes, max_tex, max_mb, tail))
    mats, chosen = materials_for(params, tail)
    rows = []
    for mat in mats:
        row = {"material": mat.name, "findings": []}
        if not mat.use_nodes or mat.node_tree is None:
            row.update({"nodes": 0, "note": "use_nodes is off - the material is its flat viewport colour"})
            rows.append(row)
            continue
        top = mat.node_tree
        trees = _trees(mat)
        depth = {top.as_pointer(): 0}
        for t in trees:
            for n in t.nodes:
                if n.type == "GROUP" and getattr(n, "node_tree", None) is not None:
                    depth[n.node_tree.as_pointer()] = max(depth.get(n.node_tree.as_pointer(), 0),
                                                          depth.get(t.as_pointer(), 0) + 1)
        expanded = 0

        def count(t, d=0):
            if d > _DEPTH:
                return 0
            c = 0
            for n in t.nodes:
                c += 1
                if n.type == "GROUP" and getattr(n, "node_tree", None) is not None:
                    c += count(n.node_tree, d + 1)
            return c
        expanded = count(top)
        out_node, outs = _active_output(top)
        live = _reach_back(top, out_node)
        dead = sorted(n.name for n in top.nodes if n.name not in live and n.type not in ("FRAME",)
                      and n not in outs)
        images, seen = [], set()
        image_nodes = 0
        for t in trees:
            for n in t.nodes:
                if n.type == "TEX_IMAGE":
                    image_nodes += 1
                    img = n.image
                    if img is not None and img.name not in seen:
                        seen.add(img.name)
                        w, h = int(img.size[0]), int(img.size[1])
                        ch = int(img.channels)
                        per = _BYTES_FLOAT if img.is_float else _BYTES_BYTE
                        images.append({"image": img.name, "size": [w, h], "channels": ch, "float": bool(img.is_float),
                                       "bytes": w * h * ch * per})
        tex_bytes = sum(i["bytes"] for i in images)
        surf = out_node.inputs.get("Surface") if out_node is not None else None
        row.update({"nodes": len(top.nodes), "nodesExpanded": expanded,
                    "groups": sorted({n.node_tree.name for t in trees for n in t.nodes
                                      if n.type == "GROUP" and getattr(n, "node_tree", None) is not None}),
                    "groupDepth": max(depth.values()), "deadNodes": dead, "longestChain": _chain(top, out_node),
                    "imageNodes": image_nodes, "images": images, "textureBytes": tex_bytes,
                    "textureMb": round(tex_bytes / 1048576.0, 3), "outputs": [n.name for n in outs],
                    "activeOutput": out_node.name if out_node is not None else None})

        def flag(check, severity, measured, limit, why, fix):
            row["findings"].append({"check": check, "severity": severity, "measured": measured, "limit": limit,
                                    "why": why, "fix": fix})
        if out_node is None:
            flag("noOutput", "fail", 0, "a Material Output", "the tree has no Material Output, so nothing renders "
                 "from it", "add_group_node ShaderNodeOutputMaterial and link a shader into Surface")
        elif surf is not None and not surf.is_linked:
            flag("surfaceUnlinked", "fail", out_node.name, "a shader into Surface",
                 "the active Material Output's Surface is not linked, so the material has no surface shader",
                 "link_group_nodes a shader into Surface")
        if len(outs) > 1:
            flag("severalOutputs", "info", [n.name for n in outs], "one", "only the active output (%s) renders"
                 % (out_node.name if out_node is not None else "none"), "remove_node the others")
        if dead:
            flag("deadNodes", "info", len(dead), 0, "these nodes reach no output - evaluated by nothing, kept in the "
                 "file", "remove_node them, or wire them in")
        if expanded > max_nodes:
            flag("overMaxNodes", "warn", expanded, "<= %d" % max_nodes, "more nodes than the limit you set",
                 "bake it (bake_texture_set) or simplify")
        if len(images) > max_tex:
            flag("overMaxTextures", "warn", len(images), "<= %d" % max_tex, "more distinct images than the limit",
                 "pack channels (channel_pack_image), or bake to a set")
        if tex_bytes > max_mb * 1048576.0:
            flag("overTextureMemory", "warn", row["textureMb"], "<= %g MB" % max_mb,
                 "the decoded images take more memory than the limit", "resize_image, or use byte images for data")
        rows.append(row)
    flagged = [r["material"] for r in rows if any(f["severity"] in ("fail", "warn") for f in r["findings"])]
    return {"chosenBy": chosen, "materialsChecked": len(rows), "materials": rows, "flagged": flagged,
            "follows": not flagged,
            "limits": {"maxNodes": max_nodes, "maxTextures": max_tex, "maxTextureMb": max_mb},
            "rule": ("nodes are counted with every nested group expanded where it is used; a dead node is one with no "
                     "link path to the active Material Output; texture memory is width x height x channels at 1 byte, "
                     "or 4 for a float image, each distinct image once - the decoded size, not the file's")}


# ------------------------------------------------------------------------------------------- material_uv_usage

MATERIAL_UV_USAGE_PARAMS = ("materials", "objects", "object")


def _uv_reads(mat):
    """Every place a material reads a UV map: (node, kind, uv map name or '' for the active render map)."""
    reads = []
    for t in _trees(mat):
        for n in t.nodes:
            if n.type == "UVMAP":
                if any(o.is_linked for o in n.outputs):
                    reads.append((n.name, "uvMapNode", n.uv_map or ""))
            elif n.type == "TEX_IMAGE":
                vec = n.inputs.get("Vector")
                if vec is not None and not vec.is_linked and any(o.is_linked for o in n.outputs):
                    reads.append((n.name, "imageImplicit", ""))
            elif n.type == "NORMAL_MAP":
                if n.space == "TANGENT" and n.inputs["Color"].is_linked:
                    reads.append((n.name, "normalMapTangent", n.uv_map or ""))
            elif n.type == "TEX_COORD":
                uv = n.outputs.get("UV")
                if uv is not None and uv.is_linked:
                    reads.append((n.name, "textureCoordinateUv", ""))
            elif n.type == "ATTRIBUTE":
                if any(o.is_linked for o in n.outputs) and getattr(n, "attribute_type", "GEOMETRY") == "GEOMETRY":
                    reads.append((n.name, "attribute", n.attribute_name))
    return reads


def op_material_uv_usage(params):
    """Check which UV maps materials read against the UV maps of every mesh that uses them: a named map the mesh lacks,
    a mesh with no UV map at all, the active-render map an unnamed read takes, and the mesh's maps nothing reads.

    params:
      materials (list[str]) / objects / object   as material_pbr_check; default every material with a user
    A read is a UV Map node, an Image Texture with nothing in Vector (it takes the active RENDER map), a tangent-space
    Normal Map node, a Texture Coordinate's UV, or an Attribute node naming a UV map. Per material: reads [{node, kind,
    uvMap ('' = active render)}], users [{object, uvMaps, activeRender, active, findings}]. Findings: missingUvMap
    (fail), noUvMaps (fail), renderNotActive (info: unnamed reads take the render map, not the one being edited),
    unreadUvMaps (info). Read-only.
    """
    reject_unknown(params, MATERIAL_UV_USAGE_PARAMS, "material_uv_usage")
    tail = "NOTHING was measured."
    mats, chosen = materials_for(params, tail)
    users = {}
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for s in ob.material_slots:
            if s.material is not None:
                users.setdefault(s.material.name, [])
                if ob not in users[s.material.name]:
                    users[s.material.name].append(ob)
    rows, findings = [], []
    by_obj_reads = {}
    for mat in mats:
        reads = _uv_reads(mat)
        row = {"material": mat.name, "reads": [{"node": n, "kind": k, "uvMap": u} for n, k, u in reads], "users": []}
        for ob in users.get(mat.name, []):
            layers = [uv.name for uv in ob.data.uv_layers]
            render = next((uv.name for uv in ob.data.uv_layers if uv.active_render), None)
            active = ob.data.uv_layers.active.name if ob.data.uv_layers.active is not None else None
            u = {"object": ob.name, "uvMaps": layers, "activeRender": render, "active": active, "findings": []}
            got = by_obj_reads.setdefault(ob.name, set())

            def flag(check, severity, measured, why, fix, u=u, mat=mat, ob=ob):
                u["findings"].append(check)
                findings.append({"check": check, "severity": severity, "material": mat.name, "object": ob.name,
                                 "measured": measured, "why": why, "fix": fix})
            uv_reads = [(n, k, nm) for n, k, nm in reads if k != "attribute" or nm in layers]
            if uv_reads and not layers:
                flag("noUvMaps", "fail", [n for n, _k, _u in uv_reads], "the material reads UVs and the mesh has none, "
                     "so every read is (0, 0) - one texel stretched over the surface", "uv_unwrap the mesh")
            for n, k, nm in uv_reads:
                if nm and nm not in layers:
                    flag("missingUvMap", "fail", {"node": n, "uvMap": nm, "has": layers},
                         "node '%s' names UV map '%s', which this mesh does not have" % (n, nm),
                         "set_uv_layer rename a map to '%s', or point the node at one it has" % nm)
                elif nm:
                    got.add(nm)
                elif render:
                    got.add(render)
            if any(not nm for _n, _k, nm in uv_reads) and render and active and render != active:
                flag("renderNotActive", "info", {"activeRender": render, "active": active},
                     "an unnamed read takes the active RENDER map '%s', not '%s' - the one selected for editing"
                     % (render, active), "set_uv_layer activeRender, or name the map on the node")
            row["users"].append(u)
        if not row["users"]:
            row["note"] = "no mesh uses this material - its reads were listed and checked against nothing"
        rows.append(row)
    for ob_name, got in sorted(by_obj_reads.items()):
        ob = bpy.data.objects[ob_name]
        mats_on = {s.material.name for s in ob.material_slots if s.material is not None}
        if not mats_on <= {m.name for m in mats}:
            continue                                  # a material not checked might read the rest
        unread = [uv.name for uv in ob.data.uv_layers if uv.name not in got]
        if unread and got:
            findings.append({"check": "unreadUvMaps", "severity": "info", "material": None, "object": ob_name,
                             "measured": unread, "why": "no material on this mesh reads these UV maps (a lightmap "
                             "map is often read by an engine, not a material)", "fix": "keep it for the engine, or "
                             "remove it"})
    if not any(r["reads"] for r in rows):
        raise MifOpError("%s read no UV map anywhere - there is nothing to check (an empty check is not a pass). %s"
                         % ([m.name for m in mats][:25], tail))
    counts = {}
    for f in findings:
        counts[f["check"]] = counts.get(f["check"], 0) + 1
    return {"chosenBy": chosen, "materialsChecked": len(rows), "materials": rows, "findings": findings,
            "findingCounts": counts, "follows": not any(f["severity"] == "fail" for f in findings),
            "rule": ("an unnamed UV read - an Image Texture with nothing in Vector, a UV Map or tangent Normal Map node "
                     "with no map named, a Texture Coordinate's UV - takes the mesh's active RENDER UV map")}


# ----------------------------------------------------------------------------------------- material_preview_render

MATERIAL_PREVIEW_RENDER_PARAMS = ("material", "shape", "size", "samples", "world", "filepath")
_SHAPES = ("SPHERE", "CUBE", "PLANE")


def _datablock_counts():
    out = {}
    for prop in bpy.types.BlendData.bl_rna.properties:
        if prop.type != "COLLECTION":
            continue
        coll = getattr(bpy.data, prop.identifier, None)
        if coll is None or not hasattr(coll, "__len__"):
            continue
        if prop.identifier == "images":
            out["images"] = sum(1 for i in coll if i.type not in ("RENDER_RESULT", "COMPOSITING"))
        else:
            try:
                out[prop.identifier] = len(coll)
            except TypeError:
                continue
    return out


def op_material_preview_render(params):
    """Render one material on a preview shape in a scene of its own - Cycles, under a uniform world - write the image
    and read it back, leaving the file's own scenes and datablocks exactly as they were.

    params:
      material (str)     required
      shape (str)        SPHERE (default) | CUBE | PLANE, 2 units across, facing an orthographic camera on -Y
      size (int)         pixels per side, default 256 (16-1024)
      samples (int)      Cycles samples, default 16 (1-4096); denoising off, so a value is the render's own
      world [r, g, b]    the uniform world's linear colour, strength 1 - default [0.5, 0.5, 0.5], a design choice
      filepath (str)     the PNG written, default mif_preview_<process id>_<material>.png in the temp folder (one
                         per process since 2026-12-02: a shared default path raced between parallel Blenders and
                         answered a raw IndexError); the write-root rule applies. A file read back as 0 x 0 is
                         refused by name.
    The view transform is Standard (no look, exposure 0), so a pixel is the linear result through the sRGB curve: an
    emission of 0.5 reads 187.5 of 255, and a matte diffuse of albedo a under the world w is the linear
    a x w through that curve. Reply: file,
    sizePx, center (the centre pixel, 8-bit sRGB), mean and coverage over the shape's pixels (the film is transparent),
    seconds, and datablocksUnchanged (every bpy.data collection's count, and the scene, read after).
    """
    reject_unknown(params, MATERIAL_PREVIEW_RENDER_PARAMS, "material_preview_render")
    tail = "NOTHING was rendered."
    import os
    import tempfile
    import time
    import bmesh
    import numpy as np                                      # noqa: PLC0415 - Blender ships numpy
    from .ops_common import abs_output_path, check_output_path
    name = take(params, "material", required=True, kind=str)
    mat = bpy.data.materials.get(name)
    if mat is None:
        have = sorted(m.name for m in bpy.data.materials)[:25]
        raise MifOpError("no material named '%s'. This file has: %s. %s" % (name, ", ".join(have) or "(none)", tail))
    shape = str(take(params, "shape", default="SPHERE", kind=str)).upper()
    if shape not in _SHAPES:
        raise MifOpError("shape is one of %s, got %r. %s" % (", ".join(_SHAPES), params.get("shape"), tail))
    size = take_int(params, "size", default=256)
    samples = take_int(params, "samples", default=16)
    if not (16 <= size <= 1024 and 1 <= samples <= 4096):
        raise MifOpError("size is 16-1024 pixels and samples 1-4096, got %r and %r. %s" % (size, samples, tail))
    world = params.get("world", [0.5, 0.5, 0.5])
    if not isinstance(world, (list, tuple)) or len(world) != 3:
        raise MifOpError("world is [r, g, b], linear, got %r. %s" % (world, tail))
    wcol = finite_floats_local(world, tail)
    raw = take(params, "filepath", kind=str)
    # THE DEFAULT FILE IS THIS PROCESS'S OWN (FIXED 2026-12-02). It was mif_preview_<material>.png in the temp folder,
    # one path for every Blender on the machine: two sessions previewing a material of the same name at once - parallel
    # suite sweeps, MX3104's "first render of a session" - read a file the other was rewriting, Blender loaded it as
    # 0 x 0 and the reply was a raw numpy IndexError. Reproduced: four processes x 15 previews on one path, 6 of 60 died
    # that way on 3.6.23, 5.0.1 and 5.3.0; with the process id in the name, 0 of 60.
    path = abs_output_path(raw) if raw else os.path.join(tempfile.gettempdir(), "mif_preview_%d_%s.png" % (
        os.getpid(), "".join(c if c.isalnum() else "_" for c in mat.name)))
    if not path.lower().endswith(".png"):
        raise MifOpError("filepath is a .png, got %r. %s" % (raw, tail))
    check_output_path(raw or path, path, "rendered")
    home = bpy.context.window.scene if getattr(bpy.context, "window", None) is not None else bpy.context.scene
    before = _datablock_counts()
    made = {}
    t0 = time.time()
    try:
        sc = bpy.data.scenes.new("MifPreview")
        made["scene"] = sc
        me = bpy.data.meshes.new("MifPreview")
        made["mesh"] = me
        bm = bmesh.new()
        if shape == "SPHERE":
            bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=1.0, calc_uvs=True)
        elif shape == "CUBE":
            bmesh.ops.create_cube(bm, size=2.0, calc_uvs=True)
            bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0),
                             matrix=_rot(math.radians(-30.0), "Z") @ _rot(math.radians(20.0), "X"))
        else:
            bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0, calc_uvs=True)
            bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=_rot(math.radians(90.0), "X"))
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = shape == "SPHERE"
        me.materials.append(mat)
        ob = bpy.data.objects.new("MifPreview", me)
        made["object"] = ob
        sc.collection.objects.link(ob)
        cd = bpy.data.cameras.new("MifPreview")
        made["camera"] = cd
        cd.type = "ORTHO"
        cd.ortho_scale = 2.4
        cam = bpy.data.objects.new("MifPreviewCam", cd)
        made["cameraObject"] = cam
        cam.location = (0.0, -6.0, 0.0)
        cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
        sc.collection.objects.link(cam)
        sc.camera = cam
        w = bpy.data.worlds.new("MifPreview")
        made["world"] = w
        if hasattr(w, "use_nodes") and not w.use_nodes:
            w.use_nodes = True
        bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
        bg.inputs["Color"].default_value = tuple(wcol) + (1.0,)
        bg.inputs["Strength"].default_value = 1.0
        sc.world = w
        sc.render.engine = "CYCLES"
        sc.cycles.samples = samples
        sc.cycles.device = "CPU"
        if hasattr(sc.cycles, "use_denoising"):
            sc.cycles.use_denoising = False
        sc.render.film_transparent = True
        sc.render.resolution_x = sc.render.resolution_y = size
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGBA"
        sc.render.image_settings.color_depth = "8"
        sc.view_settings.view_transform = "Standard"
        try:
            sc.view_settings.look = "None"
        except TypeError:
            pass
        sc.view_settings.exposure = 0.0
        sc.view_settings.gamma = 1.0
        sc.render.filepath = path
        try:
            bpy.ops.render.render(write_still=True, scene=sc.name)
        except RuntimeError as exc:     # "cannot save" - the folder, or another process holding the same file
            raise MifOpError("the preview render could not write '%s': %s. %s" % (path, str(exc).strip(), tail))
        seconds = round(time.time() - t0, 3)
        if not os.path.isfile(path):
            raise MifOpError("the render ran and wrote no file at '%s'. %s" % (path, tail))
        img = bpy.data.images.load(path, check_existing=False)
        try:
            iw, ih, ch = int(img.size[0]), int(img.size[1]), int(img.channels)
            px = np.empty(iw * ih * ch, dtype=np.float32)
            img.pixels.foreach_get(px)
        finally:
            bpy.data.images.remove(img)
        if iw <= 0 or ih <= 0 or px.size != iw * ih * ch:
            # a file another process truncated or is still writing (a caller's own filepath can still be shared)
            raise MifOpError("the render wrote '%s' but Blender read it back as %d x %d pixels - another process "
                             "writing the same file at the same moment does this; give each caller its own "
                             "filepath. %s" % (path, iw, ih, tail))
        px = px.reshape(ih, iw, ch)
    finally:
        for key in ("scene", "object", "cameraObject", "mesh", "camera", "world"):
            db = made.get(key)
            if db is None:
                continue
            store = {"scene": bpy.data.scenes, "object": bpy.data.objects, "cameraObject": bpy.data.objects,
                     "mesh": bpy.data.meshes, "camera": bpy.data.cameras, "world": bpy.data.worlds}[key]
            try:
                store.remove(db)
            except (ReferenceError, RuntimeError):
                pass
    after = _datablock_counts()
    alpha = px[:, :, 3] if ch >= 4 else np.ones(px.shape[:2], dtype=np.float32)
    cover = alpha > 0.5
    c = px[ih // 2, iw // 2]
    mean = [float(px[:, :, k][cover].mean()) for k in range(3)] if cover.any() else None
    changed = {k: [before[k], after.get(k)] for k in before if before[k] != after.get(k)}
    return {"material": mat.name, "file": path, "sizePx": [iw, ih], "shape": shape, "samples": samples,
            "world": rnd(wcol), "engine": "CYCLES", "viewTransform": "Standard",
            "center": [round(float(v) * 255.0, 2) for v in c[:3]], "centerAlpha": round(float(c[3]), 4) if ch >= 4
            else None, "mean": [round(v * 255.0, 2) for v in mean] if mean else None,
            "coverage": round(float(cover.mean()), 4), "seconds": seconds,
            "datablocksUnchanged": not changed and bpy.context.scene == home, "datablocksChanged": changed or None,
            "pixelScale": "8-bit sRGB, 0-255, through the Standard view transform"}


def _rot(angle, axis):
    from mathutils import Matrix                              # noqa: PLC0415
    return Matrix.Rotation(angle, 4, axis)


def finite_floats_local(vals, tail):
    out = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise MifOpError("world is three finite linear values of 0 or more, got %r. %s" % (list(vals), tail))
        out.append(float(v))
    return out


OPS = {
    "material_pbr_check": op_material_pbr_check,
    "material_texture_audit": op_material_texture_audit,
    "material_complexity_report": op_material_complexity_report,
    "material_uv_usage": op_material_uv_usage,
    "material_preview_render": op_material_preview_render,
}
