"""Material conversion: a material built from single-purpose shaders rewritten as one Principled BSDF (2026-11-29).

WHAT THIS IS FOR. A material made of a Diffuse, a Glossy, a Glass, an Emission, a Transparent, a Subsurface or the
EEVEE-only Specular shader - or a Mix / Add Shader of them, a Principled BSDF mixed with a Transparent for its alpha
among them - renders differently across engines (the Specular shader is EEVEE's alone) and reaches an exporter as
nothing: the glTF and FBX writers, the hand-off to Unreal and bake_texture_set's baked material all read a Principled
BSDF. material_to_principled rewrites the surface as one Principled BSDF with the same inputs, so every engine and
exporter reads it the same way, without a bake: texture chains are relinked into the Principled inputs, a Mix Shader's
factor becomes Mix nodes on the inputs it changes.

UNITS. Colours are linear, as node sockets hold them. Every mapping is energy linear: a Mix Shader of A and B by f is
the Principled inputs of A and B mixed by f (a Diffuse is metallic 0 and specular 0, a Glossy metallic 1, an Emission
a black base with its colour times its strength as the emission, a Transparent alpha 0 and nothing else), which is
what the mix renders for the parts the two shaders share.

THE DATA PATH. The surface is read from the active Material Output's Surface link back through Mix Shader, Add
Shader and Reroute nodes (`_parse`), every input as a constant or the socket that drives it. Nothing is written until
the whole surface has been read; anything this cannot carry is refused with the list. The write adds one Principled
BSDF (and a Mix node per mixed input), links it to the output, removes the shader nodes it replaced, and reads every
Principled input back into the reply.
"""
import bpy

from .ops_common import MifOpError, reject_unknown, take, take_bool
from .ops_material import PRINCIPLED_ALIASES, _resolve_input

# The Principled inputs a surface is carried into: (key, socket kind). Socket names per build come from
# ops_material.PRINCIPLED_ALIASES (3.6's Specular / Emission / Subsurface / Transmission, 4.0+'s renamed ones);
# diffuseRoughness is 4.3+ ("Diffuse Roughness") and normal is "Normal" on every build.
_KEYS = (("baseColor", "COLOR"), ("metallic", "FLOAT"), ("roughness", "FLOAT"), ("specular", "FLOAT"),
         ("transmission", "FLOAT"), ("ior", "FLOAT"), ("emissive", "COLOR"), ("emissiveStrength", "FLOAT"),
         ("alpha", "FLOAT"), ("subsurfaceWeight", "FLOAT"), ("anisotropic", "FLOAT"), ("diffuseRoughness", "FLOAT"))
_KIND = dict(_KEYS)
_EXTRA_SOCKETS = {"diffuseRoughness": ("Diffuse Roughness",), "normal": ("Normal",)}
_BLACK = (0.0, 0.0, 0.0, 1.0)
# By bl_idname, which holds across builds (node.type does not: measured 2026-11-29, a Diffuse BSDF was not matched by its
# type string on 4.4.0). 4.0 merged Glossy into ShaderNodeBsdfAnisotropic; 3.6 has both.
_SHADER_TYPES = ("ShaderNodeBsdfDiffuse", "ShaderNodeBsdfGlossy", "ShaderNodeBsdfAnisotropic", "ShaderNodeBsdfGlass", "ShaderNodeEmission", "ShaderNodeBsdfTransparent",
                 "ShaderNodeSubsurfaceScattering", "ShaderNodeEeveeSpecular", "ShaderNodeBsdfPrincipled", "ShaderNodeMixShader", "ShaderNodeAddShader", "NodeReroute")


def _const(v):
    return ("c", v)


def _is_const(p, value=None, tol=1e-9):
    if p is None or p[0] != "c":
        return False
    if value is None:
        return True
    a, b = p[1], value
    if isinstance(a, tuple) != isinstance(b, tuple):
        return False
    if isinstance(a, tuple):
        return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))
    return abs(a - b) <= tol


def _same(a, b):
    if a is None or b is None:
        return a is b
    if a[0] == "c" and b[0] == "c":
        return _is_const(a, b[1])
    if a[0] == "l" and b[0] == "l":
        return a[1] == b[1]
    return False


def _read(node, names, why):
    """One input of a shader node as ("c", value) / ("l", socket), or None when the node has no such input."""
    sock = next((s for s in node.inputs if s.name in names and s.enabled), None) if names else None
    if sock is None:
        return None
    if sock.is_linked:
        links = [lk for lk in sock.links if lk.is_valid and not lk.is_muted]
        if links:
            return ("l", links[0].from_socket)
    v = sock.default_value
    return _const(tuple(float(x) for x in v) if hasattr(v, "__len__") else float(v))


def _emission(color, strength):
    """(emissive, emissiveStrength): a constant colour is carried premultiplied by a constant strength (strength 1)."""
    if color is None:
        return _const(_BLACK), _const(1.0)
    if strength is None:
        strength = _const(1.0)
    if color[0] == "c" and strength[0] == "c":
        s = strength[1]
        return _const(tuple(c * s for c in color[1][:3]) + (1.0,)), _const(1.0)
    return color, strength


def _leaf(node, notes, bad):
    """The Principled inputs one shader node stands for -> {key: param or None}; None means "this shader does not
    have it", which a mix fills from the other side. Appends to bad what it cannot carry."""
    t = node.bl_idname
    p = {k: None for k, _kind in _KEYS}
    p["normal"] = _read(node, ("Normal",), "normal")
    if p["normal"] is not None and p["normal"][0] != "l":
        p["normal"] = None                       # an unlinked Normal is the shading normal: nothing to carry
    if t == "ShaderNodeBsdfPrincipled":
        for key, _kind in _KEYS:
            names = PRINCIPLED_ALIASES.get(key) or _EXTRA_SOCKETS.get(key)
            p[key] = _read(node, names, key)
        p["emissive"], p["emissiveStrength"] = _emission(p["emissive"], p["emissiveStrength"])
        for key in ("sheen", "clearcoat"):
            v = _read(node, PRINCIPLED_ALIASES[key], key)
            if v is not None and not _is_const(v, 0.0):
                bad.append("'%s' (a Principled BSDF inside the mix) uses %s, which this carries only from a Principled at "
                           "the top - set it on the result" % (node.name, key))
        return p
    if t == "ShaderNodeBsdfTransparent":
        col = _read(node, ("Color",), "color")
        if not _is_const(col, (1.0, 1.0, 1.0, 1.0), 1e-6):
            bad.append("'%s' is a tinted or textured Transparent BSDF - a Principled alpha is colourless" % node.name)
        p = {k: None for k in p}
        p["alpha"] = _const(0.0)
        return p
    for key in ("metallic", "specular", "transmission", "subsurfaceWeight"):
        p[key] = _const(0.0)
    p["alpha"] = _const(1.0)
    p["emissive"], p["emissiveStrength"] = _const(_BLACK), _const(1.0)
    if t == "ShaderNodeBsdfDiffuse":
        p["baseColor"] = _read(node, ("Color",), "color")
        rough = _read(node, ("Roughness",), "roughness")
        if rough is not None and not _is_const(rough, 0.0):
            if _principled_has("Diffuse Roughness"):
                p["diffuseRoughness"] = rough
            else:
                notes.append("'%s''s Oren-Nayar roughness has no Principled input before Blender 4.3; it was dropped"
                             % node.name)
    elif t in ("ShaderNodeBsdfGlossy", "ShaderNodeBsdfAnisotropic"):
        p["baseColor"] = _read(node, ("Color",), "color")
        p["roughness"] = _read(node, ("Roughness",), "roughness")
        p["metallic"] = _const(1.0)
        p["specular"] = None
        aniso = _read(node, ("Anisotropy",), "anisotropy")
        if aniso is not None and not _is_const(aniso, 0.0):
            p["anisotropic"] = aniso
    elif t == "ShaderNodeBsdfGlass":
        p["baseColor"] = _read(node, ("Color",), "color")
        p["roughness"] = _read(node, ("Roughness",), "roughness")
        p["ior"] = _read(node, ("IOR",), "ior")
        p["transmission"] = _const(1.0)
        p["specular"] = None
    elif t == "ShaderNodeEmission":
        p["baseColor"] = _const(_BLACK)
        p["emissive"], p["emissiveStrength"] = _emission(_read(node, ("Color",), "color"),
                                                         _read(node, ("Strength",), "strength"))
    elif t == "ShaderNodeSubsurfaceScattering":
        p["baseColor"] = _read(node, ("Color",), "color")
        p["subsurfaceWeight"] = _const(1.0)
        p["specular"] = None
    elif t == "ShaderNodeEeveeSpecular":
        p["baseColor"] = _read(node, ("Base Color",), "base color")
        p["roughness"] = _read(node, ("Roughness",), "roughness")
        p["specular"] = None
        p["emissive"], p["emissiveStrength"] = _emission(_read(node, ("Emissive Color",), "emissive"), None)
        tr = _read(node, ("Transparency",), "transparency")
        if tr is not None:
            if tr[0] != "c":
                bad.append("'%s''s Transparency is driven by a node - a Principled alpha would need it inverted; set "
                           "it by hand" % node.name)
            else:
                p["alpha"] = _const(1.0 - tr[1])
        spec = _read(node, ("Specular",), "specular")
        if spec is not None and not _is_const(spec, (0.03, 0.03, 0.03, 1.0), 1e-3):
            notes.append("'%s''s Specular colour (F0) has no Principled input; the Principled's own IOR-based "
                         "specular is used" % node.name)
        for nm in ("Clear Coat", "Clear Coat Roughness", "Occlusion"):
            v = _read(node, (nm,), nm)
            if v is not None and v[0] == "l":
                notes.append("'%s''s %s is linked and has no carried Principled input; it was dropped" % (node.name, nm))
    return p


def _principled_has(name):
    """True when this build's Principled BSDF has the input: Diffuse Roughness arrived in Blender 4.3 (its release
    notes; the only input asked about here), read by version so the check writes nothing."""
    return name == "Diffuse Roughness" and bpy.app.version >= (4, 3, 0)


def _mix(f, a, b):
    """The value of key `a` / `b` mixed by factor f (a param), folding constants. ("mix", f, a, b) when a node is needed."""
    if a is None:
        return b
    if b is None:
        return a
    if _same(a, b):
        return a
    if f[0] == "c":
        fv = f[1]
        if fv <= 0.0:
            return a
        if fv >= 1.0:
            return b
        if a[0] == "c" and b[0] == "c":
            if isinstance(a[1], tuple):
                return _const(tuple(x + (y - x) * fv for x, y in zip(a[1], b[1])))
            return _const(a[1] + (b[1] - a[1]) * fv)
    if _is_const(a, 0.0) and _is_const(b, 1.0):
        return f
    return ("mix", f, a, b)


def _parse(sock, seen, notes, bad, depth=0):
    """The Principled inputs that a shader output socket stands for. seen collects the shader nodes read."""
    node = sock.node
    if depth > 64:
        bad.append("the shader chain is deeper than 64 nodes")
        return None
    seen.append(node)
    t = node.bl_idname
    if t == "NodeReroute":
        src = node.inputs[0].links[0].from_socket if node.inputs[0].is_linked else None
        if src is None:
            bad.append("reroute '%s' carries nothing" % node.name)
            return None
        return _parse(src, seen, notes, bad, depth + 1)
    if t == "ShaderNodeMixShader":
        fac = _read(node, ("Fac", "Factor"), "fac")
        shaders = [s for s in node.inputs if s.type == "SHADER"]
        parts = []
        for s in shaders[:2]:
            if not s.is_linked:
                bad.append("Mix Shader '%s' has an empty shader input (it renders black there)" % node.name)
                return None
            parts.append(_parse(s.links[0].from_socket, seen, notes, bad, depth + 1))
        if any(x is None for x in parts):
            return None
        a, b = parts
        out = {}
        for key, _kind in _KEYS:
            out[key] = _mix(fac, a[key], b[key])
        na, nb = a.get("normal"), b.get("normal")
        if na is not None and nb is not None and not _same(na, nb):
            bad.append("Mix Shader '%s' mixes two shaders with different Normal inputs - one Principled has one" % node.name)
        out["normal"] = na if na is not None else nb
        # one emission strength for both sides: equal strengths, or a side that emits nothing
        sa, sb = a["emissiveStrength"], b["emissiveStrength"]
        if sa is not None and sb is not None and not _same(sa, sb):
            if _is_const(a["emissive"], _BLACK):
                out["emissiveStrength"] = sb
            elif _is_const(b["emissive"], _BLACK):
                out["emissiveStrength"] = sa
            else:
                bad.append("Mix Shader '%s' mixes two emissions of different strengths driven by nodes" % node.name)
        return out
    if t == "ShaderNodeAddShader":
        shaders = [s for s in node.inputs if s.type == "SHADER"]
        parts = []
        for s in shaders[:2]:
            if not s.is_linked:
                bad.append("Add Shader '%s' has an empty input" % node.name)
                return None
            parts.append((s.links[0].from_node, _parse(s.links[0].from_socket, seen, notes, bad, depth + 1)))
        if any(x[1] is None for x in parts):
            return None
        emit = [x for x in parts if x[0].bl_idname == "ShaderNodeEmission"]
        if not emit:
            bad.append("Add Shader '%s' adds two reflecting shaders - more light out than in; one Principled cannot "
                       "carry that (an Emission added to a shader can)" % node.name)
            return None
        e = emit[0][1]
        other = parts[1][1] if parts[0][0] is emit[0][0] else parts[0][1]
        if not _is_const(other["emissive"], _BLACK):
            bad.append("Add Shader '%s' adds an Emission to a shader that already emits" % node.name)
            return None
        out = dict(other)
        out["emissive"], out["emissiveStrength"] = e["emissive"], e["emissiveStrength"]
        return out
    if t in _SHADER_TYPES:
        return _leaf(node, notes, bad)
    bad.append("'%s' is a %s, which has no Principled equivalent here" % (node.name, node.bl_idname))
    return None


def _surface(mat, tail):
    tree = mat.node_tree if mat.use_nodes else None
    if tree is None:
        raise MifOpError("material '%s' has no node tree (use_nodes is off) - its viewport colour is all it has. %s"
                         % (mat.name, tail))
    outs = [n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    out = next((n for n in outs if n.is_active_output), None) or (outs[0] if outs else None)
    if out is None:
        raise MifOpError("material '%s' has no Material Output node. %s" % (mat.name, tail))
    surf = out.inputs["Surface"]
    if not surf.is_linked:
        raise MifOpError("material '%s''s Material Output has nothing in Surface. %s" % (mat.name, tail))
    return tree, out, surf.links[0].from_socket


def _materialize(tree, p, kind, made, x, y):
    """A param as a constant or an output socket, adding a Mix node for ("mix", ...)."""
    if p[0] in ("c", "l"):
        return p
    _tag, f, a, b = p
    f_m = _materialize(tree, f, "FLOAT", made, x - 200, y)
    a_m = _materialize(tree, a, kind, made, x - 200, y - 60)
    b_m = _materialize(tree, b, kind, made, x - 200, y - 120)
    n = tree.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA" if kind == "COLOR" else "FLOAT"
    n.location = (x, y)
    made.append(n)
    suffix = "Color" if kind == "COLOR" else "Float"
    ins = {s.identifier: s for s in n.inputs}
    for val, ident in ((f_m, "Factor_Float"), (a_m, "A_" + suffix), (b_m, "B_" + suffix)):
        sock = ins[ident]
        if val[0] == "l":
            tree.links.new(val[1], sock)
        else:
            sock.default_value = val[1]
    return ("l", next(o for o in n.outputs if o.identifier == "Result_" + suffix))


def _describe(p):
    if p is None:
        return None
    if p[0] == "c":
        return {"value": [round(v, 6) for v in p[1]] if isinstance(p[1], tuple) else round(p[1], 6)}
    if p[0] == "l":
        return {"linkedFrom": "%s.%s" % (p[1].node.name, p[1].name)}
    return {"mixedBy": _describe(p[1]), "a": _describe(p[2]), "b": _describe(p[3])}


def _socket_for(node, key):
    names = PRINCIPLED_ALIASES.get(key) or _EXTRA_SOCKETS.get(key)
    if key in PRINCIPLED_ALIASES:
        return _resolve_input(node, key)
    return next((s for s in node.inputs if s.name in names), None)


MATERIAL_TO_PRINCIPLED_PARAMS = ("material", "name", "dryRun", "keepOld", "syncViewport")


def op_material_to_principled(params):
    """Rewrite a material whose surface is built from single-purpose shaders as one Principled BSDF with the same
    inputs - what every engine renders alike and every exporter reads - without a bake.

    params:
      material / name (str)   required
      dryRun (bool)           report the mapping and what would be made; write nothing
      keepOld (bool)          leave the replaced shader nodes in the tree, unlinked (default: removed)
      syncViewport (bool)     default true: a constant base colour, metallic and roughness also go to the material's
                              viewport display (diffuse_color, metallic, roughness - what Solid view and Workbench show)
    CARRIED: Diffuse (base, specular 0; its roughness to Diffuse Roughness on 4.3+), Glossy / Anisotropic (metallic 1,
    roughness, anisotropy), Glass (transmission 1, roughness, IOR), Emission (black base, colour x strength), Transparent
    (alpha 0; white only), Subsurface Scattering (subsurface 1), the EEVEE Specular shader (base, roughness, emissive,
    1 - transparency), a Principled BSDF, Reroutes, a Mix Shader of any two (each input mixed by its factor - a constant
    folded, a driven factor a Mix node) and an Add Shader of an Emission and one other. Linked inputs (texture chains)
    are relinked into the Principled. Anything else - Toon, Hair, Sheen, Translucent, a group, an Add of two reflecting
    shaders, a tinted Transparent - is refused with the list, NOTHING changed. A surface that is a Principled BSDF alone
    is refused: there is nothing to convert. Reply: mapping (each Principled input: a value, the socket it is linked
    from, or how it is mixed), readBack (every written Principled input read off the node), replaced (the shader nodes
    removed), mixNodes, notes (what was dropped).
    """
    reject_unknown(params, MATERIAL_TO_PRINCIPLED_PARAMS, "material_to_principled")
    tail = "NOTHING was changed."
    want = take(params, "material", "name", required=True, kind=str)
    mat = bpy.data.materials.get(want)
    if mat is None:
        have = sorted(m.name for m in bpy.data.materials)[:25]
        raise MifOpError("no material named '%s'. This file has: %s. %s" % (want, ", ".join(have) or "(none)", tail))
    if getattr(mat, "library", None) is not None:
        raise MifOpError("'%s' is linked from %s - convert it in that file. %s" % (mat.name, mat.library.filepath, tail))
    dry = take_bool(params, "dryRun", default=False)
    keep = take_bool(params, "keepOld", default=False)
    sync = take_bool(params, "syncViewport", default=True)
    tree, out_node, src = _surface(mat, tail)
    if src.node.bl_idname == "ShaderNodeBsdfPrincipled":
        raise MifOpError("material '%s''s surface is already a Principled BSDF ('%s') - there is nothing to convert. %s"
                         % (mat.name, src.node.name, tail))
    seen, notes, bad = [], [], []
    plan = _parse(src, seen, notes, bad)
    if bad or plan is None:
        raise MifOpError("material '%s' cannot be carried into one Principled BSDF: %s. %s"
                         % (mat.name, "; ".join(dict.fromkeys(bad)) or "its surface could not be read", tail))
    if plan.get("diffuseRoughness") is not None and not _principled_has("Diffuse Roughness"):
        plan["diffuseRoughness"] = None
    mapping = {k: _describe(v) for k, v in plan.items() if v is not None}
    shader_nodes = list(dict.fromkeys(seen))
    out = {"material": mat.name, "dryRun": dry, "mapping": mapping, "notes": notes,
           "shaderNodes": [n.name for n in shader_nodes]}
    if dry:
        out["mixNodesNeeded"] = sum(1 for v in plan.values() if v is not None and v[0] == "mix")
        out["note"] = "dry run: nothing was written"
        return out
    loc = tuple(src.node.location)
    made = []
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = loc
    made.append(bsdf)
    try:
        for key, value in plan.items():
            if value is None:
                continue
            sock = _socket_for(bsdf, key)
            if sock is None:
                if value[0] == "c" and key in ("anisotropic", "diffuseRoughness") and _is_const(value, 0.0):
                    continue
                raise MifOpError("this Blender's Principled BSDF has no input for %s. %s" % (key, tail))
            val = _materialize(tree, value, _KIND.get(key, "FLOAT"), made, loc[0] - 250, loc[1])
            if val[0] == "l":
                tree.links.new(val[1], sock)
            elif isinstance(val[1], tuple) and len(sock.default_value) == 3:
                sock.default_value = val[1][:3]
            else:
                sock.default_value = val[1]
    except Exception:
        for n in made:
            tree.nodes.remove(n)
        raise
    surf = out_node.inputs["Surface"]
    for lk in list(surf.links):
        tree.links.remove(lk)
    tree.links.new(bsdf.outputs[0], surf)
    replaced = []
    if not keep:
        doomed = {n.name for n in shader_nodes}
        for n in shader_nodes:
            # a shader node that also feeds a node outside the replaced set stays (another output reads it)
            if any(lk.to_node.name not in doomed and lk.to_node is not out_node for o in n.outputs for lk in o.links):
                notes.append("'%s' also feeds another node, so it was kept" % n.name)
                doomed.discard(n.name)
        for n in shader_nodes:
            if n.name in doomed and tree.nodes.get(n.name) is not None:
                replaced.append(n.name)
                tree.nodes.remove(n)
    back = {}
    for key, value in plan.items():
        if value is None:
            continue
        sock = _socket_for(bsdf, key)
        if sock is None:
            continue
        if sock.is_linked:
            back[key] = {"linkedFrom": "%s.%s" % (sock.links[0].from_node.name, sock.links[0].from_socket.name)}
        else:
            v = sock.default_value
            back[key] = {"value": [round(float(x), 6) for x in v] if hasattr(v, "__len__") else round(float(v), 6)}
    viewport = None
    if sync:
        base, metal, rough = plan.get("baseColor"), plan.get("metallic"), plan.get("roughness")
        if base is not None and base[0] == "c":
            mat.diffuse_color = tuple(base[1][:3]) + (float(mat.diffuse_color[3]),)
        if metal is not None and metal[0] == "c":
            mat.metallic = metal[1]
        if rough is not None and rough[0] == "c":
            mat.roughness = rough[1]
        viewport = {"color": [round(float(v), 6) for v in mat.diffuse_color], "metallic": round(float(mat.metallic), 6),
                    "roughness": round(float(mat.roughness), 6)}
    alpha = plan.get("alpha")
    out.update({"principled": bsdf.name, "readBack": back, "replaced": replaced, "kept": [] if not keep else
                [n.name for n in shader_nodes], "mixNodes": [n.name for n in made if n is not bsdf],
                "surfaceLinked": bool(surf.is_linked and surf.links[0].from_node == bsdf), "viewport": viewport})
    if alpha is not None and not _is_const(alpha, 1.0):
        out["alphaNote"] = ("the surface has alpha now on the Principled; EEVEE draws it through the material's own "
                            "blend settings, which this left as they were (set_material_settings)")
    return out


OPS = {
    "material_to_principled": op_material_to_principled,
}
