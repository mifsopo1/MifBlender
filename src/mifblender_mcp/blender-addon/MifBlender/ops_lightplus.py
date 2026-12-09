"""Lighting, world and camera work past the basic setters - a gobo, a light turned into a glowing mesh, who a linked
light reaches, what each light is worth, a sky, an HDRI's grade, fog, a world measured as light, a gradient sky, an
orbit rig, a shake, a subject placed on a third, and what hides it (2026-11-29).

WHAT THIS IS FOR. create_light / set_light make and tune a light, set_light_linking writes its linking, set_world puts
a colour or an HDRI behind the scene, set_camera and camera_frame_object place a camera. Each of these ops answers what
those leave to hand-built node trees, keyframes or a render:

  light_gobo              project an image through a spot light (a Cycles light node chain), sized to its cone
  light_emissive_mesh     replace an area or point light with a mesh that emits the same power, measured equal
  light_linking_report    which lights reach which objects and which objects shadow them, from the linking
                          collections (4.0+), with the objects no light reaches
  light_power_budget      every light's emitted power (exposure and normalize included from 5.0), its share and stops
                          from the key, emissive meshes estimated, and each light's irradiance at a point
  world_sky_texture       a Sky Texture world of this build's sky types, its sun from angles or from a Sun light
  world_hdri_adjust       exposure, saturation, hue, gamma and tint on the HDRI that drives the world
  world_fog_volume        a Principled Volume on the world's Volume socket - fog through the whole scene
  world_ambient_probe     the world integrated as light: irradiance per axis, average radiance, the dominant
                          direction and how peaked it is - a uniform colour, an HDRI (with its rotation and this
                          module's grade) or this module's gradient
  world_gradient          a zenith / horizon / ground gradient sky
  camera_rig_orbit        a camera parented to a pivot keyed through whole turns, linear, looping
  camera_shake            noise on a camera's rotation (and location), its strength set so the MEASURED peak is the
                          amplitude asked for
  camera_subject_framing  turn a camera (or slide an orthographic one) so a subject lands on a third or a frame point
  camera_occlusion_report rays from a camera to points on a subject: the share seen and the objects that hide the rest

UNITS: angles in degrees in every parameter and reply, lengths in Blender units (1 unit taken as 1 m), power in
Blender's watts (a sun's in W/m2), irradiance in W/m2 as light_exposure_meter gives it.

MEASURED (Cycles, a white Diffuse card, Standard view, no bounces - the pixel is E / pi; 3.6.23, 4.2.17, 5.0.1, 5.2.1):
  * gobo: a light's Texture Coordinate Normal divided by its z, scaled by -1 / (2 tan(coverage / 2)) and offset 0.5,
    lays the image's u along the light's local +X and v along its +Y - upright and unmirrored seen from behind the
    light - with the image's edge at the coverage angle. EEVEE ignores a light's node tree: the same light rendered
    with no pattern.
  * emissive mesh: a plane of Emission strength P / (pi A) put 2.34 on the card where a 4.2+ area light of power P and
    the same size put 2.34 (3.6's area light put pi/4 of it, 1.83, and the plane still 2.34); a UV sphere of strength
    P / (pi A) gave 6.19 against a radius-0.1 point light's 6.31 (2% under, the sphere's facets).
  * light linking (Cycles 4.2.17, 5.2.1): no receiver collection or an empty one lights everything; one with an
    INCLUDE member lights only included objects; one with only EXCLUDE members lights everything else; a child
    collection's state applies to its objects. EEVEE ignored linking on 4.2.17 and honoured it on 5.2.1.
  * world: an equirectangular image's texel (u, v) is the direction (cos lat cos phi, cos lat sin phi, sin lat) with
    lat = (v - 0.5) pi and phi = (0.5 - u) 2 pi, and a Mapping rotation R looks the texture up at R d: the integral of
    a 128 x 64 test image matched Cycles' card to 1-2% facing up, +X, -Y and +Y, at rotation 0 and 0.7.
  * the world's Generated coordinate is the view direction (z +1 looking up); Normal is its negative.
  * sky: Blender's sun at sun_rotation r and elevation e is toward (sin r cos e, cos r cos e, sin e) - set_sun_position's
    convention (a 500 mm lens aimed there saw the disc at 2.4 million; 0.3 rad off, under 10). EEVEE renders every sky
    type on every build. 5.0 replaced NISHITA with SINGLE_SCATTERING and MULTIPLE_SCATTERING and dust_density with
    aerosol_density.
"""
import math
import os

import bpy
import bmesh
from mathutils import Matrix, Vector

from .ops_common import (MifOpError, finite_floats, get_object, reject_unknown, take, take_bool, take_float,
                         take_int)
from . import ops_camlight as CL

_LIST_DEFAULT = 100
_LUM = (0.2126, 0.7152, 0.0722)   # Rec. 709 luminance, Blender's scene-linear primaries (as ops_camlight._Y)
_GOBO = "MifGobo"
_HDRI = "MifHdriAdjust"
_FOG = "MifFog"
_GRAD = "MifGradient"
_SHAKE = "MifShake"


def _euler(*a):
    from mathutils import Euler                                 # noqa: PLC0415 - the offline stub has no Euler
    return Euler(*a)


def _r(v, places=6):
    return [round(float(x), places) for x in v]


def _lum(c):
    return sum(float(a) * w for a, w in zip(list(c)[:3], _LUM))


def _vec(params, key, tail, n=3, default=None):
    raw = params.get(key)
    if raw is None:
        return default
    if not isinstance(raw, (list, tuple)) or len(raw) != n:
        raise MifOpError("%s is %d numbers, not %r. %s" % (key, n, raw, tail))
    return finite_floats(list(raw), key)


def _rgb(params, key, tail, default=None):
    v = _vec(params, key, tail, 3, default)
    if v is not None and any(c < 0 for c in v):
        raise MifOpError("%s is a colour of three numbers 0 or more, not %r. %s" % (key, v, tail))
    return v


def _names(params, key, tail, what="object"):
    raw = params.get(key)
    if raw is None:
        return None
    names = [raw] if isinstance(raw, str) else raw
    if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
        raise MifOpError("%s is a list of %s names, not %r. %s" % (key, what, raw, tail))
    out = []
    for n in dict.fromkeys(names):
        o = bpy.data.objects.get(n)
        if o is None:
            raise MifOpError("no object named '%s' (in %s). %s" % (n, key, tail))
        out.append(o)
    return out


def _light_obj(name, tail, types=None):
    if not isinstance(name, str) or not name:
        raise MifOpError("light is required: a light object's name (list_lights). %s" % tail)
    obj = bpy.data.objects.get(name)
    if obj is None:
        known = [o.name for o in bpy.data.objects if o.type == "LIGHT"][:25]
        raise MifOpError("no object named '%s'. Lights present: %s. %s" % (name, ", ".join(known) or "<none>", tail))
    if obj.type != "LIGHT":
        raise MifOpError("'%s' is a %s, not a LIGHT. %s" % (name, obj.type, tail))
    if types and obj.data.type not in types:
        raise MifOpError("'%s' is a %s light; this takes %s. %s" % (name, obj.data.type, " or ".join(types), tail))
    return obj


def _visible_lights(names_obj=None):
    if names_obj is not None:
        return names_obj
    vl = bpy.context.view_layer
    return [o for o in vl.objects if o.type == "LIGHT" and not o.hide_render]


def _scene_world(name, tail, create=False):
    """(world, made) - the named world or the scene's; with create, a new World when the scene has none. Refusals end
    with tail and happen before anything is made."""
    sc = bpy.context.scene
    if name is not None:
        w = bpy.data.worlds.get(name)
        if w is None:
            raise MifOpError("no world named '%s'. Present: %s. %s"
                             % (name, ", ".join(sorted(x.name for x in bpy.data.worlds)) or "<none>", tail))
        return w, False
    if sc.world is None:
        if not create:
            raise MifOpError("the scene has no world. %s" % tail)
        return None, True
    return sc.world, False


def _make_world_if(world, made):
    sc = bpy.context.scene
    if made:
        world = bpy.data.worlds.new("World")
        sc.world = world
    if not world.use_nodes:
        world.use_nodes = True
    return world


def _world_output(tree):
    outs = [n for n in tree.nodes if n.type == "OUTPUT_WORLD"]
    return next((n for n in outs if getattr(n, "is_active_output", False)), outs[0] if outs else None)


def _linked_from(tree, socket):
    return next((l for l in tree.links if l.to_socket == socket), None)


def _background_for_write(world, tail):
    """The Background node driving the world's Surface - wired by set_world's own helper when the tree has none, so
    the two ops share one idea of 'the world background'. Refused when something else (a mix) drives the Surface."""
    from .ops_world import _background_node, _surface_source        # noqa: PLC0415
    src = _surface_source(world)
    if src is not None and src.type != "BACKGROUND":
        raise MifOpError("the world's Surface is driven by '%s' (%s), not a Background node - this writes the "
                         "Background's colour and would change nothing you see. %s" % (src.name, src.type, tail))
    return _background_node(world)


def _remove_labelled(tree, label):
    gone = [n for n in tree.nodes if n.label == label]
    for n in gone:
        tree.nodes.remove(n)
    return len(gone)


def _node(tree, idname, label, loc):
    n = tree.nodes.new(idname)
    n.label = label
    n.location = loc
    return n


def _mix_rgba(tree, label, loc):
    """ShaderNodeMix in RGBA mode, MULTIPLY - its colour sockets found by identifier (the float, vector and rotation
    pairs share the names A and B)."""
    m = _node(tree, "ShaderNodeMix", label, loc)
    m.data_type = "RGBA"
    m.blend_type = "MULTIPLY"
    a = next(s for s in m.inputs if s.identifier == "A_Color")
    b = next(s for s in m.inputs if s.identifier == "B_Color")
    res = next(s for s in m.outputs if s.identifier == "Result_Color")
    fac = next(s for s in m.inputs if s.identifier == "Factor_Float")
    return m, a, b, res, fac


# ================================================================================================ light_gobo

LIGHT_GOBO_PARAMS = ("light", "object", "image", "filepath", "coverage", "rotation", "clear")


def _gobo_state(obj):
    ld = obj.data
    nt = ld.node_tree
    nodes = [n for n in nt.nodes if n.label == _GOBO] if nt is not None else []
    tex = next((n for n in nodes if n.type == "TEX_IMAGE"), None)
    mp = next((n for n in nodes if n.type == "MAPPING"), None)
    emit = next((n for n in nt.nodes if n.type == "EMISSION"), None) if nt is not None else None
    linked = bool(tex is not None and emit is not None
                  and any(l.from_node == tex and l.to_node == emit and l.to_socket.name == "Color" for l in nt.links))
    out = {"light": obj.name, "tree": "light:%s" % ld.name, "useNodes": bool(getattr(ld, "use_nodes", False)),
           "goboNodes": len(nodes), "image": tex.image.name if tex is not None and tex.image else None,
           "linkedToEmissionColor": linked}
    if mp is not None:
        k = float(mp.inputs["Scale"].default_value[0])
        out["coverageDeg"] = round(math.degrees(2.0 * math.atan(1.0 / (2.0 * abs(k)))), 4) if k else None
        out["rotationDeg"] = round(math.degrees(float(mp.inputs["Rotation"].default_value[2])), 4)
        out["mappingScale"] = round(k, 6)
    return out


def op_light_gobo(params):
    """Project an image through a spot light - a gobo - as a Cycles light node chain, the image square spanning the
    coverage angle, or remove it.

    params:
      light (str)        required, a SPOT light
      image (str)        an image datablock to project; or
      filepath (str)     an image file, loaded (an existing datablock of that file is reused)
      coverage (float)   degrees the image's width spans, default the spot's cone (spot_size), 1 to 179
      rotation (float)   degrees the image turns about the beam, default 0
      clear (bool)       remove this op's gobo nodes, keeping the rest of the light's tree
    The chain is Texture Coordinate Normal / its z, scaled by -1 / (2 tan(coverage / 2)) about 0.5, into an Image
    Texture (Clip) feeding the Emission Color - measured to lay the image upright and unmirrored seen from behind the
    light. Cycles renders it; EEVEE ignores a light's node tree (measured), reported as engineHonoursGobo.
    """
    reject_unknown(params, LIGHT_GOBO_PARAMS, "light_gobo")
    tail = "NOTHING was changed."
    obj = _light_obj(take(params, "light", "object", kind=str), tail)
    ld = obj.data
    if take_bool(params, "clear", default=False):
        given = [k for k in ("image", "filepath", "coverage", "rotation") if params.get(k) is not None]
        if given:
            raise MifOpError("clear removes the gobo, and %s would set one - send one or the other. %s"
                             % (", ".join(given), tail))
        removed = _remove_labelled(ld.node_tree, _GOBO) if ld.node_tree is not None else 0
        out = _gobo_state(obj)
        out.update({"cleared": True, "nodesRemoved": removed})
        return out
    if ld.type == "AREA":
        # MEASURED 2026-12-02 (3.6.23, 4.2.17, 5.0.1, 5.3.0; Cycles, a 0.5 m and a 0.05 m area light 3 m over a white
        # floor, a left-black right-white image): through this chain the floor's two halves read the same (0.261 /
        # 0.261) - an area light's Texture Coordinate Normal does not vary with the direction the light leaves in, so
        # nothing is projected. Its UV patterns the panel itself on 4.2 and later (0.561 / 0.630 at 3 m, blurred by
        # distance) and is ignored on 3.6 - a patterned emitter, not a gobo.
        raise MifOpError("'%s' is an AREA light: its Texture Coordinate Normal does not vary with direction, so an "
                         "image cannot be projected through it (measured: a half-black image lit both halves of the "
                         "floor equally, 3.6-5.3). A gobo needs a SPOT - set_light type SPOT. %s" % (obj.name, tail))
    if ld.type != "SPOT":
        raise MifOpError("'%s' is a %s light. A gobo is projected through a SPOT's cone (the chain was measured on "
                         "spots) - set_light type SPOT, or use a spot. %s" % (obj.name, ld.type, tail))
    img_name = take(params, "image", kind=str)
    path = take(params, "filepath", kind=str)
    if bool(img_name) == bool(path):
        raise MifOpError("pass image (a datablock) or filepath (a file) - exactly one. %s" % tail)
    img = None
    if img_name:
        img = bpy.data.images.get(img_name)
        if img is None:
            raise MifOpError("no image named '%s'. Present: %s. %s"
                             % (img_name, ", ".join(i.name for i in bpy.data.images[:25]) or "<none>", tail))
    else:
        path = os.path.abspath(os.path.expanduser(bpy.path.abspath(path)))
        if not os.path.isfile(path):
            raise MifOpError("no image file at '%s'. %s" % (path, tail))
    cov = take_float(params, "coverage", default=math.degrees(ld.spot_size))
    if not (math.isfinite(cov) and 1.0 <= cov <= 179.0):
        raise MifOpError("coverage is the angle the image spans, 1 to 179 degrees, not %r. %s" % (cov, tail))
    rot = take_float(params, "rotation", default=0.0)
    if not math.isfinite(rot):
        raise MifOpError("rotation is degrees, a finite number. %s" % tail)
    nt0 = ld.node_tree
    if nt0 is not None:
        emit0 = next((n for n in nt0.nodes if n.type == "EMISSION"), None)
        if emit0 is not None:
            lk = _linked_from(nt0, emit0.inputs["Color"])
            if lk is not None and lk.from_node.label != _GOBO:
                raise MifOpError("the light's Emission Color is already driven by '%s' (%s) - a gobo there would "
                                 "replace it. Remove that link first (unlink_group_nodes). %s"
                                 % (lk.from_node.name, lk.from_node.type, tail))
    if path:
        try:
            img = bpy.data.images.load(path, check_existing=True)
        except RuntimeError as exc:
            raise MifOpError("Blender could not read '%s' as an image (%s). %s" % (path, exc, tail))
    had_nodes = bool(getattr(ld, "use_nodes", False))
    ld.use_nodes = True
    nt = ld.node_tree
    if nt is None:
        ld.use_nodes = had_nodes
        raise MifOpError("this Blender gave the light no node tree with use_nodes on. %s" % tail)
    _remove_labelled(nt, _GOBO)
    out_node = next((n for n in nt.nodes if n.type == "OUTPUT_LIGHT"), None) or nt.nodes.new("ShaderNodeOutputLight")
    emit = next((n for n in nt.nodes if n.type == "EMISSION"), None)
    if emit is None:
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.location = (out_node.location[0] - 200, out_node.location[1])
    if not any(l.from_node == emit and l.to_node == out_node for l in nt.links):
        nt.links.new(emit.outputs[0], out_node.inputs[0])
    x0, y0 = emit.location[0], emit.location[1]
    tc = _node(nt, "ShaderNodeTexCoord", _GOBO, (x0 - 1300, y0))
    sep = _node(nt, "ShaderNodeSeparateXYZ", _GOBO, (x0 - 1100, y0))
    dx = _node(nt, "ShaderNodeMath", _GOBO, (x0 - 900, y0 + 80))
    dy = _node(nt, "ShaderNodeMath", _GOBO, (x0 - 900, y0 - 80))
    comb = _node(nt, "ShaderNodeCombineXYZ", _GOBO, (x0 - 700, y0))
    mp = _node(nt, "ShaderNodeMapping", _GOBO, (x0 - 520, y0))
    tex = _node(nt, "ShaderNodeTexImage", _GOBO, (x0 - 300, y0))
    dx.operation = dy.operation = "DIVIDE"
    nt.links.new(tc.outputs["Normal"], sep.inputs[0])
    nt.links.new(sep.outputs[0], dx.inputs[0])
    nt.links.new(sep.outputs[2], dx.inputs[1])
    nt.links.new(sep.outputs[1], dy.inputs[0])
    nt.links.new(sep.outputs[2], dy.inputs[1])
    nt.links.new(dx.outputs[0], comb.inputs[0])
    nt.links.new(dy.outputs[0], comb.inputs[1])
    nt.links.new(comb.outputs[0], mp.inputs["Vector"])
    nt.links.new(mp.outputs[0], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
    k = -1.0 / (2.0 * math.tan(math.radians(cov) / 2.0))
    mp.inputs["Location"].default_value = (0.5, 0.5, 0.0)
    mp.inputs["Scale"].default_value = (k, k, 1.0)
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot))
    tex.image = img
    tex.extension = "CLIP"
    engine = bpy.context.scene.render.engine
    out = _gobo_state(obj)
    out.update({"imageSize": list(img.size), "imageFile": img.filepath or None,
                "spotSizeDeg": round(math.degrees(ld.spot_size), 4),
                "footprintAt1m": round(2.0 * math.tan(math.radians(cov) / 2.0), 6),
                "renderEngine": engine, "engineHonoursGobo": "CYCLES" in engine,
                "projection": "image u along the light's local +X, v along its +Y, upright seen from behind the light"})
    if cov > math.degrees(ld.spot_size) + 1e-6:
        out["coverageNote"] = ("coverage %g is wider than the %g degree cone: the cone cuts the image's edges"
                               % (cov, math.degrees(ld.spot_size)))
    if "CYCLES" not in engine:
        out["engineNote"] = ("%s does not read a light's node tree - the gobo renders in Cycles only (measured: the "
                             "light rendered with no pattern in EEVEE on 3.6.23 to 5.2.1)" % engine)
    return out


# ================================================================================================ light_emissive_mesh

LIGHT_EMISSIVE_MESH_PARAMS = ("light", "object", "name", "keepLight", "oneSided")


def _emit_material(name, color, strength, one_sided, cone=None):
    """cone (cos of the half angle, cos where the blend ends, the spot's world axis): the emission is masked to a spot's
    cone - the direction it leaves in (Geometry Incoming, world space) against the axis, smoothstep across the blend,
    as Cycles weights a spot (light_exposure_meter's spot factor)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    em = nt.nodes.new("ShaderNodeEmission")
    em.location = (-100, 60)
    em.inputs["Color"].default_value = tuple(color[:3]) + (1.0,)
    em.inputs["Strength"].default_value = strength
    if cone is not None:
        # THE AXIS IS WRITTEN IN WORLD SPACE (measured 2026-12-02): Incoming through a Vector Transform World -> Object
        # rendered the sphere black in Cycles 5.3.0 - a mesh light's emission sampled from a lit surface gets no
        # object transform there - so the spot's -Z at the time of the call is the constant; re-run after turning it.
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        geo.location = (-540, 200)
        dot = nt.nodes.new("ShaderNodeVectorMath")
        dot.location = (-380, 200)
        dot.operation = "DOT_PRODUCT"
        dot.inputs[1].default_value = tuple(cone[2])
        nt.links.new(geo.outputs["Incoming"], dot.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-220, 200)
        mr.interpolation_type = "SMOOTHSTEP"
        mr.inputs["From Min"].default_value = cone[0]
        mr.inputs["From Max"].default_value = max(cone[1], cone[0] + 1e-6)
        mul = nt.nodes.new("ShaderNodeMath")
        mul.location = (-220, 0)
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = strength
        nt.links.new(dot.outputs["Value"], mr.inputs["Value"])
        nt.links.new(mr.outputs[0], mul.inputs[0])
        nt.links.new(mul.outputs[0], em.inputs["Strength"])
    if one_sided:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        geo.location = (-300, 200)
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        tr.location = (-100, -100)
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.location = (100, 0)
        nt.links.new(geo.outputs["Backfacing"], mix.inputs[0])
        nt.links.new(em.outputs[0], mix.inputs[1])
        nt.links.new(tr.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
    else:
        nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m, em


def _world_area(obj):
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        return sum(f.calc_area() for f in bm.faces)
    finally:
        bm.free()


def op_light_emissive_mesh(params):
    """Replace an area, point or spot light with a mesh that emits the same power - a plane or disk of the area's size,
    a sphere of the point's or spot's radius - and hide the light from the render.

    SPOTS (EXTENDED 2026-12-02): a spot's sphere is the point's, its emission masked to the cone - Geometry Incoming
    (the direction the light leaves in) against the spot's world axis at the time of the call, smoothstep from cos(half
    angle) to the blend's end, as Cycles weights a spot (a Vector Transform to object space rendered black in 5.3.0).
    Measured on a white floor 3 m below a 200 W spot of 60 degrees, blend 0.3, radius 0.05, at 512 samples: 0.540 /
    0.503 / 0.424 / 0.059 in 0.5 m rings against the spot's 0.551 / 0.507 / 0.428 / 0.059, 3.6.23, 4.2.17, 5.0.1 and
    5.3.0 alike. It was refused ("a cone has no mesh equivalent").

    params:
      light (str)        required, an AREA light, or a POINT or SPOT light with a radius
      name (str)         the mesh object's name, default '<light>_Emitter'
      keepLight (bool)   leave the light rendering too (it is hidden from the render by default, which undoes)
      oneSided (bool)    an area's panel emits from its front only - its back is transparent - default true
    Strength is P / (pi A) for the light's power P (exposure and normalize from 5.0 included) over the mesh's world
    area A; on Blender 3.6, whose area lights give pi/4 of 4.2's light (measured), the panel is matched to what the 3.6
    light gave. The mesh is linked into the light's first collection at the light's transform.
    """
    reject_unknown(params, LIGHT_EMISSIVE_MESH_PARAMS, "light_emissive_mesh")
    tail = "NOTHING was changed."
    lo = _light_obj(take(params, "light", "object", kind=str), tail)
    ld = lo.data
    if ld.type == "SUN":
        raise MifOpError("'%s' is a SUN light: a sun is a direction, with no emitting surface a mesh can copy - this "
                         "takes an AREA light, or a POINT or SPOT light with a radius. %s" % (lo.name, tail))
    radius = float(getattr(ld, "shadow_soft_size", 0.0))
    if ld.type in ("POINT", "SPOT") and radius <= 1e-6:
        raise MifOpError("'%s' is a %s light of radius 0 - it has no surface for a mesh to copy. Give it a radius "
                         "(set_light radius). %s" % (lo.name, ld.type.lower(), tail))
    name = take(params, "name", kind=str) or "%s_Emitter" % lo.name
    if bpy.data.objects.get(name) is not None:
        raise MifOpError("an object named '%s' already exists - pass another name. %s" % (name, tail))
    keep = take_bool(params, "keepLight", default=False)
    one_sided = take_bool(params, "oneSided", default=True)
    power, how = CL.light_power(lo)
    if power <= 0.0:
        raise MifOpError("'%s' emits no power (%g W) - there is nothing to match. %s" % (lo.name, power, tail))
    linked_tree = bool(getattr(ld, "use_nodes", False) and ld.node_tree is not None
                       and any(n.type in ("TEX_IES", "TEX_IMAGE") for n in ld.node_tree.nodes))
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        if ld.type == "AREA":
            sx = ld.size
            sy = ld.size_y if ld.shape in ("RECTANGLE", "ELLIPSE") else ld.size
            if ld.shape in ("DISK", "ELLIPSE"):
                n = 64
                ring = [bm.verts.new((math.cos(2 * math.pi * i / n) * sx / 2, math.sin(2 * math.pi * i / n) * sy / 2,
                                      0.0)) for i in range(n)]
            else:
                ring = [bm.verts.new(c) for c in ((-sx / 2, -sy / 2, 0), (sx / 2, -sy / 2, 0), (sx / 2, sy / 2, 0),
                                                  (-sx / 2, sy / 2, 0))]
            # wound so the face's normal is the light's local -Z, the way an area light shines
            bm.faces.new(list(reversed(ring)))
            kind = "disk" if ld.shape in ("DISK", "ELLIPSE") else "plane"
        else:
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
            kind = "sphere"
        bm.normal_update()
        bm.to_mesh(me)
    finally:
        bm.free()
    em_obj = bpy.data.objects.new(name, me)
    coll = lo.users_collection[0] if lo.users_collection else bpy.context.scene.collection
    coll.objects.link(em_obj)
    if ld.type == "AREA":
        em_obj.matrix_world = lo.matrix_world.copy()
    elif ld.type == "SPOT":     # the sphere takes the spot's rotation; the cone mask holds the spot's world axis
        loc, rot_q, _sc = lo.matrix_world.decompose()
        em_obj.matrix_world = Matrix.Translation(loc) @ rot_q.to_matrix().to_4x4()
    else:
        em_obj.matrix_world = Matrix.Translation(lo.matrix_world.to_translation())
    bpy.context.view_layer.update()
    area = _world_area(em_obj)
    factor = CL._AREA_FACTOR if ld.type == "AREA" else 1.0
    strength = power * factor / (math.pi * area)
    cone = None
    if ld.type == "SPOT":
        ch = math.cos(ld.spot_size / 2.0)
        axis = (lo.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        cone = (ch, ch + (1.0 - ch) * float(ld.spot_blend), list(axis))
    mat, em = _emit_material("%s_Emit" % name, list(ld.color), strength, one_sided and ld.type == "AREA", cone)
    me.materials.append(mat)
    hidden_before = bool(lo.hide_render)
    if not keep:
        lo.hide_render = True
    s_back = (float(next(n for n in mat.node_tree.nodes if n.type == "MATH").inputs[1].default_value)
              if cone is not None else float(em.inputs["Strength"].default_value))
    out = {"light": lo.name, "type": ld.type, "object": em_obj.name, "mesh": kind, "material": mat.name,
           "collection": coll.name, "faces": len(me.polygons), "areaM2": round(area, 6),
           "location": _r(em_obj.matrix_world.to_translation()),
           "lightPower": round(power, 6), "powerFrom": how, "strength": round(s_back, 6),
           "color": _r(ld.color, 4), "oneSided": bool(one_sided and ld.type == "AREA"),
           "powerEquivalent": round(s_back * math.pi * area / factor, 6),
           "lightHiddenFromRender": bool(lo.hide_render), "lightWasHidden": hidden_before,
           "rule": "strength = power / (pi x area)" + (" x pi/4 (Blender 3.6's area lights, measured)"
                                                         if factor != 1.0 else ""),
           "matched": ("measured in Cycles: the plane matched an area light of the same power and size on a white card "
                       "(2.34 against 2.34), the sphere a point light to 2%, a cone-masked sphere a spot to 2% across "
                       "its beam (0.540 / 0.503 / 0.424 / 0.059 against 0.551 / 0.507 / 0.428 / 0.059 in 0.5 m rings, "
                       "3.6.23 to 5.3.0)")}
    if cone is not None:
        out["cone"] = {"spotSizeDeg": round(math.degrees(ld.spot_size), 4), "blend": round(float(ld.spot_blend), 4),
                       "cosHalf": round(cone[0], 6), "cosBlendEnd": round(cone[1], 6), "axisWorld": [round(c, 6) for c in cone[2]],
                       "rule": "strength x smoothstep(cosHalf, cosBlendEnd, the leaving direction . axisWorld)",
                       "axisNote": "the spot's world -Z when this ran - turning the mesh does not turn the beam; "
                                   "run it again on the turned light"}
    if linked_tree:
        out["treeNote"] = "the light's node tree (an IES profile or gobo) shapes its light and is not carried over"
    if "CYCLES" not in bpy.context.scene.render.engine:
        out["engineNote"] = ("the equivalence was measured under Cycles; %s does not light other surfaces from an "
                             "emissive mesh the way it does from a light" % bpy.context.scene.render.engine)
    return out


# ================================================================================================ light_linking_report

LIGHT_LINKING_REPORT_PARAMS = ("lights", "objects", "listLimit")
_RECEIVER_TYPES = ("MESH", "CURVE", "SURFACE", "FONT", "META", "CURVES", "POINTCLOUD", "VOLUME")


def _link_states(coll):
    """{object name: INCLUDE | EXCLUDE} for a linking collection - its own objects first, then each child collection's
    state on every object inside it (an object's own entry wins)."""
    states = {}
    for i, o in enumerate(coll.objects):
        states[o.name] = coll.collection_objects[i].light_linking.link_state
    for i, c in enumerate(coll.children):
        st = coll.collection_children[i].light_linking.link_state
        for o in c.all_objects:
            states.setdefault(o.name, st)
    return states


def _linking_rule(coll):
    """(mode, states, test): everything (no collection, or an empty one), only (some member INCLUDE) or allExcept (only
    EXCLUDE members) - the measured rule."""
    if coll is None:
        return "everything", {}, lambda name: True
    states = _link_states(coll)
    if not states:
        return "everything", states, lambda name: True
    if any(v == "INCLUDE" for v in states.values()):
        return "only", states, lambda name: states.get(name) == "INCLUDE"
    return "allExcept", states, lambda name: states.get(name) != "EXCLUDE"


def op_light_linking_report(params):
    """Which lights reach which objects and which objects shadow them, read off every light's (and emissive mesh's)
    linking collections, with the objects no light reaches.

    params:
      lights (list[str])    emitters to read, default every render-visible light plus any object with linking set
      objects (list[str])   receivers, default every render-visible mesh, curve, text, metaball, curves, point
                            cloud and volume in the view layer
      listLimit (int)       rows listed, default 100 (the counts cover all)
    The rule is Cycles', measured: no receiver collection, or an empty one, lights everything; one with an INCLUDE
    member lights only included objects; one with only EXCLUDE members lights everything else; a child collection's
    state applies to its objects. Blender 4.0+. Read-only.
    """
    reject_unknown(params, LIGHT_LINKING_REPORT_PARAMS, "light_linking_report")
    tail = "NOTHING was measured."
    if "light_linking" not in bpy.types.Object.bl_rna.properties:
        raise MifOpError("this Blender (%s) has no light linking - it arrived in 4.0. %s"
                         % (bpy.app.version_string, tail))
    limit = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if not 1 <= limit <= 10000:
        raise MifOpError("listLimit is 1 to 10000, not %r. %s" % (limit, tail))
    vl = bpy.context.view_layer
    emitters = _names(params, "lights", tail, "light")
    if emitters is None:
        emitters = [o for o in vl.objects if not o.hide_render and (
            o.type == "LIGHT" or o.light_linking.receiver_collection is not None
            or o.light_linking.blocker_collection is not None)]
    receivers = _names(params, "objects", tail)
    if receivers is None:
        receivers = [o for o in vl.objects if o.type in _RECEIVER_TYPES and not o.hide_render]
    if not emitters:
        raise MifOpError("there is no light to report on - none named and none render-visible in the view layer. %s"
                         % tail)
    if not receivers:
        raise MifOpError("there is no object to report on - none named and no render-visible geometry in the view "
                         "layer (an empty report is not a pass). %s" % tail)
    in_layer = {o.name for o in vl.objects}
    rows, lit_by, shadow_from = [], {o.name: [] for o in receivers}, {o.name: [] for o in receivers}
    shared = {}
    findings = []
    for e in emitters:
        ll = e.light_linking
        rc, bc = ll.receiver_collection, ll.blocker_collection
        rmode, rstates, lit = _linking_rule(rc)
        bmode, bstates, casts = _linking_rule(bc)
        lit_names = [o.name for o in receivers if lit(o.name)]
        cast_names = [o.name for o in receivers if casts(o.name)]
        for n in lit_names:
            lit_by[n].append(e.name)
        for n in cast_names:
            shadow_from[n].append(e.name)
        for c in (rc, bc):
            if c is not None:
                shared.setdefault(c.name, set()).add(e.name)
        absent = sorted(n for n in list(rstates) + list(bstates) if n not in in_layer)
        row = {"emitter": e.name, "type": e.data.type if e.type == "LIGHT" else e.type,
               "receiverCollection": rc.name if rc else None, "receivers": rmode,
               "litCount": len(lit_names), "notLit": [o.name for o in receivers if not lit(o.name)][:limit],
               "blockerCollection": bc.name if bc else None, "shadowCasters": bmode,
               "castsShadowCount": len(cast_names),
               "noShadowFrom": [o.name for o in receivers if not casts(o.name)][:limit]}
        if absent:
            row["membersNotInViewLayer"] = absent[:limit]
        rows.append(row)
        if not lit_names:
            findings.append({"check": "lightsNothing", "emitter": e.name,
                             "detail": "its receiver collection '%s' leaves none of the %d objects lit"
                                       % (rc.name if rc else "", len(receivers))})
    unlit = sorted(n for n, v in lit_by.items() if not v)
    if unlit:
        findings.append({"check": "unlitByAnyLight", "objects": unlit[:limit], "count": len(unlit),
                         "detail": "no checked light reaches these (the world still may)"})
    for cname, users in shared.items():
        if len(users) > 1:
            findings.append({"check": "sharedLinkingCollection", "collection": cname, "emitters": sorted(users),
                             "detail": "one collection links several emitters - editing it changes all of them"})
    objects = [{"object": o.name, "litBy": lit_by[o.name], "notLitBy": [e.name for e in emitters
                                                                         if e.name not in lit_by[o.name]],
                "shadowsFrom": shadow_from[o.name]} for o in receivers]
    engine = bpy.context.scene.render.engine
    out = {"emitters": rows, "emitterCount": len(rows), "objects": objects[:limit], "objectCount": len(objects),
           "truncated": len(objects) > limit, "findings": findings, "findingCount": len(findings),
           "renderEngine": engine, "blenderVersion": bpy.app.version_string}
    if "EEVEE" in engine:
        out["engineNote"] = ("measured: EEVEE ignored light linking on 4.2.17 and honoured it on 5.2.1 (Cycles honours "
                             "it from 4.0)")
    return out


# ================================================================================================ light_power_budget

LIGHT_POWER_BUDGET_PARAMS = ("lights", "at", "normal", "occlusion", "emissive", "listLimit")
_QUIET_SHARE = 0.02             # design choice: a light under 2% of its class's total is called out as barely seen


def _emission_value(tree):
    """(luminance x strength of the surface's emission, two-sided?) for a material whose Surface is a constant
    Emission, a Principled BSDF's emission, or light_emissive_mesh's one-sided mix; None when a link drives it."""
    out = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and getattr(n, "is_active_output", True)), None)
    if out is None:
        return None
    lk = _linked_from(tree, out.inputs["Surface"])
    if lk is None:
        return None
    n = lk.from_node
    two = True
    if n.type == "MIX_SHADER":
        f = _linked_from(tree, n.inputs[0])
        if f is not None and f.from_node.type == "NEW_GEOMETRY" and f.from_socket.name == "Backfacing":
            front = _linked_from(tree, n.inputs[1])
            if front is None:
                return None
            n, two = front.from_node, False
        else:
            return None
    if n.type == "EMISSION":
        c, s = n.inputs["Color"], n.inputs["Strength"]
    elif n.type == "BSDF_PRINCIPLED":
        c = n.inputs.get("Emission Color") or n.inputs.get("Emission")
        s = n.inputs.get("Emission Strength")
        if c is None or s is None:
            return None
    else:
        return None
    if c.is_linked or s.is_linked:
        return None
    return _lum(c.default_value) * float(s.default_value), two


def _emissive_rows(vl):
    rows = []
    for o in vl.objects:
        if o.type != "MESH" or o.hide_render or not o.material_slots:
            continue
        per = {}
        for i, slot in enumerate(o.material_slots):
            m = slot.material
            if m is None or not m.use_nodes or m.node_tree is None:
                continue
            got = _emission_value(m.node_tree)
            if got is not None and got[0] > 0.0:
                per[i] = got
        if not per:
            continue
        bm = bmesh.new()
        try:
            bm.from_mesh(o.data)
            bm.transform(o.matrix_world)
            area = {}
            for f in bm.faces:
                if f.material_index in per:
                    area[f.material_index] = area.get(f.material_index, 0.0) + f.calc_area()
        finally:
            bm.free()
        p = sum(math.pi * per[i][0] * a * (2.0 if per[i][1] else 1.0) for i, a in area.items())
        if p > 0.0:
            rows.append({"object": o.name, "type": "EMISSIVE_MESH", "power": round(p, 6), "unit": "W",
                         "emittingAreaM2": round(sum(area.values()), 6),
                         "twoSided": any(per[i][1] for i in area), "estimate": True})
    return rows


def op_light_power_budget(params):
    """Every light's emitted power with exposure and normalize included (5.0+), its share and stops from the key
    light, emissive meshes estimated, and - with at - each light's irradiance at a point and its share there.

    params:
      lights (list[str])   these lights, default every render-visible light in the view layer
      at [x, y, z]         also meter each light at this point (light_exposure_meter's formulas, occlusion by ray)
      normal [x, y, z]     the surface facing at `at`, default [0, 0, 1]
      occlusion (bool)     cast rays at `at`, default true
      emissive (bool)      add meshes whose material emits a constant (power pi x strength x luminance x area per
                           side - an estimate), default true
      listLimit (int)      rows listed, default 100
    Suns are W/m2 and the rest W, so each is a class of its own: share and stopsFromKey are within the class. A spot's
    power is that of the point it is cut from. A light under 2% of its class's total (a design choice) is called out.
    Read-only.
    """
    reject_unknown(params, LIGHT_POWER_BUDGET_PARAMS, "light_power_budget")
    tail = "NOTHING was measured."
    limit = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if not 1 <= limit <= 10000:
        raise MifOpError("listLimit is 1 to 10000, not %r. %s" % (limit, tail))
    named = _names(params, "lights", tail, "light")
    if named is not None:
        for o in named:
            if o.type != "LIGHT":
                raise MifOpError("'%s' is a %s, not a LIGHT. %s" % (o.name, o.type, tail))
    at = _vec(params, "at", tail)
    nrm = _vec(params, "normal", tail, default=[0.0, 0.0, 1.0])
    if params.get("normal") is not None and at is None:
        raise MifOpError("normal is the facing at `at`, and no at was given. %s" % tail)
    if Vector(nrm).length < 1e-9:
        raise MifOpError("normal [0, 0, 0] has no direction. %s" % tail)
    occl = take_bool(params, "occlusion", default=True)
    with_emissive = take_bool(params, "emissive", default=True)
    vl = bpy.context.view_layer
    lights = _visible_lights(named)
    rows = []
    for lo in lights:
        p, how = CL.light_power(lo)
        rows.append({"light": lo.name, "type": lo.data.type, "power": round(p, 6),
                     "unit": "W/m2" if lo.data.type == "SUN" else "W", "powerFrom": how,
                     "color": _r(lo.data.color, 4), "luminousShare": round(_lum(lo.data.color), 6)})
    if with_emissive and named is None:
        rows.extend(_emissive_rows(vl))
    if not rows:
        raise MifOpError("there is no light to budget - no render-visible light in the view layer%s. %s"
                         % (" and no emissive mesh" if with_emissive else "", tail))
    findings = []
    classes = {}
    for unit in ("W", "W/m2"):
        cls = [r for r in rows if r["unit"] == unit]
        total = sum(r["power"] for r in cls)
        key = max(cls, key=lambda r: r["power"]) if cls else None
        for r in cls:
            r["share"] = round(r["power"] / total, 6) if total > 0 else None
            r["stopsFromKey"] = (round(math.log2(r["power"] / key["power"]), 4)
                                 if key and key["power"] > 0 and r["power"] > 0 else None)
            r["isKey"] = r is key and key["power"] > 0
            if r["power"] <= 0.0:
                findings.append({"check": "zeroPower", "light": r.get("light", r.get("object")),
                                 "detail": "emits nothing - energy or exposure takes it to 0"})
            elif total > 0 and r["power"] / total < _QUIET_SHARE and len(cls) > 1:
                findings.append({"check": "underTwoPercent", "light": r.get("light", r.get("object")),
                                 "share": r["share"],
                                 "detail": "under 2%% of the %s total - barely seen beside the key" % unit})
        if cls:
            classes[unit] = {"total": round(total, 6), "key": key.get("light", key.get("object")), "count": len(cls)}
    for r in rows:
        how = r.get("powerFrom") or {}
        if how.get("exposure") or how.get("normalize") is False:
            findings.append({"check": "powerIsNotEnergy", "light": r["light"], "energy": how.get("energy"),
                             "power": r["power"], "detail": "exposure %s, normalize %s - the light emits %g, not its "
                             "energy" % (how.get("exposure"), how.get("normalize"), r["power"])})
    rows.sort(key=lambda r: (r["unit"], -r["power"]))
    out = {"lights": rows[:limit], "count": len(rows), "truncated": len(rows) > limit,
           "watts": classes.get("W"), "suns": classes.get("W/m2"), "findings": findings,
           "findingCount": len(findings), "blenderVersion": bpy.app.version_string}
    if at is not None:
        sc = bpy.context.scene
        p = Vector(at)
        n = Vector(nrm).normalized()
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        eps = 1e-4 * max(1.0, p.length)
        metered = []
        for lo in lights:
            if lo.data.type not in ("SUN", "POINT", "SPOT", "AREA"):
                continue
            if lo.data.type != "SUN" and (lo.matrix_world.to_translation() - p).length < 1e-9:
                raise MifOpError("`at` is at light '%s' itself. %s" % (lo.name, tail))
            r = CL._light_row(lo, p, n, sc, dg, occl, 16, eps)
            metered.append({"light": lo.name, "irradiance": r["irradiance"], "occludedShare": r["occludedShare"]})
        tot = sum(m["irradiance"] for m in metered)
        top = max((m["irradiance"] for m in metered), default=0.0)
        for m in metered:
            m["shareAtPoint"] = round(m["irradiance"] / tot, 6) if tot > 0 else None
            m["stopsFromBrightest"] = (round(math.log2(m["irradiance"] / top), 4)
                                       if top > 0 and m["irradiance"] > 0 else None)
        metered.sort(key=lambda m: -m["irradiance"])
        out["atPoint"] = {"point": _r(p), "normal": _r(n), "irradiance": round(tot, 6), "lights": metered[:limit],
                          "ratioRule": "stopsFromBrightest = log2(E / E of the brightest light here) - key to fill",
                          "note": "lights only; light_exposure_meter adds the world"}
    return out


# ================================================================================================ world_sky_texture

WORLD_SKY_TEXTURE_PARAMS = ("world", "type", "sunElevation", "sunRotation", "fromSun", "sunDirection", "altitude",
                            "airDensity", "aerosolDensity", "ozoneDensity", "sunDisc", "sunSize", "sunIntensity",
                            "turbidity", "groundAlbedo", "strength")
_ANALYTIC = ("PREETHAM", "HOSEK_WILKIE")
# key -> (attribute, degrees?, the types that read it: "physical" (Nishita and its 5.0 successors) or "analytic")
_SKY_KEYS = {
    "altitude": ("altitude", False, "physical"),
    "airDensity": ("air_density", False, "physical"),
    "aerosolDensity": ("aerosol_density|dust_density", False, "physical"),
    "ozoneDensity": ("ozone_density", False, "physical"),
    "sunDisc": ("sun_disc", False, "physical"),
    "sunSize": ("sun_size", True, "physical"),
    "sunIntensity": ("sun_intensity", False, "physical"),
    "turbidity": ("turbidity", False, "analytic"),
    "groundAlbedo": ("ground_albedo", False, "HOSEK_WILKIE"),
}


def _sky_types():
    return [i.identifier for i in bpy.types.ShaderNodeTexSky.bl_rna.properties["sky_type"].enum_items]


def _sky_attr(spec):
    rna = bpy.types.ShaderNodeTexSky.bl_rna.properties
    return next((a for a in spec.split("|") if a in rna), None)


def _sky_state(node, bg):
    t = node.sky_type
    out = {"node": node.name, "type": t, "strength": round(float(bg.inputs["Strength"].default_value), 6)}
    if t in _ANALYTIC:
        d = Vector(node.sun_direction)
        out["sunDirection"] = _r(d)
        if d.length > 1e-9:
            d = d.normalized()
            out["sunElevationDeg"] = round(math.degrees(math.asin(max(-1.0, min(1.0, d.z)))), 4)
            out["sunRotationDeg"] = round(math.degrees(math.atan2(d.x, d.y)) % 360.0, 4)
    else:
        out["sunElevationDeg"] = round(math.degrees(node.sun_elevation), 4)
        out["sunRotationDeg"] = round(math.degrees(node.sun_rotation), 4)
    for key, (spec, deg, who) in _SKY_KEYS.items():
        if who == t or (who == "analytic" and t in _ANALYTIC) or (who == "physical" and t not in _ANALYTIC):
            a = _sky_attr(spec)
            if a is not None:
                v = getattr(node, a)
                out[key] = bool(v) if isinstance(v, bool) else round(math.degrees(v) if deg else float(v), 6)
    e = math.radians(out.get("sunElevationDeg", 0.0))
    r = math.radians(out.get("sunRotationDeg", 0.0))
    out["towardSun"] = _r((math.sin(r) * math.cos(e), math.cos(r) * math.cos(e), math.sin(e)))
    return out


def op_world_sky_texture(params):
    """Light the world with a Sky Texture of one of this build's sky types, its sun set by elevation and rotation or
    taken from a Sun light, and read every setting back.

    params:
      world (str)            a world by name, default the scene's (one is made when the scene has none)
      type (str)             this build's sky_type enum (read off the build: PREETHAM, HOSEK_WILKIE, NISHITA to 4.4;
                             SINGLE_SCATTERING, MULTIPLE_SCATTERING, PREETHAM, HOSEK_WILKIE from 5.0), default
                             the node's kept type, or the build's default for a new node
      sunElevation (float)   degrees above the horizon
      sunRotation (float)    degrees, the sun's azimuth from +Y toward +X (set_sun_position's convention)
      fromSun (str)          a SUN light's name: the sky's sun points where that light comes from
      sunDirection [x, y, z] the analytic skies' sun vector (PREETHAM, HOSEK_WILKIE)
      altitude, airDensity, aerosolDensity (dust_density before 5.0), ozoneDensity, sunDisc, sunSize (degrees),
      sunIntensity           the physical skies' settings
      turbidity              PREETHAM and HOSEK_WILKIE; groundAlbedo HOSEK_WILKIE
      strength (float)       the Background's strength
    A key the chosen type does not read is refused by name. The sky replaces whatever drove the Background's colour
    (an HDRI, a gradient), which is reported.
    """
    reject_unknown(params, WORLD_SKY_TEXTURE_PARAMS, "world_sky_texture")
    tail = "NOTHING was changed."
    types = _sky_types()
    world, made = _scene_world(take(params, "world", kind=str), tail, create=True)
    existing = None
    if world is not None and world.use_nodes and world.node_tree is not None:
        from .ops_world import _find_background, _trace_to_texture     # noqa: PLC0415
        bg0, _conn = _find_background(world)
        if bg0 is not None:
            existing = _trace_to_texture(world.node_tree, bg0.inputs["Color"], types=("TEX_SKY",))
    want = take(params, "type", kind=str)
    if want is not None:
        want = want.upper()
        if want not in types:
            moved = (" NISHITA became SINGLE_SCATTERING and MULTIPLE_SCATTERING in 5.0." if want == "NISHITA" else
                     " These are 5.0's; before it the physical sky is NISHITA." if "SCATTERING" in want else "")
            raise MifOpError("this Blender (%s) has no sky type '%s'. Its types: %s.%s %s"
                             % (bpy.app.version_string, want, ", ".join(types), moved, tail))
    sky_type = want or (existing.sky_type if existing is not None else
                        bpy.types.ShaderNodeTexSky.bl_rna.properties["sky_type"].default)
    analytic = sky_type in _ANALYTIC
    rna = bpy.types.ShaderNodeTexSky.bl_rna.properties
    writes = []
    for key, (spec, deg, who) in _SKY_KEYS.items():
        if params.get(key) is None:
            continue
        reads = who == sky_type or (who == "analytic" and analytic) or (who == "physical" and not analytic)
        if not reads:
            readers = ("PREETHAM, HOSEK_WILKIE" if who == "analytic" else who if who in types else
                       ", ".join(t for t in types if t not in _ANALYTIC))
            raise MifOpError("%s is read by %s, and this sky is %s - it would change nothing. %s"
                             % (key, readers, sky_type, tail))
        attr = _sky_attr(spec)
        if attr is None:
            raise MifOpError("this Blender's Sky Texture has no %s. %s" % (spec.replace("|", " or "), tail))
        prop = rna[attr]
        if prop.type == "BOOLEAN":
            v = params[key]
            if not isinstance(v, bool):
                raise MifOpError("%s is true or false, not %r. %s" % (key, v, tail))
        else:
            v = take_float(params, key)
            if not math.isfinite(v):
                raise MifOpError("%s must be finite. %s" % (key, tail))
            raw = math.radians(v) if deg else v
            if not prop.hard_min <= raw <= prop.hard_max:
                lo, hi = (math.degrees(prop.hard_min), math.degrees(prop.hard_max)) if deg else (prop.hard_min,
                                                                                                 prop.hard_max)
                raise MifOpError("%s is %g to %g on this build, not %g. %s" % (key, lo, hi, v, tail))
            v = raw
        writes.append((attr, v))
    sun_keys = [k for k in ("sunElevation", "sunRotation", "fromSun", "sunDirection") if params.get(k) is not None]
    if "fromSun" in sun_keys and len(sun_keys) > 1:
        raise MifOpError("fromSun sets the sun, and %s set it too - send one. %s"
                         % (", ".join(k for k in sun_keys if k != "fromSun"), tail))
    if "sunDirection" in sun_keys and not analytic:
        raise MifOpError("sunDirection is read by PREETHAM and HOSEK_WILKIE; %s takes sunElevation and sunRotation. %s"
                         % (sky_type, tail))
    if "sunDirection" in sun_keys and len(sun_keys) > 1:
        raise MifOpError("sunDirection and sunElevation / sunRotation both set the sun - send one. %s" % tail)
    toward = None
    sun_from = None
    if params.get("fromSun") is not None:
        so = _light_obj(take(params, "fromSun", kind=str), tail, types=("SUN",))
        toward = (so.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()   # a sun shines down its -Z
        sun_from = so.name
    elif params.get("sunDirection") is not None:
        toward = Vector(_vec(params, "sunDirection", tail))
        if toward.length < 1e-9:
            raise MifOpError("sunDirection [0, 0, 0] has no direction. %s" % tail)
        toward.normalize()
    el = take_float(params, "sunElevation", default=None)
    az = take_float(params, "sunRotation", default=None)
    for k, v in (("sunElevation", el), ("sunRotation", az)):
        if v is not None and not math.isfinite(v):
            raise MifOpError("%s must be finite. %s" % (k, tail))
    if el is not None and not -90.0 <= el <= 90.0:
        raise MifOpError("sunElevation is -90 to 90 degrees, not %g. %s" % (el, tail))
    strength = take_float(params, "strength", default=None)
    if strength is not None and not (math.isfinite(strength) and strength >= 0.0):
        raise MifOpError("strength is 0 or more, not %r. %s" % (strength, tail))
    if world is not None and world.use_nodes and world.node_tree is not None:
        from .ops_world import _surface_source                           # noqa: PLC0415
        src = _surface_source(world)
        if src is not None and src.type != "BACKGROUND":
            raise MifOpError("the world's Surface is driven by '%s' (%s), not a Background node. %s"
                             % (src.name, src.type, tail))
    # ---- writes
    world = _make_world_if(world, made)
    bg = _background_for_write(world, tail)
    tree = world.node_tree
    prev = _linked_from(tree, bg.inputs["Color"])
    replaced = ("%s (%s)" % (prev.from_node.name, prev.from_node.type)) if prev is not None else None
    node = existing
    if node is None:
        node = tree.nodes.new("ShaderNodeTexSky")
        node.location = (bg.location[0] - 300, bg.location[1])
    node.sky_type = sky_type
    if prev is None or prev.from_node != node:
        tree.links.new(node.outputs["Color"], bg.inputs["Color"])
    else:
        replaced = None
    for attr, v in writes:
        setattr(node, attr, v)
    if toward is not None:
        if analytic:
            node.sun_direction = toward
        else:
            node.sun_elevation = math.asin(max(-1.0, min(1.0, toward.z)))
            node.sun_rotation = math.atan2(toward.x, toward.y) % (2.0 * math.pi)
    if analytic and (el is not None or az is not None):
        cur = Vector(node.sun_direction)
        cur = cur.normalized() if cur.length > 1e-9 else Vector((0.0, 0.0, 1.0))
        e = math.radians(el) if el is not None else math.asin(max(-1.0, min(1.0, cur.z)))
        a = math.radians(az) if az is not None else math.atan2(cur.x, cur.y)
        node.sun_direction = (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))
    elif not analytic:
        if el is not None:
            node.sun_elevation = math.radians(el)
        if az is not None:
            node.sun_rotation = math.radians(az) % (2.0 * math.pi)
    if strength is not None:
        bg.inputs["Strength"].default_value = strength
    out = {"world": world.name, "madeWorld": made, "sky": _sky_state(node, bg), "skyTypesOnThisBuild": types,
           "replacedColorSource": replaced, "sunFrom": sun_from,
           "linkedToBackground": any(l.from_node == node and l.to_node == bg for l in tree.links),
           "engineNote": "EEVEE and Cycles both render every sky type on every build (measured)"}
    if bpy.app.version >= (5, 0, 0):
        out["buildNote"] = ("5.0 replaced NISHITA with SINGLE_SCATTERING and MULTIPLE_SCATTERING, renamed dust_density "
                            "aerosol_density, and a new node starts at 15 degrees elevation and 100 m altitude")
    return out


# ================================================================================================ world field (probe)

def _rgb_to_hsv(a):
    import numpy as np                                          # noqa: PLC0415
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.max(a, axis=-1)
    mn = np.min(a, axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1), 0.0)
    nz = d > 1e-12
    rc = np.where(nz, (mx - r) / np.where(nz, d, 1), 0)
    gc = np.where(nz, (mx - g) / np.where(nz, d, 1), 0)
    bc = np.where(nz, (mx - b) / np.where(nz, d, 1), 0)
    h = np.where(r == mx, bc - gc, np.where(g == mx, 2.0 + rc - bc, 4.0 + gc - rc))
    h = np.where(nz, (h / 6.0) % 1.0, 0.0)
    return np.stack([h, s, mx], -1)


def _hsv_to_rgb(a):
    import numpy as np                                          # noqa: PLC0415
    h, s, v = a[..., 0], a[..., 1], a[..., 2]
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.astype(int) % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def _apply_grade(rgb, steps):
    """This module's HDRI grade, in the order its nodes sit: gamma (pow), hue / saturation / value (Blender's HSV),
    then a multiply by the tint."""
    import numpy as np                                          # noqa: PLC0415
    for kind, val in steps:
        if kind == "gamma":
            rgb = np.power(np.clip(rgb, 0, None), val)
        elif kind == "hsv":
            hue, sat, value = val
            hsv = _rgb_to_hsv(rgb)
            hsv[..., 0] = (hsv[..., 0] + hue - 0.5) % 1.0
            hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0.0, 1.0)
            hsv[..., 2] = hsv[..., 2] * value
            rgb = np.clip(_hsv_to_rgb(hsv), 0, None)
        elif kind == "tint":
            rgb = rgb * np.array(val, dtype=np.float64)
    return rgb


def _srgb_to_linear(a):
    import numpy as np                                          # noqa: PLC0415
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _no_pixels(img):
    return "the environment image '%s' has no pixels (missing file?)" % img.name


def _image_grid(img, res):
    """(H x W x 3 float64 radiance as stored, how) - the image's pixels, scaled down to res wide on a copy when wider,
    sRGB-encoded byte images decoded to linear. (None, why) for an image with no pixels: REPORTED, not raised, so the
    measurement world_hdri_adjust takes after its write cannot refuse there - each op decides what no pixels means."""
    import numpy as np                                          # noqa: PLC0415
    w, h = img.size
    if w <= 0 or h <= 0:
        return None, _no_pixels(img)
    src, how = img, "%d x %d" % (w, h)
    tmp = None
    if w > res:
        tmp = img.copy()
        tmp.scale(res, max(1, int(round(res * h / float(w)))))
        src, how = tmp, "%d x %d scaled to %d x %d" % (w, h, tmp.size[0], tmp.size[1])
    try:
        W, H = src.size
        buf = np.empty(W * H * src.channels, dtype=np.float32)
        src.pixels.foreach_get(buf)
        a = buf.reshape(H, W, src.channels)[..., :3].astype(np.float64)
    finally:
        if tmp is not None:
            bpy.data.images.remove(tmp)
    # is_float is read AFTER the pixels: a file image's buffer loads on first read, and is_float is False until then
    if not img.is_float and not img.colorspace_settings.is_data and img.colorspace_settings.name.lower().startswith(
            "srgb"):
        a = _srgb_to_linear(a)
        how += ", sRGB decoded"
    return a, how


def _world_field(world, res, tail):
    """The world's radiance on a grid of directions: {L (H x W x 3), dirs (H x W x 3), dom (H x W solid angles), how}
    or {measured: False, why}. Uniform colours, an equirectangular HDRI (its Mapping rotation and this module's grade
    applied) and this module's gradient are evaluated; anything else is reported, not guessed."""
    import numpy as np                                          # noqa: PLC0415
    from .ops_world import _surface_source                      # noqa: PLC0415

    def grid(W, H):
        js, is_ = np.mgrid[0:H, 0:W]
        u = (is_ + 0.5) / W
        v = (js + 0.5) / H
        lat = (v - 0.5) * math.pi
        phi = (0.5 - u) * 2.0 * math.pi
        d = np.stack([np.cos(lat) * np.cos(phi), np.cos(lat) * np.sin(phi), np.sin(lat)], -1)
        dom = (2.0 * math.pi / W) * (math.pi / H) * np.cos(lat)
        return d, dom

    def uniform(c, how):
        d, dom = grid(64, 32)
        L = np.broadcast_to(np.array(c[:3], dtype=np.float64), d.shape).copy()
        return {"measured": True, "L": L, "dirs": d, "dom": dom, "how": how}

    if world is None:
        return uniform((0.0, 0.0, 0.0), "the scene has no world")
    if not world.use_nodes or world.node_tree is None:
        return uniform(list(world.color), "the world's flat color (no nodes)")
    tree = world.node_tree
    src = _surface_source(world)
    if src is None:
        return uniform((0.0, 0.0, 0.0), "the world output has nothing linked")
    if src.type != "BACKGROUND":
        return {"measured": False, "why": "the world's Surface is %s (%s), not a Background node" % (src.name, src.type)}
    if src.inputs["Strength"].is_linked:
        return {"measured": False, "why": "the Background's strength is driven by a link"}
    strength = float(src.inputs["Strength"].default_value)
    lk = _linked_from(tree, src.inputs["Color"])
    if lk is None:
        f = uniform([c * strength for c in src.inputs["Color"].default_value[:3]], "a uniform Background")
        return f
    node = lk.from_node
    steps = []
    while node.label == _HDRI:
        if node.type == "GAMMA":
            steps.append(("gamma", float(node.inputs["Gamma"].default_value)))
            nxt = _linked_from(tree, node.inputs["Color"])
        elif node.type == "HUE_SAT":
            steps.append(("hsv", (float(node.inputs["Hue"].default_value),
                                  float(node.inputs["Saturation"].default_value),
                                  float(node.inputs["Value"].default_value))))
            nxt = _linked_from(tree, node.inputs["Color"])
        elif node.type == "MIX":
            b = next(s for s in node.inputs if s.identifier == "B_Color")
            steps.append(("tint", list(b.default_value)[:3]))
            nxt = _linked_from(tree, next(s for s in node.inputs if s.identifier == "A_Color"))
        else:
            return {"measured": False, "why": "an unknown node '%s' in the HDRI grade" % node.name}
        if nxt is None:
            return {"measured": False, "why": "the HDRI grade has an unlinked input"}
        node = nxt.from_node
    steps.reverse()
    if node.type == "TEX_SKY":
        return {"measured": False, "why": "a Sky Texture (%s) drives the colour - it is evaluated only by the renderer"
                                          % node.sky_type}
    if node.type == "VALTORGB" and node.label == _GRAD:
        d, dom = grid(64, 128)
        ramp = node.color_ramp
        rows = np.array([list(ramp.evaluate(float((z + 1.0) / 2.0)))[:3] for z in d[:, 0, 2]], dtype=np.float64)
        L = np.broadcast_to(rows[:, None, :], d.shape).copy() * strength
        return {"measured": True, "L": L, "dirs": d, "dom": dom, "how": "world_gradient's ramp"}
    if node.type != "TEX_ENVIRONMENT":
        return {"measured": False, "why": "'%s' (%s) drives the Background's colour - only a uniform colour, an "
                                          "environment texture or world_gradient is integrated" % (node.name, node.type)}
    if node.image is None:
        return uniform((0.0, 0.0, 0.0), "an environment texture with no image (renders black)")
    if node.projection != "EQUIRECTANGULAR":
        return {"measured": False, "why": "the environment texture's projection is %s; only EQUIRECTANGULAR is "
                                          "integrated" % node.projection}
    rot = Matrix.Identity(3)
    vk = _linked_from(tree, node.inputs["Vector"])
    if vk is not None:
        mp = vk.from_node
        if mp.type != "MAPPING" or getattr(mp, "vector_type", "POINT") != "POINT":
            return {"measured": False, "why": "the texture's vector comes from %s, not a POINT Mapping" % mp.type}
        if any(s.is_linked for s in mp.inputs if s.name in ("Location", "Rotation", "Scale")):
            return {"measured": False, "why": "the Mapping's inputs are driven by links"}
        if Vector(mp.inputs["Location"].default_value).length > 1e-9 or \
                any(abs(x - 1.0) > 1e-9 for x in mp.inputs["Scale"].default_value):
            return {"measured": False, "why": "the Mapping moves or scales the lookup, which is not integrated"}
        ck = _linked_from(tree, mp.inputs["Vector"])
        if ck is not None and not (ck.from_node.type == "TEX_COORD" and ck.from_socket.name == "Generated"):
            return {"measured": False, "why": "the Mapping is fed by %s %s, not Texture Coordinate Generated"
                                              % (ck.from_node.type, ck.from_socket.name)}
        rot = _euler(tuple(mp.inputs["Rotation"].default_value), "XYZ").to_matrix()
    a, how = _image_grid(node.image, res)
    if a is None:
        return {"measured": False, "why": how, "noPixels": True}
    H, W = a.shape[:2]
    d_img, dom = grid(W, H)
    # the texture is looked up at R d, so texel direction d_img is world direction R^-1 d_img (measured)
    rinv = np.array(rot.inverted(), dtype=np.float64)
    dirs = d_img @ rinv.T
    L = _apply_grade(a, steps) * strength
    return {"measured": True, "L": L, "dirs": dirs, "dom": dom,
            "how": "environment texture '%s' (%s)%s%s" % (node.image.name, how,
                                                          ", rotation applied" if vk is not None else "",
                                                          ", grade applied" if steps else "")}


def _irradiance(field, n):
    import numpy as np                                          # noqa: PLC0415
    cos = np.clip(field["dirs"] @ np.array(n, dtype=np.float64), 0.0, None)
    e = (field["L"] * (cos * field["dom"])[..., None]).sum(axis=(0, 1))
    return [float(x) for x in e]


def _field_summary(field):
    import numpy as np                                          # noqa: PLC0415
    L, d, dom = field["L"], field["dirs"], field["dom"]
    lum = L @ np.array(_LUM)
    power = float((lum * dom).sum())
    avg = (L * dom[..., None]).sum(axis=(0, 1)) / (4.0 * math.pi)
    vec = (d * (lum * dom)[..., None]).sum(axis=(0, 1))
    out = {"averageRadiance": _r(avg), "averageLuminance": round(float(avg @ np.array(_LUM)), 6)}
    if power > 0:
        dv = Vector(vec.tolist())
        out["directionality"] = round(dv.length / power, 6)
        if dv.length > 1e-12:
            dv.normalize()
            out["dominantDirection"] = _r(dv)
            out["dominantElevationDeg"] = round(math.degrees(math.asin(max(-1.0, min(1.0, dv.z)))), 4)
            out["dominantAzimuthDeg"] = round(math.degrees(math.atan2(dv.x, dv.y)) % 360.0, 4)
        flat_l, flat_dom = lum.ravel(), dom.ravel()
        order = np.argsort(-flat_l)
        cum = np.cumsum(flat_dom[order])
        k = int(np.searchsorted(cum, 0.01 * 4.0 * math.pi)) + 1
        out["brightestOnePercentShare"] = round(float((flat_l[order[:k]] * flat_dom[order[:k]]).sum()) / power, 6)
        i = int(order[0])
        out["peakRadiance"] = round(float(flat_l[i]), 6)
        out["peakDirection"] = _r(d.reshape(-1, 3)[i])
    return out


def _sun_disc(field):
    """The world's sun, separated from its sky: the directions within _SUN_CONE_DEG of the brightest one whose luminance
    is at least _SUN_SHARE of it. Its irradiance on a surface facing it is a Sun light's strength (W/m2)."""
    import numpy as np                                          # noqa: PLC0415
    L, d, dom = field["L"], field["dirs"], field["dom"]
    lum = L @ np.array(_LUM)
    flat_l, flat_d, flat_w, flat_rgb = lum.ravel(), d.reshape(-1, 3), dom.ravel(), L.reshape(-1, 3)
    i = int(np.argmax(flat_l))
    peak, med = float(flat_l[i]), float(np.median(flat_l))
    if not peak > _SUN_OVER_MEDIAN * max(med, 1e-12):
        return {"found": False, "why": "no direction is brighter than %g x the median radiance (%g against %g): there is "
                                       "no sun to separate from the sky" % (_SUN_OVER_MEDIAN, peak, med)}
    cone = flat_d @ flat_d[i] >= math.cos(math.radians(_SUN_CONE_DEG))
    disc = cone & (flat_l >= _SUN_SHARE * peak)
    w = flat_w[disc]
    dirs = flat_d[disc]
    mean = (dirs * (flat_l[disc] * w)[:, None]).sum(axis=0)
    dv = Vector(mean.tolist()).normalized()
    cosv = np.clip(dirs @ np.array(dv[:]), 0.0, None)
    e_rgb = (flat_rgb[disc] * (w * cosv)[:, None]).sum(axis=0)
    omega = float(w.sum())
    power = float((flat_l * flat_w).sum())
    top = float(e_rgb.max())
    rot = dv.to_track_quat("Z", "Y").to_euler()
    angle = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - omega / (2.0 * math.pi))))
    return {"found": True, "direction": _r(dv), "elevationDeg": round(math.degrees(math.asin(max(-1.0, min(1.0, dv.z)))), 4),
            "azimuthDeg": round(math.degrees(math.atan2(dv.x, dv.y)) % 360.0, 4),
            "irradiance": round(float(e_rgb @ np.array(_LUM)), 6), "irradianceRgb": _r(e_rgb.tolist()),
            "pixels": int(disc.sum()), "solidAngle": round(omega, 8), "angleDeg": round(math.degrees(angle), 4),
            "powerShare": round(float((flat_l[disc] * w).sum()) / power, 6) if power > 0 else None,
            "sunLight": {"type": "SUN", "energy": round(top, 6),
                         "color": _r((e_rgb / top).tolist()) if top > 0 else [1.0, 1.0, 1.0],
                         "angle": round(angle, 6), "rotation": _r(rot)},
            "rule": "the disc: within %g deg of the brightest direction and at least %g of its radiance; energy x color "
                    "= the disc's irradiance on a surface facing it; angle from the disc's solid angle (one grid cell at "
                    "least, so a real sun reads wider)" % (_SUN_CONE_DEG, _SUN_SHARE)}


_SUN_CONE_DEG = 10.0         # design choice: how far from the peak a pixel may be and still be the sun's
_SUN_SHARE = 0.1             # design choice: the share of the peak radiance a sun pixel holds at least
_SUN_OVER_MEDIAN = 4.0       # design choice: a peak under this many medians is sky, not a sun
WORLD_AMBIENT_PROBE_PARAMS = ("world", "normal", "resolution", "sun")


def op_world_ambient_probe(params):
    """Integrate the world as light: the irradiance it puts on a surface facing each axis (and a normal), its average
    radiance, the direction its light comes from most and how peaked it is - for a uniform colour, an
    equirectangular HDRI (its Mapping rotation and world_hdri_adjust's grade applied) or a world_gradient sky.

    params:
      world (str)          a world by name, default the scene's
      normal [x, y, z]     also the irradiance on a surface facing this way
      resolution (int)     an HDRI wider than this is integrated on a copy scaled to this width, default 256 (32 to
                           2048)
      sun (bool)           also separate the world's sun from its sky: its direction, irradiance, colour, angular size
                           and share of the world's light, and sunLight - a SUN light's energy, color, angle (radians)
                           and rotation (Euler XYZ, its -Z along the light) for create_light to match it
    E(n) = the sum over directions of L x max(0, d . n) x solid angle, in W/m2 (a white diffuse card facing n renders
    E / pi); checked against Cycles to 1-2%. No occlusion: light_exposure_meter does that for a uniform world. A Sky
    Texture or another node is reported as not measured. Read-only.
    """
    reject_unknown(params, WORLD_AMBIENT_PROBE_PARAMS, "world_ambient_probe")
    tail = "NOTHING was measured."
    name = take(params, "world", kind=str)
    if name is not None:
        world = bpy.data.worlds.get(name)
        if world is None:
            raise MifOpError("no world named '%s'. Present: %s. %s"
                             % (name, ", ".join(sorted(w.name for w in bpy.data.worlds)) or "<none>", tail))
    else:
        world = bpy.context.scene.world
    want_sun = take_bool(params, "sun", default=False)
    nrm = _vec(params, "normal", tail)
    if nrm is not None and Vector(nrm).length < 1e-9:
        raise MifOpError("normal [0, 0, 0] has no direction. %s" % tail)
    res = take_int(params, "resolution", default=256)
    if not 32 <= res <= 2048:
        raise MifOpError("resolution is 32 to 2048, not %r. %s" % (res, tail))
    field = _world_field(world, res, tail)
    if field.get("noPixels"):
        raise MifOpError("%s. %s" % (field["why"], tail))
    out = {"world": world.name if world is not None else None}
    if not field.get("measured"):
        out.update({"measured": False, "why": field["why"]})
        return out
    axes = {}
    for key, n in (("+X", (1, 0, 0)), ("-X", (-1, 0, 0)), ("+Y", (0, 1, 0)), ("-Y", (0, -1, 0)), ("+Z", (0, 0, 1)),
                   ("-Z", (0, 0, -1))):
        e = _irradiance(field, n)
        axes[key] = {"irradiance": round(_lum(e), 6), "irradianceRgb": _r(e)}
    out.update({"measured": True, "how": field["how"], "irradianceByFacing": axes,
                "rule": "E(n) = sum of L x max(0, d . n) x solid angle; a white diffuse card facing n renders E / pi"})
    out.update(_field_summary(field))
    if nrm is not None:
        n = Vector(nrm).normalized()
        e = _irradiance(field, n)
        out["atNormal"] = {"normal": _r(n), "irradiance": round(_lum(e), 6), "irradianceRgb": _r(e)}
    if want_sun:
        out["sun"] = _sun_disc(field)
    vis = getattr(world, "cycles_visibility", None) if world is not None else None
    if vis is not None and not (vis.diffuse and vis.glossy):
        out["visibilityNote"] = ("the world's Cycles ray visibility has diffuse %s, glossy %s - Cycles lights %s from it"
                                 % (vis.diffuse, vis.glossy, "nothing diffuse" if not vis.diffuse else
                                    "no reflection"))
    return out


# ================================================================================================ world_gradient

WORLD_GRADIENT_PARAMS = ("world", "zenith", "horizon", "ground", "horizonBlend", "strength")


def op_world_gradient(params):
    """A gradient sky: the zenith colour overhead blending down to the horizon colour, the ground colour below, as a
    colour ramp on the view direction's height driving the Background.

    params:
      world (str)            a world by name, default the scene's (one is made when the scene has none)
      zenith [r, g, b]       overhead, default [0.05, 0.15, 0.5] (a design choice)
      horizon [r, g, b]      at the horizon, default [0.6, 0.7, 0.8]
      ground [r, g, b]       below the horizon, default [0.1, 0.09, 0.08]
      horizonBlend (float)   how far below the horizon ground blends into horizon, as a share of the height range,
                             default 0.02, 0.001 to 0.5
      strength (float)       the Background's strength, default kept
    The ramp is linear in the direction's height (sin of the elevation) from horizon to zenith. A rerun replaces this
    op's nodes; set_world color or hdri replaces the gradient. world_ambient_probe integrates it.
    """
    reject_unknown(params, WORLD_GRADIENT_PARAMS, "world_gradient")
    tail = "NOTHING was changed."
    world, made = _scene_world(take(params, "world", kind=str), tail, create=True)
    zen = _rgb(params, "zenith", tail, [0.05, 0.15, 0.5])
    hor = _rgb(params, "horizon", tail, [0.6, 0.7, 0.8])
    gnd = _rgb(params, "ground", tail, [0.1, 0.09, 0.08])
    blend = take_float(params, "horizonBlend", default=0.02)
    if not (math.isfinite(blend) and 0.001 <= blend <= 0.5):
        raise MifOpError("horizonBlend is 0.001 to 0.5, not %r. %s" % (blend, tail))
    strength = take_float(params, "strength", default=None)
    if strength is not None and not (math.isfinite(strength) and strength >= 0.0):
        raise MifOpError("strength is 0 or more, not %r. %s" % (strength, tail))
    if world is not None and world.use_nodes and world.node_tree is not None:
        from .ops_world import _surface_source                           # noqa: PLC0415
        src = _surface_source(world)
        if src is not None and src.type != "BACKGROUND":
            raise MifOpError("the world's Surface is driven by '%s' (%s), not a Background node. %s"
                             % (src.name, src.type, tail))
    world = _make_world_if(world, made)
    bg = _background_for_write(world, tail)
    tree = world.node_tree
    removed = _remove_labelled(tree, _GRAD)
    prev = _linked_from(tree, bg.inputs["Color"])
    replaced = ("%s (%s)" % (prev.from_node.name, prev.from_node.type)) if prev is not None else None
    x, y = bg.location[0], bg.location[1]
    tc = _node(tree, "ShaderNodeTexCoord", _GRAD, (x - 900, y))
    sep = _node(tree, "ShaderNodeSeparateXYZ", _GRAD, (x - 700, y))
    ma = _node(tree, "ShaderNodeMath", _GRAD, (x - 520, y))
    ramp = _node(tree, "ShaderNodeValToRGB", _GRAD, (x - 330, y))
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = 0.5
    ma.inputs[2].default_value = 0.5
    # the world's Generated coordinate is the view direction - z +1 straight up (measured)
    tree.links.new(tc.outputs["Generated"], sep.inputs[0])
    tree.links.new(sep.outputs[2], ma.inputs[0])
    tree.links.new(ma.outputs[0], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    cr = ramp.color_ramp
    cr.interpolation = "LINEAR"
    els = cr.elements
    while len(els) > 2:
        els.remove(els[-1])
    els[0].position, els[0].color = 0.0, tuple(gnd) + (1.0,)
    els[1].position, els[1].color = 1.0, tuple(zen) + (1.0,)
    e = els.new(0.5 - blend / 2.0)
    e.color = tuple(gnd) + (1.0,)
    e = els.new(0.5)
    e.color = tuple(hor) + (1.0,)
    if strength is not None:
        bg.inputs["Strength"].default_value = strength

    def at(elev):
        return _r(list(cr.evaluate(float((math.sin(math.radians(elev)) + 1.0) / 2.0)))[:3], 6)

    return {"world": world.name, "madeWorld": made, "replacedColorSource": replaced, "nodesReplaced": removed,
            "stops": [{"position": round(el.position, 6), "color": _r(list(el.color)[:3], 6)} for el in cr.elements],
            "colorAt": {"zenith": at(90.0), "elevation30": at(30.0), "horizon": at(0.0), "below": at(-30.0),
                        "nadir": at(-90.0)},
            "strength": round(float(bg.inputs["Strength"].default_value), 6),
            "linkedToBackground": any(l.from_node == ramp and l.to_node == bg for l in tree.links)}


# ================================================================================================ world_hdri_adjust

WORLD_HDRI_ADJUST_PARAMS = ("world", "exposure", "saturation", "hue", "gamma", "tint", "clear")


def _hdri_chain_state(tree):
    nodes = [n for n in tree.nodes if n.label == _HDRI]
    g = next((n for n in nodes if n.type == "GAMMA"), None)
    h = next((n for n in nodes if n.type == "HUE_SAT"), None)
    m = next((n for n in nodes if n.type == "MIX"), None)
    if not nodes:
        return None
    out = {"nodes": len(nodes)}
    if g is not None:
        out["gamma"] = round(float(g.inputs["Gamma"].default_value), 6)
    if h is not None:
        v = float(h.inputs["Value"].default_value)
        out["exposure"] = round(math.log2(v), 6) if v > 0 else None
        out["saturation"] = round(float(h.inputs["Saturation"].default_value), 6)
        out["hueDeg"] = round((float(h.inputs["Hue"].default_value) - 0.5) * 360.0, 4)
    if m is not None:
        out["tint"] = _r(list(next(s for s in m.inputs if s.identifier == "B_Color").default_value)[:3])
    return out


def _avg_lum(world, tail):
    f = _world_field(world, 128, tail)
    return _field_summary(f)["averageLuminance"] if f.get("measured") else None


def op_world_hdri_adjust(params):
    """Grade the HDRI that lights the world - exposure in stops, saturation, hue, gamma and a tint - as nodes between
    the environment texture and the Background, re-measuring its average light; or remove the grade.

    params:
      world (str)          a world by name, default the scene's
      exposure (float)     stops, -10 to 10, default 0 (2^exposure multiplies the light)
      saturation (float)   0 to 2, default 1
      hue (float)          degrees the hue turns, -180 to 180, default 0
      gamma (float)        0.01 to 10, default 1 (pow per channel, before the rest)
      tint [r, g, b]       multiplies the result, default white
      clear (bool)         remove this op's grade and wire the texture back where it went
    An environment texture must drive the Background's colour (set_world hdri). The grade is one chain - Gamma, Hue
    Saturation Value, a multiply - replaced on each call. averageLuminanceBefore / After come from world_ambient_probe's
    integral.
    """
    reject_unknown(params, WORLD_HDRI_ADJUST_PARAMS, "world_hdri_adjust")
    tail = "NOTHING was changed."
    world, _made = _scene_world(take(params, "world", kind=str), tail)
    if not world.use_nodes or world.node_tree is None:
        raise MifOpError("the world '%s' does not use nodes - it has no HDRI to grade (set_world hdri). %s"
                         % (world.name, tail))
    from .ops_world import _find_background, _trace_to_texture          # noqa: PLC0415
    tree = world.node_tree
    bg, connected = _find_background(world)
    tex = _trace_to_texture(tree, bg.inputs["Color"]) if bg is not None else None
    if tex is None or not connected:
        raise MifOpError("no environment texture drives the world's Background%s - load an HDRI with set_world hdri "
                         "first. %s" % ("" if connected or bg is None else " (the Background is not wired to the "
                                        "output)", tail))
    # NO PIXELS IS REFUSED HERE, above the first write. The measurement after the grade used to be where it refused, so
    # an old chain was already removed and the new one built when "NOTHING was changed" came back
    if tex.image is not None and (tex.image.size[0] <= 0 or tex.image.size[1] <= 0):
        raise MifOpError("%s - there is nothing to grade. %s" % (_no_pixels(tex.image), tail))
    clear = take_bool(params, "clear", default=False)
    keys = [k for k in ("exposure", "saturation", "hue", "gamma", "tint") if params.get(k) is not None]
    if clear and keys:
        raise MifOpError("clear removes the grade, and %s would set one - send one or the other. %s"
                         % (", ".join(keys), tail))
    exposure = take_float(params, "exposure", default=0.0)
    sat = take_float(params, "saturation", default=1.0)
    hue = take_float(params, "hue", default=0.0)
    gamma = take_float(params, "gamma", default=1.0)
    tint = _rgb(params, "tint", tail, [1.0, 1.0, 1.0])
    for k, v, lo, hi in (("exposure", exposure, -10.0, 10.0), ("saturation", sat, 0.0, 2.0),
                         ("hue", hue, -180.0, 180.0), ("gamma", gamma, 0.01, 10.0)):
        if not (math.isfinite(v) and lo <= v <= hi):
            raise MifOpError("%s is %g to %g, not %r. %s" % (k, lo, hi, v, tail))
    before_state = _hdri_chain_state(tree)
    before_lum = _avg_lum(world, tail)
    # unwire an existing chain: whatever its last node fed, the texture feeds again
    chain = [n for n in tree.nodes if n.label == _HDRI]
    consumers = []
    if chain:
        last = next((n for n in chain if not any(l.from_node == n and l.to_node.label == _HDRI for l in tree.links)),
                    None)
        if last is not None:
            consumers = [l.to_socket for l in tree.links if l.from_node == last and l.to_node.label != _HDRI]
        for n in chain:
            tree.nodes.remove(n)
        for s in consumers:
            tree.links.new(tex.outputs["Color"], s)
    if not consumers:
        consumers = [l.to_socket for l in tree.links if l.from_node == tex and l.from_socket.name == "Color"]
    removed = len(chain)
    if clear:
        out = {"world": world.name, "cleared": True, "nodesRemoved": removed, "environment": tex.name,
               "gradeBefore": before_state, "grade": _hdri_chain_state(tree),
               "averageLuminanceBefore": before_lum, "averageLuminanceAfter": _avg_lum(world, tail)}
        return out
    x, y = tex.location[0], tex.location[1]
    g = _node(tree, "ShaderNodeGamma", _HDRI, (x + 300, y))
    h = _node(tree, "ShaderNodeHueSaturation", _HDRI, (x + 480, y))
    m, ma, mb, mres, mfac = _mix_rgba(tree, _HDRI, (x + 680, y))
    g.inputs["Gamma"].default_value = gamma
    h.inputs["Hue"].default_value = (0.5 + hue / 360.0) % 1.0
    h.inputs["Saturation"].default_value = sat
    h.inputs["Value"].default_value = 2.0 ** exposure
    mfac.default_value = 1.0
    mb.default_value = tuple(tint) + (1.0,)
    for l in [l for l in tree.links if l.from_node == tex and l.from_socket.name == "Color"]:
        tree.links.remove(l)
    tree.links.new(tex.outputs["Color"], g.inputs["Color"])
    tree.links.new(g.outputs[0], h.inputs["Color"])
    tree.links.new(h.outputs[0], ma)
    for s in consumers:
        tree.links.new(mres, s)
    return {"world": world.name, "environment": tex.name,
            "image": tex.image.name if tex.image else None, "grade": _hdri_chain_state(tree), "gradeBefore": before_state,
            "nodesReplaced": removed, "feeds": ["%s.%s" % (s.node.name, s.name) for s in consumers],
            "averageLuminanceBefore": before_lum, "averageLuminanceAfter": _avg_lum(world, tail),
            "order": "gamma, then hue / saturation / value (value = 2^exposure), then x tint"}


# ================================================================================================ world_fog_volume

WORLD_FOG_VOLUME_PARAMS = ("world", "density", "color", "anisotropy", "absorptionColor", "clear")


def _fog_state(world):
    tree = world.node_tree
    out_node = _world_output(tree)
    lk = _linked_from(tree, out_node.inputs["Volume"]) if out_node is not None else None
    sc = bpy.context.scene
    st = {"volumeLinked": lk is not None, "volumeNode": lk.from_node.name if lk is not None else None,
          "eeveeVolumeStart": round(float(sc.eevee.volumetric_start), 6),
          "eeveeVolumeEnd": round(float(sc.eevee.volumetric_end), 6)}
    if hasattr(world, "use_eevee_finite_volume"):
        st["eeveeFiniteVolume"] = bool(world.use_eevee_finite_volume)
    if lk is not None and lk.from_node.type == "PRINCIPLED_VOLUME":
        n = lk.from_node
        st.update({"density": round(float(n.inputs["Density"].default_value), 6),
                   "color": _r(list(n.inputs["Color"].default_value)[:3]),
                   "anisotropy": round(float(n.inputs["Anisotropy"].default_value), 6),
                   "absorptionColor": _r(list(n.inputs["Absorption Color"].default_value)[:3])})
    return st


def op_world_fog_volume(params):
    """Fill the scene with fog: a Principled Volume on the world output's Volume socket, its density, colour,
    anisotropy and absorption read back with EEVEE's volume range; or remove it.

    params:
      world (str)               a world by name, default the scene's
      density (float)           per Blender unit, default 0.02 (a design choice), 0 to 100
      color [r, g, b]           the scattering colour, default white
      anisotropy (float)        -1 (back) to 1 (forward scattering), default 0
      absorptionColor [r, g, b] default black
      clear (bool)              remove this op's fog
    A world volume has no edge: Cycles marches it along every ray (slow), EEVEE renders it between its volumetric
    start and end. Refused when another node already drives the Volume socket.
    """
    reject_unknown(params, WORLD_FOG_VOLUME_PARAMS, "world_fog_volume")
    tail = "NOTHING was changed."
    world, _made = _scene_world(take(params, "world", kind=str), tail)
    clear = take_bool(params, "clear", default=False)
    keys = [k for k in ("density", "color", "anisotropy", "absorptionColor") if params.get(k) is not None]
    if clear and keys:
        raise MifOpError("clear removes the fog, and %s would set it - send one or the other. %s"
                         % (", ".join(keys), tail))
    density = take_float(params, "density", default=0.02)
    if not (math.isfinite(density) and 0.0 <= density <= 100.0):
        raise MifOpError("density is 0 to 100 per unit, not %r. %s" % (density, tail))
    color = _rgb(params, "color", tail, [1.0, 1.0, 1.0])
    aniso = take_float(params, "anisotropy", default=0.0)
    if not (math.isfinite(aniso) and -1.0 <= aniso <= 1.0):
        raise MifOpError("anisotropy is -1 to 1, not %r. %s" % (aniso, tail))
    absorb = _rgb(params, "absorptionColor", tail, [0.0, 0.0, 0.0])
    if world.use_nodes and world.node_tree is not None:
        out0 = _world_output(world.node_tree)
        lk = _linked_from(world.node_tree, out0.inputs["Volume"]) if out0 is not None else None
        if lk is not None and lk.from_node.label != _FOG:
            raise MifOpError("the world's Volume is already driven by '%s' (%s) - this would replace it. %s"
                             % (lk.from_node.name, lk.from_node.type, tail))
    elif clear:
        return {"world": world.name, "cleared": True, "nodesRemoved": 0, "fog": None}
    if clear:
        removed = _remove_labelled(world.node_tree, _FOG)
        return {"world": world.name, "cleared": True, "nodesRemoved": removed, "fog": _fog_state(world)}
    if not world.use_nodes:
        world.use_nodes = True
    tree = world.node_tree
    _remove_labelled(tree, _FOG)
    out_node = _world_output(tree) or tree.nodes.new("ShaderNodeOutputWorld")
    pv = _node(tree, "ShaderNodeVolumePrincipled", _FOG, (out_node.location[0] - 300, out_node.location[1] - 250))
    pv.inputs["Density"].default_value = density
    pv.inputs["Color"].default_value = tuple(color) + (1.0,)
    pv.inputs["Anisotropy"].default_value = aniso
    pv.inputs["Absorption Color"].default_value = tuple(absorb) + (1.0,)
    tree.links.new(pv.outputs["Volume"], out_node.inputs["Volume"])
    return {"world": world.name, "fog": _fog_state(world),
            "note": "a world volume fills every ray: EEVEE draws it between eeveeVolumeStart and eeveeVolumeEnd, "
                    "Cycles everywhere"}


# ================================================================================================ camera rigs

def _cam(name, tail):
    return CL._camera(name, tail, default_scene=False)


def _aim_error_deg(cam_obj, point):
    fwd = (cam_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    to = Vector(point) - cam_obj.matrix_world.to_translation()
    if to.length < 1e-12:
        return None
    return round(math.degrees(fwd.angle(to.normalized(), 0.0)), 6)


CAMERA_RIG_ORBIT_PARAMS = ("camera", "target", "radius", "height", "turns", "clockwise", "frameStart", "frameEnd",
                           "seamless", "pivotName")


def op_camera_rig_orbit(params):
    """An orbit rig: the camera parented to a pivot Empty at the target, the pivot keyed through whole turns (linear,
    looping) over a frame range, the camera aimed at the target; the orbit measured at sampled frames.

    params:
      camera (str)          required
      target (str | [x, y, z])  an object (its origin) or a point, required
      radius (float)        horizontal distance, default the camera's own
      height (float)        height above the target, default the camera's own
      turns (float)         whole or part turns, default 1
      clockwise (bool)      seen from above, default false (counter-clockwise)
      frameStart / frameEnd (int)  default the scene's range
      seamless (bool)       key the end turn one frame past frameEnd so the last frame does not repeat the first,
                            default true
      pivotName (str)       default '<camera>_Orbit'
    Refused: a camera already parented, constrained or animated.
    """
    reject_unknown(params, CAMERA_RIG_ORBIT_PARAMS, "camera_rig_orbit")
    tail = "NOTHING was changed."
    cam = _cam(take(params, "camera", kind=str), tail)
    if cam.parent is not None:
        raise MifOpError("'%s' is parented to '%s' - an orbit parents it to its pivot. Clear the parent first "
                         "(set_parent clear). %s" % (cam.name, cam.parent.name, tail))
    live = [c.name for c in cam.constraints if getattr(c, "enabled", not getattr(c, "mute", False))]
    if live:
        raise MifOpError("'%s' has enabled constraints (%s) that would fight the rig. %s"
                         % (cam.name, ", ".join(live), tail))
    if cam.animation_data is not None and cam.animation_data.action is not None:
        raise MifOpError("'%s' is animated (action '%s') - its keys would fight the rig. %s"
                         % (cam.name, cam.animation_data.action.name, tail))
    raw = params.get("target")
    if isinstance(raw, str):
        tgt_obj = get_object(raw)
        target = tgt_obj.matrix_world.to_translation()
        tname = tgt_obj.name
    elif isinstance(raw, (list, tuple)) and len(raw) == 3:
        target = Vector(finite_floats(list(raw), "target"))
        tname = None
    else:
        raise MifOpError("target is required: an object name or [x, y, z]. %s" % tail)
    c0 = cam.matrix_world.to_translation()
    rel = c0 - target
    radius = take_float(params, "radius", default=math.hypot(rel.x, rel.y))
    height = take_float(params, "height", default=rel.z)
    if not (math.isfinite(radius) and radius > 1e-6):
        raise MifOpError("radius %r: the orbit needs a horizontal distance above 0 (the camera is over the target - "
                         "pass radius). %s" % (radius, tail))
    if not math.isfinite(height):
        raise MifOpError("height must be finite. %s" % tail)
    turns = take_float(params, "turns", default=1.0)
    if not (math.isfinite(turns) and 0.0 < abs(turns) <= 100.0):
        raise MifOpError("turns is above 0 and at most 100, not %r. %s" % (turns, tail))
    sc = bpy.context.scene
    f0 = take_int(params, "frameStart", default=sc.frame_start)
    f1 = take_int(params, "frameEnd", default=sc.frame_end)
    if f1 <= f0:
        raise MifOpError("frameEnd %d must come after frameStart %d. %s" % (f1, f0, tail))
    cw = take_bool(params, "clockwise", default=False)
    seamless = take_bool(params, "seamless", default=True)
    pname = take(params, "pivotName", kind=str) or "%s_Orbit" % cam.name
    if bpy.data.objects.get(pname) is not None:
        raise MifOpError("an object named '%s' already exists - pass pivotName. %s" % (pname, tail))
    a0 = math.atan2(rel.y, rel.x) if math.hypot(rel.x, rel.y) > 1e-9 else 0.0
    # ---- writes
    pivot = bpy.data.objects.new(pname, None)
    pivot.empty_display_type = "SPHERE"
    pivot.empty_display_size = max(0.1, radius * 0.1)
    coll = cam.users_collection[0] if cam.users_collection else sc.collection
    coll.objects.link(pivot)
    pivot.location = target
    pivot.rotation_mode = "XYZ"
    pivot.rotation_euler = (0.0, 0.0, a0)
    local = Vector((radius, 0.0, height))
    cam.parent = pivot
    cam.matrix_parent_inverse = Matrix.Identity(4)
    cam.rotation_mode = "XYZ"
    cam.location = local
    cam.rotation_euler = (-local).to_track_quat("-Z", "Y").to_euler()
    cam.scale = cam.scale
    sign = -1.0 if cw else 1.0
    end_frame = f1 + 1 if seamless else f1
    pivot.keyframe_insert("rotation_euler", index=2, frame=f0)
    pivot.rotation_euler[2] = a0 + sign * 2.0 * math.pi * turns
    pivot.keyframe_insert("rotation_euler", index=2, frame=end_frame)
    from .ops_anim import _fcurves                              # noqa: PLC0415
    curves = [fc for fc in _fcurves(pivot) if fc.data_path == "rotation_euler" and fc.array_index == 2]
    for fc in curves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.update()
    # ---- measured at sampled frames, the scene's frame put back
    cur = sc.frame_current
    samples = []
    try:
        for f in sorted({f0, f0 + (f1 - f0) // 4, f0 + (f1 - f0) // 2, f1}):
            sc.frame_set(f)
            p = cam.matrix_world.to_translation()
            d = p - target
            samples.append({"frame": f, "location": _r(p), "distance": round(d.length, 6),
                            "angleDeg": round(math.degrees(math.atan2(d.y, d.x)) % 360.0, 4),
                            "heightAboveTarget": round(d.z, 6), "aimErrorDeg": _aim_error_deg(cam, target)})
    finally:
        sc.frame_set(cur)
    per_frame = 360.0 * turns / (end_frame - f0)
    return {"camera": cam.name, "pivot": pivot.name, "target": tname, "targetPoint": _r(target),
            "radius": round(radius, 6), "height": round(height, 6), "turns": turns, "clockwise": cw,
            "frameStart": f0, "frameEnd": f1, "endKeyFrame": end_frame, "degreesPerFrame": round(sign * per_frame, 6),
            "interpolation": sorted({kp.interpolation for fc in curves for kp in fc.keyframe_points}),
            "keys": sum(len(fc.keyframe_points) for fc in curves), "samples": samples,
            "expectedDistance": round(math.hypot(radius, height), 6)}


CAMERA_SHAKE_PARAMS = ("camera", "rotationDeg", "location", "scale", "seed", "clear")
_ROLL_SHARE = 0.5               # design choice: roll (Y) shakes at half the tilt and pan amplitude


def _deviation(fc, mod, frames):
    """(peak |deviation|, rms, sign changes) of an F-curve from itself with the modifier muted, over frames."""
    mod.mute = True
    base = [fc.evaluate(f) for f in frames]
    mod.mute = False
    dev = [fc.evaluate(f) - b for f, b in zip(frames, base)]
    peak = max(abs(d) for d in dev)
    rms = math.sqrt(sum(d * d for d in dev) / len(dev))
    flips = sum(1 for a, b in zip(dev, dev[1:]) if (a > 0) != (b > 0))
    return peak, rms, flips


def op_camera_shake(params):
    """Shake a camera: noise on its rotation (and location), each channel's strength set so the MEASURED peak over the
    scene's frame range is the amplitude asked for; or remove it.

    params:
      camera (str)           required, rotating by Euler angles
      rotationDeg (float)    the peak tilt and pan in degrees, default 1; roll shakes at half (a design choice); 0 to 45
      location (float)       the peak drift on each axis in units, default 0 (none), 0 to 10
      scale (float)          Blender's noise scale in frames - larger is slower - default 10, 1 to 1000
      seed (int)             phase offset, default 0
      clear (bool)           remove this op's noise modifiers (keys it inserted stay)
    A channel with no F-curve is keyed once at the current frame first. The noise is Blender's NOISE F-curve modifier,
    named MifShake; the reply gives each channel's measured peak, RMS and wiggles per second.
    """
    reject_unknown(params, CAMERA_SHAKE_PARAMS, "camera_shake")
    tail = "NOTHING was changed."
    cam = _cam(take(params, "camera", kind=str), tail)
    from .ops_anim import _fcurves                              # noqa: PLC0415
    clear = take_bool(params, "clear", default=False)
    if clear:
        given = [k for k in ("rotationDeg", "location", "scale", "seed") if params.get(k) is not None]
        if given:
            raise MifOpError("clear removes the shake, and %s would set it - send one or the other. %s"
                             % (", ".join(given), tail))
        removed = 0
        for fc in _fcurves(cam):
            for m in [m for m in fc.modifiers if m.name == _SHAKE]:
                fc.modifiers.remove(m)
                removed += 1
        return {"camera": cam.name, "cleared": True, "modifiersRemoved": removed}
    if cam.rotation_mode not in ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"):
        raise MifOpError("'%s' rotates by %s - the shake writes Euler rotation. set_object_properties settings {rotation_mode: XYZ} "
                         "first. %s" % (cam.name, cam.rotation_mode, tail))
    rot = take_float(params, "rotationDeg", default=1.0)
    loc = take_float(params, "location", default=0.0)
    scale = take_float(params, "scale", default=10.0)
    seed = take_int(params, "seed", default=0)
    for k, v, lo, hi in (("rotationDeg", rot, 0.0, 45.0), ("location", loc, 0.0, 10.0), ("scale", scale, 1.0, 1000.0)):
        if not (math.isfinite(v) and lo <= v <= hi):
            raise MifOpError("%s is %g to %g, not %r. %s" % (k, lo, hi, v, tail))
    if rot == 0.0 and loc == 0.0:
        raise MifOpError("rotationDeg and location are both 0 - there is no shake to add. %s" % tail)
    sc = bpy.context.scene
    f0, f1 = sc.frame_start, sc.frame_end
    if f1 - f0 < 2:
        raise MifOpError("the scene's frame range %d-%d is under 3 frames - there is no motion to measure. %s"
                         % (f0, f1, tail))
    channels = []
    if rot > 0.0:
        channels += [("rotation_euler", 0, math.radians(rot)), ("rotation_euler", 1, math.radians(rot) * _ROLL_SHARE),
                     ("rotation_euler", 2, math.radians(rot))]
    if loc > 0.0:
        channels += [("location", i, loc) for i in range(3)]
    keyed = []
    for path, idx, _a in channels:
        if not any(fc.data_path == path and fc.array_index == idx for fc in _fcurves(cam)):
            cam.keyframe_insert(path, index=idx, frame=sc.frame_current)
            keyed.append("%s[%d]" % (path, idx))
    frames = [f0 + i * 0.5 for i in range(int((f1 - f0) * 2) + 1)]
    fps = sc.render.fps / sc.render.fps_base
    rows = []
    for n, (path, idx, amp) in enumerate(channels):
        fc = next(fc for fc in _fcurves(cam) if fc.data_path == path and fc.array_index == idx)
        for m in [m for m in fc.modifiers if m.name == _SHAKE]:
            fc.modifiers.remove(m)
        mod = fc.modifiers.new("NOISE")
        mod.name = _SHAKE
        mod.blend_type = "REPLACE"
        mod.scale = scale
        mod.phase = 1.0 + seed * 13.0 + n * 7.31
        mod.strength = 2.0 * amp
        peak, _rms, _fl = _deviation(fc, mod, frames)
        if peak > 1e-12:
            mod.strength = 2.0 * amp * amp / peak
        peak, rms, flips = _deviation(fc, mod, frames)
        deg = path == "rotation_euler"
        conv = math.degrees if deg else (lambda v: v)
        rows.append({"channel": "%s[%d]" % (path, idx), "unit": "deg" if deg else "units",
                     "amplitude": round(conv(amp), 6), "measuredPeak": round(conv(peak), 6),
                     "measuredRms": round(conv(rms), 6), "strength": round(mod.strength, 9),
                     "phase": round(mod.phase, 4), "scale": mod.scale,
                     "wigglesPerSecond": round(flips / 2.0 / ((f1 - f0) / fps), 4)})
    live = [c.name for c in cam.constraints if getattr(c, "enabled", not getattr(c, "mute", False))]
    out = {"camera": cam.name, "channels": rows, "keyedFirst": keyed, "frameRange": [f0, f1],
           "measuredOver": "every half frame of the scene's range, against the same curve with the noise muted"}
    if live:
        out["constraintNote"] = ("enabled constraints (%s) act after the F-curves - a Track To or Damped Track replaces "
                                 "the rotation shake" % ", ".join(live))
    return out


# ================================================================================================ subject framing

CAMERA_SUBJECT_FRAMING_PARAMS = ("camera", "subject", "at", "rule", "anchor", "dryRun")
_THIRDS = ((1.0 / 3, 1.0 / 3), (2.0 / 3, 1.0 / 3), (1.0 / 3, 2.0 / 3), (2.0 / 3, 2.0 / 3))


def _subject_points(objs):
    import numpy as np                                          # noqa: PLC0415
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    return np.vstack([CL.object_points(o, dg)[0] for o in objs])


def _uv(cam_obj, point, m):
    import numpy as np                                          # noqa: PLC0415
    u, v, d = CL.project(cam_obj, np.array([list(point)]), cam_matrix=m)
    return float(u[0]), float(v[0]), float(d[0])


def op_camera_subject_framing(params):
    """Turn a camera (or slide an orthographic one) so a subject's anchor lands on a third or a given frame point,
    keeping it level, and measure where it lands; dryRun reports without writing.

    params:
      camera (str)             required
      subject (list[str])      required, the objects framed (their evaluated vertices)
      at [u, v]                the frame point, 0..1 from the bottom-left; or
      rule (str)               thirds (the third crossing nearest the subject now, default) | center
      anchor [x, y, z]         the point on the subject's world bounding box, 0..1 per axis, default its centre
                               ([0.5, 0.5, 0.9] for a person's eyes)
      dryRun (bool)            say where the subject is and where it would go; nothing is written
    A perspective camera pans and tilts about its own position (no roll), solved by Newton steps on Blender's own frame
    (Camera.view_frame); an orthographic one moves in its image plane. Refused: a camera with enabled constraints.
    """
    reject_unknown(params, CAMERA_SUBJECT_FRAMING_PARAMS, "camera_subject_framing")
    tail = "NOTHING was changed."
    import numpy as np                                          # noqa: PLC0415
    cam = _cam(take(params, "camera", kind=str), tail)
    objs = _names(params, "subject", tail)
    if not objs:
        raise MifOpError("subject is required: the objects to frame. %s" % tail)
    if cam in objs:
        raise MifOpError("the camera is in subject. %s" % tail)
    at = _vec(params, "at", tail, n=2)
    rule = take(params, "rule", kind=str)
    if at is not None and rule is not None:
        raise MifOpError("at and rule both choose the frame point - send one. %s" % tail)
    if rule is not None and rule.lower() not in ("thirds", "center"):
        raise MifOpError("rule is thirds or center, not %r. %s" % (rule, tail))
    if at is not None and not all(0.0 <= c <= 1.0 for c in at):
        raise MifOpError("at is [u, v] inside the frame, each 0 to 1, not %r. %s" % (at, tail))
    anchor = _vec(params, "anchor", tail, default=[0.5, 0.5, 0.5])
    if not all(0.0 <= c <= 1.0 for c in anchor):
        raise MifOpError("anchor is [x, y, z] on the subject's bounding box, each 0 to 1, not %r. %s" % (anchor, tail))
    dry = take_bool(params, "dryRun", default=False)
    live = [c.name for c in cam.constraints if getattr(c, "enabled", not getattr(c, "mute", False))]
    if live and not dry:
        raise MifOpError("'%s' has enabled constraints (%s) that set its rotation each update - a framing would be "
                         "undone. %s" % (cam.name, ", ".join(live), tail))
    pts = _subject_points(objs)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    A = Vector((lo + (hi - lo) * np.array(anchor)).tolist())
    m0 = CL._cam_matrix(cam)
    u0, v0, d0 = _uv(cam, A, m0)
    if at is not None:
        target, how = (at[0], at[1]), "at"
    elif (rule or "thirds").lower() == "center":
        target, how = (0.5, 0.5), "center"
    else:
        ref = (u0, v0) if d0 > 0 else (0.5, 0.5)
        target = min(_THIRDS, key=lambda t: (t[0] - ref[0]) ** 2 + (t[1] - ref[1]) ** 2)
        how = "thirds"
    loc0 = cam.matrix_world.to_translation()
    ortho = cam.data.type == "ORTHO"
    iterations = 0
    if ortho:
        x0, x1, y0, y1, _o = CL.frame_bounds(cam)
        r3 = m0.to_3x3()
        right, up = r3.col[0].normalized(), r3.col[1].normalized()
        loc = loc0 + right * ((u0 - target[0]) * (x1 - x0)) + up * ((v0 - target[1]) * (y1 - y0))
        rot3 = r3
    else:
        e = (A - loc0).to_track_quat("-Z", "Y").to_euler("XYZ")
        th, ps = e.x, e.z

        def f(t, p):
            mm = Matrix.Translation(loc0) @ _euler((t, 0.0, p), "XYZ").to_matrix().to_4x4()
            return _uv(cam, A, mm)

        for iterations in range(1, 31):
            u, v, d = f(th, ps)
            ru, rv = u - target[0], v - target[1]
            if abs(ru) < 1e-9 and abs(rv) < 1e-9 and d > 0:
                break
            h = 1e-5
            ut, vt, _ = f(th + h, ps)
            up_, vp, _ = f(th, ps + h)
            j = ((ut - u) / h, (up_ - u) / h, (vt - v) / h, (vp - v) / h)
            det = j[0] * j[3] - j[1] * j[2]
            if abs(det) < 1e-12:
                break
            dth = (j[3] * ru - j[1] * rv) / det
            dps = (-j[2] * ru + j[0] * rv) / det
            step = max(abs(dth), abs(dps))
            if step > 0.5:
                dth, dps = dth * 0.5 / step, dps * 0.5 / step
            th, ps = th - dth, ps - dps
        rot3 = _euler((th, 0.0, ps), "XYZ").to_matrix()
        loc = loc0
    new_m = Matrix.Translation(loc) @ rot3.to_4x4()
    up_, vp_, dp_ = _uv(cam, A, new_m)
    if dp_ <= 0:
        raise MifOpError("no level pan and tilt puts the anchor at %r in front of this camera. %s" % (target, tail))
    out = {"camera": cam.name, "type": cam.data.type, "subject": [o.name for o in objs], "anchor": anchor,
           "anchorWorld": _r(A), "target": {"u": round(target[0], 6), "v": round(target[1], 6), "rule": how},
           "before": {"u": round(u0, 6), "v": round(v0, 6), "depth": round(d0, 6), "inFront": d0 > 0},
           "plan": {"location": _r(loc), "rotationEuler": _r(new_m.to_euler()), "iterations": iterations,
                    "u": round(up_, 6), "v": round(vp_, 6)}}
    if dry:
        out.update({"dryRun": True, "changed": False, "note": "DRY RUN - nothing was written."})
        return out
    _l, _q, scale = cam.matrix_world.decompose()
    cam.matrix_world = new_m @ Matrix.Diagonal(scale.to_4d())
    bpy.context.view_layer.update()
    u1, v1, _d1 = _uv(cam, A, CL._cam_matrix(cam))
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    rows = [CL.frustum_row(cam, o, *CL.object_points(o, dg)) for o in objs]
    rects = [r["frameRect"] for r in rows if r.get("frameRect")]
    rect = [min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects),
            max(r[3] for r in rects)] if len(rects) == len(rows) and rects else None
    res_x = sc.render.resolution_x * sc.render.resolution_percentage / 100.0
    res_y = sc.render.resolution_y * sc.render.resolution_percentage / 100.0
    out.update({"changed": True, "after": {"u": round(u1, 6), "v": round(v1, 6),
                                           "location": _r(cam.matrix_world.to_translation()),
                                           "rotationEuler": _r(cam.matrix_world.to_euler())},
                "errorPixels": round(math.hypot((u1 - target[0]) * res_x, (v1 - target[1]) * res_y), 4),
                "rollDeg": round(math.degrees(math.asin(max(-1.0, min(1.0, (cam.matrix_world.to_3x3() @
                                                                            Vector((1.0, 0.0, 0.0))).z)))), 6),
                "allInFrame": all(r["status"] == "inside" for r in rows), "frustum": rows})
    if rect:
        out["subjectRect"] = [round(x, 5) for x in rect]
        out["frameFill"] = round(rect[3] - rect[1], 5)
        out["headroom"] = round(1.0 - rect[3], 5)
    if cam.animation_data is not None and cam.animation_data.action is not None:
        out["animatedNote"] = "'%s' has an action; keyed rotation puts the camera back on the next frame change" \
                              % cam.name
    return out


# ================================================================================================ occlusion

CAMERA_OCCLUSION_REPORT_PARAMS = ("camera", "subject", "samples", "listLimit")


def op_camera_occlusion_report(params):
    """Cast rays from a camera to points on a subject: the share of its in-frame points the camera sees, the share
    the subject hides itself, and the objects that hide the rest, each with its share.

    params:
      camera (str)             default the scene camera
      subject (list[str])      required, the objects that should be seen
      samples (int)            points taken evenly from the subject's evaluated vertices, default 400 (16 to 20000)
      listLimit (int)          occluders listed, default 100
    visibleShare = seen / (seen + hidden by others): the subject's own far side is counted apart, as hiddenBySelf.
    A point on a ray grazing its own surface counts as seen. Read-only.
    """
    reject_unknown(params, CAMERA_OCCLUSION_REPORT_PARAMS, "camera_occlusion_report")
    tail = "NOTHING was measured."
    import numpy as np                                          # noqa: PLC0415
    cam = CL._camera(take(params, "camera", kind=str), tail)
    objs = _names(params, "subject", tail)
    if not objs:
        raise MifOpError("subject is required: the objects that should be seen. %s" % tail)
    n = take_int(params, "samples", default=400)
    if not 16 <= n <= 20000:
        raise MifOpError("samples is 16 to 20000, not %r. %s" % (n, tail))
    limit = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if not 1 <= limit <= 10000:
        raise MifOpError("listLimit is 1 to 10000, not %r. %s" % (limit, tail))
    pts = _subject_points(objs)
    if len(pts) > n:
        pts = pts[np.linspace(0, len(pts) - 1, n).astype(int)]
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    u, v, d = CL.project(cam, pts)
    m = cam.matrix_world
    origin = m.to_translation()
    fwd = (m.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    ortho = cam.data.type == "ORTHO"
    names = {o.name for o in objs}
    seen = self_hidden = out_frame = 0
    blockers = {}
    for i, p in enumerate(pts):
        if not (0.0 <= u[i] <= 1.0 and 0.0 <= v[i] <= 1.0 and cam.data.clip_start <= d[i] <= cam.data.clip_end):
            out_frame += 1
            continue
        pv = Vector(p.tolist())
        start = pv - fwd * float(d[i]) if ortho else origin
        ray = pv - start
        dist = ray.length
        if dist < 1e-9:
            seen += 1
            continue
        ray /= dist
        tol = 1e-4 * max(1.0, dist)
        hit, _loc, _nrm, _idx, hobj, _mat = sc.ray_cast(dg, start, ray, distance=dist + tol)
        if not hit or (_loc - start).length >= dist - tol * 10.0:
            seen += 1
            continue
        hname = hobj.original.name if hasattr(hobj, "original") and hobj.original is not None else hobj.name
        if hname in names:
            self_hidden += 1
        else:
            blockers[hname] = blockers.get(hname, 0) + 1
    in_frame = len(pts) - out_frame
    hidden = sum(blockers.values())
    occ = sorted(({"object": k, "samples": c, "share": round(c / float(in_frame), 6) if in_frame else None}
                  for k, c in blockers.items()), key=lambda r: -r["samples"])
    out = {"camera": cam.name, "subject": [o.name for o in objs], "samples": len(pts), "inFrame": in_frame,
           "outOfFrame": out_frame, "seen": seen, "hiddenBySelf": self_hidden, "hiddenByOthers": hidden,
           "visibleShare": round(seen / float(seen + hidden), 6) if seen + hidden else None,
           "occluders": occ[:limit], "occluderCount": len(occ)}
    if in_frame == 0:
        out["note"] = "no subject point is inside the frame and the clip range - camera_frustum_check says where it is"
    return out


OPS = {
    "light_gobo": op_light_gobo,
    "light_emissive_mesh": op_light_emissive_mesh,
    "light_linking_report": op_light_linking_report,
    "light_power_budget": op_light_power_budget,
    "world_sky_texture": op_world_sky_texture,
    "world_ambient_probe": op_world_ambient_probe,
    "world_gradient": op_world_gradient,
    "world_hdri_adjust": op_world_hdri_adjust,
    "world_fog_volume": op_world_fog_volume,
    "camera_rig_orbit": op_camera_rig_orbit,
    "camera_shake": op_camera_shake,
    "camera_subject_framing": op_camera_subject_framing,
    "camera_occlusion_report": op_camera_occlusion_report,
}
