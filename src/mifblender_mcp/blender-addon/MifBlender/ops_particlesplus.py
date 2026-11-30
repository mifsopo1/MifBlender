"""Particles made into geometry - a particle system's state at this frame kept as a mesh (2026-11-29).

WHAT THIS IS FOR. A particle system is a simulation result that lives only while its emitter evaluates: an exporter
writes the emitter, not the particles, a Geometry Nodes tree cannot read them, and the next frame change moves them on.
Kept as a mesh they become data - points to instance on, scatter positions to export, hair strands to bake.

DATA PATH. The system is read EVALUATED (the emitter through the depsgraph at the scene's current frame), never the
original, whose particle list is empty (measured on 3.6.23 and 5.2.1: 50 evaluated particles, 0 on the original).
  EMITTER  one vertex per particle in the states asked (ALIVE by default) at ParticleSystem.particles[i].location,
           which is WORLD space (measured: an emitter at (3, 0, 1) tilted 0.5 rad gives particles around x 3 on its
           face), so the new object sits at the world origin with identity transform. velocity, size, age (the current
           frame less the birth frame), birthFrame and particleIndex are kept as point attributes. Virtual children
           have no position Blender exposes and are not included.
  HAIR     Blender's own Convert (object.modifier_convert on the system's modifier): one polyline per displayed strand,
           at the system's display steps (2^display_step + 1 points), children instead of parents when the system has
           them, in world space - measured on 3.6.23 and 5.2.1: 10 strands at display_step 2 made 50 vertices and 40
           edges at the emitter's world position. Blender's Convert refuses an emitter (CANCELLED, measured), which is
           why the emitter path is written here.

UNITS. Blender units in world space; age and birthFrame in frames.
"""
import bpy

from .ops_common import (MifOpError, assign_id_name, get_object, reject_unknown, require_editable, select_only,
                         selection_restore, selection_snapshot, take, take_bool)
from .ops_common import remove_objects

PARTICLES_TO_MESH_PARAMS = ("object", "name", "system", "states", "newName", "attributes")
_STATES = ("UNBORN", "ALIVE", "DYING", "DEAD")


def _system(obj, params, tail):
    systems = obj.particle_systems
    if not len(systems):
        raise MifOpError("'%s' has no particle system. %s" % (obj.name, tail))
    sname = take(params, "system", default=None, kind=str)
    if sname is None:
        return systems.active, systems.active_index
    for i, ps in enumerate(systems):
        if ps.name == sname:
            return ps, i
    raise MifOpError("'%s' has no particle system '%s'; it has %s. %s"
                     % (obj.name, sname, ", ".join(ps.name for ps in systems), tail))


def op_particles_to_mesh(params):
    """Make a particle system's state at the current frame into a new mesh object: an emitter's particles as points
    with velocity, size, age, birth frame and index attributes, a hair system's strands as polylines (Blender's
    Convert). The emitter and its system are not changed; the new mesh is read back against the system."""
    tail = "NOTHING was made."
    reject_unknown(params, PARTICLES_TO_MESH_PARAMS, "particles_to_mesh")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    psys, index = _system(obj, params, tail)
    kind = psys.settings.type
    mod = next((m for m in obj.modifiers if m.type == "PARTICLE_SYSTEM" and m.particle_system == psys), None)
    if mod is None or not mod.show_viewport:
        raise MifOpError("the modifier of '%s' on '%s' is %s, so the system does not evaluate and there is nothing to "
                         "read - turn it on (bl_set_modifier show_viewport). %s"
                         % (psys.name, obj.name, "missing" if mod is None else "off in the viewport", tail))
    new_name = take(params, "newName", default=None, kind=str)
    if new_name is not None and not new_name.strip():
        raise MifOpError("newName is a name for the new object, got an empty one. %s" % tail)
    states = params.get("states")
    attrs = take_bool(params, "attributes", default=True)
    if kind == "HAIR":
        if states is not None:
            raise MifOpError("states picks an emitter's particles by life; '%s' is a HAIR system. %s" % (psys.name, tail))
        if params.get("attributes") is not None:
            raise MifOpError("attributes are an emitter's per-particle values; a HAIR system's strands carry none. %s"
                             % tail)
    else:
        if states is None:
            states = ["ALIVE"]
        if (not isinstance(states, list) or not states or any(not isinstance(s, str) or s.upper() not in _STATES
                                                              for s in states)):
            raise MifOpError("states is a non-empty list from %s, got %r. %s" % (", ".join(_STATES), states, tail))
        states = sorted({s.upper() for s in states}, key=_STATES.index)
    if bpy.context.mode != "OBJECT":
        raise MifOpError("Blender is in %s mode; particles are made into a mesh in OBJECT mode. %s"
                         % (bpy.context.mode, tail))
    frame = bpy.context.scene.frame_current
    eps = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).particle_systems[index]
    if kind == "HAIR":
        return _hair_to_mesh(obj, psys, eps, mod, new_name, frame, tail)
    picked = [(i, p) for i, p in enumerate(eps.particles) if p.alive_state in states]
    counts = {}
    for p in eps.particles:
        counts[p.alive_state] = counts.get(p.alive_state, 0) + 1
    if not picked:
        raise MifOpError("'%s' has no %s particle at frame %d (it has %s). Move to a frame inside its life "
                         "(bl_set_frame), or pass states. %s"
                         % (psys.name, " or ".join(states), frame,
                            ", ".join("%d %s" % (n, s) for s, n in sorted(counts.items())) or "none", tail))
    require_editable(obj, "read")
    coll = obj.users_collection[0] if obj.users_collection else bpy.context.scene.collection
    wanted = new_name or "%s_%s_points" % (obj.name, psys.name)
    me = bpy.data.meshes.new(wanted)
    pts = [tuple(p.location) for _i, p in picked]
    me.from_pydata(pts, [], [])
    written = []
    if attrs:
        fields = (("velocity", "FLOAT_VECTOR", lambda i, p: tuple(p.velocity)),
                  ("size", "FLOAT", lambda i, p: p.size),
                  ("age", "FLOAT", lambda i, p: frame - p.birth_time),
                  ("birthFrame", "FLOAT", lambda i, p: p.birth_time),
                  ("particleIndex", "INT", lambda i, p: i))
        for name, dtype, get in fields:
            a = me.attributes.new(name, dtype, "POINT")
            key = "vector" if dtype == "FLOAT_VECTOR" else "value"
            for k, (i, p) in enumerate(picked):
                setattr(a.data[k], key, get(i, p))
            written.append(name)
    me.update()
    new = bpy.data.objects.new(wanted, me)
    coll.objects.link(new)
    got = assign_id_name(new, wanted, bpy.data.objects)
    assign_id_name(me, got, bpy.data.meshes)
    # READ BACK: every vertex against the particle it came from
    err = max((new.matrix_world @ v.co - type(v.co)(pts[k])).length for k, v in enumerate(new.data.vertices))
    back = {n: len(new.data.attributes[n].data) for n in written if n in new.data.attributes}
    return {
        "object": obj.name, "system": psys.name, "type": "EMITTER", "frame": frame,
        "newObject": new.name, "requestedName": wanted, "collection": coll.name, "nameWasSuffixed": new.name != wanted,
        "states": states, "particlesByState": counts, "vertices": len(new.data.vertices),
        "maxPositionError": round(err, 9), "attributes": back, "space": "world (the new object at the origin)",
        "childrenNote": ("the system's %d virtual children have no position Blender exposes and are not included"
                         % len(eps.child_particles)) if len(eps.child_particles) else None,
    }


def _hair_to_mesh(obj, psys, eps, mod, new_name, frame, tail):
    parents, children = len(eps.particles), len(eps.child_particles)
    if not parents:
        raise MifOpError("'%s' has no strands at frame %d. %s" % (psys.name, frame, tail))
    require_editable(obj, "read")
    before = set(bpy.data.objects)
    snap = selection_snapshot()
    mode = None
    try:
        select_only([obj])
        try:
            mode = bpy.ops.object.modifier_convert(modifier=mod.name)
        except RuntimeError as exc:
            raise MifOpError("Blender refused Convert on '%s': %s. %s" % (mod.name, str(exc).strip(), tail))
    finally:
        made = [o for o in bpy.data.objects if o not in before]
        selection_restore(snap)
    if "FINISHED" not in (mode or set()) or len(made) != 1 or made[0].type != "MESH":
        remove_objects(made)
        raise MifOpError("Blender's Convert on '%s' returned %s and made %d object(s); the system has no strand paths "
                         "to convert (is it shown in the viewport?). %s" % (mod.name, mode, len(made), tail))
    new = made[0]
    if new_name is not None:
        assign_id_name(new, new_name, bpy.data.objects)
    else:
        assign_id_name(new, "%s_%s_strands" % (obj.name, psys.name), bpy.data.objects)
    assign_id_name(new.data, new.name, bpy.data.meshes)
    nv, ne = len(new.data.vertices), len(new.data.edges)
    strands = nv - ne       # each strand is one open polyline: n points, n - 1 edges
    steps = 2 ** psys.settings.display_step + 1
    return {
        "object": obj.name, "system": psys.name, "type": "HAIR", "frame": frame,
        "newObject": new.name, "collection": new.users_collection[0].name if new.users_collection else None,
        "nameWasSuffixed": new_name is not None and new.name != new_name,
        "vertices": nv, "edges": ne, "strands": strands, "pointsPerStrand": nv // strands if strands else 0,
        "displayStepPoints": steps, "parentStrands": parents, "childStrands": children,
        "space": "world (Blender's Convert writes the strands in world space, the new object at the origin)",
        "by": "object.modifier_convert",
    }


OPS = {
    "particles_to_mesh": op_particles_to_mesh,
}
