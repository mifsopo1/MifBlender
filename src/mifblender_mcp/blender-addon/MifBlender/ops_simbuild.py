"""Simulation builders and caches: a rope or chain of rigid links, a ragdoll from an armature, a cloth or soft body
baked into a mesh cache that plays without simulating, and a check of a simulation's setup for what makes it unstable
before its first frame (2026-11-29).

WHAT THIS IS FOR. add_rigid_body and add_rigid_body_constraint make one body and one joint at a time, and the two
setups people build from them most - a rope hanging from a point and a character going limp - each take dozens of
bodies placed along a path or a skeleton, a joint at every meeting point and a way back from the bodies to the bones;
nothing built either. A cloth or soft body re-simulates on every frame change from its first frame, so a settled drape
was kept only by Alembic out and back (export_scene, import_scene) or a VAT for an engine; nothing kept it inside the
file as a cache Blender's own Mesh Cache modifier plays. And the failures that blow a simulation up on its first steps
- edges of no length, faces of no area, bodies that start inside each other, a heavy body hung on a light one, a joint
whose bodies are not in the world - were found one at a time, after stepping.

UNITS. Lengths are Blender units in world space; masses kg; angles degrees in the parameters (radians inside Blender).

THE DATA PATH.
  rope_chain        mesh objects made here (an 8-sided prism per link, its origin at the link's middle, local Z along
                    it) in a new collection; made rigid bodies by op_add_rigid_body (CAPSULE) and joined by
                    op_add_rigid_body_constraint (POINT, at each meeting point, collisions between the pair off); the
                    scene's RigidBodyWorld holds them. Read back off each object's matrix_world and rigid_body.
  ragdoll_from_armature  one prism per bone from its head to its tail in the CURRENT pose (origin at the head, local Y
                    along the bone, as the bone's own axes), op_add_rigid_body (CONVEX_HULL), its mass written onto
                    rigid_body.mass; a GENERIC joint by op_add_rigid_body_constraint at each child's head with its
                    linear limits locked and its angular limits written here; and on each pose bone a COPY_TRANSFORMS
                    constraint named "Ragdoll" (world to world) that hands the body's transform back to the bone.
  bake_mesh_cache   the evaluated mesh (object space) stepped frame by frame from the simulation's cache start, the
                    modifiers after the simulation paused; written as a PC2 file (header 'POINTCACHE2\\0', version 1,
                    points, start frame, sample rate, samples, then little-endian float32 x y z); a MESH_CACHE modifier
                    reading it is put where the simulation sat and the simulation modifiers are switched off (kept).
  sim_stability_check  the base mesh of each cloth / soft body (world space through its matrix), the rigid body world's
                    bodies and joints, and ops_settle.op_rigid_body_overlap_report's verdict for the bodies. Read-only.
"""
import math
import os
import struct
import time

import bpy

from .ops_common import (MifOpError, check_output_path, file_before, finite_floats, get_object, reject_unknown,
                         remove_objects, replaced_fields, rnd, take, take_bool, take_float, take_int)

_CREATED = "NOTHING was created."
_CHANGED = "NOTHING was changed."
_WRITTEN = "NOTHING was written."
_MEASURED = "NOTHING was measured."
_SIDES = 8                     # design choice: an 8-sided prism is the lightest shape that reads as round in a viewport


def _number(params, key, default, lo, hi, tail, open_low=True):
    v = take_float(params, key, default=default)
    if v is None:
        return None
    if not math.isfinite(v) or (v <= lo if open_low else v < lo) or v > hi:
        raise MifOpError("%s is %s %g and at most %g, not %r. %s"
                         % (key, "above" if open_low else "at least", lo, hi, v, tail))
    return v


def _whole(params, key, default, lo, hi, tail):
    v = take_int(params, key, default=default)
    if v is None:
        return None
    if not lo <= v <= hi:
        raise MifOpError("%s is %d-%d, not %d. %s" % (key, lo, hi, v, tail))
    return v


def _prism(name, radius, length, axis, centred):
    """A closed 8-sided prism mesh of `radius` along local `axis` ('Y' or 'Z'): centred on the origin, or from 0 to
    `length` along the axis."""
    lo, hi = (-length / 2.0, length / 2.0) if centred else (0.0, length)
    verts = []
    for h in (lo, hi):
        for k in range(_SIDES):
            a = 2.0 * math.pi * k / _SIDES
            u, v = radius * math.cos(a), radius * math.sin(a)
            verts.append((u, v, h) if axis == "Z" else (u, h, v))
    faces = [tuple(range(_SIDES - 1, -1, -1)), tuple(range(_SIDES, 2 * _SIDES))]
    faces += [(k, (k + 1) % _SIDES, _SIDES + (k + 1) % _SIDES, _SIDES + k) for k in range(_SIDES)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    return me


def _new_collection(name, sc):
    coll = bpy.data.collections.new(name)
    sc.collection.children.link(coll)
    return coll


def _undo_build(objs, coll):
    """Take back what a build made when a nested op refused part-way: its objects (bodies and joints) and its
    collection. Returns the names removed."""
    present = set(bpy.data.objects.keys())
    live = [o for o in objs if o is not None and o.name in present]
    names = remove_objects(live) if live else []
    if coll is not None and coll.name in bpy.data.collections:
        bpy.data.collections.remove(coll)
    return names


# ------------------------------------------------------------------------------------------------------- rope_chain

ROPE_CHAIN_PARAMS = ("name", "points", "curve", "links", "radius", "mass", "anchor", "collection", "listLimit")
_ANCHORS = ("START", "END", "BOTH", "NONE")


def _polyline_from_curve(cobj, tail):
    """The world points of a curve object's one spline, evaluated (resolution and modifiers applied), in order."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = cobj.evaluated_get(deps)
    me = ev.to_mesh()
    try:
        if len(me.polygons):
            raise MifOpError("'%s' evaluates to faces (a bevel, an extrusion or a fill), not a line - the rope follows a "
                             "curve's centre line. Take its bevel off, or pass points. %s" % (cobj.name, tail))
        nbr = {}
        for e in me.edges:
            a, b = e.vertices
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
        if not nbr or any(len(v) > 2 for v in nbr.values()):
            raise MifOpError("'%s' does not evaluate to one unbranched line (%d points, %d edges). %s"
                             % (cobj.name, len(me.vertices), len(me.edges), tail))
        ends = [k for k, v in nbr.items() if len(v) == 1]
        start = ends[0] if ends else min(nbr)
        order, prev, cur = [start], None, start
        while True:
            nxt = [n for n in nbr[cur] if n != prev and n not in order[-2:]]
            nxt = [n for n in nxt if n != start or not ends]
            if not nxt or nxt[0] == start:
                break
            prev, cur = cur, nxt[0]
            order.append(cur)
            if len(order) > len(me.vertices):
                break
        if len(order) != len(nbr):
            raise MifOpError("'%s' evaluates to more than one spline (%d of %d points on the first) - the rope follows "
                             "one. %s" % (cobj.name, len(order), len(nbr), tail))
        mw = cobj.matrix_world
        pts = [mw @ me.vertices[i].co for i in order]
        if not ends:                               # a closed spline: walked once round, closed by its first point
            pts.append(pts[0].copy())
        return pts
    finally:
        ev.to_mesh_clear()


def _resample(pts, n):
    """n + 1 points at equal arc length along the polyline `pts` (mathutils Vectors), its two ends included."""
    seg = [(pts[i + 1] - pts[i]).length for i in range(len(pts) - 1)]
    total = sum(seg)
    out, i, run = [pts[0].copy()], 0, 0.0
    for k in range(1, n):
        want = total * k / n
        while i < len(seg) - 1 and run + seg[i] < want:
            run += seg[i]
            i += 1
        t = 0.0 if seg[i] <= 0.0 else (want - run) / seg[i]
        out.append(pts[i].lerp(pts[i + 1], max(0.0, min(1.0, t))))
    out.append(pts[-1].copy())
    return out, total


def op_rope_chain(params):
    """A rope or chain of rigid links along points or a curve - each link its own rigid body, a ball joint at every
    meeting point, one end or both held still - in a collection of its own; every link and joint read back.

    params:
      points [[x, y, z], ...]  the path in world space, 2 or more points, or
      curve (str)          a curve object whose one spline (evaluated, no bevel) is the path
      links (int)          2-500 links of equal length along the path (default 10)
      radius (float)       each link's radius (default a tenth of a link's length, a design choice); under half a
                           link's length, so its CAPSULE collision shape is a capsule
      mass (float)         kg for the whole rope (default 1), split evenly over the moving links
      anchor (str)         START (default) | END | BOTH | NONE: the end links made PASSIVE, which hold their joint still
      name (str)           default "Rope": the collection's name, and the links' <name>_Link_NNN, joints <name>_Joint
      collection (str)     an existing collection to put the links and joints in instead of a new one
      listLimit (int)      links listed in the reply (default 50; the counts cover all)
    Reply: links, joints, linkLength, pathLength, anchored, massTotal (read back), jointGapMax (the largest distance from
    a joint to the two link ends it holds, read off the made objects), the collection, requestedName / nameWasSuffixed.
    """
    reject_unknown(params, ROPE_CHAIN_PARAMS, "rope_chain")
    tail = _CREATED
    from mathutils import Matrix, Vector                  # noqa: PLC0415
    sc = bpy.context.scene
    pts_raw = params.get("points")
    curve_name = take(params, "curve", default=None, kind=str)
    if (pts_raw is None) == (curve_name is None):
        raise MifOpError("rope_chain takes the path as points [[x, y, z], ...] or as a curve - exactly one. %s" % tail)
    n = _whole(params, "links", 10, 2, 500, tail)
    mass = _number(params, "mass", 1.0, 0.0, 1e6, tail)
    radius = _number(params, "radius", None, 0.0, 1e6, tail)
    anchor = str(take(params, "anchor", default="START", kind=str)).upper()
    if anchor not in _ANCHORS:
        raise MifOpError("anchor is START, END, BOTH or NONE, not %r. %s" % (params.get("anchor"), tail))
    name = take(params, "name", default="Rope", kind=str)
    if not name or not name.strip():
        raise MifOpError("name is the rope's name, not an empty string. %s" % tail)
    into = take(params, "collection", default=None, kind=str)
    limit = _whole(params, "listLimit", 50, 1, 10000, tail)
    dest = None
    if into is not None:
        dest = bpy.data.collections.get(into)
        if dest is None:
            raise MifOpError("no collection named '%s'. Leave collection out and the rope gets one of its own. %s"
                             % (into, tail))
        if dest != sc.collection and dest not in sc.collection.children_recursive:
            raise MifOpError("collection '%s' is not in this scene, so a rope put there would not simulate. %s"
                             % (into, tail))
    if curve_name is not None:
        cobj = get_object(curve_name)
        if cobj.type != "CURVE":
            raise MifOpError("'%s' is a %s; curve names a curve object. %s" % (cobj.name, cobj.type, tail))
        path = _polyline_from_curve(cobj, tail)
    else:
        if not isinstance(pts_raw, (list, tuple)) or len(pts_raw) < 2:
            raise MifOpError("points is a list of 2 or more [x, y, z] points, got %r. %s" % (pts_raw, tail))
        path = []
        for i, p in enumerate(pts_raw):
            if not isinstance(p, (list, tuple)) or len(p) != 3:
                raise MifOpError("points[%d] is not [x, y, z]: %r. %s" % (i, p, tail))
            path.append(Vector(finite_floats(p, "points[%d]" % i)))
    nodes, total = _resample(path, n)
    if total <= 1e-9:
        raise MifOpError("the path has no length (%g), so there is nothing to hang links along. %s" % (total, tail))
    link_len = total / n
    if radius is None:
        radius = link_len / 10.0
    if radius >= link_len / 2.0:
        raise MifOpError("radius %g is not under half a link's length (%g / 2): a CAPSULE that wide is a sphere and the "
                         "links would overlap. Use more links over a shorter path, or a smaller radius. %s"
                         % (radius, link_len, tail))
    passive_idx = {"START": {0}, "END": {n - 1}, "BOTH": {0, n - 1}, "NONE": set()}[anchor]
    moving = n - len(passive_idx)
    if moving < 1:
        raise MifOpError("with anchor BOTH on 2 links nothing moves. Use 3 or more links. %s" % tail)

    made, coll, made_coll = [], dest, False
    try:
        if coll is None:
            coll = _new_collection(name, sc)
            made_coll = True
        for i in range(n):
            a, b = nodes[i], nodes[i + 1]
            d = b - a
            rot = Vector((0.0, 0.0, 1.0)).rotation_difference(d.normalized()).to_matrix().to_4x4()
            me = _prism("%s_Link_%03d" % (name, i), radius, d.length, "Z", True)
            ob = bpy.data.objects.new("%s_Link_%03d" % (name, i), me)
            coll.objects.link(ob)
            ob.matrix_world = Matrix.Translation((a + b) / 2.0) @ rot
            made.append(ob)
        bpy.context.view_layer.update()
        from .ops_physics import op_add_rigid_body, op_add_rigid_body_constraint  # noqa: PLC0415
        act = [made[i].name for i in range(n) if i not in passive_idx]
        pas = [made[i].name for i in sorted(passive_idx)]
        rb_reply = op_add_rigid_body({"objects": act, "type": "ACTIVE", "collisionShape": "CAPSULE",
                                      "mass": mass / moving})
        if pas:
            op_add_rigid_body({"objects": pas, "type": "PASSIVE", "collisionShape": "CAPSULE"})
        joints = []
        for i in range(1, n):
            r = op_add_rigid_body_constraint({"object1": made[i - 1].name, "object2": made[i].name, "type": "POINT",
                                              "location": list(nodes[i]), "disableCollisions": True,
                                              "name": "%s_Joint" % name, "collection": coll.name})
            joints.append(bpy.data.objects[r["object"]])
            made.append(joints[-1])
    except MifOpError as exc:
        removed = _undo_build(made, coll if made_coll else None)
        raise MifOpError("%s The rope's own %d object(s) were taken back." % (str(exc).rstrip("."), len(removed)))
    bpy.context.view_layer.update()
    links = made[:n]
    gap = 0.0
    for i, j in enumerate(joints, 1):
        p = j.matrix_world.translation
        for ob, sign in ((links[i - 1], 1.0), (links[i], -1.0)):
            end = ob.matrix_world @ Vector((0.0, 0.0, sign * link_len / 2.0))
            gap = max(gap, (end - p).length)
    rows = [{"name": ob.name, "location": rnd(ob.matrix_world.translation, 6), "type": ob.rigid_body.type,
             "mass": round(float(ob.rigid_body.mass), 6) if ob.rigid_body.type == "ACTIVE" else None,
             "shape": ob.rigid_body.collision_shape} for ob in links]
    rbw = sc.rigidbody_world
    out = {"name": coll.name if made_coll else name, "requestedName": name,
           "nameWasSuffixed": bool(made_coll and coll.name != name), "collection": coll.name,
           "collectionCreated": made_coll, "links": len(links), "joints": len(joints), "jointType": "POINT",
           "linkLength": round(link_len, 6), "pathLength": round(total, 6), "radius": round(radius, 6),
           "anchor": anchor, "anchored": [links[i].name for i in sorted(passive_idx)],
           "massTotal": round(sum(float(o.rigid_body.mass) for o in links if o.rigid_body.type == "ACTIVE"), 6),
           "jointGapMax": round(gap, 7), "linkRows": rows[:limit], "linkRowsTruncated": len(rows) > limit,
           "first": links[0].name, "last": links[-1].name,
           "worldJointCount": len(rbw.constraints.objects) if rbw is not None and rbw.constraints else 0,
           "cacheFrameStart": int(rbw.point_cache.frame_start) if rbw is not None else None}
    if rb_reply.get("bakedWorldNote"):
        out["bakedWorldNote"] = rb_reply["bakedWorldNote"]
    out["note"] = ("the links are rigid bodies stepped from the world's first frame: rigid_body_settle drops the rope to "
                   "rest, bake_physics bakes it; joined links do not collide with each other, every other pair does")
    return out


# ------------------------------------------------------------------------------------------- ragdoll_from_armature

RAGDOLL_FROM_ARMATURE_PARAMS = ("armature", "object", "bones", "minLength", "radiusFactor", "totalMass", "angleLimit",
                                "name", "collection", "listLimit")
_RAGDOLL_CONSTRAINT = "Ragdoll"


def _bone_world(arm, pb):
    return arm.matrix_world @ pb.matrix


def op_ragdoll_from_armature(params):
    """Make an armature a ragdoll: a rigid body per bone in its current pose, a joint with angle limits where each bone
    meets its parent, and a constraint on every bone that makes it follow its body - so the rig falls and folds as the
    simulation steps.

    params:
      armature (str)       required (object is its alias), an armature object at scale 1
      bones [str]          the bones made bodies (default every deform bone at least minLength long)
      minLength (float)    default 0.01: shorter deform bones are left out of the default set (a design choice - a body
                           that small steps unstably); a listed bone shorter than this is refused
      radiusFactor (float) each body's radius as a fraction of its bone's length (default 0.2, a design choice)
      totalMass (float)    kg for the whole body (default 70, an adult's mass - a design choice), split by each bone's
                           length (a design choice: split by volume, a thigh came out 11 times a pelvis, past what a
                           joint holds steadily - sim_stability_check's massRatio)
      angleLimit (float)   degrees each joint turns at most about each of its axes (default 45, a design choice)
      name (str)           the bodies' prefix: <name>_<bone> (default the armature's name); joints <name>_Joint
      collection (str)     the new collection for bodies and joints (default <armature>_Ragdoll)
      listLimit (int)      bodies listed in the reply (default 50)
    Bodies that touch at the start and share no joint (two thighs at a pelvis) would push apart on the first frame, so
    each such pair gets a joint with no limits and collisions off (noCollidePairs), Blender's way of telling two bodies
    not to collide. Mute the "Ragdoll" bone constraints to hand the bones back to their animation.
    Refused, nothing made: not an armature, in Edit Mode, its object scale not 1, a bone missing, a listed bone shorter
    than minLength, a chosen pose bone scaled, a bone that already has a "Ragdoll" constraint.
    Reply: bodies [{bone, object, mass, headWorld, originError}], joints, noCollidePairs, bonesConstrained, massTotal (read
    back), originErrorMax (a body's origin against its bone's head, read off both), requestedName / nameWasSuffixed.
    """
    reject_unknown(params, RAGDOLL_FROM_ARMATURE_PARAMS, "ragdoll_from_armature")
    tail = _CREATED
    arm = get_object(take(params, "armature", "object", required=True, kind=str))
    if arm.type != "ARMATURE":
        raise MifOpError("'%s' is a %s, not an armature. %s" % (arm.name, arm.type, tail))
    if arm.mode == "EDIT":
        raise MifOpError("'%s' is in Edit Mode, where its pose cannot be read. Leave it first. %s" % (arm.name, tail))
    scale = arm.matrix_world.to_scale()
    if any(abs(s - 1.0) > 1e-5 for s in scale):
        raise MifOpError("'%s' is scaled %s: a bone made to copy an unscaled body's transform would shrink or grow with "
                         "it. Apply its scale first (apply_transform). %s" % (arm.name, rnd(scale, 5), tail))
    min_len = _number(params, "minLength", 0.01, 0.0, 1e6, tail, open_low=False)
    factor = _number(params, "radiusFactor", 0.2, 0.0, 2.0, tail)
    total_mass = _number(params, "totalMass", 70.0, 0.0, 1e7, tail)
    angle = _number(params, "angleLimit", 45.0, 0.0, 180.0, tail, open_low=False)
    prefix = take(params, "name", default=arm.name, kind=str)
    if not prefix or not prefix.strip():
        raise MifOpError("name is the bodies' prefix, not an empty string. %s" % tail)
    cname = take(params, "collection", default="%s_Ragdoll" % arm.name, kind=str)
    if not cname or not cname.strip():
        raise MifOpError("collection is a name, not an empty string. %s" % tail)
    limit = _whole(params, "listLimit", 50, 1, 10000, tail)
    bones = arm.data.bones
    wanted = params.get("bones")
    if wanted is not None:
        if not isinstance(wanted, (list, tuple)) or not wanted or not all(isinstance(b, str) for b in wanted):
            raise MifOpError("bones is a list of bone names, not %r. %s" % (wanted, tail))
        missing = [b for b in wanted if bones.get(b) is None]
        if missing:
            raise MifOpError("'%s' has no bone %s. Bones: %s. %s"
                             % (arm.name, ", ".join(missing[:12]), ", ".join(b.name for b in bones)[:400], tail))
        short = [b for b in wanted if bones[b].length < min_len]
        if short:
            raise MifOpError("%s %s shorter than minLength %g. %s"
                             % (", ".join(short[:12]), "is" if len(short) == 1 else "are", min_len, tail))
        chosen = list(dict.fromkeys(wanted))
    else:
        chosen = [b.name for b in bones if b.use_deform and b.length >= min_len]
        if not chosen:
            raise MifOpError("'%s' has no deform bone at least %g long - pass bones. %s" % (arm.name, min_len, tail))
    if len(chosen) > 256:
        raise MifOpError("%d bones is over 256, the most one call makes bodies for. %s" % (len(chosen), tail))
    pbs = arm.pose.bones
    scaled = [b for b in chosen if any(abs(s - 1.0) > 1e-5 for s in pbs[b].matrix.to_scale())]
    if scaled:
        raise MifOpError("%s %s scaled in the pose, and a bone following its body loses that scale. Reset the pose's "
                         "scale first. %s" % (", ".join(scaled[:12]), "is" if len(scaled) == 1 else "are", tail))
    taken = [b for b in chosen if pbs[b].constraints.get(_RAGDOLL_CONSTRAINT) is not None]
    if taken:
        raise MifOpError("%s already %s a '%s' constraint - this armature is a ragdoll already. Remove those first. %s"
                         % (", ".join(taken[:12]), "has" if len(taken) == 1 else "have", _RAGDOLL_CONSTRAINT, tail))
    chosen_set = set(chosen)

    def body_parent(bname):
        p = bones[bname].parent
        while p is not None and p.name not in chosen_set:
            p = p.parent
        return p.name if p is not None else None

    sc = bpy.context.scene
    bpy.context.view_layer.update()
    vols = {b: bones[b].length for b in chosen}
    vsum = sum(vols.values())
    made, coll = [], None
    body_of, joints, nocollide = {}, [], []
    try:
        coll = _new_collection(cname, sc)
        for b in chosen:
            mw = _bone_world(arm, pbs[b])
            length = bones[b].length
            me = _prism("%s_%s" % (prefix, b), length * factor, length, "Y", False)
            ob = bpy.data.objects.new("%s_%s" % (prefix, b), me)
            coll.objects.link(ob)
            ob.matrix_world = mw.normalized()
            made.append(ob)
            body_of[b] = ob
        bpy.context.view_layer.update()
        from .ops_physics import op_add_rigid_body, op_add_rigid_body_constraint  # noqa: PLC0415
        rb_reply = op_add_rigid_body({"objects": [body_of[b].name for b in chosen], "type": "ACTIVE",
                                      "collisionShape": "CONVEX_HULL"})
        for b in chosen:
            body_of[b].rigid_body.mass = max(0.001, total_mass * vols[b] / vsum)
        rad = math.radians(angle)
        joined = set()
        for b in chosen:
            parent = body_parent(b)
            if parent is None:
                continue
            head = _bone_world(arm, pbs[b]).translation
            r = op_add_rigid_body_constraint({"object1": body_of[parent].name, "object2": body_of[b].name,
                                              "type": "GENERIC", "location": list(head), "disableCollisions": True,
                                              "name": "%s_Joint" % prefix, "collection": coll.name})
            j = bpy.data.objects[r["object"]]
            made.append(j)
            c = j.rigid_body_constraint
            for ax in ("x", "y", "z"):
                setattr(c, "use_limit_lin_" + ax, True)
                setattr(c, "limit_lin_%s_lower" % ax, 0.0)
                setattr(c, "limit_lin_%s_upper" % ax, 0.0)
                setattr(c, "use_limit_ang_" + ax, True)
                setattr(c, "limit_ang_%s_lower" % ax, -rad)
                setattr(c, "limit_ang_%s_upper" % ax, rad)
            joints.append((j, parent, b))
            joined.add(frozenset((parent, b)))
        # BODIES THAT MEET AT THE START AND SHARE NO JOINT: a free GENERIC joint with collisions off between them
        boxes = {}
        for b in chosen:
            ob = body_of[b]
            ws = [ob.matrix_world @ v.co for v in ob.data.vertices]
            boxes[b] = ([min(p[i] for p in ws) for i in range(3)], [max(p[i] for p in ws) for i in range(3)])
        pad = max(float(body_of[b].rigid_body.collision_margin) for b in chosen)
        for i, a in enumerate(chosen):
            for b in chosen[i + 1:]:
                if frozenset((a, b)) in joined:
                    continue
                ba, bb = boxes[a], boxes[b]
                if all(ba[0][k] - pad <= bb[1][k] and bb[0][k] - pad <= ba[1][k] for k in range(3)):
                    mid = [(ba[0][k] + ba[1][k] + bb[0][k] + bb[1][k]) / 4.0 for k in range(3)]
                    r = op_add_rigid_body_constraint({"object1": body_of[a].name, "object2": body_of[b].name,
                                                      "type": "GENERIC", "location": mid, "disableCollisions": True,
                                                      "name": "%s_NoCollide" % prefix, "collection": coll.name})
                    made.append(bpy.data.objects[r["object"]])
                    nocollide.append([a, b])
    except MifOpError as exc:
        removed = _undo_build(made, coll)
        raise MifOpError("%s The ragdoll's own %d object(s) were taken back." % (str(exc).rstrip("."), len(removed)))
    for b in chosen:
        con = pbs[b].constraints.new("COPY_TRANSFORMS")
        con.name = _RAGDOLL_CONSTRAINT
        con.target = body_of[b]
        con.owner_space = "WORLD"
        con.target_space = "WORLD"
    bpy.context.view_layer.update()
    rows, worst = [], 0.0
    for b in chosen:
        ob = body_of[b]
        head = _bone_world(arm, pbs[b]).translation
        err = (ob.matrix_world.translation - head).length
        worst = max(worst, err)
        rows.append({"bone": b, "object": ob.name, "mass": round(float(ob.rigid_body.mass), 6),
                     "headWorld": rnd(head, 6), "originError": round(err, 7),
                     "parentBody": body_of[body_parent(b)].name if body_parent(b) else None})
    rbw = sc.rigidbody_world
    out = {"armature": arm.name, "collection": coll.name, "requestedName": cname,
           "nameWasSuffixed": coll.name != cname, "bodies": rows[:limit], "bodyCount": len(chosen),
           "bodiesTruncated": len(rows) > limit, "joints": len(joints), "jointType": "GENERIC",
           "angleLimitDeg": angle, "noCollidePairs": nocollide, "noCollideCount": len(nocollide),
           "bonesConstrained": sum(1 for b in chosen if pbs[b].constraints.get(_RAGDOLL_CONSTRAINT) is not None),
           "constraintName": _RAGDOLL_CONSTRAINT,
           "massTotal": round(sum(float(body_of[b].rigid_body.mass) for b in chosen), 6),
           "originErrorMax": round(worst, 7), "roots": [b for b in chosen if body_parent(b) is None],
           "cacheFrameStart": int(rbw.point_cache.frame_start) if rbw is not None else None}
    if rb_reply.get("bakedWorldNote"):
        out["bakedWorldNote"] = rb_reply["bakedWorldNote"]
    out["note"] = ("the bones follow their bodies through the '%s' constraints as the rigid body world steps from its "
                   "first frame; bake_physics bakes it, and muting the constraints gives the bones back to their "
                   "animation" % _RAGDOLL_CONSTRAINT)
    return out


# ---------------------------------------------------------------------------------------------------- bake_mesh_cache

BAKE_MESH_CACHE_PARAMS = ("object", "name", "file", "frameStart", "frameEnd", "maxSeconds", "allowSimulation",
                          "overwrite")
_CACHE_SIMS = ("CLOTH", "SOFT_BODY")
_PC2_HEADER = 32                       # 'POINTCACHE2\0' (12) + version, points (int32) + start, rate (float32) + samples


def _write_pc2(path, frames, start, rate=1.0):
    n = len(frames[0]) // 3 if frames else 0
    with open(path, "wb") as fh:
        fh.write(b"POINTCACHE2\0" + struct.pack("<iiffi", 1, n, float(start), float(rate), len(frames)))
        for cos in frames:
            fh.write(struct.pack("<%df" % (3 * n), *cos))


def _object_coords(obj, deps):
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    try:
        out = [0.0] * (3 * len(me.vertices))
        me.vertices.foreach_get("co", out)
        return out
    finally:
        ev.to_mesh_clear()


def op_bake_mesh_cache(params):
    """Bake a cloth or soft body's frames into a PC2 file and a Mesh Cache modifier that plays them, the simulation
    switched off - a settled or animated drape kept in the file without simulating again.

    params:
      object (str)         required, a mesh with a CLOTH or SOFT_BODY modifier
      file (str)           required, the .pc2 path (inside the write roots)
      frameStart / frameEnd (int)  default the simulation cache's range; at most 5000 frames, from the cache's first
                           frame or later (the frames before frameStart are stepped too, in order, and not written)
      maxSeconds (float)   at most 600 (default 120): over it the bake stops and nothing is written
      overwrite (bool)     default true: an existing file is replaced (overwrote says so); false refuses it
      allowSimulation (bool) step other live simulations too (refused otherwise)
    The modifiers after the simulation are paused while it steps and put back; one that changes the vertex count before
    it is refused. Afterwards the MESH_CACHE modifier (frame_start = frameStart, so scene frame frameStart plays the
    first sample) sits where the first simulation modifier was, and each simulation modifier has show_viewport and
    show_render off - switch them back on and remove the cache to simulate again.
    Reply: file, bytes (32 + 12 x vertices x frames), vertices, frames, modifier, simulationsSwitchedOff,
    maxPlaybackError (the cache played at its first, middle and last frame against what was stepped, read back),
    overwrote.
    """
    reject_unknown(params, BAKE_MESH_CACHE_PARAMS, "bake_mesh_cache")
    tail = _WRITTEN
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    mods = list(obj.modifiers)
    sims = [m for m in mods if m.type in _CACHE_SIMS]
    if not sims:
        raise MifOpError("'%s' has no CLOTH or SOFT_BODY modifier to bake (it has %s). %s"
                         % (obj.name, ", ".join(m.type for m in mods) or "none", tail))
    live = [m for m in sims if m.show_viewport]
    if not live:
        raise MifOpError("every simulation modifier on '%s' is switched off (show_viewport), so stepping simulates "
                         "nothing - baked into a cache already? %s" % (obj.name, tail))
    raw = take(params, "file", required=True, kind=str)
    path = os.path.abspath(bpy.path.abspath(str(raw)))
    if os.path.splitext(path)[1].lower() != ".pc2":
        raise MifOpError("file is a .pc2 path (the format this writes and Mesh Cache reads), got '%s'. %s" % (raw, tail))
    check_output_path(raw, path, "written")
    overwrite = take_bool(params, "overwrite", default=True)
    if os.path.exists(path) and not overwrite:
        raise MifOpError("%s already exists and overwrite is false. %s" % (path, tail))
    pc = live[0].point_cache
    cstart, cend = int(pc.frame_start), int(pc.frame_end)
    start = take_int(params, "frameStart", default=cstart)
    end = take_int(params, "frameEnd", default=cend)
    if end < start:
        raise MifOpError("frameEnd %d is before frameStart %d. %s" % (end, start, tail))
    if start < cstart:
        raise MifOpError("frameStart %d is before the simulation cache's first frame %d, where it starts from rest. %s"
                         % (start, cstart, tail))
    if end - start + 1 > 5000:
        raise MifOpError("%d frames is over 5000. %s" % (end - start + 1, tail))
    max_s = take_float(params, "maxSeconds", default=120.0)
    if not (math.isfinite(max_s) and 0.0 < max_s <= 600.0):
        raise MifOpError("maxSeconds is above 0 and at most 600, not %r. %s" % (max_s, tail))
    allow = take_bool(params, "allowSimulation", default=False)
    from .ops_settle import _other_sims                  # noqa: PLC0415  the settle ops' rule, not a second copy
    sim_names = {m.name for m in live}
    others, _colliders = _other_sims(bpy.context.scene, [end],
                                     lambda r: r["object"] == obj.name and r["modifier"] in sim_names, allow,
                                     "bake_mesh_cache", tail)
    sc = bpy.context.scene
    last_sim = max(mods.index(m) for m in sims)
    after = [m for m in mods[last_sim + 1:] if m.show_viewport]
    n_base = len(obj.data.vertices)
    frame_before = int(sc.frame_current)
    frames, stopped = [], None
    t0 = time.time()
    try:
        for m in after:
            m.show_viewport = False
        for f in range(cstart, end + 1):
            if time.time() - t0 > max_s:
                stopped = f
                break
            sc.frame_set(f)
            if f < start:
                continue
            cos = _object_coords(obj, bpy.context.evaluated_depsgraph_get())
            if len(cos) != 3 * n_base:
                raise MifOpError("a modifier before the simulation on '%s' changes its vertex count (%d evaluated, %d in "
                                 "the mesh), and a mesh cache holds one position per vertex - apply it first. The scene "
                                 "is on frame %d. %s" % (obj.name, len(cos) // 3, n_base, f, tail))
            if not all(math.isfinite(c) for c in cos):
                raise MifOpError("'%s' has a vertex that is not finite at frame %d - the simulation ran away "
                                 "(step_simulation finds where). The scene is on frame %d. %s" % (obj.name, f, f, tail))
            frames.append(cos)
    finally:
        for m in after:
            m.show_viewport = True
    if stopped is not None:
        sc.frame_set(frame_before)
        raise MifOpError("maxSeconds %g ran out at frame %d of %d-%d. Bake fewer frames, or raise maxSeconds (at most "
                         "600). The scene is back on frame %d. %s" % (max_s, stopped, start, end, frame_before, tail))
    before = file_before(path)
    _write_pc2(path, frames, start)
    first = mods.index(sims[0])
    mc = obj.modifiers.new("MeshCache", "MESH_CACHE")
    mc.cache_format = "PC2"
    mc.filepath = path
    mc.frame_start = float(start)
    cur = obj.modifiers.find(mc.name)
    if cur != first:
        if hasattr(obj.modifiers, "move"):
            obj.modifiers.move(cur, first)
        else:
            with bpy.context.temp_override(object=obj, active_object=obj):
                bpy.ops.object.modifier_move_to_index(modifier=mc.name, index=first)
    for m in live:
        m.show_viewport = False
        m.show_render = False
    # PLAYED BACK AT THE SAME STACK POINT IT WAS STEPPED AT: the modifiers after it paused again for the read
    worst, checked = 0.0, []
    try:
        for m in after:
            m.show_viewport = False
        for k in sorted({0, len(frames) // 2, len(frames) - 1}):
            sc.frame_set(start + k)
            got = _object_coords(obj, bpy.context.evaluated_depsgraph_get())
            if len(got) == len(frames[k]):
                worst = max(worst, max(abs(a - b) for a, b in zip(got, frames[k])) if got else 0.0)
            else:
                worst = float("inf")
            checked.append(start + k)
    finally:
        for m in after:
            m.show_viewport = True
    sc.frame_set(frame_before)
    size = os.path.getsize(path)
    out = {"object": obj.name, "file": path, "bytes": size, "expectedBytes": _PC2_HEADER + 12 * n_base * len(frames),
           "vertices": n_base, "frames": len(frames), "frameStart": start, "frameEnd": end, "cacheFrameStart": cstart,
           "modifier": mc.name, "modifierIndex": obj.modifiers.find(mc.name), "modifierFrameStart": float(mc.frame_start),
           "simulationsSwitchedOff": [m.name for m in live], "modifiersPaused": [m.name for m in after],
           "playbackFramesChecked": checked,
           "maxPlaybackError": round(worst, 7) if math.isfinite(worst) else None,
           "playbackMatches": math.isfinite(worst) and worst < 1e-5,
           "frame": int(sc.frame_current), "elapsedSeconds": round(time.time() - t0, 3)}
    out.update(replaced_fields(before))
    if others:
        out["simulationsStepped"] = others
    return out


# ---------------------------------------------------------------------------------------------- sim_stability_check

SIM_STABILITY_CHECK_PARAMS = ("objects", "massRatio", "minEdge", "listLimit")


def _soft_targets(names):
    objs = [bpy.data.objects[n] for n in names] if names is not None else list(bpy.data.objects)
    return [o for o in objs if o.type == "MESH" and any(m.type in _CACHE_SIMS for m in o.modifiers)]


def op_sim_stability_check(params):
    """Check a simulation's setup for what blows it up on its first steps - cloth and soft-body edges of no length and
    faces of no area, vertices no face holds, rigid bodies that start inside each other, a heavy body hung on a light
    one, joints whose bodies are not in the world. Read-only.

    params:
      objects [str]        only these objects (cloth, soft bodies, rigid bodies, joints); default every one
      minEdge (float)      an edge shorter than this is of no length (default 1e-6, world units)
      massRatio (float)    a joint between two moving bodies whose masses differ by more than this is listed (default
                           10, a design choice: a ratio past ten makes a joint stretch and jitter at default iterations)
      listLimit (int)      rows listed per finding (default 50; counts cover all)
    Reply: findings [{code, object, count, rows, why}] with codes ZERO_LENGTH_EDGES, ZERO_AREA_FACES, LOOSE_VERTICES,
    OVERLAPPING_BODIES, MASS_RATIO, JOINT_WITHOUT_BODIES; checked (what was looked at); counts by code; clean.
    Refused: nothing in scope has a cloth, soft body, rigid body or joint - an empty check is not a clean one.
    """
    reject_unknown(params, SIM_STABILITY_CHECK_PARAMS, "sim_stability_check")
    tail = _MEASURED
    names = params.get("objects")
    if names is not None:
        if not isinstance(names, (list, tuple)) or not names or not all(isinstance(n, str) for n in names):
            raise MifOpError("objects is a list of object names, not %r. %s" % (names, tail))
        missing = [n for n in names if bpy.data.objects.get(n) is None]
        if missing:
            raise MifOpError("no object named %s. %s" % (", ".join("'%s'" % n for n in missing[:12]), tail))
    min_edge = _number(params, "minEdge", 1e-6, 0.0, 1e3, tail)
    ratio_lim = _number(params, "massRatio", 10.0, 1.0, 1e9, tail)
    limit = _whole(params, "listLimit", 50, 1, 10000, tail)
    focus = set(names) if names is not None else None
    sc = bpy.context.scene
    rbw = getattr(sc, "rigidbody_world", None)
    world_bodies = ([o for o in rbw.collection.objects if getattr(o, "rigid_body", None) is not None]
                    if rbw is not None and rbw.collection is not None else [])
    world_names = {o.name for o in world_bodies}
    joints = ([o for o in rbw.constraints.objects if o.rigid_body_constraint is not None]
              if rbw is not None and rbw.constraints is not None else [])
    soft = _soft_targets(names)
    bodies = [o for o in world_bodies if focus is None or o.name in focus]
    joints_in = [j for j in joints if focus is None or j.name in focus
                 or (j.rigid_body_constraint.object1 and j.rigid_body_constraint.object1.name in focus)
                 or (j.rigid_body_constraint.object2 and j.rigid_body_constraint.object2.name in focus)]
    if not soft and not bodies and not joints_in:
        raise MifOpError("nothing in scope has a cloth, a soft body, a rigid body in the world or a joint, so there is "
                         "nothing to check. %s" % tail)
    findings = []

    def add(code, obj_name, rows, why, count=None):
        count = len(rows) if count is None else count
        findings.append({"code": code, "object": obj_name, "count": count, "rows": rows[:limit],
                         "truncated": count > len(rows[:limit]), "why": why})

    from .ops_physics import _loose_vertices             # noqa: PLC0415  step_simulation's own reader
    for o in soft:
        me, mw = o.data, o.matrix_world
        ws = [mw @ v.co for v in me.vertices]
        zero = [{"edge": e.index, "vertices": list(e.vertices), "length": round((ws[e.vertices[0]] - ws[e.vertices[1]]).length, 9)}
                for e in me.edges if (ws[e.vertices[0]] - ws[e.vertices[1]]).length < min_edge]
        if zero:
            add("ZERO_LENGTH_EDGES", o.name, zero,
                "an edge of no length is a spring with no direction; a cloth with them was measured running away, "
                "3, 6, then 9 m/s over three frames. Merge its two ends (clean_mesh mergeDistance).")
        flat = []
        for p in me.polygons:
            vs = [ws[i] for i in p.vertices]
            area = 0.0
            for k in range(1, len(vs) - 1):
                area += ((vs[k] - vs[0]).cross(vs[k + 1] - vs[0])).length / 2.0
            if area < min_edge * min_edge:
                flat.append({"face": p.index, "area": area})
        if flat:
            add("ZERO_AREA_FACES", o.name, flat,
                "a face of no area has no normal, so collisions against it push in no defined direction. Dissolve it "
                "(clean_mesh dissolveDegenerate) or merge its corners.")
        loose = _loose_vertices(o)
        if loose:
            add("LOOSE_VERTICES", o.name, loose["vertices"],
                "a vertex no face uses has no area for the solver to hold, so it falls on gravity alone and reads as the "
                "simulation running away. Delete it (delete_mesh_elements).", count=loose["count"])
    overlap = None
    meshes = [o for o in bodies if o.type == "MESH" and len(o.data.polygons)]
    if len(meshes) >= 2:
        from .ops_settle import op_rigid_body_overlap_report   # noqa: PLC0415  its verdict, not a second copy
        overlap = op_rigid_body_overlap_report({"objects": [o.name for o in meshes]} if focus is not None else {})
        if overlap.get("overlapping"):
            for row in overlap["overlapping"]:
                add("OVERLAPPING_BODIES", row["a"], [row],
                    "bodies that start inside each other are pushed apart at the solver's full force on the first "
                    "frames. Move them apart, or drop them from clear positions with rigid_body_settle.")
    ratios, broken = [], []
    for j in joints_in:
        c = j.rigid_body_constraint
        a, b = c.object1, c.object2
        missing = [lbl for lbl, ob in (("object1", a), ("object2", b))
                   if ob is None or ob.name not in world_names]
        if missing:
            broken.append({"joint": j.name, "object1": a.name if a else None, "object2": b.name if b else None,
                           "notInWorld": missing})
            continue
        ra, rb = a.rigid_body, b.rigid_body
        if ra.type == "ACTIVE" and rb.type == "ACTIVE" and not ra.kinematic and not rb.kinematic:
            ma, mb = float(ra.mass), float(rb.mass)
            r = max(ma, mb) / max(1e-9, min(ma, mb))
            if r > ratio_lim:
                ratios.append({"joint": j.name, "object1": a.name, "mass1": round(ma, 6), "object2": b.name,
                               "mass2": round(mb, 6), "ratio": round(r, 3)})
    if ratios:
        add("MASS_RATIO", None, ratios,
            "a joint between bodies whose masses differ this much is the case an iterative solver converges on "
            "slowest: it stretches and jitters at the default iterations. Even the masses, or raise the joint's "
            "solverIterations (add_rigid_body_constraint update).")
    if broken:
        add("JOINT_WITHOUT_BODIES", None, broken,
            "a joint acts only between two rigid bodies in the world's collection; one missing or outside it holds "
            "nothing, and the bodies fall apart.")
    counts = {}
    for f in findings:
        counts[f["code"]] = counts.get(f["code"], 0) + f["count"]
    out = {"findings": findings, "counts": counts, "clean": not findings,
           "checked": {"softBodies": [o.name for o in soft], "rigidBodies": len(bodies), "joints": len(joints_in),
                       "overlapPairsTested": overlap.get("pairsTested") if overlap else 0},
           "minEdge": min_edge, "massRatio": ratio_lim, "frame": int(sc.frame_current)}
    if rbw is not None and rbw.point_cache is not None and int(sc.frame_current) != int(rbw.point_cache.frame_start):
        out["frameNote"] = ("measured at frame %d; the rigid bodies start from their positions at the cache's first "
                            "frame (%d)" % (sc.frame_current, rbw.point_cache.frame_start))
    return out


OPS = {
    "rope_chain": op_rope_chain,
    "ragdoll_from_armature": op_ragdoll_from_armature,
    "bake_mesh_cache": op_bake_mesh_cache,
    "sim_stability_check": op_sim_stability_check,
}
