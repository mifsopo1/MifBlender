"""Physics settling: rigid bodies and cloth stepped until they come to rest and the rest kept as the model, and the
rigid bodies that start inside each other found before a simulation throws them apart (2026-11-29).

WHAT THIS IS FOR. Dropping rocks onto a slope, props into a crate, a tablecloth onto a table or a blanket over a sofa
is a simulation used as a MODELLING tool: the result wanted is the pose things come to rest in, kept as their
transform or their mesh, not an animation. step_simulation steps and stops on a runaway; nothing stepped until things
were STILL and kept that, so it was a bake, a frame picked by eye and raw Python. And a rigid body that starts
inside another is pushed out at the solver's full penalty on the first frame - the "explodes on frame 1" scene - which
objects_overlap could find only one named pair at a time.

THE DATA PATH. Rigid bodies: the scene's RigidBodyWorld (scene.rigidbody_world), its collection holding the bodies,
each object's rigid_body (type ACTIVE or PASSIVE); the simulation is stepped from its point cache's first frame by
scene.frame_set, frame after frame, and each body's evaluated matrix_world read after each step. Cloth: the object's
CLOTH modifier and its point cache, stepped the same way; the evaluated mesh's vertices read through
ops_physics._world_positions (world space, metres) for the speed, and in the object's own space for the write.

SETTLED IS A SPEED, NOT A POSITION. A simulation is deterministic only per build, so a rest pose is judged by
how still it is, never by where it lands. The op stops when the fastest point has moved slower than settleSpeed (m/s, world
metres at the scene's fps) for settleFrames frames running, and reports the speed it stopped at; for a rigid body the
points are its bounding box's eight corners, so a body still turning on the spot is not still. The defaults (0.05 m/s
for 5 frames for bodies, 3 for cloth) are a design choice: under a millimetre a frame at 24 fps, below what reads as
motion.

WHAT A FRAME CHANGE STEPS. Every other live simulation in the view layer steps with it (ops_common.live_simulations,
the rule every frame-moving op here follows): any but the one being settled is refused unless allowSimulation is true.

THE SCENE IS LEFT ON THE CACHE'S FIRST FRAME, where the settled pose is now the starting one: going back to a frame
past it would step the simulation again.
"""
import math
import time

import bpy
from mathutils import Vector

from .ops_common import (MifOpError, get_object, live_simulations, reject_unknown, rnd, take, take_bool, take_float,
                         take_int)
from .ops_physics import _world_positions

_CHANGED = "NOTHING was changed."
_MEASURED = "NOTHING was measured."


def _fps(sc):
    return float(sc.render.fps) / float(sc.render.fps_base or 1.0)


def _metres(sc):
    return float(getattr(sc.unit_settings, "scale_length", 1.0) or 1.0)


def _positive(params, key, default, lo, hi, tail):
    v = take_float(params, key, default=default)
    if not (lo < v <= hi):
        raise MifOpError("%s is above %g and at most %g, not %r. %s" % (key, lo, hi, v, tail))
    return v


def _whole(params, key, default, lo, hi, tail):
    v = take_int(params, key, default=default)
    if not lo <= v <= hi:
        raise MifOpError("%s is %d-%d, not %d. %s" % (key, lo, hi, v, tail))
    return v


def _other_sims(sc, frames, keep, allow, what, tail):
    """Refuse when moving to `frames` steps a live simulation that `keep(row)` does not claim, unless allow."""
    rows, colliders, _gn = live_simulations(frames, sc)
    others = [r for r in rows if not keep(r)]
    if others and not allow:
        raise MifOpError("%s steps the scene frame by frame, and that would also step %d other live simulation(s): %s. "
                         "Bake them (bake_physics), take them out of the depsgraph (hide_viewport, or the modifier's "
                         "show_viewport off), or pass allowSimulation=true. %s"
                         % (what, len(others), "; ".join("%s%s (%s)" % (r["object"] + " / " if r["object"] else "",
                                                                        r["modifier"], r["type"]) for r in others), tail))
    return others, colliders


def _rigid_world(sc, tail):
    rbw = getattr(sc, "rigidbody_world", None)
    if rbw is None or rbw.collection is None:
        raise MifOpError("scene '%s' has no rigid body world - add_rigid_body makes one. %s" % (sc.name, tail))
    return rbw


def _bodies(rbw):
    return [o for o in rbw.collection.objects if getattr(o, "rigid_body", None) is not None]


# -------------------------------------------------------------------------------------- rigid_body_overlap_report

RIGID_BODY_OVERLAP_REPORT_PARAMS = ("objects", "tolerance", "includePassivePairs", "listLimit", "maxPairs")


def _aabb(obj):
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return [min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]


def _boxes_meet(a, b, pad):
    return all(a[0][i] - pad <= b[1][i] and b[0][i] - pad <= a[1][i] for i in range(3))


def op_rigid_body_overlap_report(params):
    """The rigid bodies that start inside each other: every pair in the scene's rigid body world whose geometry
    intersects or contains the other at the current frame, by objects_overlap's verdict. Read-only.

    params:
      objects [str]            only pairs with at least one of these bodies (default every body)
      tolerance (float)        objects_overlap's: how deep a point must be to count as inside (default 1e-5)
      includePassivePairs (bool) default false: two PASSIVE bodies never push each other, so their pairs are skipped
      maxPairs (int)           at most this many pairs whose boxes meet are tested (default 2000)
      listLimit (int)          pairs listed (default 100)
    Reply: bodies, pairsTested, boxPairs, overlapping [{a, b, verdict, aType, bType, aShape, bShape,
    samplesInsideOther}], touching (pairs whose surfaces meet with no shared volume: resting contact, listed by name),
    counts per verdict, frame and the cache's first frame - the simulation starts from that frame's positions.
    """
    reject_unknown(params, RIGID_BODY_OVERLAP_REPORT_PARAMS, "rigid_body_overlap_report")
    tail = _MEASURED
    from .ops_query import op_objects_overlap       # the verdict is objects_overlap's own, not a second copy of it
    sc = bpy.context.scene
    rbw = _rigid_world(sc, tail)
    tol = take_float(params, "tolerance", default=1e-5)
    if not (math.isfinite(tol) and tol >= 0.0):
        raise MifOpError("tolerance is 0 or more, not %r. %s" % (tol, tail))
    passive_pairs = take_bool(params, "includePassivePairs", default=False)
    max_pairs = _whole(params, "maxPairs", 2000, 1, 100000, tail)
    limit = _whole(params, "listLimit", 100, 1, 10000, tail)
    bodies = _bodies(rbw)
    meshes = [o for o in bodies if o.type == "MESH" and len(o.data.polygons)]
    skipped = sorted(o.name for o in bodies if o not in meshes)
    focus = params.get("objects")
    if focus is not None:
        if not isinstance(focus, (list, tuple)) or not focus or not all(isinstance(n, str) for n in focus):
            raise MifOpError("objects is a list of rigid body names, not %r. %s" % (focus, tail))
        names = {o.name for o in meshes}
        bad = [n for n in focus if n not in names]
        if bad:
            raise MifOpError("%s %s not a mesh rigid body in the world. Bodies: %s. %s"
                             % (", ".join(bad), "is" if len(bad) == 1 else "are",
                                ", ".join(sorted(names)[:25]), tail))
        focus = set(focus)
    bpy.context.view_layer.update()
    boxes = {o.name: _aabb(o) for o in meshes}
    pad = max(tol, max((float(o.rigid_body.collision_margin) for o in meshes), default=0.0))
    cand, passive_skipped = [], 0
    for i, a in enumerate(meshes):
        for b in meshes[i + 1:]:
            if focus is not None and a.name not in focus and b.name not in focus:
                continue
            if not _boxes_meet(boxes[a.name], boxes[b.name], pad):
                continue
            if not passive_pairs and a.rigid_body.type == "PASSIVE" and b.rigid_body.type == "PASSIVE":
                passive_skipped += 1
                continue
            cand.append((a, b))
    if len(cand) > max_pairs:
        raise MifOpError("%d pairs of bodies have boxes that meet, over maxPairs %d - pass objects to look at fewer, or "
                         "raise maxPairs. %s" % (len(cand), max_pairs, tail))
    counts, overlapping, touching = {}, [], []
    for a, b in cand:
        r = op_objects_overlap({"a": a.name, "b": b.name, "tolerance": tol})
        verdict = r.get("verdict")
        counts[verdict] = counts.get(verdict, 0) + 1
        if verdict in ("INTERSECTING", "A_INSIDE_B", "B_INSIDE_A"):
            overlapping.append({"a": a.name, "b": b.name, "verdict": verdict, "aType": a.rigid_body.type,
                                "bType": b.rigid_body.type, "aShape": a.rigid_body.collision_shape,
                                "bShape": b.rigid_body.collision_shape,
                                "samplesInsideOther": r.get("samplesInsideOther")})
        elif verdict == "TOUCHING":
            touching.append([a.name, b.name])
    start = int(rbw.point_cache.frame_start)
    out = {"bodies": len(meshes), "skipped": skipped, "boxPairs": len(cand) + passive_skipped,
           "pairsTested": len(cand), "passivePairsSkipped": passive_skipped, "counts": counts,
           "overlapping": overlapping[:limit], "overlapCount": len(overlapping),
           "overlappingTruncated": len(overlapping) > limit, "touching": touching[:limit],
           "frame": int(sc.frame_current), "cacheFrameStart": start, "clean": not overlapping}
    if int(sc.frame_current) != start:
        out["frameNote"] = ("measured at frame %d; the simulation starts from the positions at its cache's first frame "
                            "(%d) - move there to check what it starts from" % (sc.frame_current, start))
    if overlapping:
        out["note"] = ("bodies that start inside each other are pushed apart at the solver's full force on the first "
                       "frames; move them apart, or let rigid_body_settle drop them from clear positions")
    if any(o.rigid_body.collision_shape not in ("MESH", "CONVEX_HULL") for o in meshes):
        out["shapeNote"] = ("the test is on each body's mesh; a BOX, SPHERE, CAPSULE, CYLINDER or CONE collision shape "
                            "is the solver's own primitive around it, which can meet where the meshes do not")
    return out


# ------------------------------------------------------------------------------------------------ rigid_body_settle

RIGID_BODY_SETTLE_PARAMS = ("objects", "maxFrames", "settleSpeed", "settleFrames", "maxSeconds", "apply",
                            "allowSimulation")


def _corners(obj, deps):
    ev = obj.evaluated_get(deps)
    mw = ev.matrix_world
    return [mw @ Vector(c) for c in obj.bound_box], ev.matrix_world.copy()


def op_rigid_body_settle(params):
    """Step the rigid body world from its first frame until the bodies come to rest, and keep the rest pose as their
    transforms - rocks dropped onto a slope, props into a crate.

    params:
      objects [str]        the ACTIVE bodies measured and written (default every ACTIVE body in the world); every
                           body still simulates
      maxFrames (int)      1-5000 frames stepped at most (default 250)
      settleSpeed (float)  m/s: the fastest corner of every measured body under this ... (default 0.05)
      settleFrames (int)   ... for this many frames running (default 5)
      maxSeconds (float)   at most 600 (default 60): the call holds Blender's one socket
      apply (bool)         default true: write each body's settled world transform as its own (the body stays a rigid
                           body, now starting at rest); false measures only
      allowSimulation (bool) step other live simulations too (refused otherwise)
    Refused, nothing changed: no rigid body world or a disabled one, a baked world cache (free it first: bake_physics
    clear), a name that is not an ACTIVE body in the world, other live simulations without allowSimulation.
    Reply: settled, stoppedBecause (settled | maxFrames | maxSeconds | notFinite), settledFrame, framesStepped, the
    last frame's fastest corner speed, peakSpeed, and per body the settled location, rotation (Euler XYZ degrees) and
    how far it moved; written true when the transforms were written.
    """
    reject_unknown(params, RIGID_BODY_SETTLE_PARAMS, "rigid_body_settle")
    tail = _CHANGED
    sc = bpy.context.scene
    rbw = _rigid_world(sc, tail)
    if not rbw.enabled:
        raise MifOpError("the rigid body world of '%s' is disabled (set_physics_world enabled true). %s" % (sc.name, tail))
    if rbw.point_cache.is_baked:
        raise MifOpError("the rigid body world's cache is baked, so stepping replays the bake instead of simulating - "
                         "free it first (bake_physics clear true). %s" % tail)
    max_frames = _whole(params, "maxFrames", 250, 1, 5000, tail)
    speed_lim = _positive(params, "settleSpeed", 0.05, 0.0, 1000.0, tail)
    need = _whole(params, "settleFrames", 5, 1, 1000, tail)
    max_s = _positive(params, "maxSeconds", 60.0, 0.0, 600.0, tail)
    apply = take_bool(params, "apply", default=True)
    allow = take_bool(params, "allowSimulation", default=False)
    bodies = _bodies(rbw)
    active = [o for o in bodies if o.rigid_body.type == "ACTIVE"]
    names = params.get("objects")
    if names is not None:
        if not isinstance(names, (list, tuple)) or not names or not all(isinstance(n, str) for n in names):
            raise MifOpError("objects is a list of rigid body names, not %r. %s" % (names, tail))
        by = {o.name: o for o in active}
        bad = [n for n in names if n not in by]
        if bad:
            raise MifOpError("%s %s not an ACTIVE rigid body in the world (ACTIVE: %s). %s"
                             % (", ".join(bad), "is" if len(bad) == 1 else "are",
                                ", ".join(sorted(by)[:25]) or "none", tail))
        measured = [by[n] for n in names]
    else:
        measured = active
    if not measured:
        raise MifOpError("the rigid body world has no ACTIVE body to settle. %s" % tail)
    start = int(rbw.point_cache.frame_start)
    last_frame = start + max_frames
    others, _colliders = _other_sims(sc, [last_frame], lambda r: r["type"] == "RIGID_BODY", allow,
                                     "rigid_body_settle", tail)
    fps, mpu = _fps(sc), _metres(sc)
    frame_before = int(sc.frame_current)
    sc.frame_set(start)
    deps = bpy.context.evaluated_depsgraph_get()
    begin = {o.name: _corners(o, deps) for o in measured}
    prev = {n: c for n, (c, _m) in begin.items()}
    still, stopped, settled_at, rows_speed, peak = 0, "maxFrames", None, [], 0.0
    t0 = time.time()
    frame = start
    final = None
    for frame in range(start + 1, last_frame + 1):
        if time.time() - t0 > max_s:
            stopped = "maxSeconds"
            frame -= 1
            break
        sc.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        fastest, finite = 0.0, True
        now = {}
        for o in measured:
            corners, mw = _corners(o, deps)
            now[o.name] = (corners, mw)
            for a, b in zip(prev[o.name], corners):
                if not all(math.isfinite(x) for x in b):
                    finite = False
                fastest = max(fastest, (b - a).length * fps * mpu)
        prev = {n: c for n, (c, _m) in now.items()}
        final = now
        rows_speed.append(round(fastest, 6))
        peak = max(peak, fastest)
        if not finite:
            stopped = "notFinite"
            break
        still = still + 1 if fastest < speed_lim else 0
        if still >= need:
            stopped, settled_at = "settled", frame
            break
    settled = stopped == "settled"
    final = final or {o.name: begin[o.name] for o in measured}
    out = {"stoppedBecause": stopped, "settled": settled, "settledFrame": settled_at, "cacheFrameStart": start,
           "framesStepped": len(rows_speed), "lastSpeed": rows_speed[-1] if rows_speed else None,
           "peakSpeed": round(peak, 6), "settleSpeed": speed_lim, "settleFrames": need,
           "speeds": rows_speed[-60:], "elapsedSeconds": round(time.time() - t0, 3), "frameBefore": frame_before}
    if others:
        out["simulationsStepped"] = others
    body_rows = []
    for o in measured:
        mw = final[o.name][1]
        m0 = begin[o.name][1]
        loc, rot = mw.to_translation(), mw.to_euler("XYZ")
        body_rows.append({"name": o.name, "location": rnd(loc, 6), "rotationDeg": [round(math.degrees(a), 4) for a in rot],
                          "movedM": round((loc - m0.to_translation()).length * mpu, 6),
                          "finite": all(math.isfinite(x) for row in mw for x in row)})
    out["bodies"] = body_rows
    # back to the first frame - the simulation resets there - and only then the rest pose written over the start
    sc.frame_set(start)
    write = apply and settled
    if write:
        for o in measured:
            o.matrix_world = final[o.name][1]
        # A WORLD SETTING WRITTEN ONTO ITSELF resets the cache for every body (bake_physics measured it: a body moved
        # after the cache was made stayed put until a world setting was written), so the next play starts at rest.
        rbw.substeps_per_frame = rbw.substeps_per_frame
        bpy.context.view_layer.update()
        for row, o in zip(body_rows, measured):
            row["written"] = rnd(o.matrix_world.to_translation(), 6)
    out["written"] = write
    out["frame"] = int(sc.frame_current)
    if apply and not settled:
        out["note"] = ("not written: the bodies did not come to rest (%s) - raise maxFrames, or lower the drop" % stopped)
    elif write:
        out["note"] = ("the rest pose is each body's transform now, at the cache's first frame %d; the bodies are still "
                       "rigid bodies and start from it" % start)
    return out


# ------------------------------------------------------------------------------------------------------ cloth_settle

CLOTH_SETTLE_PARAMS = ("object", "name", "maxFrames", "settleSpeed", "settleFrames", "maxSpeed", "maxSeconds",
                       "result", "shapeKey", "keepCloth", "allowSimulation", "writeAtEnd")


def _local_positions(obj, deps):
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    try:
        return [v.co.copy() for v in me.vertices]
    finally:
        ev.to_mesh_clear()


def op_cloth_settle(params):
    """Step a cloth from its cache's first frame until it comes to rest, and keep the draped shape as the mesh or a
    shape key - a tablecloth on a table, a blanket over a sofa.

    params:
      object (str)         required, a mesh with a CLOTH modifier
      maxFrames (int)      1-2000 (default 120)
      settleSpeed (float)  m/s: the fastest vertex under this ... (default 0.05)
      settleFrames (int)   ... for this many frames running (default 3)
      maxSpeed (float)     m/s: a vertex faster than this is a cloth running away - stopped and nothing written
                           (default 50)
      maxSeconds (float)   at most 600 (default 60)
      result (str)         MESH (default): the mesh's vertices become the draped shape; SHAPE_KEY: a new shape key
                           holds it (value 1), the mesh untouched
      shapeKey (str)       SHAPE_KEY's name (default "Settled")
      keepCloth (bool)     default false: the cloth modifier is removed after the write, as applying it would; true
                           keeps it (it then starts from the draped shape)
      allowSimulation (bool) step other live simulations too (refused otherwise)
      writeAtEnd (bool)    default false: a cloth still moving at maxFrames is written as it is at that frame (a
                           pinned settle run for a fixed number of frames); a runaway or non-finite cloth never is
    The modifiers after the cloth are switched off while it steps and put back; a modifier before it that changes the
    vertex count is refused. Refused, nothing changed: no CLOTH modifier, MESH on a mesh with shape keys (use
    SHAPE_KEY), a shapeKey name the mesh has, other live simulations without allowSimulation.
    Reply: settled, stoppedBecause (settled | maxFrames | maxSeconds | maxSpeed | notFinite), settledFrame,
    framesStepped, lastSpeed, peakSpeed, verticesWritten, maxMoveM, the world box before and after, written.
    """
    reject_unknown(params, CLOTH_SETTLE_PARAMS, "cloth_settle")
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    mods = list(obj.modifiers)
    cloth = next((m for m in mods if m.type == "CLOTH"), None)
    if cloth is None:
        raise MifOpError("'%s' has no CLOTH modifier - add_cloth adds one. %s" % (obj.name, tail))
    sc = bpy.context.scene
    max_frames = _whole(params, "maxFrames", 120, 1, 2000, tail)
    speed_lim = _positive(params, "settleSpeed", 0.05, 0.0, 1000.0, tail)
    need = _whole(params, "settleFrames", 3, 1, 1000, tail)
    runaway = _positive(params, "maxSpeed", 50.0, 0.0, 1e6, tail)
    max_s = _positive(params, "maxSeconds", 60.0, 0.0, 600.0, tail)
    result = str(take(params, "result", default="MESH", kind=str)).upper()
    if result not in ("MESH", "SHAPE_KEY"):
        raise MifOpError("result is MESH or SHAPE_KEY, not %r. %s" % (result, tail))
    key_name = take(params, "shapeKey", kind=str)
    if key_name is not None and result != "SHAPE_KEY":
        raise MifOpError("shapeKey names the key result SHAPE_KEY writes - give result SHAPE_KEY with it. %s" % tail)
    key_name = key_name or "Settled"
    keys = obj.data.shape_keys
    if result == "MESH" and keys is not None and len(keys.key_blocks):
        raise MifOpError("'%s' has shape keys, and writing the mesh under them would leave every key holding the old "
                         "shape - use result SHAPE_KEY. %s" % (obj.name, tail))
    if result == "SHAPE_KEY" and keys is not None and keys.key_blocks.get(key_name) is not None:
        raise MifOpError("'%s' already has a shape key '%s' - give another shapeKey. %s" % (obj.name, key_name, tail))
    keep = take_bool(params, "keepCloth", default=False)
    write_end = take_bool(params, "writeAtEnd", default=False)
    allow = take_bool(params, "allowSimulation", default=False)
    pc = cloth.point_cache
    start = int(pc.frame_start)
    last_frame = start + max_frames
    others, _colliders = _other_sims(sc, [last_frame],
                                     lambda r: r["object"] == obj.name and r["modifier"] == cloth.name, allow,
                                     "cloth_settle", tail)
    import numpy as np                              # after the guards, as step_simulation does
    fps = _fps(sc)
    n_base = len(obj.data.vertices)
    after_cloth = mods[mods.index(cloth) + 1:]
    switched = [m for m in after_cloth if m.show_viewport]
    frame_before = int(sc.frame_current)
    box_before = None
    stopped, settled_at, speeds, peak, still = "maxFrames", None, [], 0.0, 0
    local = None
    t0 = time.time()
    try:
        for m in switched:
            m.show_viewport = False
        sc.frame_set(start)
        deps = bpy.context.evaluated_depsgraph_get()
        prev = _world_positions(obj, deps)
        if len(prev) != n_base:
            raise MifOpError("a modifier before the cloth on '%s' changes its vertex count (%d evaluated, %d in the mesh), "
                             "so the draped shape cannot be written back vertex for vertex - apply it first. The scene is on the cloth "
                             "cache's first frame. %s" % (obj.name, len(prev), n_base, tail))
        box_before = [rnd(prev.min(axis=0), 6), rnd(prev.max(axis=0), 6)]
        for frame in range(start + 1, last_frame + 1):
            if time.time() - t0 > max_s:
                stopped = "maxSeconds"
                break
            sc.frame_set(frame)
            deps = bpy.context.evaluated_depsgraph_get()
            pos = _world_positions(obj, deps)
            if not np.isfinite(pos).all():
                stopped = "notFinite"
                break
            fastest = float(np.linalg.norm(pos - prev, axis=1).max()) * fps if len(pos) else 0.0
            prev = pos
            speeds.append(round(fastest, 6))
            peak = max(peak, fastest)
            if fastest > runaway:
                stopped = "maxSpeed"
                break
            still = still + 1 if fastest < speed_lim else 0
            if still >= need:
                stopped, settled_at = "settled", frame
                local = _local_positions(obj, deps)
                break
        if stopped == "maxFrames" and write_end and speeds:
            local = _local_positions(obj, deps)
        box_after = [rnd(prev.min(axis=0), 6), rnd(prev.max(axis=0), 6)]
    finally:
        for m in switched:
            m.show_viewport = True
    settled = stopped == "settled"
    out = {"object": obj.name, "modifier": cloth.name, "stoppedBecause": stopped, "settled": settled,
           "settledFrame": settled_at, "cacheFrameStart": start, "framesStepped": len(speeds),
           "lastSpeed": speeds[-1] if speeds else None, "peakSpeed": round(peak, 6), "settleSpeed": speed_lim,
           "settleFrames": need, "speeds": speeds[-60:], "elapsedSeconds": round(time.time() - t0, 3),
           "boxBefore": box_before, "boxAfter": box_after, "frameBefore": frame_before,
           "modifiersPaused": [m.name for m in switched]}
    if others:
        out["simulationsStepped"] = others
    sc.frame_set(start)
    written = False
    if (settled or (write_end and stopped == "maxFrames")) and local is not None:
        me = obj.data
        base = [v.co.copy() for v in me.vertices]
        mw = obj.matrix_world
        move = max(((mw @ a - mw @ b).length for a, b in zip(base, local)), default=0.0)
        if result == "MESH":
            for v, co in zip(me.vertices, local):
                v.co = co
            me.update()
        else:
            if me.shape_keys is None:
                obj.shape_key_add(name="Basis", from_mix=False)
            kb = obj.shape_key_add(name=key_name, from_mix=False)
            for p, co in zip(kb.data, local):
                p.co = co
            kb.value = 1.0
            out["shapeKey"] = kb.name
        if not keep:
            obj.modifiers.remove(cloth)
        bpy.context.view_layer.update()
        written = True
        out.update({"verticesWritten": len(local), "maxMoveM": round(move * _metres(sc), 6), "result": result,
                    "clothKept": keep})
    out["written"] = written
    out["frame"] = int(sc.frame_current)
    if not settled:
        out["note"] = ("written at maxFrames, still moving (writeAtEnd)" if written else
                       "not written: the cloth did not come to rest (%s)" % stopped)
    return out


OPS = {
    "rigid_body_overlap_report": op_rigid_body_overlap_report,
    "rigid_body_settle": op_rigid_body_settle,
    "cloth_settle": op_cloth_settle,
}
