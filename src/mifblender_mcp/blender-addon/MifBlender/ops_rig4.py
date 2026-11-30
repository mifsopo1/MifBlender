"""MifBlender ops: an armature split in two, bones split into a chain and turned end for end, a constrained pose made the
pose itself, vertex groups ordered and folded together, bones laid along a curve, an armature grown from a Skin
modifier, an IK pole angle solved and every IK chain reported (2026-11-29). Also the helpers behind three Extends:
set_bone_properties ik (a pose bone's own IK locks, limits, stiffness and stretch), rename_bones sides (side names from
where each head sits, or flipped) and the IK fields list_bones does not read.

WHAT THIS IS FOR. A rig arrives as one armature and the engine wants the weapon bones on their own; a long bone wants
more joints; a chain built tail-first wants turning round; a pose an IK or a Copy Rotation holds has to become plain
channels before the constraint goes; an engine's skin palette is read in vertex-group order; a twist bone is folded
into its parent before export; a tail or a cable wants bones along its curve with a Spline IK; a Skin modifier sketch
wants the armature Blender can grow from it; an IK chain with a pole flips until its pole angle is right, and a rig
with ten chains needs every one of them read at once.

DATA PATH AND UNITS. Bones are edited as Blender's own Edit Mode does it - armature.separate, armature.subdivide,
armature.switch_direction and object.skin_armature_create run on the bones selected here, the armature the only object
selected (an armature left selected beside it would enter Edit Mode with it and lose its own selected bones), and the
mode is put back after. Bone positions are in the ARMATURE's space (what Edit Mode shows, head_local / tail_local);
curve points and IK reach are world space; angles in and out are degrees. A pose is read from pose.bones after a
view-layer update - Blender writes the evaluated pose, constraints included, back onto the original's pose bones.
Vertex weights are read and written on the base mesh (VertexGroup.add / weight), never the evaluated one.
"""
import math

import bpy
from mathutils import Matrix

from .ops_common import (MifOpError, assign_id_name, finite_float, finite_floats, get_object, reject_unknown,
                         require_editable, rnd, select_only, selection_restore, selection_snapshot, take, take_bool,
                         take_float, take_int)

_TAIL = "NOTHING was changed."
_READ_TAIL = "NOTHING was measured."
_LIST_DEFAULT = 50      # design choice: rows listed per list; counts are always the whole number
_LIST_CAP = 1000
_NAME_LIMIT = 63        # Blender cuts a bone or object name at 63 bytes before 5.0 (ops_rig _ID_NAME_LIMIT)
_POS_TOL = 1e-5         # design choice: a read-back position within 10 micro-units is the one written


def _r(v, places=6):
    return round(float(v), places)


def _limit(params, tail):
    n = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if n < 0 or n > _LIST_CAP:
        raise MifOpError("listLimit must be 0 to %d, got %d. %s" % (_LIST_CAP, n, tail))
    return n


def _names_list(raw, key, tail, minimum=1):
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or len(raw) < minimum or any(not isinstance(n, str) or not n for n in raw):
        raise MifOpError("%s is a list of at least %d name(s). %s" % (key, minimum, tail))
    if len(set(raw)) != len(raw):
        raise MifOpError("%s names something twice. %s" % (key, tail))
    return raw


def _armature(name, tail, what="changed"):
    obj = get_object(name)
    if obj.type != "ARMATURE":
        raise MifOpError("'%s' is a %s, not an ARMATURE. %s" % (obj.name, obj.type, tail))
    if what:
        require_editable(obj, what)
    return obj


def _mode_ok(obj, tail, modes=("OBJECT", "POSE")):
    """Edit-bone work switches the armature into Edit Mode and back; refused while anything else is in an editor."""
    cur = bpy.context.mode
    if obj.mode not in modes or (cur not in ("OBJECT", "POSE")):
        held = bpy.context.object.name if bpy.context.object is not None else "?"
        raise MifOpError("Blender is in %s mode (on '%s'); leave it first - the bones are edited from Object or Pose "
                         "Mode. %s" % (cur, held, tail))
    if obj.hide_get() or obj.hide_viewport:
        raise MifOpError("'%s' is hidden, and Blender cannot enter Edit Mode on a hidden object. Show it first. %s"
                         % (obj.name, tail))
    if obj.name not in bpy.context.view_layer.objects:
        raise MifOpError("'%s' is not in the active view layer, so it cannot enter Edit Mode. %s" % (obj.name, tail))


def _missing_bones(obj, names, tail):
    missing = [n for n in names if obj.data.bones.get(n) is None]
    if missing:
        raise MifOpError("'%s' has no bone %s (it has %d: %s). %s"
                         % (obj.name, ", ".join(repr(n) for n in missing[:10]), len(obj.data.bones),
                            ", ".join(b.name for b in list(obj.data.bones)[:20]), tail))


class _EditBones:
    """The armature alone selected and active, in Edit Mode for the block; its mode and the selection put back after.
    `select` names the bones selected (head, tail and body), every other bone deselected."""

    def __init__(self, obj, select=None):
        self.obj, self.select = obj, select

    def __enter__(self):
        self.snap = selection_snapshot()
        self.mode = self.obj.mode
        select_only([self.obj])
        bpy.ops.object.mode_set(mode="EDIT")
        ebs = self.obj.data.edit_bones
        if self.select is not None:
            want = set(self.select)
            for eb in ebs:
                s = eb.name in want
                eb.select = eb.select_head = eb.select_tail = s
            first = next((ebs[n] for n in self.select if ebs.get(n) is not None), None)
            ebs.active = first
        return ebs

    def __exit__(self, *_exc):
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError:
            pass
        if self.mode == "POSE":
            try:
                bpy.context.view_layer.objects.active = self.obj
                bpy.ops.object.mode_set(mode="POSE")
            except RuntimeError:
                pass
        selection_restore(self.snap)
        return False


def _bone_row(b):
    return {"name": b.name, "parent": b.parent.name if b.parent else None, "head": rnd(b.head_local),
            "tail": rnd(b.tail_local), "length": _r(b.length), "connected": bool(b.use_connect),
            "useDeform": bool(b.use_deform)}


def _skinned_meshes(obj):
    return [m for m in bpy.data.objects if m.type == "MESH"
            and any(md.type == "ARMATURE" and md.object is obj for md in m.modifiers)]


def _rest_warning(obj, meshes):
    if not meshes:
        return None
    return ("%d mesh(es) skinned to '%s' deform from the rest as it was before this call - their Armature modifier now "
            "reads a different rest: %s. Re-bind their weights, or apply their Armature modifier first."
            % (len(meshes), obj.name, ", ".join(m.name for m in meshes[:10])))


# ------------------------------------------------------------------------------------------------ separate_armature

SEPARATE_ARMATURE_PARAMS = ("object", "bones", "descendants", "name")


def op_separate_armature(params):
    """Move bones (with their descendants, by default) out of an armature into a new armature object - Blender's
    Separate Bones - and say what the move cut: the moved bones that lost their parent, the objects parented to a moved
    bone, and the skinned meshes whose groups now name a bone their armature no longer has."""
    reject_unknown(params, SEPARATE_ARMATURE_PARAMS, "separate_armature")
    tail = _TAIL
    obj = _armature(take(params, "object", required=True, kind=str), tail, "separate the bones of")
    names = _names_list(params.get("bones"), "bones", tail)
    _missing_bones(obj, names, tail)
    with_desc = take_bool(params, "descendants", default=True)
    wanted = take(params, "name", default="%s_part" % obj.name, kind=str)
    if not wanted or not wanted.strip() or len(wanted.encode("utf-8")) > _NAME_LIMIT:
        raise MifOpError("name is the new armature's name, 1-%d bytes, got %r. %s" % (_NAME_LIMIT, wanted, tail))
    if obj.data.users > 1:
        raise MifOpError("'%s' shares its armature data '%s' with %d other object(s); separating bones edits that "
                         "data for every one of them. Make it single-user first. %s"
                         % (obj.name, obj.data.name, obj.data.users - 1, tail))
    _mode_ok(obj, tail)
    data = obj.data
    moving = list(names)
    if with_desc:
        seen = set(moving)
        for n in names:
            for c in data.bones[n].children_recursive:
                if c.name not in seen:
                    seen.add(c.name)
                    moving.append(c.name)
    if len(moving) >= len(data.bones):
        raise MifOpError("that moves every bone of '%s' (%d), which leaves it an empty armature - duplicate the "
                         "object instead. %s" % (obj.name, len(data.bones), tail))
    moved_set = set(moving)
    cut = sorted(n for n in moving if data.bones[n].parent is not None and data.bones[n].parent.name not in moved_set)
    left_cut = sorted(b.name for b in data.bones if b.name not in moved_set and b.parent is not None
                      and b.parent.name in moved_set)
    deform_moved = {n for n in moving if data.bones[n].use_deform}
    meshes = _skinned_meshes(obj)
    groups_hit = {}
    for m in meshes:
        hit = sorted(g.name for g in m.vertex_groups if g.name in deform_moved)
        if hit:
            groups_hit[m.name] = hit
    children = [o for o in bpy.data.objects if o.parent is obj and o.parent_type == "BONE" and o.parent_bone in moved_set]
    before = set(bpy.data.objects.keys())
    with _EditBones(obj, select=moving):
        res = bpy.ops.armature.separate()
    new = [bpy.data.objects[n] for n in bpy.data.objects.keys() if n not in before]
    if "FINISHED" not in res or len(new) != 1 or new[0].type != "ARMATURE":
        raise MifOpError("Blender's Separate Bones answered %s and made %d object(s) (%s) - expected one armature."
                         % (sorted(res), len(new), ", ".join(o.name for o in new)))
    part = new[0]
    got = assign_id_name(part, wanted, bpy.data.objects)
    assign_id_name(part.data, wanted, bpy.data.armatures)
    left_names = [b.name for b in data.bones]
    part_names = [b.name for b in part.data.bones]
    lost = sorted(moved_set - set(part_names))
    stayed = sorted(moved_set & set(left_names))
    if lost or stayed:
        raise MifOpError("after the separate, %s are not on '%s' and %s are still on '%s'."
                         % (lost[:10], part.name, stayed[:10], obj.name))
    moved_world = max(abs(a - b) for ra, rb in zip(obj.matrix_world, part.matrix_world) for a, b in zip(ra, rb))
    out = {"object": obj.name, "newObject": part.name, "requestedName": wanted, "nameWasSuffixed": got != wanted,
           "newData": part.data.name, "moved": moving, "movedCount": len(moving),
           "bonesAfter": {obj.name: len(left_names), part.name: len(part_names)},
           "parentsCut": cut, "parentsCutOnOriginal": left_cut,
           "transformMatches": moved_world < 1e-6,
           "childObjects": [{"object": o.name, "parent": o.parent.name if o.parent else None,
                             "parentBone": o.parent_bone} for o in children],
           "skinnedMeshesOnMovedBones": [{"mesh": m, "groups": g} for m, g in sorted(groups_hit.items())]}
    if cut:
        out["parentsCutNote"] = ("moved bone(s) whose parent stayed are roots of '%s' now: %s"
                                 % (part.name, ", ".join(cut[:10])))
    if groups_hit:
        out["skinNote"] = ("these meshes' Armature modifier still reads '%s', which no longer has the moved bones - "
                           "the vertices in those groups stop following them. Add an Armature modifier for '%s' "
                           "(add_modifier ARMATURE) to keep them moving." % (obj.name, part.name))
    return out


# ------------------------------------------------------------------------------------------------- subdivide_bones

SUBDIVIDE_BONES_PARAMS = ("object", "bones", "cuts", "weights")
_SPLIT_MODES = ("KEEP", "SPLIT")


def _split_weights(obj, meshes, chains, rest):
    """Each skinned mesh's group named after a subdivided bone shared over its segments: a vertex's weight w goes to the
    two segments whose middles it lies between along the old bone, linearly (a tent), so the sum stays w."""
    out = []
    iw = obj.matrix_world.inverted()
    for m in meshes:
        mw = m.matrix_world
        for bone, segs in chains.items():
            g = m.vertex_groups.get(bone)
            if g is None:
                continue
            h, t = rest[bone]
            axis = t - h
            ll = axis.length_squared
            n = len(segs)
            gi = g.index
            plan = {}
            for v in m.data.vertices:
                w = next((e.weight for e in v.groups if e.group == gi), None)
                if w is None:
                    continue
                p = iw @ (mw @ v.co)
                s = 0.0 if ll <= 0.0 else max(0.0, min(1.0, (p - h).dot(axis) / ll))
                x = s * n - 0.5
                if x <= 0.0:
                    parts = {0: w}
                elif x >= n - 1:
                    parts = {n - 1: w}
                else:
                    k = int(math.floor(x))
                    f = x - k
                    parts = {k: w * (1.0 - f), k + 1: w * f}
                plan[v.index] = parts
            groups = [g] + [m.vertex_groups.get(s) or m.vertex_groups.new(name=s) for s in segs[1:]]
            for vi, parts in plan.items():
                for k, grp in enumerate(groups):
                    val = parts.get(k, 0.0)
                    if val > 0.0:
                        grp.add([vi], val, "REPLACE")
                    elif k == 0:
                        grp.remove([vi])
            worst, counts = 0.0, {s: 0 for s in segs}
            for vi, parts in plan.items():
                total = 0.0
                for k, grp in enumerate(groups):
                    try:
                        wv = grp.weight(vi)
                    except RuntimeError:
                        continue
                    total += wv
                    if wv > 0.0:
                        counts[segs[k]] += 1
                worst = max(worst, abs(total - sum(parts.values())))
            out.append({"mesh": m.name, "group": bone, "vertices": len(plan), "verticesPerSegment": counts,
                        "maxSumError": _r(worst, 7)})
    return out


def op_subdivide_bones(params):
    """Split bones into equal connected segments along themselves - Blender's Subdivide on armature bones - each bone's
    name kept on its first segment, its children moved onto the last; optionally share each skinned mesh's weights out
    over the segments by where each vertex lies along the old bone."""
    reject_unknown(params, SUBDIVIDE_BONES_PARAMS, "subdivide_bones")
    tail = _TAIL
    obj = _armature(take(params, "object", required=True, kind=str), tail, "subdivide the bones of")
    names = _names_list(params.get("bones"), "bones", tail)
    _missing_bones(obj, names, tail)
    cuts = take_int(params, "cuts", default=1)
    if not 1 <= cuts <= 64:
        raise MifOpError("cuts is 1-64 (a bone becomes cuts + 1 segments), got %d. %s" % (cuts, tail))
    mode = str(take(params, "weights", default="KEEP", kind=str)).upper()
    if mode not in _SPLIT_MODES:
        raise MifOpError("weights is KEEP (the bone's group stays on its first segment) or SPLIT, got %r. %s"
                         % (params.get("weights"), tail))
    if obj.data.users > 1:
        raise MifOpError("'%s' shares its armature data with %d other object(s). %s" % (obj.name, obj.data.users - 1,
                                                                                       tail))
    _mode_ok(obj, tail)
    data = obj.data
    rest = {n: (data.bones[n].head_local.copy(), data.bones[n].tail_local.copy()) for n in names}
    kids = {n: [c.name for c in data.bones[n].children] for n in names}
    meshes = _skinned_meshes(obj)
    if mode == "SPLIT":
        for m in meshes:
            if m.data.users > 1:
                raise MifOpError("'%s' shares its mesh data, so its weights cannot be split for it alone. %s"
                                 % (m.name, tail))
            if m.mode != "OBJECT":
                raise MifOpError("'%s' is in %s mode; its weights are written in Object Mode. %s" % (m.name, m.mode,
                                                                                                   tail))
    before = {b.name for b in data.bones}
    with _EditBones(obj, select=names):
        res = bpy.ops.armature.subdivide(number_cuts=cuts)
    new = {b.name for b in data.bones} - before
    if "FINISHED" not in res or len(new) != cuts * len(names):
        raise MifOpError("Blender's Subdivide answered %s and made %d bone(s); %d were expected."
                         % (sorted(res), len(new), cuts * len(names)))
    chains, rows = {}, []
    for n in names:
        seg, cur = [n], data.bones[n]
        for _ in range(cuts):
            nxt = [c for c in cur.children if c.name in new]
            if len(nxt) != 1:
                raise MifOpError("bone '%s' was subdivided but its segments do not form one chain (at '%s')."
                                 % (n, cur.name))
            cur = nxt[0]
            seg.append(cur.name)
        chains[n] = seg
        h, t = rest[n]
        b0, bl = data.bones[seg[0]], data.bones[seg[-1]]
        gap = max((b0.head_local - h).length, (bl.tail_local - t).length)
        rows.append({"bone": n, "segments": [_bone_row(data.bones[s]) for s in seg], "endsHeld": gap < _POS_TOL,
                     "childrenNowOn": {c: (data.bones[c].parent.name if data.bones[c].parent else None)
                                       for c in kids[n]}})
    out = {"object": obj.name, "cuts": cuts, "bones": rows, "newBones": sorted(new), "newBoneCount": len(new),
           "boneCount": len(data.bones), "weights": mode}
    if mode == "SPLIT":
        out["weightsSplit"] = _split_weights(obj, meshes, chains, rest)
    else:
        kept = sorted({m.name for m in meshes if any(m.vertex_groups.get(n) for n in names)})
        out["skinnedMeshesKept"] = kept
        if kept:
            out["weightsNote"] = ("each subdivided bone's vertex group stays under its name, now the FIRST segment "
                                  "only - the new segments deform nothing (weights SPLIT shares them out).")
    return out


# -------------------------------------------------------------------------------------------- switch_bone_direction

SWITCH_BONE_DIRECTION_PARAMS = ("object", "bones")


def op_switch_bone_direction(params):
    """Turn bones end for end - Blender's Switch Direction: each head and tail swap, and a chain of them is reparented
    the other way round; the parents Blender clears doing it (the chain's old parent, children off the chain) are
    named."""
    reject_unknown(params, SWITCH_BONE_DIRECTION_PARAMS, "switch_bone_direction")
    tail = _TAIL
    obj = _armature(take(params, "object", required=True, kind=str), tail, "switch the bones of")
    names = _names_list(params.get("bones"), "bones", tail)
    _missing_bones(obj, names, tail)
    if obj.data.users > 1:
        raise MifOpError("'%s' shares its armature data with %d other object(s). %s" % (obj.name, obj.data.users - 1,
                                                                                       tail))
    _mode_ok(obj, tail)
    data = obj.data
    was = {b.name: (b.head_local.copy(), b.tail_local.copy(), b.parent.name if b.parent else None)
           for b in data.bones}
    with _EditBones(obj, select=names):
        res = bpy.ops.armature.switch_direction()
    if "FINISHED" not in res:
        raise MifOpError("Blender's Switch Direction answered %s." % sorted(res))
    rows, off = [], []
    for n in names:
        b = data.bones[n]
        h0, t0, p0 = was[n]
        if (b.head_local - t0).length > _POS_TOL or (b.tail_local - h0).length > _POS_TOL:
            off.append(n)
        rows.append({"bone": n, "head": rnd(b.head_local), "tail": rnd(b.tail_local), "parentBefore": p0,
                     "parent": b.parent.name if b.parent else None})
    if off:
        raise MifOpError("bone(s) %s did not swap head and tail." % ", ".join(off[:10]))
    cleared = sorted(n for n, (_h, _t, p) in was.items() if p is not None and data.bones[n].parent is None)
    changed = sorted(n for n, (_h, _t, p) in was.items() if n not in names and data.bones[n].parent is not None
                     and data.bones[n].parent.name != p)
    meshes = _skinned_meshes(obj)
    out = {"object": obj.name, "switched": rows, "switchedCount": len(rows), "parentsCleared": cleared,
           "otherParentsChanged": changed, "skinnedMeshes": [m.name for m in meshes]}
    if cleared:
        out["parentsNote"] = ("Blender clears these parents when it turns a chain round: %s. set_bone_properties "
                              "parent puts one back." % ", ".join(cleared[:10]))
    warn = _rest_warning(obj, meshes)
    if warn:
        out["warning"] = warn
    return out


# ------------------------------------------------------------------------------------------------ apply_visual_pose

APPLY_VISUAL_POSE_PARAMS = ("object", "bones", "clearConstraints", "listLimit")


def _pose_points(obj):
    return {pb.name: (pb.head.copy(), pb.tail.copy()) for pb in obj.pose.bones}


def op_apply_visual_pose(params):
    """Write the pose the constraints show into the bones' own location, rotation and scale - Blender's Apply Visual
    Transform in Pose Mode - optionally removing those bones' constraints, and measure how far the pose moved."""
    reject_unknown(params, APPLY_VISUAL_POSE_PARAMS, "apply_visual_pose")
    tail = _TAIL
    obj = _armature(take(params, "object", required=True, kind=str), tail, "pose")
    raw = params.get("bones")
    names = _names_list(raw, "bones", tail) if raw is not None else [pb.name for pb in obj.pose.bones]
    _missing_bones(obj, names, tail)
    clear = take_bool(params, "clearConstraints", default=False)
    limit = _limit(params, tail)
    if obj.mode == "EDIT":
        raise MifOpError("'%s' is in Edit Mode, where the pose is not evaluated. Leave it first. %s" % (obj.name, tail))
    bpy.context.view_layer.update()
    pbs = obj.pose.bones
    before = _pose_points(obj)
    basis_before = {n: pbs[n].matrix_basis.copy() for n in names}
    local = {n: obj.convert_space(pose_bone=pbs[n], matrix=pbs[n].matrix, from_space="POSE", to_space="LOCAL")
             for n in names}
    for n in names:
        pbs[n].matrix_basis = local[n]
    removed = {}
    if clear:
        for n in names:
            cons = list(pbs[n].constraints)
            if cons:
                removed[n] = [c.name for c in cons]
                for c in cons:
                    pbs[n].constraints.remove(c)
    bpy.context.view_layer.update()
    after = _pose_points(obj)
    drift = []
    for n, (h0, t0) in before.items():
        h1, t1 = after[n]
        d = max((h1 - h0).length, (t1 - t0).length)
        if d > _POS_TOL:
            drift.append({"bone": n, "moved": _r(d)})
    drift.sort(key=lambda r: -r["moved"])
    changed = []
    for n in names:
        delta = max(abs(a - b) for ra, rb in zip(basis_before[n], pbs[n].matrix_basis) for a, b in zip(ra, rb))
        if delta > 1e-6:
            pb = pbs[n]
            rot = (list(pb.rotation_quaternion) if pb.rotation_mode == "QUATERNION" else
                   list(pb.rotation_axis_angle) if pb.rotation_mode == "AXIS_ANGLE" else list(pb.rotation_euler))
            changed.append({"bone": n, "location": rnd(pb.location), "rotationMode": pb.rotation_mode,
                            "rotation": rnd(rot), "scale": rnd(pb.scale)})
    kept = sorted(n for n in names if len(pbs[n].constraints) and not any(c.mute for c in pbs[n].constraints))
    from .ops_anim import animated_channels                     # noqa: PLC0415 - one reader of what an action keys
    paths = []
    for n in names:
        for ch in ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale"):
            paths.append('pose.bones["%s"].%s' % (n, ch))
    animated = animated_channels(obj, set(paths))
    out = {"object": obj.name, "bonesApplied": len(names), "bonesChanged": len(changed),
           "changed": changed[:limit] if limit else changed, "changedTruncated": bool(limit) and len(changed) > limit,
           "constraintsRemoved": removed, "constraintsKept": kept, "maxDrift": drift[0]["moved"] if drift else 0.0,
           "drifted": drift[:limit] if limit else drift}
    if kept:
        out["constraintsNote"] = ("these bones' constraints still act, now on top of the applied pose, so they move "
                                  "again (maxDrift): %s. clearConstraints true removes them, or mute them."
                                  % ", ".join(kept[:10]))
    if animated:
        out["animatedChannels"] = sorted(animated)[:limit or None]
        out["animationNote"] = ("an action keys %d of these channels; the next frame change plays its value back over "
                                "the applied pose. Key the pose (key_pose) to keep it." % len(animated))
    return out


# ----------------------------------------------------------------------------------------------- sort_vertex_groups

SORT_VERTEX_GROUPS_PARAMS = ("object", "order", "groups")
_SORT_ORDERS = ("NAME", "BONE_HIERARCHY", "LIST")
_SORT_CAP = 1000        # design choice: LIST moves a group one place per operator call


def _weights_by_name(obj):
    names = [g.name for g in obj.vertex_groups]
    return [tuple(sorted((names[e.group], round(e.weight, 6)) for e in v.groups if e.group < len(names)))
            for v in obj.data.vertices]


def _vg_move(obj, index, direction):
    obj.vertex_groups.active_index = index
    with bpy.context.temp_override(object=obj, active_object=obj):
        return bpy.ops.object.vertex_group_move(direction=direction)


def op_sort_vertex_groups(params):
    """Put a mesh's vertex groups in order - by name, by the armature's bone hierarchy (Blender's Sort Vertex Groups),
    or a given list first - the order an engine's skin reads them in; every vertex's weights checked unchanged."""
    reject_unknown(params, SORT_VERTEX_GROUPS_PARAMS, "sort_vertex_groups")
    tail = _TAIL
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    require_editable(obj, "sort the vertex groups of")
    order = str(take(params, "order", default="NAME", kind=str)).upper()
    if order not in _SORT_ORDERS:
        raise MifOpError("order is NAME, BONE_HIERARCHY or LIST, got %r. %s" % (params.get("order"), tail))
    names = [g.name for g in obj.vertex_groups]
    if len(names) < 2:
        raise MifOpError("'%s' has %d vertex group(s) - there is nothing to order. %s" % (obj.name, len(names), tail))
    if obj.data.users > 1:
        raise MifOpError("'%s' shares its mesh data with %d other object(s), whose weights the order also re-indexes. "
                         "%s" % (obj.name, obj.data.users - 1, tail))
    raw = params.get("groups")
    if order == "LIST":
        first = _names_list(raw, "groups", tail)
        unknown = [n for n in first if n not in names]
        if unknown:
            raise MifOpError("'%s' has no vertex group %s. %s" % (obj.name, ", ".join(repr(n) for n in unknown[:10]),
                                                                  tail))
        if len(names) > _SORT_CAP:
            raise MifOpError("LIST moves groups one place at a time; %d groups is over %d. %s"
                             % (len(names), _SORT_CAP, tail))
        target = first + [n for n in names if n not in set(first)]
    else:
        if raw is not None:
            raise MifOpError("groups goes with order LIST. %s" % tail)
        if order == "BONE_HIERARCHY" and not any(m.type == "ARMATURE" and m.object is not None for m in obj.modifiers):
            raise MifOpError("BONE_HIERARCHY orders by the bones of the mesh's Armature modifier, and '%s' has none "
                             "with an object. %s" % (obj.name, tail))
        target = None
    weights_before = _weights_by_name(obj)
    active_before = obj.vertex_groups.active.name if obj.vertex_groups.active is not None else None
    if target is None:
        with bpy.context.temp_override(object=obj, active_object=obj):
            res = bpy.ops.object.vertex_group_sort(sort_type=order)
        if "FINISHED" not in res:
            raise MifOpError("Blender's Sort Vertex Groups answered %s. %s" % (sorted(res), tail))
        moves = None
    else:
        moves = 0
        for i, n in enumerate(target):
            cur = [g.name for g in obj.vertex_groups].index(n)
            while cur > i:
                _vg_move(obj, cur, "UP")
                cur -= 1
                moves += 1
    now = [g.name for g in obj.vertex_groups]
    if target is not None and now != target:
        raise MifOpError("the groups came out %s, not the order asked %s." % (now[:20], target[:20]))
    if active_before is not None and obj.vertex_groups.get(active_before) is not None:
        obj.vertex_groups.active_index = obj.vertex_groups[active_before].index
    same = _weights_by_name(obj) == weights_before
    if not same:
        raise MifOpError("the order changed but a vertex's weights by group name did not read back the same.")
    moved = sum(1 for i, n in enumerate(now) if names[i] != n)
    out = {"object": obj.name, "order": order, "groupsBefore": names, "groups": now, "groupsMoved": moved,
           "weightsPreserved": same, "verticesChecked": len(weights_before), "activeGroup": active_before}
    if moves is not None:
        out["moves"] = moves
    return out


# ---------------------------------------------------------------------------------------------- merge_vertex_groups

MERGE_VERTEX_GROUPS_PARAMS = ("object", "groups", "target", "mode", "removeSources")
_MERGE_MODES = ("ADD", "MAX", "AVERAGE")


def op_merge_vertex_groups(params):
    """Fold vertex groups into one: each vertex's weights in the sources (and the target, when it exists) added -
    clamped to 1 - or the largest taken, or averaged, written to the target, the sources removed - a twist or helper
    bone's weights given to the bone that keeps them."""
    reject_unknown(params, MERGE_VERTEX_GROUPS_PARAMS, "merge_vertex_groups")
    tail = _TAIL
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    require_editable(obj, "merge the vertex groups of")
    sources = _names_list(params.get("groups"), "groups", tail)
    target = take(params, "target", required=True, kind=str)
    if not target or len(target.encode("utf-8")) > _NAME_LIMIT:
        raise MifOpError("target is a group name of 1-%d bytes. %s" % (_NAME_LIMIT, tail))
    mode = str(take(params, "mode", default="ADD", kind=str)).upper()
    if mode not in _MERGE_MODES:
        raise MifOpError("mode is ADD (summed, clamped to 1), MAX or AVERAGE, got %r. %s" % (params.get("mode"), tail))
    remove = take_bool(params, "removeSources", default=True)
    vgs = obj.vertex_groups
    unknown = [n for n in sources if vgs.get(n) is None]
    if unknown:
        raise MifOpError("'%s' has no vertex group %s (it has %s). %s"
                         % (obj.name, ", ".join(repr(n) for n in unknown[:10]),
                            ", ".join(g.name for g in list(vgs)[:20]) or "none", tail))
    srcs = [n for n in sources if n != target]
    if not srcs:
        raise MifOpError("the only source is the target itself - there is nothing to fold in. %s" % tail)
    if obj.data.users > 1:
        raise MifOpError("'%s' shares its mesh data with %d other object(s). %s" % (obj.name, obj.data.users - 1, tail))
    tgt = vgs.get(target)
    locked = [n for n in srcs + ([target] if tgt is not None else []) if vgs[n].lock_weight]
    if locked:
        raise MifOpError("vertex group(s) %s are locked (lock_weight); unlock them first (set_vertex_weights lock "
                         "false). %s" % (", ".join(locked), tail))
    inputs = srcs + ([target] if tgt is not None else [])
    idx = {vgs[n].index: n for n in inputs}
    plan = {}
    for v in obj.data.vertices:
        ws = {idx[e.group]: e.weight for e in v.groups if e.group in idx}
        if not ws:
            continue
        vals = [ws.get(n, 0.0) for n in inputs]
        if mode == "ADD":
            plan[v.index] = sum(vals)
        elif mode == "MAX":
            plan[v.index] = max(vals)
        else:
            plan[v.index] = sum(vals) / len(inputs)
    clamped = sum(1 for w in plan.values() if w > 1.0)
    created = tgt is None
    if created:
        tgt = vgs.new(name=target)
    for vi, w in plan.items():
        tgt.add([vi], min(1.0, w), "REPLACE")
    worst = 0.0
    for vi, w in plan.items():
        try:
            worst = max(worst, abs(tgt.weight(vi) - min(1.0, w)))
        except RuntimeError:
            worst = max(worst, 1.0)
    arm = next((m.object for m in obj.modifiers if m.type == "ARMATURE" and m.object is not None), None)
    removed = []
    if remove:
        for n in srcs:
            vgs.remove(vgs[n])
            removed.append(n)
    still = [n for n in removed if vgs.get(n) is not None]
    if still:
        raise MifOpError("group(s) %s are still on '%s' after their removal." % (still, obj.name))
    bones_left = []
    if arm is not None and removed:
        bones_left = sorted(n for n in removed if arm.data.bones.get(n) is not None and arm.data.bones[n].use_deform)
    vals = [min(1.0, w) for w in plan.values()]
    out = {"object": obj.name, "target": tgt.name, "targetCreated": created, "inputs": inputs, "mode": mode,
           "verticesWritten": len(plan), "clampedVertices": clamped if mode == "ADD" else 0,
           "weightRange": [_r(min(vals)), _r(max(vals))] if vals else None, "sourcesRemoved": removed,
           "maxReadbackError": _r(worst, 7), "groups": [g.name for g in vgs]}
    if bones_left:
        out["bonesWithoutGroup"] = bones_left
        out["bonesNote"] = ("deform bone(s) %s of '%s' have no vertex group on '%s' now and move none of it - "
                            "set_bone_properties useDeform false keeps an exporter from writing them as influences."
                            % (", ".join(bones_left[:10]), arm.name, obj.name))
    if clamped and mode == "ADD":
        out["clampNote"] = ("%d vertex(es) summed past 1 and were written 1 - normalize_weights afterwards if the sum "
                            "across bones matters." % clamped)
    return out


# ----------------------------------------------------------------------------------------------- bones_along_curve

BONES_ALONG_CURVE_PARAMS = ("curve", "bones", "armature", "name", "prefix", "parent", "splineIK", "deform")


def op_bones_along_curve(params):
    """Lay a connected chain of equal bones along a curve's one spline - in a new armature or added to one - with,
    optionally, a Spline IK on the last bone that keeps the chain on the curve as it moves."""
    reject_unknown(params, BONES_ALONG_CURVE_PARAMS, "bones_along_curve")
    tail = _TAIL
    cobj = get_object(take(params, "curve", required=True, kind=str))
    if cobj.type != "CURVE":
        raise MifOpError("'%s' is a %s, not a CURVE. %s" % (cobj.name, cobj.type, tail))
    n = take_int(params, "bones", default=8)
    if not 1 <= n <= 256:
        raise MifOpError("bones is 1-256, got %d. %s" % (n, tail))
    arm_name = take(params, "armature", default=None, kind=str)
    new_name = take(params, "name", default=None, kind=str)
    if arm_name is not None and new_name is not None:
        raise MifOpError("name is the NEW armature's name; with armature the bones go on that one. %s" % tail)
    prefix = take(params, "prefix", default=cobj.name, kind=str)
    if not prefix or len(prefix.encode("utf-8")) > _NAME_LIMIT - 4:
        raise MifOpError("prefix names the bones <prefix>_001 ..., 1-%d bytes. %s" % (_NAME_LIMIT - 4, tail))
    parent = take(params, "parent", default=None, kind=str)
    spline_ik = take_bool(params, "splineIK", default=False)
    deform = take_bool(params, "deform", default=True)
    if parent is not None and arm_name is None:
        raise MifOpError("parent is a bone of an existing armature - pass armature too. %s" % tail)
    from .ops_simbuild import _polyline_from_curve, _resample   # noqa: PLC0415 - one curve reader, one resampler
    pts = _polyline_from_curve(cobj, tail)
    if len(pts) < 2:
        raise MifOpError("'%s' evaluates to fewer than 2 points. %s" % (cobj.name, tail))
    samples, length = _resample(pts, n)
    if length <= 1e-6:
        raise MifOpError("'%s' has no length. %s" % (cobj.name, tail))
    if min((samples[i + 1] - samples[i]).length for i in range(n)) <= 1e-6:
        raise MifOpError("two samples along '%s' fall on one point (a closed or doubled spline). %s" % (cobj.name, tail))
    names = ["%s_%03d" % (prefix, i + 1) for i in range(n)]
    if arm_name is not None:
        arm = _armature(arm_name, tail, "add bones to")
        taken = [b for b in names if arm.data.bones.get(b) is not None]
        if taken:
            raise MifOpError("'%s' already has bone(s) %s - pick another prefix. %s" % (arm.name, taken[:5], tail))
        if parent is not None and arm.data.bones.get(parent) is None:
            raise MifOpError("'%s' has no bone '%s' to parent the chain to. %s" % (arm.name, parent, tail))
        if arm.mode != "OBJECT":
            raise MifOpError("'%s' is in %s mode; bones are added from Object Mode. %s" % (arm.name, arm.mode, tail))
        to_local = arm.matrix_world.inverted()
    else:
        to_local = Matrix.Identity(4)
    local = [to_local @ p for p in samples]
    bones = []
    for i in range(n):
        b = {"name": names[i], "head": list(local[i]), "tail": list(local[i + 1])}
        if i:
            b["parent"], b["connect"] = names[i - 1], True
        elif parent is not None:
            b["parent"] = parent
        bones.append(b)
    if arm_name is not None:
        from .ops_rig import op_add_bones                       # noqa: PLC0415 - the one way bones are added
        made = op_add_bones({"object": arm.name, "bones": bones})
        created, naming = False, {}
    else:
        from .ops_create import op_create_armature              # noqa: PLC0415 - the one way an armature is made
        made = op_create_armature({"name": new_name or "%s_Rig" % cobj.name, "bones": bones, "location": [0, 0, 0]})
        arm = bpy.data.objects[made["name"]]
        created = True
        naming = {k: made[k] for k in ("requestedName", "nameWasSuffixed") if k in made}
    if not deform:
        for b in names:
            arm.data.bones[b].use_deform = False
    out = {"armature": arm.name, "armatureCreated": created, "curve": cobj.name, "bones": names,
           "boneLength": _r(length / n), "pathLength": _r(length), "parent": parent, "deform": deform}
    out.update(naming)
    world = arm.matrix_world
    rest_err = max((world @ arm.data.bones[names[i]].head_local - samples[i]).length for i in range(n))
    out["restError"] = _r(rest_err)
    if spline_ik:
        from .ops_constraint import op_add_constraint, op_set_constraint   # noqa: PLC0415
        con = op_add_constraint({"object": arm.name, "bone": names[-1], "type": "SPLINE_IK", "target": cobj.name,
                                 "constraintName": "Spline IK"})
        cname = (con.get("constraint") or {}).get("name") or "Spline IK"
        op_set_constraint({"object": arm.name, "bone": names[-1], "constraint": cname, "settings": {"chain_count": n}})
        bpy.context.view_layer.update()
        pbs = arm.pose.bones
        err = max((world @ pbs[names[i]].head - samples[i]).length for i in range(n))
        tip = (world @ pbs[names[-1]].tail - samples[-1]).length
        c = pbs[names[-1]].constraints[cname]
        out["splineIK"] = {"bone": names[-1], "constraint": c.name, "chainCount": int(c.chain_count),
                           "yScaleMode": getattr(c, "y_scale_mode", None), "maxHeadError": _r(err),
                           "tipError": _r(tip), "isValid": bool(c.is_valid)}
    return out


# ---------------------------------------------------------------------------------------------- armature_from_skin

ARMATURE_FROM_SKIN_PARAMS = ("object", "modifier", "name")


def op_armature_from_skin(params):
    """Grow an armature from a mesh's Skin modifier - Blender's Create Armature: a bone along each edge from the root
    out, a vertex group per bone and an Armature modifier on the mesh - and read every bone and group back."""
    reject_unknown(params, ARMATURE_FROM_SKIN_PARAMS, "armature_from_skin")
    tail = _TAIL
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    require_editable(obj, "rig")
    mods = [m for m in obj.modifiers if m.type == "SKIN"]
    mname = take(params, "modifier", default=None, kind=str)
    if mname is not None:
        mod = obj.modifiers.get(mname)
        if mod is None or mod.type != "SKIN":
            raise MifOpError("'%s' has no SKIN modifier named %r (its Skin modifiers: %s). %s"
                             % (obj.name, mname, ", ".join(m.name for m in mods) or "none", tail))
    elif not mods:
        raise MifOpError("'%s' has no Skin modifier - add_modifier SKIN first, set_skin_vertices for the radii and "
                         "root. %s" % (obj.name, tail))
    else:
        mod = mods[0]
    wanted = take(params, "name", default="%s_Armature" % obj.name, kind=str)
    if not wanted or len(wanted.encode("utf-8")) > _NAME_LIMIT:
        raise MifOpError("name is 1-%d bytes. %s" % (_NAME_LIMIT, tail))
    if obj.data.users > 1:
        raise MifOpError("'%s' shares its mesh data, which takes the new vertex groups. %s" % (obj.name, tail))
    have = [m.name for m in obj.modifiers if m.type == "ARMATURE"]
    if have:
        raise MifOpError("'%s' already has an Armature modifier (%s); a second would deform it twice. %s"
                         % (obj.name, ", ".join(have), tail))
    if not len(obj.data.edges):
        raise MifOpError("'%s' has no edges, and the skin's bones run along edges. %s" % (obj.name, tail))
    if bpy.context.mode != "OBJECT":
        raise MifOpError("Blender is in %s mode; the armature is made from Object Mode. %s" % (bpy.context.mode, tail))
    if obj.name not in bpy.context.view_layer.objects or obj.hide_get():
        raise MifOpError("'%s' is hidden or outside the view layer. %s" % (obj.name, tail))
    groups_before = {g.name for g in obj.vertex_groups}
    before = set(bpy.data.objects.keys())
    snap = selection_snapshot()
    try:
        select_only([obj])
        with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
            res = bpy.ops.object.skin_armature_create(modifier=mod.name)
    finally:
        selection_restore(snap)
    new = [bpy.data.objects[n] for n in bpy.data.objects.keys() if n not in before]
    arms = [o for o in new if o.type == "ARMATURE"]
    if "FINISHED" not in res or len(arms) != 1:
        raise MifOpError("Blender's Create Armature answered %s and made %d armature(s)." % (sorted(res), len(arms)))
    arm = arms[0]
    got = assign_id_name(arm, wanted, bpy.data.objects)
    assign_id_name(arm.data, wanted, bpy.data.armatures)
    mw, aw = obj.matrix_world, arm.matrix_world
    verts = [mw @ v.co for v in obj.data.vertices]
    worst = 0.0
    for b in arm.data.bones:
        for p in (aw @ b.head_local, aw @ b.tail_local):
            worst = max(worst, min((p - q).length for q in verts))
    made_groups = sorted(g.name for g in obj.vertex_groups if g.name not in groups_before)
    weighted = {g: 0 for g in made_groups}
    gi = {obj.vertex_groups[g].index: g for g in made_groups}
    for v in obj.data.vertices:
        for e in v.groups:
            if e.group in gi and e.weight > 0.0:
                weighted[gi[e.group]] += 1
    amods = [m for m in obj.modifiers if m.type == "ARMATURE"]
    bones = [_bone_row(b) for b in arm.data.bones]
    return {"object": obj.name, "armature": arm.name, "requestedName": wanted, "nameWasSuffixed": got != wanted,
            "boneCount": len(bones), "edges": len(obj.data.edges), "bones": bones[:_LIST_DEFAULT],
            "bonesTruncated": len(bones) > _LIST_DEFAULT, "groupsCreated": made_groups,
            "verticesPerGroup": weighted,
            "armatureModifier": {"name": amods[0].name, "object": amods[0].object.name if amods[0].object else None}
            if amods else None,
            "maxEndGap": _r(worst), "skinModifier": mod.name}


# ----------------------------------------------------------------------------------------------------- ik_pole_angle

IK_POLE_ANGLE_PARAMS = ("object", "bone", "constraint", "apply")
_SCAN_STEP = 2.0        # design choice: degrees between the search's first samples when the formula misses


def _ik_constraint(obj, bone, cname, tail):
    pb = obj.pose.bones[bone]
    iks = [c for c in pb.constraints if c.type == "IK"]
    if cname is not None:
        con = pb.constraints.get(cname)
        if con is None or con.type != "IK":
            raise MifOpError("bone '%s' has no IK constraint named %r (its IK constraints: %s). %s"
                             % (bone, cname, ", ".join(c.name for c in iks) or "none", tail))
        return pb, con
    if len(iks) != 1:
        raise MifOpError("bone '%s' has %d IK constraints - name one with constraint. %s" % (bone, len(iks), tail))
    return pb, iks[0]


def _ik_chain(obj, pb, con):
    """The pose bones an IK constraint moves, tip first: the bone itself (or its parent when use_tail is off), then
    chain_count - 1 ancestors (every ancestor when chain_count is 0)."""
    start = pb if con.use_tail else pb.parent
    out, cur = [], start
    while cur is not None and (con.chain_count == 0 or len(out) < con.chain_count):
        out.append(cur)
        cur = cur.parent
    return out


def _chain_state(obj, chain):
    rows = []
    for pb in chain:
        x = pb.matrix.to_3x3().col[0].normalized() * max(pb.length, 1e-6)
        rows.append((pb.head.copy(), pb.tail.copy(), pb.head + x))
    return rows


def _chain_error(a, b):
    return max((p - q).length for ra, rb in zip(a, b) for p, q in zip(ra, rb))


def op_ik_pole_angle(params):
    """Find the pole angle that keeps an IK chain where it is posed without the IK - so turning the IK on does not twist
    or flip it - and set it; the chain's error with the old angle and the new one is measured, not assumed."""
    reject_unknown(params, IK_POLE_ANGLE_PARAMS, "ik_pole_angle")
    tail = _TAIL
    obj = _armature(take(params, "object", required=True, kind=str), tail, "pose")
    bone = take(params, "bone", required=True, kind=str)
    _missing_bones(obj, [bone], tail)
    cname = take(params, "constraint", default=None, kind=str)
    apply = take_bool(params, "apply", default=True)
    if obj.mode == "EDIT":
        raise MifOpError("'%s' is in Edit Mode, where the pose is not evaluated. %s" % (obj.name, tail))
    pb, con = _ik_constraint(obj, bone, cname, tail)
    if con.target is None or (con.target.type == "ARMATURE" and not con.subtarget):
        raise MifOpError("IK '%s' on '%s' has no target. %s" % (con.name, bone, tail))
    if con.pole_target is None or (con.pole_target.type == "ARMATURE" and not con.pole_subtarget):
        raise MifOpError("IK '%s' on '%s' has no pole target, so no pole angle acts on it. %s" % (con.name, bone, tail))
    chain = _ik_chain(obj, pb, con)
    if len(chain) < 2:
        raise MifOpError("IK '%s' moves %d bone(s); a pole angle turns a chain of two or more. %s"
                         % (con.name, len(chain), tail))
    old_angle, old_mute = float(con.pole_angle), bool(con.mute)
    vl = bpy.context.view_layer
    con.mute = True
    vl.update()
    fk = _chain_state(obj, chain)
    world = obj.matrix_world
    tip_fk = world @ chain[0].tail
    if con.target.type == "ARMATURE":
        tgt = con.target.matrix_world @ con.target.pose.bones[con.subtarget].head
        pole = con.pole_target.matrix_world @ con.pole_target.pose.bones[con.pole_subtarget].head \
            if con.pole_target.type == "ARMATURE" else con.pole_target.matrix_world.translation
    else:
        tgt = con.target.matrix_world.translation
        pole = con.pole_target.matrix_world @ con.pole_target.pose.bones[con.pole_subtarget].head \
            if con.pole_target.type == "ARMATURE" else con.pole_target.matrix_world.translation
    gap = (tip_fk - tgt).length

    def err_at(angle):
        con.pole_angle = angle
        con.mute = False
        vl.update()
        return _chain_error(_chain_state(obj, chain), fk)

    try:
        before = err_at(old_angle)
        from .ops_rig import _signed_angle                       # noqa: PLC0415 - add_control_rig's sign convention
        inv = world.inverted()
        pole_l = inv @ pole
        head_b = fk[-1][0]
        tip_l = fk[0][1]
        axis = (fk[-1][1] - head_b)
        normal = (tip_l - head_b).cross(pole_l - head_b)
        projected = normal.cross(axis)
        x_axis = (fk[-1][2] - head_b)
        formula = _signed_angle(x_axis, projected, axis) if projected.length > 1e-9 else old_angle
        best_a, best_e = formula, err_at(formula)
        method = "FORMULA"
        scale = max(sum(p.length for p in chain), 1e-6)
        if best_e > 1e-4 * scale:
            method = "SEARCH"
            steps = int(round(360.0 / _SCAN_STEP))
            for k in range(steps):
                a = math.radians(-180.0 + k * _SCAN_STEP)
                e = err_at(a)
                if e < best_e:
                    best_a, best_e = a, e
            lo, hi = best_a - math.radians(_SCAN_STEP), best_a + math.radians(_SCAN_STEP)
            for _ in range(40):
                m1, m2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
                if err_at(m1) < err_at(m2):
                    hi = m2
                else:
                    lo = m1
            mid = (lo + hi) / 2.0
            e_mid = err_at(mid)
            if e_mid < best_e:
                best_a, best_e = mid, e_mid
        best_a = math.atan2(math.sin(best_a), math.cos(best_a))
        after = err_at(best_a)
    finally:
        con.mute = old_mute
        if not apply:
            con.pole_angle = old_angle
        vl.update()
    if apply:
        con.pole_angle = best_a
        vl.update()
    out = {"object": obj.name, "bone": bone, "constraint": con.name, "chain": [p.name for p in chain],
           "poleAngleBefore": _r(math.degrees(old_angle), 4), "poleAngle": _r(math.degrees(best_a), 4),
           "applied": apply, "poleAngleNow": _r(math.degrees(con.pole_angle), 4), "method": method,
           "chainErrorBefore": _r(before), "chainError": _r(after), "targetGap": _r(gap)}
    if gap > 1e-3 * scale:
        out["targetNote"] = ("the IK target sits %.4f from the chain's end as posed, so the chain moves to reach it "
                             "whatever the pole angle - chainError is the least that move allows, not a twist."
                             % gap)
    return out


# --------------------------------------------------------------------------------------------------- ik_chain_report

IK_CHAIN_REPORT_PARAMS = ("object", "listLimit")


def ik_fields(pb):
    """A pose bone's own IK settings as set_bone_properties ik writes them: locks, limits (degrees, or false), stiffness
    and stretch."""
    out = {}
    for ax in ("x", "y", "z"):
        A = ax.upper()
        out["lock" + A] = bool(getattr(pb, "lock_ik_" + ax))
        out["limit" + A] = ([_r(math.degrees(getattr(pb, "ik_min_" + ax)), 4),
                             _r(math.degrees(getattr(pb, "ik_max_" + ax)), 4)]
                            if getattr(pb, "use_ik_limit_" + ax) else False)
    out["stiffness"] = [_r(getattr(pb, "ik_stiffness_" + ax), 6) for ax in ("x", "y", "z")]
    out["stretch"] = _r(pb.ik_stretch, 6)
    return out


def op_ik_chain_report(params):
    """Read every IK chain of an armature: the bones it moves, its length, target and pole, each bone's locks and
    limits, and what keeps it from working - a target out of reach, a pole on the chain's line, every axis locked, a
    chain run to the root, a target inside its own chain, two chains over one bone. Read-only."""
    reject_unknown(params, IK_CHAIN_REPORT_PARAMS, "ik_chain_report")
    tail = _READ_TAIL
    obj = _armature(take(params, "object", required=True, kind=str), tail, what=None)
    limit = _limit(params, tail)
    if obj.mode == "EDIT":
        raise MifOpError("'%s' is in Edit Mode, where the pose is not evaluated. %s" % (obj.name, tail))
    bpy.context.view_layer.update()
    world = obj.matrix_world
    chains, findings, owner = [], [], {}

    def find(code, chain, why, **extra):
        row = {"code": code, "chain": chain, "why": why}
        row.update(extra)
        findings.append(row)

    for pb in obj.pose.bones:
        for con in pb.constraints:
            if con.type != "IK":
                continue
            label = "%s/%s" % (pb.name, con.name)
            bones = _ik_chain(obj, pb, con)
            names = [b.name for b in bones]
            length = sum(obj.data.bones[n].length for n in names)
            tgt = pole = None
            if con.target is not None:
                if con.target.type == "ARMATURE" and con.subtarget:
                    sb = con.target.pose.bones.get(con.subtarget)
                    tgt = con.target.matrix_world @ sb.head if sb is not None else None
                elif con.target.type != "ARMATURE":
                    tgt = con.target.matrix_world.translation.copy()
            if con.pole_target is not None:
                if con.pole_target.type == "ARMATURE" and con.pole_subtarget:
                    sp = con.pole_target.pose.bones.get(con.pole_subtarget)
                    pole = con.pole_target.matrix_world @ sp.head if sp is not None else None
                elif con.pole_target.type != "ARMATURE":
                    pole = con.pole_target.matrix_world.translation.copy()
            root = world @ bones[-1].head if bones else None
            reach = (tgt - root).length if tgt is not None and root is not None else None
            row = {"bone": pb.name, "constraint": con.name, "chainCount": int(con.chain_count), "chain": names,
                   "chainLength": _r(length), "target": con.target.name if con.target else None,
                   "subtarget": con.subtarget or None, "poleTarget": con.pole_target.name if con.pole_target else None,
                   "poleSubtarget": con.pole_subtarget or None, "poleAngle": _r(math.degrees(con.pole_angle), 4),
                   "useTail": bool(con.use_tail), "useStretch": bool(con.use_stretch),
                   "iterations": int(con.iterations), "influence": _r(con.influence), "mute": bool(con.mute),
                   "isValid": bool(con.is_valid), "targetDistance": _r(reach) if reach is not None else None,
                   "bones": [dict(ik_fields(b), name=b.name) for b in bones]}
            chains.append(row)
            if con.mute:
                continue
            if tgt is None:
                find("NO_TARGET", label, "an IK with no target moves nothing (or, with use_tail off and no target, only "
                     "Auto IK in the viewport). Give it a target (add_constraint target / subtarget).")
            elif not con.is_valid:
                find("INVALID", label, "Blender marks this constraint invalid - its target does not resolve; it "
                     "contributes nothing.")
            if con.chain_count == 0 and len(bones) > 2:
                find("CHAIN_TO_ROOT", label, "chain_count 0 runs the chain to the root (%d bones: %s), so the hips or "
                     "the root turn to reach the target. Set chain_count (set_constraint)." % (len(bones), names[-1]),
                     bones=len(bones))
            stretches = con.use_stretch and any(b.ik_stretch > 0.0 for b in bones)
            if reach is not None and not stretches and reach > length * (1.0 + 1e-4) + 1e-6:
                find("OUT_OF_REACH", label, "the target is %.4f from the chain's root and the chain is %.4f long and "
                     "cannot stretch (use_stretch off, or every bone's IK stretch 0), so the chain lies straight and "
                     "points at it." % (reach, length), distance=_r(reach), chainLength=_r(length))
            if pole is not None and tgt is not None and root is not None:
                line = tgt - root
                off = (pole - root).cross(line).length / line.length if line.length > 1e-9 else 0.0
                if off < 1e-4 * max(length, 1e-6):
                    find("POLE_ON_AXIS", label, "the pole lies on the line from the chain's root to its target, so it "
                         "picks no bend plane and the chain can flip. Move the pole off that line.",
                         poleDistance=_r(off))
            locked = [b.name for b in bones if b.lock_ik_x and b.lock_ik_y and b.lock_ik_z]
            if locked:
                find("ALL_AXES_LOCKED", label, "these bones have every IK axis locked and never bend: %s. "
                     "set_bone_properties ik unlocks them." % ", ".join(locked), bones=locked)
            if con.target is obj and con.subtarget:
                anc = obj.pose.bones.get(con.subtarget)
                hit = None
                while anc is not None:
                    if anc.name in names:
                        hit = anc.name
                        break
                    anc = anc.parent
                if hit is not None:
                    find("TARGET_IN_CHAIN", label, "the target bone '%s' is in or under the chain it pulls (at '%s') - "
                         "a dependency cycle: it moves with the chain and the chain chases it." % (con.subtarget, hit),
                         target=con.subtarget)
            for n in names:
                owner.setdefault(n, []).append(label)
    shared = {n: ls for n, ls in owner.items() if len(ls) > 1}
    for n, ls in sorted(shared.items()):
        find("SHARED_BONE", ", ".join(ls), "bone '%s' is in %d IK chains; the last one evaluated wins and the others "
             "fight it." % (n, len(ls)), bone=n)
    counts = {}
    for f in findings:
        counts[f["code"]] = counts.get(f["code"], 0) + 1
    return {"object": obj.name, "chainCount": len(chains), "chains": chains[:limit] if limit else chains,
            "chainsTruncated": bool(limit) and len(chains) > limit, "findings": findings[:limit] if limit else findings,
            "findingsTruncated": bool(limit) and len(findings) > limit, "counts": counts, "clean": not findings}


# ------------------------------------------------------------------------------- set_bone_properties ik (an Extend)

IK_KEYS = ("lockX", "lockY", "lockZ", "limitX", "limitY", "limitZ", "stiffness", "stretch")


def ik_parse(raw, tail):
    """set_bone_properties ik {lockX/Y/Z bool, limitX/Y/Z [minDeg, maxDeg] or false, stiffness [x, y, z] 0-0.99,
    stretch 0-1} - checked whole, before any write. Blender clamps each silently, so a value outside is refused."""
    if not isinstance(raw, dict) or not raw:
        raise MifOpError("ik is {lockX, lockY, lockZ, limitX, limitY, limitZ, stiffness, stretch}. %s" % tail)
    stray = sorted(set(raw) - set(IK_KEYS))
    if stray:
        raise MifOpError("ik takes %s, not %s. %s" % (", ".join(IK_KEYS), ", ".join(stray), tail))
    out = {}
    for k, v in raw.items():
        if k.startswith("lock"):
            out[k] = take_bool(raw, k)
        elif k.startswith("limit"):
            if v is False:
                out[k] = False
                continue
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                raise MifOpError("ik.%s is [minDegrees, maxDegrees] or false (no limit). %s" % (k, tail))
            lo, hi = finite_floats(list(v), "ik.%s" % k)
            if not (-180.0 <= lo <= 0.0 <= hi <= 180.0):
                raise MifOpError("ik.%s is [min -180..0, max 0..180] degrees (Blender's own ranges, clamped silently), "
                                 "got %r. %s" % (k, list(v), tail))
            out[k] = [_r(lo, 4), _r(hi, 4)]
        elif k == "stiffness":
            if not isinstance(v, (list, tuple)) or len(v) != 3:
                raise MifOpError("ik.stiffness is [x, y, z], each 0-0.99. %s" % tail)
            vals = finite_floats(list(v), "ik.stiffness")
            if any(not 0.0 <= s <= 0.99 for s in vals):
                raise MifOpError("ik.stiffness values are 0-0.99 (Blender's range), got %r. %s" % (list(v), tail))
            out[k] = [_r(s, 6) for s in vals]
        else:
            s = finite_float(v, "ik.stretch")
            if not 0.0 <= s <= 1.0:
                raise MifOpError("ik.stretch is 0-1, got %r. %s" % (v, tail))
            out[k] = _r(s, 6)
    return out


def ik_write(pb, values):
    for k, v in values.items():
        if k.startswith("lock"):
            setattr(pb, "lock_ik_" + k[-1].lower(), bool(v))
        elif k.startswith("limit"):
            ax = k[-1].lower()
            setattr(pb, "use_ik_limit_" + ax, v is not False)
            if v is not False:
                setattr(pb, "ik_min_" + ax, math.radians(v[0]))
                setattr(pb, "ik_max_" + ax, math.radians(v[1]))
        elif k == "stiffness":
            for ax, s in zip(("x", "y", "z"), v):
                setattr(pb, "ik_stiffness_" + ax, s)
        else:
            pb.ik_stretch = v


def ik_held(row, values):
    for k, v in values.items():
        got = row.get(k)
        if isinstance(v, list):
            if not isinstance(got, list) or max(abs(a - b) for a, b in zip(got, v)) > 1e-3:
                return False
        elif got != v and not (isinstance(v, float) and isinstance(got, float) and abs(got - v) < 1e-5):
            return False
    return True


# ------------------------------------------------------------------------------------- rename_bones sides (an Extend)

_SIDE_STYLES = {".L": (".L", ".R"), "_L": ("_L", "_R"), ".l": (".l", ".r"), "_l": ("_l", "_r")}
SIDES_KEYS = ("rule", "style", "bones", "axis", "tolerance")


def sides_renames(obj, raw, tail):
    """rename_bones sides {rule AUTOSIDE | FLIP, style, bones, axis, tolerance}: the {old: new} map it makes, and what
    it left alone. AUTOSIDE reads each bone's rest head: off the centre plane by more than tolerance it is on + (L) or -
    (R); a name with no side gets style's suffix, a name whose side is the other one is flipped (Blender's flip_name), a
    name already right is kept. FLIP flips every name Blender's flip_name changes."""
    if not isinstance(raw, dict):
        raise MifOpError("sides is {rule AUTOSIDE | FLIP, style, bones, axis, tolerance}. %s" % tail)
    stray = sorted(set(raw) - set(SIDES_KEYS))
    if stray:
        raise MifOpError("sides takes %s, not %s. %s" % (", ".join(SIDES_KEYS), ", ".join(stray), tail))
    rule = str(take(raw, "rule", default="AUTOSIDE", kind=str)).upper()
    if rule not in ("AUTOSIDE", "FLIP"):
        raise MifOpError("sides.rule is AUTOSIDE or FLIP, got %r. %s" % (raw.get("rule"), tail))
    style = take(raw, "style", default=".L", kind=str)
    if style not in _SIDE_STYLES:
        raise MifOpError("sides.style is one of %s, got %r. %s" % (", ".join(_SIDE_STYLES), style, tail))
    if rule == "FLIP" and (raw.get("style") is not None or raw.get("axis") is not None
                           or raw.get("tolerance") is not None):
        raise MifOpError("style, axis and tolerance go with rule AUTOSIDE; FLIP reads only names. %s" % tail)
    axis = str(take(raw, "axis", default="X", kind=str)).upper()
    if axis not in ("X", "Y", "Z"):
        raise MifOpError("sides.axis is X, Y or Z, got %r. %s" % (raw.get("axis"), tail))
    tol = take_float(raw, "tolerance", default=1e-4)
    if tol < 0.0:
        raise MifOpError("sides.tolerance is 0 or more. %s" % tail)
    bones = obj.data.bones
    names = _names_list(raw["bones"], "sides.bones", tail) if raw.get("bones") is not None else [b.name for b in bones]
    _missing_bones(obj, names, tail)
    ai = "XYZ".index(axis)
    renames, centre, kept, flipped, suffixed = {}, [], [], [], []
    for n in names:
        other = bpy.utils.flip_name(n)
        if rule == "FLIP":
            if other != n:
                renames[n] = other
                flipped.append(n)
            continue
        x = bones[n].head_local[ai]
        side = None if abs(x) <= tol else ("L" if x > 0 else "R")
        if side is None:
            centre.append(n)
            continue
        if other == n:
            renames[n] = n + _SIDE_STYLES[style][0 if side == "L" else 1]
            suffixed.append(n)
            continue
        cur = _name_side(n, other)
        if cur == side or cur is None:
            kept.append(n)
        else:
            renames[n] = other
            flipped.append(n)
    info = {"rule": rule, "centre": centre, "kept": kept, "flipped": flipped, "suffixed": suffixed}
    if rule == "AUTOSIDE":
        info.update({"style": style, "axis": axis, "tolerance": tol})
    return renames, info


def _name_side(name, other):
    """L or R for a name with a side marker - which of the name and its flip reads as left - or None."""
    import re                                                    # noqa: PLC0415
    for a, b in ((name, other),):
        for rx, side in ((r"(^|[._ -])(l|left)($|[._ -])", "L"), (r"(^|[._ -])(r|right)($|[._ -])", "R"),
                         (r"left", "L"), (r"right", "R")):
            ma, mb = re.search(rx, a, re.I), re.search(rx, b, re.I)
            if ma and not mb:
                return side
            if mb and not ma:
                return "R" if side == "L" else "L"
    return None


OPS = {
    "separate_armature": op_separate_armature,
    "subdivide_bones": op_subdivide_bones,
    "switch_bone_direction": op_switch_bone_direction,
    "apply_visual_pose": op_apply_visual_pose,
    "sort_vertex_groups": op_sort_vertex_groups,
    "merge_vertex_groups": op_merge_vertex_groups,
    "bones_along_curve": op_bones_along_curve,
    "armature_from_skin": op_armature_from_skin,
    "ik_pole_angle": op_ik_pole_angle,
    "ik_chain_report": op_ik_chain_report,
}
