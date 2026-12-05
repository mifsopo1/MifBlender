"""Rigging audits - a skin's weights and an armature read for what an engine or an animator will trip on, and the pose
cleared back to rest (2026-11-29).

WHAT THIS IS FOR. A rig that looks right in Blender fails later in other places: a vertex no bone holds stays behind
when the character moves, weights that sum to 0.6 are renormalised by the engine's importer into a different
deformation, a fifth influence is dropped on import, a weight on a bone whose deform is off moves nothing, a .L bone
with no .R partner breaks every mirrored pose. Each op here reads those off the data and names the vertices or bones
it found them on, with the tool that fixes each.

THE SECOND BATCH (2026-11-29): rig_weight_report mirror reads a skin's two sides against each other; rig_weight_repair
fills what a failed heat bind left empty with set_parent's own fill (ops_create._fill_unweighted), on a skin as it
stands; rig_deform_test bends each bone and reads the skinned meshes through the depsgraph, the pose put back after;
rig_skeleton_profile reads a skeleton's naming, humanoid roles (build_body's reader, ops_body._side_and_base), chains,
height, facing and bone axes.

DATA PATH. Weights are read from the mesh as authored (mesh.vertices[i].groups - the base mesh, not an evaluated
result), bones from armature.data.bones (rest, armature space: head_local / tail_local) and the pose from pose.bones.
A vertex group counts as a BONE INFLUENCE when it names a deform bone (use_deform) of the armature its Armature
modifier points at - Blender's Armature modifier reads exactly those groups and ignores the rest.

UNITS. Lengths are Blender units in armature space; weights are 0-1.
"""
import math

import bpy
from mathutils import Vector

from .ops_common import MifOpError, get_object, reject_unknown, require_editable, take, take_float, take_int

_LIST_DEFAULT = 20      # design choice: indices listed per finding; the count is always the whole number
_LIST_CAP = 1000


def _limit(params, tail):
    n = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if n < 0 or n > _LIST_CAP:
        raise MifOpError("listLimit must be 0 to %d, got %d. %s" % (_LIST_CAP, n, tail))
    return n


def _skin_modifier(obj):
    """The first Armature modifier of a mesh (enabled or not), or None."""
    return next((m for m in obj.modifiers if m.type == "ARMATURE"), None)


def _finding(issue, count, first, fix, **extra):
    row = {"issue": issue, "count": count, "first": first, "fix": fix}
    row.update(extra)
    return row


# ------------------------------------------------------------------------------------------------- weight report

RIG_WEIGHT_REPORT_PARAMS = ("object", "name", "armature", "maxInfluences", "tolerance", "minWeight", "listLimit",
                            "mirror")
_MIRROR_KEYS = ("axis", "tolerance", "weightTolerance", "nameRule")


def op_rig_weight_report(params):
    """Read a skinned mesh's weights against its armature: unweighted vertices, sums off 1, too many influences,
    weights on non-deform bones or on groups no bone reads, deform bones that move nothing. Read-only.

    armature: default the object of the mesh's first Armature modifier; with neither, every vertex group counts as an
    influence and the bone checks are listed in notMeasured. maxInfluences (default 4 - an engine's skin cache default,
    the figure bl_normalize_weights caps to), tolerance on a sum (default 0.001, a design choice: 16-bit weights an
    engine stores are 1/65535 apart), minWeight (default 0: off) counts weights above zero and under it.

    mirror {axis X (default) | Y | Z, tolerance, weightTolerance, nameRule} (2026-11-29) also reads the skin's SIDES:
    each vertex on the + side is matched to the vertex at its mirrored position (nearest, within tolerance - default
    0.0001 mesh units, set_vertex_weights MIRROR's), and each of its weights is set against the partner group's
    (nameRule, default FLIP_NAME: arm.L reads arm.R; a group with no side reads itself) on that vertex. A pair apart by
    more than weightTolerance (default 0.01, a design choice: under what a paint stroke shows) is listed under
    weightsOutOfMirror; + side vertices with no mirror vertex are counted in notes (the mesh itself is not symmetric).
    """
    tail = "NOTHING was measured."
    reject_unknown(params, RIG_WEIGHT_REPORT_PARAMS, "rig_weight_report")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    max_inf = take_int(params, "maxInfluences", default=4)
    if max_inf < 1 or max_inf > 32:
        raise MifOpError("maxInfluences must be 1 to 32, got %d. %s" % (max_inf, tail))
    tol = take_float(params, "tolerance", default=0.001)
    if tol <= 0.0 or tol >= 1.0:
        raise MifOpError("tolerance must be above 0 and under 1, got %g. %s" % (tol, tail))
    min_w = take_float(params, "minWeight", default=0.0)
    if min_w < 0.0 or min_w >= 1.0:
        raise MifOpError("minWeight must be 0 (off) to under 1, got %g. %s" % (min_w, tail))
    limit = _limit(params, tail)
    mirror = _mirror_spec(params.get("mirror"), tail)
    mod = _skin_modifier(obj)
    arm_name = take(params, "armature", default=None, kind=str)
    if arm_name is not None:
        arm = bpy.data.objects.get(arm_name)
        if arm is None or arm.type != "ARMATURE":
            raise MifOpError("armature '%s' is not an ARMATURE object in this file. %s" % (arm_name, tail))
    else:
        arm = mod.object if (mod is not None and getattr(mod, "object", None) is not None
                             and mod.object.type == "ARMATURE") else None
    if len(obj.data.vertices) == 0:
        raise MifOpError("'%s' has no vertices - there is no skin to read. %s" % (obj.name, tail))

    groups = {g.index: g.name for g in obj.vertex_groups}
    not_measured = []
    if arm is not None:
        bones = {b.name: b for b in arm.data.bones}
        deform = {i for i, n in groups.items() if n in bones and bones[n].use_deform}
        nondeform = {i for i, n in groups.items() if n in bones and not bones[n].use_deform}
        nonbone = {i for i, n in groups.items() if n not in bones}
    else:
        bones = {}
        deform, nondeform, nonbone = set(groups), set(), set()
        not_measured += ["weightsOnNonDeformBones", "groupsNoBoneReads", "deformBonesWithoutWeights"]

    unweighted, sum_off, over, low = [], [], [], []
    n_unw = n_sum = n_over = n_low = 0
    lo_sum, hi_sum, top = None, None, 0
    weighted_in = {i: 0 for i in groups}
    hist = {}
    for v in obj.data.vertices:
        s, n = 0.0, 0
        for ge in v.groups:
            if ge.weight <= 0.0 or ge.group not in groups:
                continue
            weighted_in[ge.group] += 1
            if ge.group in deform:
                s += ge.weight
                n += 1
                if min_w > 0.0 and ge.weight < min_w:
                    n_low += 1
                    if len(low) < limit:
                        low.append({"vertex": v.index, "group": groups[ge.group], "weight": round(ge.weight, 6)})
        hist[n] = hist.get(n, 0) + 1
        top = max(top, n)
        if n == 0:
            n_unw += 1
            if len(unweighted) < limit:
                unweighted.append(v.index)
            continue
        lo_sum = s if lo_sum is None else min(lo_sum, s)
        hi_sum = s if hi_sum is None else max(hi_sum, s)
        if abs(s - 1.0) > tol:
            n_sum += 1
            if len(sum_off) < limit:
                sum_off.append({"vertex": v.index, "sum": round(s, 6)})
        if n > max_inf:
            n_over += 1
            if len(over) < limit:
                over.append({"vertex": v.index, "influences": n})

    findings = []
    if mod is None:
        findings.append(_finding("noArmatureModifier", 1, [], "bl_set_parent type ARMATURE_NAME or ARMATURE_AUTO"))
    elif not (mod.show_viewport and mod.show_render):
        findings.append(_finding("armatureModifierDisabled", 1, [mod.name], "bl_set_modifier show_viewport/show_render"))
    elif getattr(mod, "object", None) is None:
        findings.append(_finding("armatureModifierHasNoObject", 1, [mod.name], "bl_set_modifier object"))
    elif not getattr(mod, "use_vertex_groups", True):
        findings.append(_finding("armatureModifierIgnoresGroups", 1, [mod.name], "bl_set_modifier use_vertex_groups"))
    if n_unw:
        findings.append(_finding("unweightedVertices", n_unw, unweighted,
                                 "bl_set_parent fallback NEAREST, bl_paint_weights or bl_transfer_weights"))
    if n_sum:
        findings.append(_finding("weightSumNotOne", n_sum, sum_off, "bl_normalize_weights"))
    if n_over:
        findings.append(_finding("overMaxInfluences", n_over, over, "bl_normalize_weights max_influences",
                                 maxInfluences=max_inf))
    nd_rows = [{"group": groups[i], "weightedVertices": weighted_in[i]} for i in sorted(nondeform) if weighted_in[i]]
    if nd_rows:
        findings.append(_finding("weightsOnNonDeformBones", sum(r["weightedVertices"] for r in nd_rows), nd_rows[:limit],
                                 "bl_set_bone_properties use_deform, or bl_set_vertex_weights delete_groups"))
    if n_low:
        findings.append(_finding("weightsUnderMin", n_low, low, "bl_set_vertex_weights mode CLEAN threshold",
                                 minWeight=min_w))
    notes = {}
    if mirror is not None:
        found, mnotes = _mirror_weights(obj, groups, mirror, limit)
        if found is not None:
            findings.append(found)
        notes["mirror"] = mnotes
    nb_rows = [{"group": groups[i], "weightedVertices": weighted_in[i]} for i in sorted(nonbone) if weighted_in[i]]
    if arm is not None:
        # NOT AN ISSUE ON ITS OWN: a cloth pin or a mask group is read by its own modifier, never by the armature.
        notes["groupsNoBoneReads"] = nb_rows[:limit]
        have = {groups[i] for i in deform if weighted_in[i]}
        unused = [b.name for b in arm.data.bones if b.use_deform and b.name not in have]
        # A ROOT OR A HELPER CAN BE DEFORM AND HOLD NOTHING ON PURPOSE, so these are listed, not failed.
        notes["deformBonesWithoutWeights"] = unused[:limit]
        notes["deformBonesWithoutWeightsCount"] = len(unused)
    return {
        "object": obj.name, "armature": arm.name if arm is not None else None,
        "modifier": mod.name if mod is not None else None,
        "counted": ("vertex groups naming a deform bone of %s" % arm.name) if arm is not None else "every vertex group",
        "vertexCount": len(obj.data.vertices),
        "clean": not findings, "issues": findings, "notes": notes, "notMeasured": not_measured,
        "maxPerVertex": top, "perVertex": {str(k): hist[k] for k in sorted(hist)},
        "sumRange": [round(lo_sum, 6), round(hi_sum, 6)] if lo_sum is not None else None,
        "maxInfluences": max_inf, "tolerance": tol,
    }


def _mirror_spec(raw, tail):
    """rig_weight_report mirror, checked: None, or (axis index, tolerance, weight tolerance, name rule)."""
    if raw is None:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise MifOpError("mirror is {axis, tolerance, weightTolerance, nameRule} (or true for the defaults), got %r. %s"
                         % (raw, tail))
    extra = sorted(k for k in raw if k not in _MIRROR_KEYS)   # one reject_unknown per op (parity_check): keyed here
    if extra:
        raise MifOpError("mirror takes %s; %s %s not among them. %s"
                         % (", ".join(_MIRROR_KEYS), ", ".join(extra), "is" if len(extra) == 1 else "are", tail))
    axis = str(raw.get("axis", "X")).upper()
    if axis not in ("X", "Y", "Z"):
        raise MifOpError("mirror.axis must be X, Y or Z, got %r. %s" % (raw.get("axis"), tail))
    tol = take_float(raw, "tolerance", default=1e-4)
    if tol <= 0.0:
        raise MifOpError("mirror.tolerance must be above 0 (mesh units), got %g. %s" % (tol, tail))
    wtol = take_float(raw, "weightTolerance", default=0.01)
    if wtol <= 0.0 or wtol >= 1.0:
        raise MifOpError("mirror.weightTolerance must be above 0 and under 1, got %g. %s" % (wtol, tail))
    from .ops_pose import parse_name_rule   # noqa: PLC0415 - one side rule for every op that pairs
    rule = parse_name_rule(raw.get("nameRule", "FLIP_NAME"), key="mirror.nameRule", verb="measured")
    return ("XYZ".index(axis), tol, wtol, rule)


def _mirror_weights(obj, groups, spec, limit):
    """(finding or None, notes): every + side vertex's weights against its mirror vertex's in the partner groups."""
    from mathutils import kdtree        # noqa: PLC0415 - offline suites stub mathutils without submodules
    from .ops_pose import partner_name  # noqa: PLC0415
    ax, tol, wtol, rule = spec
    verts = obj.data.vertices
    tree = kdtree.KDTree(len(verts))
    for v in verts:
        tree.insert(v.co, v.index)
    tree.balance()
    by_name = {n: i for i, n in groups.items()}
    partner = {}
    for i, n in groups.items():
        other = partner_name(n, rule)
        partner[i] = by_name.get(other, -1) if other is not None else i
    weights = [{ge.group: ge.weight for ge in v.groups if ge.group in groups} for v in verts]
    rows, n_off, lonely, pairs = [], 0, 0, 0
    for v in verts:
        if v.co[ax] <= tol:
            continue
        m = v.co.copy()
        m[ax] = -m[ax]
        _co, j, dist = tree.find(m)
        if j is None or dist > tol:
            lonely += 1
            continue
        pairs += 1
        mine, theirs = weights[v.index], weights[j]
        for g in sorted(set(mine) | {k for k in partner if partner[k] in theirs}):
            w = mine.get(g, 0.0)
            pg = partner.get(g, -1)
            pw = theirs.get(pg, 0.0) if pg >= 0 else 0.0
            if abs(w - pw) > wtol:
                n_off += 1
                if len(rows) < limit:
                    rows.append({"vertex": v.index, "mirrorVertex": j, "group": groups[g], "weight": round(w, 6),
                                 "partnerGroup": groups[pg] if pg >= 0 else None, "partnerWeight": round(pw, 6)})
    notes = {"axis": "XYZ"[ax], "pairsChecked": pairs, "verticesWithoutMirror": lonely,
             "groupsWithoutPartner": sorted(groups[i] for i, p in partner.items() if p < 0)[:limit]}
    if not n_off:
        return None, notes
    return _finding("weightsOutOfMirror", n_off, rows, "bl_set_vertex_weights mode MIRROR from the side that is right",
                    weightTolerance=wtol), notes


# ------------------------------------------------------------------------------------------------------ rig audit

RIG_AUDIT_PARAMS = ("object", "name", "tolerance", "minLength", "nameRule", "listLimit")


def _hidden(bone, data, v4):
    """True when the viewport cannot show this bone: hidden itself, or every collection (4.0+) / layer (3.6) it is on
    is hidden. A bone in no collection is always shown on 4.0+."""
    if getattr(bone, "hide", False):
        return True
    if v4:
        # the bone's own list (Bone.collections, 4.0+): asking every collection for the bone is quadratic in bones
        cols = list(getattr(bone, "collections", None) or [])
        return bool(cols) and not any(getattr(c, "is_visible_effectively", c.is_visible) for c in cols)
    return not any(a and b for a, b in zip(bone.layers, data.layers))


def op_rig_audit(params):
    """Audit an armature for what breaks a mirrored pose, a bind or an export: short bones, more than one deform root,
    an unapplied object transform, bone names equal but for case (bonesEqualButForCase, each group - an engine that
    ignores case merges them; 2026-12-02), a side bone with no partner or a partner out of mirror, constraints and
    drivers that do not evaluate, bones the viewport hides, deform bones no skin uses and weights on bones whose deform is off.
    Read-only. tolerance (default 0.001 units, a design choice: 1 mm in a metre scene) is the mirror match; minLength
    (default 0.001 units) the shortest bone; nameRule (default FLIP_NAME) pairs the sides."""
    tail = "NOTHING was measured."
    reject_unknown(params, RIG_AUDIT_PARAMS, "rig_audit")
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "ARMATURE":
        raise MifOpError("'%s' is a %s, not an ARMATURE. %s" % (obj.name, obj.type, tail))
    tol = take_float(params, "tolerance", default=0.001)
    if tol <= 0.0:
        raise MifOpError("tolerance must be above 0 (armature units), got %g. %s" % (tol, tail))
    min_len = take_float(params, "minLength", default=0.001)
    if min_len < 0.0:
        raise MifOpError("minLength must be 0 or more (armature units), got %g. %s" % (min_len, tail))
    from .ops_pose import parse_name_rule, partner_name   # noqa: PLC0415 - one side rule for every op that pairs
    from .ops_rig import _bone_roll                         # noqa: PLC0415
    rule = parse_name_rule(params.get("nameRule", "FLIP_NAME"), verb="measured")
    limit = _limit(params, tail)
    data = obj.data
    bones = list(data.bones)
    if not bones:
        raise MifOpError("'%s' has no bones. %s" % (obj.name, tail))
    v4 = bpy.app.version >= (4, 0, 0)
    findings, notes = [], {}

    short = [{"bone": b.name, "length": round(b.length, 6)} for b in bones if b.length < min_len]
    if short:
        findings.append(_finding("shortBones", len(short), short[:limit], "bl_set_bone_rest head/tail", minLength=min_len))
    roots = [b.name for b in bones if b.use_deform and not _deform_parent(b)]
    if len(roots) > 1:
        findings.append(_finding("multipleDeformRoots", len(roots), roots[:limit],
                                 "bl_set_bone_properties parent, so one deform bone is the root an engine binds to"))
    loc, rot, scl = obj.matrix_world.decompose()
    off = []
    if any(abs(s - 1.0) > 1e-4 for s in scl):
        off.append({"scale": [round(s, 6) for s in scl]})
    if abs(rot.angle) > 1e-4:
        off.append({"rotationDeg": round(math.degrees(rot.angle), 4)})
    if off:
        findings.append(_finding("unappliedObjectTransform", 1, off, "bl_apply_transform rotation and scale"))

    # NAMES EQUAL BUT FOR CASE (FOUND 2026-11-29, BUILT 2026-12-02): Blender keeps Hand and hand as two bones, and an
    # engine that compares names without case (Unreal's FName) imports them as one. Each group listed, as mesh_quality's
    # kit check lists asset names.
    by_fold = {}
    for b in bones:
        by_fold.setdefault(b.name.casefold(), []).append(b.name)
    case_groups = [sorted(g) for g in by_fold.values() if len(g) > 1]
    if case_groups:
        findings.append(_finding("bonesEqualButForCase", len(case_groups), case_groups[:limit],
                                 "bl_rename_bones, so no two names differ only in case - an engine that ignores case "
                                 "merges them"))

    # THE MIRROR: head, tail and roll of each side bone against its partner's, across the armature's X.
    names = {b.name: b for b in bones}
    lonely, apart, seen = [], [], set()
    for b in bones:
        other = partner_name(b.name, rule)
        if other is None or b.name in seen:
            continue
        p = names.get(other)
        if p is None:
            lonely.append(b.name)
            continue
        seen.update((b.name, other))
        mh = Vector((-p.head_local.x, p.head_local.y, p.head_local.z))
        mt = Vector((-p.tail_local.x, p.tail_local.y, p.tail_local.z))
        d = max((b.head_local - mh).length, (b.tail_local - mt).length)
        dr = abs(math.degrees(_bone_roll(b) + _bone_roll(p)))
        dr = min(dr % 360.0, 360.0 - dr % 360.0)
        if d > tol or dr > 0.5:
            apart.append({"bone": b.name, "partner": other, "offBy": round(d, 6), "rollOffDeg": round(dr, 4)})
    if lonely:
        findings.append(_finding("sideBoneWithoutPartner", len(lonely), lonely[:limit],
                                 "bl_set_bone_rest mirror createMissing"))
    if apart:
        findings.append(_finding("partnersOutOfMirror", len(apart), apart[:limit],
                                 "bl_set_bone_rest mirror, or recalc_roll"))
    notes["pairsChecked"] = len(seen) // 2

    bad_con = []
    for pb in obj.pose.bones:
        for c in pb.constraints:
            # A TARGET DELETED UNDER A CONSTRAINT leaves it reading is_valid True (measured on 3.6.23, 4.2.17, 4.4.0,
            # 5.0.1 and 5.2.1): target None is checked too, on every constraint that has one
            lost = hasattr(c, "target") and c.target is None and c.type not in ("ARMATURE",)
            if not c.mute and (lost or not getattr(c, "is_valid", True)):
                bad_con.append({"bone": pb.name, "constraint": c.name, "type": c.type,
                                "why": "no target" if lost else "Blender marks it invalid"})
    if bad_con:
        findings.append(_finding("invalidConstraints", len(bad_con), bad_con[:limit],
                                 "bl_set_constraint target, or bl_remove_constraint"))
    ad = obj.animation_data
    bad_drv = [{"dataPath": d.data_path, "index": d.array_index} for d in (ad.drivers if ad else [])
               if not d.driver.is_valid]
    if bad_drv:
        findings.append(_finding("invalidDrivers", len(bad_drv), bad_drv[:limit], "bl_driver_diagnose then bl_driver_edit"))
    hidden = [b.name for b in bones if _hidden(b, data, v4)]
    if hidden:
        findings.append(_finding("hiddenBones", len(hidden), hidden[:limit],
                                 "bl_set_bone_collections (4.0+: show the collection) or unhide the bone"))

    # THE SKINS: every mesh whose Armature modifier points here.
    skinned = [o for o in bpy.data.objects if o.type == "MESH"
               and any(m.type == "ARMATURE" and m.object is obj for m in o.modifiers)]
    used, nd_weights = set(), {}
    for o in skinned:
        idx = {g.index: g.name for g in o.vertex_groups}
        for v in o.data.vertices:
            for ge in v.groups:
                n = idx.get(ge.group)
                if n is None or ge.weight <= 0.0 or n not in names:
                    continue
                if names[n].use_deform:
                    used.add(n)
                else:
                    nd_weights.setdefault(n, set()).add(o.name)
    if nd_weights:
        rows = [{"bone": n, "meshes": sorted(m)} for n, m in sorted(nd_weights.items())]
        findings.append(_finding("weightsOnNonDeformBones", len(rows), rows[:limit], "bl_rig_weight_report on each mesh"))
    if skinned:
        unused = [b.name for b in bones if b.use_deform and b.name not in used]
        notes["deformBonesNoSkinUses"] = unused[:limit]
        notes["deformBonesNoSkinUsesCount"] = len(unused)
    segs = [b.name for b in bones if b.use_deform and b.bbone_segments > 1]
    notes["deformBendyBones"] = segs[:limit]     # an engine importer reads one segment
    modes = {}
    for pb in obj.pose.bones:
        modes[pb.rotation_mode] = modes.get(pb.rotation_mode, 0) + 1
    notes["rotationModes"] = modes
    return {
        "object": obj.name, "boneCount": len(bones), "deformBoneCount": sum(1 for b in bones if b.use_deform),
        "deformRoots": roots[:limit], "skinnedMeshes": sorted(o.name for o in skinned),
        "organizedBy": "bone collections" if v4 else "bone layers",
        "clean": not findings, "issues": findings, "notes": notes, "tolerance": tol,
    }


def _deform_parent(bone):
    p = bone.parent
    while p is not None:
        if p.use_deform:
            return p
        p = p.parent
    return None


# ------------------------------------------------------------------------------------------------------ clear pose

RIG_CLEAR_POSE_PARAMS = ("object", "name", "bones", "namePrefix", "all", "channels")
_CHANNELS = ("location", "rotation", "scale")


def op_rig_clear_pose(params):
    """Clear pose bones back to their rest pose (location 0, rotation identity in each bone's own mode, scale 1) -
    Blender's Clear Transform on bones, all or picked, without keying. Each bone's change is read back, and the channels
    an action or NLA strip animates are named: they take the animation's value back at the next frame change."""
    tail = "NOTHING was changed."
    reject_unknown(params, RIG_CLEAR_POSE_PARAMS, "rig_clear_pose")
    from .ops_pose import _armature, pick_bones, rotation_path   # noqa: PLC0415
    obj = _armature(params)
    require_editable(obj, "clear the pose of")
    raw = params.get("channels", list(_CHANNELS))
    if not isinstance(raw, list) or not raw or any(c not in _CHANNELS for c in raw):
        raise MifOpError("channels is a non-empty list of %s, got %r. %s" % (", ".join(_CHANNELS), raw, tail))
    channels = [c for c in _CHANNELS if c in raw]
    picked = pick_bones(obj, params, "changed", default_all=True)
    identity = {"rotation_quaternion": (1.0, 0.0, 0.0, 0.0), "rotation_euler": (0.0, 0.0, 0.0),
                "rotation_axis_angle": (0.0, 0.0, 1.0, 0.0)}
    rows, paths = [], set()
    for pb in picked:
        before = {}
        if "location" in channels:
            before["location"] = list(pb.location)
        if "rotation" in channels:
            before[rotation_path(pb)] = list(getattr(pb, rotation_path(pb)))
        if "scale" in channels:
            before["scale"] = list(pb.scale)
        moved = []
        for path, val in before.items():
            want = identity.get(path, (1.0, 1.0, 1.0) if path == "scale" else (0.0, 0.0, 0.0))
            if any(abs(a - b) > 1e-7 for a, b in zip(val, want)):
                moved.append(path)
            setattr(pb, path, want)
            paths.add(pb.path_from_id(path))
        if moved:
            rows.append({"bone": pb.name, "rotationMode": pb.rotation_mode, "cleared": moved,
                         "before": {p: [round(x, 6) for x in before[p]] for p in moved}})
    bpy.context.view_layer.update()
    from .ops_anim import animated_channels   # noqa: PLC0415
    animated = animated_channels(obj, paths)
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    away = []
    for pb in picked:
        epb = ev.pose.bones[pb.name]
        d = (epb.matrix.to_translation() - pb.bone.matrix_local.to_translation()).length
        q = epb.matrix.to_3x3().normalized().to_quaternion().rotation_difference(
            pb.bone.matrix_local.to_3x3().normalized().to_quaternion())
        ang = math.degrees(q.angle)
        ang = min(ang, 360.0 - ang)
        if d > 1e-5 or ang > 1e-3:
            away.append({"bone": pb.name, "fromRestUnits": round(d, 6), "fromRestDeg": round(ang, 4),
                         "constraints": [c.type for c in pb.constraints if not c.mute] or None})
    return {
        "object": obj.name, "bonesPicked": len(picked), "bonesChanged": len(rows), "channels": channels,
        "changes": rows[:200],
        # A CLEAR OF AN ANIMATED CHANNEL READS BACK AND DOES NOT LAST: the next frame change puts the action's value back.
        "animatedChannels": sorted(animated)[:200],
        "animatedChannelCount": len(animated),
        # WHERE THE BONES STAND NOW, through the depsgraph: a constraint, a parent still posed outside the pick, or a
        # driver can hold a cleared bone away from its rest.
        "evaluatedAwayFromRest": away[:200],
        "keyed": False,
    }


# ---------------------------------------------------------------------------------------------------- weight repair

RIG_WEIGHT_REPAIR_PARAMS = ("object", "name", "armature", "method", "maxInfluences", "bones")
_REPAIR_METHODS = ("DIFFUSE", "NEAREST")


def _deform_unweighted(obj, arm):
    """Indices of obj's vertices holding no weight above 0 in a group that names a deform bone of arm."""
    deform = {b.name for b in arm.data.bones if b.use_deform}
    dg = {vg.index for vg in obj.vertex_groups if vg.name in deform}
    return [v.index for v in obj.data.vertices if not any(g.group in dg and g.weight > 0.0 for g in v.groups)]


def _skin_armature(obj, params, verb, tail):
    """(armature, deform bone names) of a skinned mesh: params' armature, else its Armature modifier's - refused when
    no Armature modifier on the mesh reads it, or it has no deform bone. rig_weight_repair's and weights_smooth's."""
    mod = _skin_modifier(obj)
    arm_name = take(params, "armature", default=None, kind=str)
    if arm_name is not None:
        arm = bpy.data.objects.get(arm_name)
        if arm is None or arm.type != "ARMATURE":
            raise MifOpError("armature '%s' is not an ARMATURE object in this file. %s" % (arm_name, tail))
    else:
        arm = getattr(mod, "object", None) if mod is not None else None
        if arm is None or arm.type != "ARMATURE":
            raise MifOpError("'%s' has no Armature modifier with an armature, so there is no skin to %s - bind it "
                             "first (bl_set_parent type ARMATURE_AUTO or ARMATURE_NAME), or pass armature. %s"
                             % (obj.name, verb, tail))
    if not any(m.type == "ARMATURE" and m.object is arm for m in obj.modifiers):
        raise MifOpError("no Armature modifier on '%s' reads '%s', so weights for its bones would deform nothing - "
                         "bl_set_parent type ARMATURE_NAME adds one. %s" % (obj.name, arm.name, tail))
    deform = [b.name for b in arm.data.bones if b.use_deform]
    if not deform:
        raise MifOpError("'%s' has no deform bone to give weight to. %s" % (arm.name, tail))
    return arm, deform


def op_rig_weight_repair(params):
    """Fill the vertices of an existing skin that no deform bone holds - what Bone Heat Weighting leaves when it 'failed
    to find a solution' - without re-weighting the rest. method DIFFUSE (default) spreads the weighted neighbours'
    weights in along the mesh's edges, one ring a pass (a piece with no weighted vertex takes NEAREST's); NEAREST weighs
    each by 1 / distance^2 to the nearest maxInfluences (default 4, 1-8) deform bone segments. bones narrows the bones a
    fill may give weight to. The same fill set_parent's fallback runs after a heat bind, here on a skin as it stands:
    every vertex that already had a deform weight is read back unchanged."""
    tail = "NOTHING was changed."
    reject_unknown(params, RIG_WEIGHT_REPAIR_PARAMS, "rig_weight_repair")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "weight")
    method = str(take(params, "method", default="DIFFUSE", kind=str)).upper()
    if method not in _REPAIR_METHODS:
        raise MifOpError("method must be DIFFUSE or NEAREST, got %r. %s" % (params.get("method"), tail))
    max_inf = take_int(params, "maxInfluences", default=4)
    if not 1 <= max_inf <= 8:
        raise MifOpError("maxInfluences must be 1-8, got %d. %s" % (max_inf, tail))
    arm, deform = _skin_armature(obj, params, "repair", tail)
    only = None
    names = params.get("bones")
    if names is not None:
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names):
            raise MifOpError("bones is a non-empty list of bone names. %s" % tail)
        missing = [n for n in names if arm.data.bones.get(n) is None]
        if missing:
            raise MifOpError("'%s' has no bone(s) %s. %s" % (arm.name, ", ".join(missing[:20]), tail))
        only = {n for n in names if arm.data.bones[n].use_deform}
        if not only:
            raise MifOpError("none of %s deforms, so none can take weight. %s" % (", ".join(names[:20]), tail))
    locked = sorted(vg.name for vg in obj.vertex_groups if vg.lock_weight and vg.name in set(deform))
    if locked and (only is None or set(locked) & only):
        raise MifOpError("vertex group(s) %s are locked (lock_weight), and the fill could write them. Unlock them "
                         "(bl_set_vertex_weights lock false) or pass bones without them. %s"
                         % (", ".join(locked[:20]), tail))
    empty = _deform_unweighted(obj, arm)
    groups_before = {vg.name for vg in obj.vertex_groups}
    if not empty:
        return {"object": obj.name, "armature": arm.name, "method": method, "verticesUnweightedBefore": 0,
                "verticesFilled": 0, "verticesUnweightedAfter": 0, "changed": False,
                "note": "every vertex already holds a deform-bone weight; nothing was written."}
    empty_set = set(empty)
    keep = [{g.group: g.weight for g in v.groups} for v in obj.data.vertices if v.index not in empty_set]
    from .ops_create import _fill_unweighted   # noqa: PLC0415 - set_parent's own fill, not a second one
    out = _fill_unweighted(obj, arm, method, max_inf, only=only)
    after_keep = [{g.group: g.weight for g in v.groups} for v in obj.data.vertices if v.index not in empty_set]
    moved = sum(1 for a, b in zip(keep, after_keep)
                if set(a) != set(b) or any(abs(a[k] - b[k]) > 1e-6 for k in a))
    deform_idx = {vg.index for vg in obj.vertex_groups if vg.name in set(deform)}
    sums, rows = [], []
    for i in empty:
        v = obj.data.vertices[i]
        ws = [(obj.vertex_groups[g.group].name, g.weight) for g in v.groups if g.group in deform_idx and g.weight > 0]
        sums.append(sum(w for _n, w in ws))
        if len(rows) < _LIST_DEFAULT:
            rows.append({"vertex": i, "weights": {n: round(w, 6) for n, w in sorted(ws, key=lambda t: -t[1])}})
    left = _deform_unweighted(obj, arm)
    return {
        "object": obj.name, "armature": arm.name, "method": method, "maxInfluences": max_inf,
        "bonesAllowed": sorted(only) if only is not None else "every deform bone",
        "verticesUnweightedBefore": len(empty), "verticesFilled": out.get("verticesFilled", 0),
        "verticesUnweightedAfter": len(left), "changed": True,
        "influencesPerFilledVertex": out.get("influencesPerFilledVertex"),
        # READ BACK from the mesh: each filled vertex's deform weights and their sum, and every other vertex unchanged
        "filledSumRange": [round(min(sums), 6), round(max(sums), 6)] if sums else None,
        "otherVerticesChanged": moved,
        "groupsCreated": sorted({vg.name for vg in obj.vertex_groups} - groups_before),
        "filled": rows,
    }


# ---------------------------------------------------------------------------------------------------- weights smooth

WEIGHTS_SMOOTH_PARAMS = ("object", "name", "armature", "groups", "iterations", "factor", "tolerance", "listLimit")
_SMOOTH_ITER_CAP = 200       # design choice: passes one call runs
_SMOOTH_VERT_CAP = 1000000   # design choice: vertices one call smooths (each written weight is one vertex_group.add)


def _read_weights(obj, np):
    """N x G weights of obj's base mesh (0 where a vertex is not in a group) and the N x G membership."""
    n, g = len(obj.data.vertices), len(obj.vertex_groups)
    w = np.zeros((n, g))
    member = np.zeros((n, g), dtype=bool)
    for v in obj.data.vertices:
        for e in v.groups:
            if e.group < g:
                w[v.index, e.group] = e.weight
                member[v.index, e.group] = True
    return w, member


def op_weights_smooth(params):
    """Smooth a skinned mesh's vertex groups in place along its edges, then normalise every vertex over the deform
    bones, locked groups untouched (2026-12-04).

    THE SMOOTH, Blender's vertex_group_smooth rule computed here the same on every build: each pass sets every vertex's
    weight in each smoothed group to (1 - factor) x its own + factor x the mean of its edge neighbours', all vertices
    from the same pass's start. groups (default every deform-bone group) names the groups smoothed; a locked one
    (lock_weight) among them is skipped and named. iterations (default 1, Blender's) passes, factor (default 0.5,
    Blender's) 0-1.

    THE NORMALISE: every vertex holding a deform weight has its UNLOCKED deform groups scaled so the deform groups sum
    to 1, the locked ones kept as they are. A vertex whose locked groups already sum to 1 or more keeps them and its
    unlocked deform weights go to 0; a vertex holding only locked weight under 1 cannot reach 1 and is named.

    READ BACK off the mesh after the write: each group's largest change, the locked groups' (0), and every weighted
    vertex's deform sum against 1 within tolerance (default 0.0001). A vertex no deform group holds is counted and left
    unweighted - smoothing gives it weight only from a weighted neighbour."""
    tail = "NOTHING was written."
    reject_unknown(params, WEIGHTS_SMOOTH_PARAMS, "weights_smooth")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "weight")
    if obj.mode != "OBJECT":
        raise MifOpError("'%s' is in %s mode; weights are read and written on the mesh in OBJECT mode. %s"
                         % (obj.name, obj.mode, tail))
    iters = take_int(params, "iterations", default=1)
    if not 1 <= iters <= _SMOOTH_ITER_CAP:
        raise MifOpError("iterations must be 1 to %d, got %d. %s" % (_SMOOTH_ITER_CAP, iters, tail))
    factor = take_float(params, "factor", default=0.5)
    if not (math.isfinite(factor) and 0.0 < factor <= 1.0):
        raise MifOpError("factor must be above 0 and at most 1 (0 would move nothing), got %r. %s"
                         % (params.get("factor"), tail))
    tol = take_float(params, "tolerance", default=1e-4)
    if not (math.isfinite(tol) and 0.0 < tol < 0.5):
        raise MifOpError("tolerance must be above 0 and under 0.5 (a weight sum's distance from 1), got %r. %s"
                         % (params.get("tolerance"), tail))
    limit = _limit(params, tail)
    arm, deform = _skin_armature(obj, params, "smooth", tail)
    vgs = obj.vertex_groups
    deform_set = set(deform)
    d_idx = [vg.index for vg in vgs if vg.name in deform_set]
    locked = {vg.index for vg in vgs if vg.lock_weight}
    names = params.get("groups")
    if names is None:
        asked = d_idx
        if not asked:
            raise MifOpError("'%s' has no vertex group named for a deform bone of '%s' - nothing to smooth. %s"
                             % (obj.name, arm.name, tail))
    else:
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names):
            raise MifOpError("groups is a non-empty list of vertex group names. %s" % tail)
        missing = [n for n in names if vgs.get(n) is None]
        if missing:
            raise MifOpError("'%s' has no vertex group(s) %s. Present: %s. %s"
                             % (obj.name, ", ".join(missing[:20]), ", ".join(vg.name for vg in vgs)[:400], tail))
        asked = sorted({vgs[n].index for n in names})
    smooth = [g for g in asked if g not in locked]
    if not smooth:
        raise MifOpError("every group asked for is locked (lock_weight): %s - unlock one (bl_set_vertex_weights lock "
                         "false) to smooth it. %s" % (", ".join(vgs[g].name for g in asked)[:400], tail))
    n = len(obj.data.vertices)
    if n > _SMOOTH_VERT_CAP:
        raise MifOpError("'%s' has %d vertices, over the %d one call smooths. %s" % (obj.name, n, _SMOOTH_VERT_CAP,
                                                                                    tail))
    import numpy as np                            # noqa: PLC0415

    w0, member0 = _read_weights(obj, np)
    w = w0.copy()
    edges = np.empty(len(obj.data.edges) * 2, dtype=np.int64)
    obj.data.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    deg = np.bincount(edges.ravel(), minlength=n).astype(float)
    has_nb = deg > 0
    for _k in range(iters):
        sub = w[:, smooth]
        acc = np.zeros_like(sub)
        np.add.at(acc, edges[:, 0], sub[edges[:, 1]])
        np.add.at(acc, edges[:, 1], sub[edges[:, 0]])
        mean = np.where(has_nb[:, None], acc / np.maximum(deg, 1.0)[:, None], sub)
        w[:, smooth] = (1.0 - factor) * sub + factor * mean
    # THE NORMALISE over the deform groups, the locked ones held
    d_lock = [g for g in d_idx if g in locked]
    d_free = [g for g in d_idx if g not in locked]
    lock_sum = w[:, d_lock].sum(axis=1) if d_lock else np.zeros(n)
    free_sum = w[:, d_free].sum(axis=1) if d_free else np.zeros(n)
    scale = np.where(free_sum > 1e-12, np.maximum(0.0, 1.0 - lock_sum) / np.maximum(free_sum, 1e-12), 0.0)
    if d_free:
        w[:, d_free] = w[:, d_free] * scale[:, None]
    # THE WRITE: every unlocked group the smooth or the normalise reaches, a vertex at a time; a weight that rose from
    # nothing joins the group, one that fell to 0 stays in it at 0 (no membership is taken away)
    touched = sorted(set(smooth) | set(d_free))
    written = 0
    for g in touched:
        vg = vgs[g]
        col, was = w[:, g], member0[:, g]
        for i in np.nonzero((was | (col > 1e-9)) & (np.abs(col - w0[:, g]) > 1e-9))[0]:
            vg.add([int(i)], float(col[i]), "REPLACE")
            written += 1
    obj.data.update()
    # READ BACK off the mesh
    w1, _m1 = _read_weights(obj, np)
    change = np.abs(w1 - w0).max(axis=0) if n else np.zeros(len(vgs))
    rows = [{"group": vgs[g].name, "maxChange": round(float(change[g]), 6), "smoothed": g in smooth,
             "deform": g in set(d_idx), "locked": g in locked}
            for g in range(len(vgs)) if g in smooth or change[g] > 0.0 or g in locked]
    dsum = w1[:, d_idx].sum(axis=1) if d_idx else np.zeros(n)
    held = (w1[:, d_idx] > 0).any(axis=1) if d_idx else np.zeros(n, dtype=bool)
    off = np.nonzero(held & (np.abs(dsum - 1.0) > tol))[0]
    return {
        "object": obj.name, "armature": arm.name, "iterations": iters, "factor": factor,
        "groupsSmoothed": [vgs[g].name for g in smooth],
        "lockedSkipped": [vgs[g].name for g in asked if g in locked],
        "normalisedOver": [vgs[g].name for g in d_free], "lockedHeld": [vgs[g].name for g in d_lock],
        "weightsWritten": written, "changed": bool(written),
        "verticesChanged": int((np.abs(w1 - w0) > 1e-6).any(axis=1).sum()) if n else 0,
        # READ BACK: per group, the largest change any vertex's weight made; a locked group's is 0
        "groups": rows,
        "lockedMaxChange": round(float(max((change[g] for g in locked), default=0.0)), 6),
        "sums": {"tolerance": tol, "verticesChecked": int(held.sum()),
                 "range": [round(float(dsum[held].min()), 6), round(float(dsum[held].max()), 6)] if held.any() else None,
                 "outOfTolerance": int(len(off)),
                 "first": [{"vertex": int(i), "sum": round(float(dsum[i]), 6)} for i in off[:limit]],
                 "allWithinTolerance": not len(off)},
        "unweightedVertices": int(n - held.sum()),
        "writtenMatchesComputed": bool(np.abs(w1[:, touched] - w[:, touched]).max() < 1e-5) if n else True,
    }


# ------------------------------------------------------------------------------------------------------ deform test

RIG_DEFORM_TEST_PARAMS = ("object", "name", "bones", "namePrefix", "all", "meshes", "angleDeg", "axes",
                          "stretchLimit", "volumeLimit", "moveTolerance", "listLimit", "sweep")
_SWEEP_KEYS = ("axis", "fromDeg", "toDeg", "steps")
_SWEEP_STEPS = 5         # design choice: a sweep's default steps, both ends included
_SWEEP_STEP_CAP = 91     # design choice: one step a degree over 90, or every 2 degrees over 180
_POSE_CAP = 400          # design choice: poses (bones x axes x 2, or bones x sweep steps) one call evaluates
_VERT_CAP = 2000000      # design choice: skinned vertices, summed over the meshes, one call reads per pose
_COLLAPSE = 0.1          # design choice: a face whose area falls under a tenth of its rest area has collapsed
_BEHIND = 0.25           # design choice: a vertex moving under a quarter of the rigid motion was left behind


def _pose_snapshot(obj):
    return {pb.name: (tuple(pb.location), tuple(pb.rotation_quaternion), tuple(pb.rotation_euler),
                      tuple(pb.rotation_axis_angle), tuple(pb.scale)) for pb in obj.pose.bones}


def _pose_restore(obj, snap):
    for pb in obj.pose.bones:
        loc, q, e, aa, s = snap[pb.name]
        pb.location, pb.rotation_quaternion, pb.rotation_euler, pb.rotation_axis_angle, pb.scale = loc, q, e, aa, s


def _eval_mesh(o, np):
    """(world vertex positions N x 3, loop triangles T x 3) of o as it evaluates now."""
    ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        mw = np.array(ev.matrix_world)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", tri)
        return co, tri.reshape(-1, 3)
    finally:
        ev.to_mesh_clear()


def _volume(co, tri, np):
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _tri_areas(co, tri, np):
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _nearest_bone(co, segs, np):
    """For each point, the index into segs of the nearest bone segment (world space)."""
    best = np.full(len(co), -1, dtype=np.int64)
    best_d = np.full(len(co), np.inf)
    for k, (a, b) in enumerate(segs):
        ab = b - a
        ln = float(ab @ ab)
        t = np.clip(((co - a) @ ab) / ln, 0.0, 1.0) if ln > 1e-18 else np.zeros(len(co))
        d = np.linalg.norm(co - (a + t[:, None] * ab), axis=1)
        closer = d < best_d
        best[closer] = k
        best_d[closer] = d[closer]
    return best


def _closed(o):
    """True when o's base mesh is closed and wound one way: every edge borders exactly two faces, which run it in
    opposite directions. Only then is the signed volume a volume - a face wound the other way makes it depend on where
    the origin is, and a rigid turn read as a 505% change on a pyramid with its base flipped (found writing the suite)."""
    seen = set()
    for p in o.data.polygons:
        vs = list(p.vertices)
        for i in range(len(vs)):
            d = (vs[i], vs[(i + 1) % len(vs)])
            if d in seen:
                return False
            seen.add(d)
    return bool(seen) and len(seen) == 2 * len(o.data.edges) and all((b, a) in seen for a, b in seen)


def _deform_meshes(obj, params, tail):
    skinned = [o for o in bpy.data.objects if o.type == "MESH"
               and any(m.type == "ARMATURE" and m.object is obj and m.show_viewport for m in o.modifiers)]
    raw = params.get("meshes")
    if raw is None:
        meshes = skinned
    else:
        if not isinstance(raw, list) or not raw or any(not isinstance(n, str) for n in raw):
            raise MifOpError("meshes is a non-empty list of mesh names. %s" % tail)
        meshes = []
        for n in raw:
            o = get_object(n, want_mesh=True)
            if o not in skinned:
                raise MifOpError("'%s' has no enabled Armature modifier on '%s', so bending its bones moves nothing "
                                 "there. %s" % (o.name, obj.name, tail))
            meshes.append(o)
    if not meshes:
        raise MifOpError("no mesh is skinned to '%s' (an enabled Armature modifier pointing at it). %s"
                         % (obj.name, tail))
    for o in meshes:
        if o.mode != "OBJECT":
            raise MifOpError("'%s' is in %s mode; the test reads meshes in OBJECT mode. %s" % (o.name, o.mode, tail))
    return meshes


def _measure_pose(m, co, row, ctx, np):
    """One posed mesh against its rest: fold the figures into the bone's row."""
    limit, tol, chain_idx, joint_idx, head, rw, far_r, deform = ctx
    move = np.linalg.norm(co - m["co"], axis=1)
    row["maxMove"] = max(row["maxMove"], float(move.max()) if len(move) else 0.0)
    score = 0.0
    if m["len"] is not None:
        ok = m["len"] > 1e-9
        r = np.linalg.norm(co[m["edges"][:, 0]] - co[m["edges"][:, 1]], axis=1)[ok] / m["len"][ok]
        if len(r):
            row["maxStretch"] = max(row["maxStretch"], float(r.max()))
            row["minStretch"] = min(row["minStretch"], float(r.min()))
            score = max(float(r.max()), 1.0 / max(float(r.min()), 1e-9))
    if m["area"] is not None:
        a1 = _tri_areas(co, m["tri"], np)
        ok = m["area"] > 1e-12
        row["collapsedFaces"] = max(row["collapsedFaces"], int((a1[ok] < _COLLAPSE * m["area"][ok]).sum()))
    if m["vol"]:
        ch = _volume(co, m["tri"], np) / m["vol"] - 1.0
        if abs(ch) > abs(row["volumeChange"]):
            row["volumeChange"] = ch
    reg = m["region"]
    out_mask = ~np.isin(reg, joint_idx) & (move > tol)
    n_out = int(out_mask.sum())
    if n_out > row["verticesLeaked"]:
        row["verticesLeaked"] = n_out
        row["leaked"] = [{"mesh": m["obj"].name, "vertex": int(i), "move": round(float(move[i]), 6),
                          "nearestBone": deform[int(reg[i])].name} for i in np.nonzero(out_mask)[0][:limit]]
    rel = m["co"] - head
    rigid = np.linalg.norm(rel @ rw.T - rel, axis=1)
    far = np.linalg.norm(rel, axis=1) > far_r
    in_mask = np.isin(reg, chain_idx) & far & (rigid > tol) & (move < _BEHIND * rigid)
    n_in = int(in_mask.sum())
    if n_in > row["verticesLeftBehind"]:
        row["verticesLeftBehind"] = n_in
        row["leftBehind"] = [{"mesh": m["obj"].name, "vertex": int(i), "move": round(float(move[i]), 6),
                              "rigidMove": round(float(rigid[i]), 6)} for i in np.nonzero(in_mask)[0][:limit]]
    return score


def _take_sweep(params, tail):
    """rig_deform_test sweep {axis, fromDeg, toDeg, steps} checked, or None: (axis, [angles in degrees])."""
    sw = params.get("sweep")
    if sw is None:
        return None
    if not isinstance(sw, dict) or set(sw) - set(_SWEEP_KEYS) or not {"axis", "fromDeg", "toDeg"} <= set(sw):
        raise MifOpError("sweep is {axis (world X, Y or Z), fromDeg, toDeg, steps (default %d)}, got %r. %s"
                         % (_SWEEP_STEPS, sw, tail))
    for k in ("angleDeg", "axes"):
        if params.get(k) is not None:
            raise MifOpError("%s is the bend-each-way test's; a sweep sets its own angles (fromDeg, toDeg, steps) "
                             "about one world axis - pass one or the other. %s" % (k, tail))
    axis = sw["axis"]
    if not isinstance(axis, str) or axis.upper() not in ("X", "Y", "Z"):
        raise MifOpError("sweep axis is the WORLD axis X, Y or Z, got %r. %s" % (axis, tail))
    lo, hi = sw["fromDeg"], sw["toDeg"]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 360.0
           for v in (lo, hi)) or lo == hi:
        raise MifOpError("sweep fromDeg and toDeg are two different angles from -360 to 360, got %r and %r. %s"
                         % (lo, hi, tail))
    steps = sw.get("steps", _SWEEP_STEPS)
    if isinstance(steps, bool) or not isinstance(steps, int) or not 2 <= steps <= _SWEEP_STEP_CAP:
        raise MifOpError("sweep steps is a whole number of poses from 2 to %d, both ends included, got %r. %s"
                         % (_SWEEP_STEP_CAP, steps, tail))
    return axis.upper(), [float(lo) + (float(hi) - float(lo)) * k / (steps - 1) for k in range(steps)]


def _fold_pose(row, step):
    """One pose's figures (a fresh row _measure_pose filled) folded into the bone's row: the worst of each."""
    row["maxStretch"] = max(row["maxStretch"], step["maxStretch"])
    row["minStretch"] = min(row["minStretch"], step["minStretch"])
    row["collapsedFaces"] = max(row["collapsedFaces"], step["collapsedFaces"])
    row["maxMove"] = max(row["maxMove"], step["maxMove"])
    if abs(step["volumeChange"]) > abs(row["volumeChange"]):
        row["volumeChange"] = step["volumeChange"]
    for n, lst in (("verticesLeaked", "leaked"), ("verticesLeftBehind", "leftBehind")):
        if step[n] > row[n]:
            row[n], row[lst] = step[n], step[lst]


def _pose_row():
    return {"maxStretch": 1.0, "minStretch": 1.0, "collapsedFaces": 0, "volumeChange": 0.0, "verticesLeaked": 0,
            "verticesLeftBehind": 0, "maxMove": 0.0, "leaked": [], "leftBehind": []}


def op_rig_deform_test(params):
    """Bend each bone of a rig through a range-of-motion test and measure what its skinned meshes do: edges stretched
    or crushed, faces that collapse, volume lost, vertices that move though they lie nearest a bone outside the bent
    chain (a weight leak), and vertices nearest the bent chain that stay behind (a missing weight). Read-only: the pose
    is put back, no key is written and the frame does not move.

    THE TEST, as Blender evaluates it: every bone goes to rest, then each tested bone in turn is rotated angleDeg
    (default 45, a design choice: a mid-range bend) each way about each of axes (default X and Z, the bend axes of a
    bone that points down its Y; add Y for twist) in its own space, and every skinned mesh (Armature modifier on the
    rig, or meshes) is read through the depsgraph against the same meshes at rest. A vertex's REGION is the deform bone
    nearest it at rest (bone segments, world space): the bent bone and its descendants are the chain; its deform parent
    is the joint's other side. stretchLimit (default 1.5, deformation_stretch's threshold) flags an edge longer than
    1.5x rest or shorter than 1/1.5; volumeLimit (default 0.05) a closed mesh's volume change; moveTolerance (default
    0.05 of the bent bone's length) the movement that counts.

    SWEEP {axis, fromDeg, toDeg, steps} (2026-12-04) replaces the bend each way: each tested bone, the rest at rest,
    is turned about the WORLD axis through its head to every angle from fromDeg to toDeg in steps poses (both ends
    included), and each pose's stretch, crush, collapsed faces, volume change and largest move is returned per step,
    with the worst step per bone (by stretch, and by volume on a closed mesh). The findings read the worst of the
    steps, the same as the bend each way."""
    tail = "NOTHING was measured, and the pose was not touched."
    reject_unknown(params, RIG_DEFORM_TEST_PARAMS, "rig_deform_test")
    from .ops_pose import _armature, pick_bones   # noqa: PLC0415
    obj = _armature(params, verb="measured")
    sweep = _take_sweep(params, tail)
    angle = take_float(params, "angleDeg", default=45.0)
    if not (math.isfinite(angle) and 1.0 <= angle <= 180.0):
        raise MifOpError("angleDeg must be 1 to 180, got %r. %s" % (params.get("angleDeg"), tail))
    axes = params.get("axes", ["X", "Z"])
    if (not isinstance(axes, list) or not axes or any(not isinstance(a, str) or a.upper() not in ("X", "Y", "Z")
                                                      for a in axes) or len({a.upper() for a in axes}) != len(axes)):
        raise MifOpError("axes is a list of different axes from X, Y, Z (the bone's own; Y runs down the bone), got "
                         "%r. %s" % (axes, tail))
    axes = [a.upper() for a in axes]
    stretch = take_float(params, "stretchLimit", default=1.5)
    if not (math.isfinite(stretch) and stretch > 1.0):
        raise MifOpError("stretchLimit must be above 1 (a length ratio), got %r. %s"
                         % (params.get("stretchLimit"), tail))
    vol_lim = take_float(params, "volumeLimit", default=0.05)
    if not (math.isfinite(vol_lim) and 0.0 < vol_lim < 1.0):
        raise MifOpError("volumeLimit must be above 0 and under 1 (a share of the volume), got %r. %s"
                         % (params.get("volumeLimit"), tail))
    move_tol = take_float(params, "moveTolerance", default=0.05)
    if not (math.isfinite(move_tol) and 0.0 < move_tol < 1.0):
        raise MifOpError("moveTolerance must be above 0 and under 1 (a share of the bent bone's length), got %r. %s"
                         % (params.get("moveTolerance"), tail))
    limit = _limit(params, tail)
    given = any(params.get(k) is not None for k in ("bones", "namePrefix", "all"))
    picked = pick_bones(obj, params, "measured", default_all=True)
    if not given:
        picked = [pb for pb in picked if pb.bone.use_deform]
    if not picked:
        raise MifOpError("'%s' has no deform bone to test; pass bones. %s" % (obj.name, tail))
    meshes = _deform_meshes(obj, params, tail)
    n_poses = len(picked) * (len(sweep[1]) if sweep else len(axes) * 2)
    if n_poses > _POSE_CAP:
        raise MifOpError("%d bones x %s is %d poses, over the %d one call evaluates - pass fewer bones or %s. %s"
                         % (len(picked), "%d sweep steps" % len(sweep[1]) if sweep else "%d axes x 2 directions"
                            % len(axes), n_poses, _POSE_CAP, "steps" if sweep else "axes", tail))
    if sum(len(o.data.vertices) for o in meshes) > _VERT_CAP:
        raise MifOpError("the meshes hold over %d vertices; test one at a time (meshes). %s" % (_VERT_CAP, tail))
    import numpy as np                            # noqa: PLC0415
    from mathutils import Matrix                  # noqa: PLC0415

    snap = _pose_snapshot(obj)
    frame = bpy.context.scene.frame_current
    rad = math.radians(angle)
    deform = [b for b in obj.data.bones if b.use_deform]
    mw = obj.matrix_world
    wscale = mw.to_scale().length / math.sqrt(3.0)
    segs = [(np.array(mw @ b.head_local), np.array(mw @ b.tail_local)) for b in deform]
    dindex = {b.name: k for k, b in enumerate(deform)}
    results, base = [], []
    try:
        for pb in obj.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        for o in meshes:
            co, tri = _eval_mesh(o, np)
            edges = np.array([tuple(e.vertices) for e in o.data.edges], dtype=np.int64).reshape(-1, 2)
            if len(co) != len(o.data.vertices):
                edges = np.zeros((0, 2), dtype=np.int64)    # a modifier changes the topology: no edge pairs up
            closed = bool(len(o.data.polygons)) and _closed(o)
            base.append({"obj": o, "co": co, "tri": tri, "edges": edges,
                         "len": np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1) if len(edges) else None,
                         "area": _tri_areas(co, tri, np) if len(tri) else None,
                         "vol": _volume(co, tri, np) if closed and len(tri) else None,
                         "region": _nearest_bone(co, segs, np) if segs else np.full(len(co), -1)})
        closed_any = any(m["vol"] for m in base)
        for pb in picked:
            b = pb.bone
            chain = {pb.name} | {c.name for c in b.children_recursive}
            chain_idx = np.array(sorted(dindex[n] for n in chain if n in dindex), dtype=np.int64)
            par = _deform_parent(b)
            joint = set(chain_idx.tolist()) | ({dindex[par.name]} if par is not None else set())
            joint_idx = np.array(sorted(joint), dtype=np.int64)
            tol = move_tol * max(b.length, 1e-6) * wscale
            head = np.array(mw @ b.head_local)
            row = dict(_pose_row(), bone=pb.name, deform=b.use_deform, worstPose=None)
            worst = -1.0
            r3 = mw.to_3x3() @ b.matrix_local.to_3x3()
            if sweep:
                # THE WORLD AXIS IN THE BONE'S OWN SPACE: every other bone is at rest, so the bone's rest matrix
                # (armature space) under the object's is the whole of its world turn; normalised, as a scaled object
                # stretches the axis it carries
                waxis = Vector({"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[sweep[0]])
                laxis = (r3.inverted() @ waxis).normalized()
                poses = [({"axis": "world " + sweep[0], "angleDeg": round(a, 6)},
                          Matrix.Rotation(math.radians(a), 4, laxis)) for a in sweep[1]]
                row["steps"] = []
            else:
                poses = [({"axis": axis, "angleDeg": sign * angle}, Matrix.Rotation(sign * rad, 4, axis))
                         for axis in axes for sign in (1, -1)]
            worst_vol = None
            for label, local in poses:
                pb.matrix_basis = local
                bpy.context.view_layer.update()
                # THE RIGID MOTION the chain would make: the bone's own rotation, taken to world space, about its head
                rw = np.array(r3 @ local.to_3x3() @ r3.inverted())
                ctx = (limit, tol, chain_idx, joint_idx, head, rw, 0.25 * b.length * wscale, deform)
                score, step = 0.0, _pose_row()
                for m in base:
                    co, _t = _eval_mesh(m["obj"], np)
                    if len(co) != len(m["co"]):
                        raise MifOpError("'%s' changes its vertex count when posed, so no vertex can be set "
                                         "against its rest. The pose was put back." % m["obj"].name)
                    score = max(score, _measure_pose(m, co, step, ctx, np))
                _fold_pose(row, step)
                if score > worst:
                    worst, row["worstPose"] = score, label
                if sweep:
                    row["steps"].append({"angleDeg": label["angleDeg"], "maxStretch": round(step["maxStretch"], 4),
                                         "minStretch": round(step["minStretch"], 4),
                                         "collapsedFaces": step["collapsedFaces"],
                                         "volumeChange": round(step["volumeChange"], 4) if closed_any else None,
                                         "maxMove": round(step["maxMove"], 6),
                                         "verticesLeaked": step["verticesLeaked"],
                                         "verticesLeftBehind": step["verticesLeftBehind"]})
                    if closed_any and (worst_vol is None or abs(step["volumeChange"]) > abs(worst_vol[1])):
                        worst_vol = (label["angleDeg"], step["volumeChange"])
                pb.matrix_basis = Matrix.Identity(4)
            if sweep:
                # THE WORST STEP: the one whose worst edge ratio (stretched, or crushed taken as its inverse) is largest
                row["worstStep"] = {"angleDeg": row["worstPose"]["angleDeg"], "by": "stretch",
                                    "stretchRatio": round(worst, 4)}
                row["worstVolumeStep"] = ({"angleDeg": worst_vol[0], "volumeChange": round(worst_vol[1], 4)}
                                          if worst_vol else None)
            bpy.context.view_layer.update()
            for k in ("maxStretch", "minStretch", "volumeChange"):
                row[k] = round(row[k], 4)
            row["maxMove"] = round(row["maxMove"], 6)
            row["regionVertices"] = int(sum(int(np.isin(m["region"], chain_idx).sum()) for m in base))
            if not row["leaked"]:
                row.pop("leaked")
            if not row["leftBehind"]:
                row.pop("leftBehind")
            results.append(row)
    finally:
        _pose_restore(obj, snap)
        bpy.context.view_layer.update()
    restored = _pose_snapshot(obj) == snap
    findings = []
    checks = (
        ("stretchedEdges", "maxStretch", lambda r: r["maxStretch"] > stretch,
         "bl_set_vertex_weights mode SMOOTH across the joint, or more edge loops there"),
        ("crushedEdges", "minStretch", lambda r: r["minStretch"] < 1.0 / stretch,
         "bl_set_vertex_weights mode SMOOTH across the joint, or more edge loops there"),
        ("collapsedFaces", "collapsedFaces", lambda r: r["collapsedFaces"] > 0,
         "spread the joint's weights (bl_set_vertex_weights SMOOTH) or add edge loops"),
        ("volumeChange", "volumeChange", lambda r: abs(r["volumeChange"]) > vol_lim,
         "the Armature modifier's use_deform_preserve_volume (bl_set_modifier), or a corrective shape key"),
        ("weightLeak", "verticesLeaked", lambda r: r["verticesLeaked"] > 0,
         "bl_rig_weight_report on the mesh, then bl_set_vertex_weights remove or mode CLEAN on the leaking group"),
        ("verticesLeftBehind", "verticesLeftBehind", lambda r: r["verticesLeftBehind"] > 0,
         "bl_rig_weight_repair, bl_paint_weights or bl_transfer_weights for the chain's bones"),
        ("boneMovesNothing", "regionVertices",
         lambda r: r["deform"] and r["regionVertices"] > 0 and r["maxMove"] <= 1e-6,
         "bl_rig_weight_repair bones [the bone], or bl_set_parent ARMATURE_AUTO bones [the bone]"))
    for key, field, test, fix in checks:
        hit = [r for r in results if test(r)]
        if hit:
            findings.append(_finding(key, len(hit), [{"bone": r["bone"], field: r[field], "worstPose": r["worstPose"]}
                                                     for r in hit[:limit]], fix))
    shape = ({"sweep": {"axis": "world " + sweep[0], "fromDeg": sweep[1][0], "toDeg": sweep[1][-1],
                        "steps": len(sweep[1]), "anglesDeg": [round(a, 6) for a in sweep[1]]}}
             if sweep else {"angleDeg": angle, "axes": axes})
    return dict(shape, **{
        "object": obj.name, "meshes": [o.name for o in meshes],
        "bonesTested": len(results), "posesTested": n_poses, "clean": not findings, "issues": findings,
        "bones": results[:_LIST_CAP],
        "limits": {"stretchLimit": stretch, "volumeLimit": vol_lim, "moveTolerance": move_tol,
                   "collapsedUnderAreaShare": _COLLAPSE, "leftBehindUnderRigidShare": _BEHIND},
        "closedMeshes": [m["obj"].name for m in base if m["vol"]],
        # READ BACK: every pose bone's channels compared, value for value, with what they were before the test
        "poseRestored": restored, "frame": bpy.context.scene.frame_current,
        "frameMoved": bpy.context.scene.frame_current != frame, "keyed": False,
    })


# -------------------------------------------------------------------------------------------------- skeleton profile

RIG_SKELETON_PROFILE_PARAMS = ("object", "name", "listLimit")
_SIDE_STYLES = ((r"\.L$|\.R$", ".L / .R"), (r"\.l$|\.r$", ".l / .r"), (r"_L$|_R$", "_L / _R"), (r"_l$|_r$", "_l / _r"),
                (r"-L$|-R$", "-L / -R"), (r"^(Left|Right)", "Left / Right first"),
                (r"(Left|Right)$", "Left / Right last"), (r"^(L|R)_", "L_ / R_ first"), (r"^(l|r)_", "l_ / r_ first"))
_END_BONE = r"(_end|\.end|end|_leaf|_nub|nub|_tip)$"
_TOWARD_CHILD_DEG = 30.0   # design choice: a bone whose tail points over 30 degrees off its one child's head


def _axis_name(v):
    k = max(range(3), key=lambda i: abs(v[i]))
    return ("+" if v[k] >= 0 else "-") + "XYZ"[k]


def _profile_roles(bones, limit):
    """build_body's role reader over every bone, without its refusal: (roles, missing, ambiguous)."""
    from .ops_body import _CENTER_BASES, _ROLE_BASES, _ROLES, _side_and_base   # noqa: PLC0415 - build_body's reader
    parsed = {b.name: _side_and_base(b.name) for b in bones}
    roles, missing, ambiguous = {}, [], {}
    for key in ["%s_%s" % (r, s) for r in _ROLES + ("ball",) for s in ("l", "r")] + ["pelvis", "neck", "head"]:
        if key in _CENTER_BASES:
            side, bases = None, _CENTER_BASES[key]
        else:
            role, side = key.rsplit("_", 1)
            bases = _ROLE_BASES[role]
        hits = [b for b in bones if parsed[b.name][0] == side and parsed[b.name][1] in bases]
        if len(hits) > 1:
            hits = [b for b in hits if b.use_deform] or hits
        if len(hits) > 1:
            hits = [b for b in hits if parsed[b.name][1] == bases[0]] or hits
        if len(hits) == 1:
            roles[key] = hits[0].name
        elif hits:
            ambiguous[key] = sorted(b.name for b in hits)[:limit]
        else:
            missing.append(key)
    core = ["%s_%s" % (r, s) for r in _ROLES for s in ("l", "r")]
    return roles, missing, ambiguous, all(k in roles for k in core) and ("neck" in roles or "head" in roles)


def _profile_chains(by, roles, limit, re):
    chains = {}
    top = by.get(roles.get("neck") or roles.get("head") or "")
    pelvis = by.get(roles.get("pelvis") or "")
    stop = pelvis.name if pelvis is not None else None
    if top is not None:
        # BY NAME: a bone's .parent is a new Python wrapper on every read, so `is` never matches it
        spine, p = [], top.parent
        while p is not None and p.name != stop:
            spine.append(p.name)
            p = p.parent
        if pelvis is not None and p is None:
            chains["spine"] = None
            chains["spineNote"] = "the neck is not below the pelvis in the hierarchy, so the spine is not counted"
        else:
            chains["spine"] = list(reversed(spine))
    if "neck" in roles and "head" in roles:
        n, p = 0, by[roles["head"]].parent
        while p is not None and p.name != roles["neck"]:
            n, p = n + 1, p.parent
        chains["neckBones"] = n + 1 if p is not None else None
    fingers = {}
    for s in ("l", "r"):
        hand = by.get(roles.get("hand_" + s) or "")
        if hand is None:
            continue
        rows = []
        for c in hand.children:
            if re.search("twist", c.name, re.I):
                continue
            n, q = 1, c
            while q.children:
                q, n = q.children[0], n + 1
            rows.append({"first": c.name, "bones": n})
        fingers[s] = {"chains": len(rows), "detail": rows[:limit]}
    chains["fingers"] = fingers
    return chains, pelvis


def op_rig_skeleton_profile(params):
    """Profile an armature's skeleton: naming (prefixes and side style, mixed styles flagged), the humanoid roles found
    and missing, the spine, neck, finger, twist and end bones, its height in metres, which way it faces and which way
    is up, and the bones whose tail does not point at their one child (an import without bone orientation). Read-only.
    The roles read names as build_body does (upper_arm.L, upperarm_l, LeftArm, a mixamorig: or DEF- prefix); facing
    is the cross product of left (the left upper arm's head minus the right's) and up (the pelvis to the head)."""
    tail = "NOTHING was measured."
    reject_unknown(params, RIG_SKELETON_PROFILE_PARAMS, "rig_skeleton_profile")
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "ARMATURE":
        raise MifOpError("'%s' is a %s, not an ARMATURE. %s" % (obj.name, obj.type, tail))
    limit = _limit(params, tail)
    bones = list(obj.data.bones)
    if not bones:
        raise MifOpError("'%s' has no bones. %s" % (obj.name, tail))
    import re                                                               # noqa: PLC0415
    from .ops_retarget import _PREFIXES                                     # noqa: PLC0415 - the retargeter's prefixes
    mw = obj.matrix_world
    prefixes, styles, unsided = {}, {}, 0
    for b in bones:
        m = _PREFIXES.match(b.name)
        if m:
            prefixes[m.group(1)] = prefixes.get(m.group(1), 0) + 1
        stem = _PREFIXES.sub("", b.name)
        hit = next((label for rx, label in _SIDE_STYLES if re.search(rx, stem)), None)
        if hit:
            styles[hit] = styles.get(hit, 0) + 1
        else:
            unsided += 1
    roles, missing, ambiguous, humanoid = _profile_roles(bones, limit)
    by = {b.name: b for b in bones}
    chains, pelvis = _profile_chains(by, roles, limit, re)
    twist = [b.name for b in bones if re.search("twist", b.name, re.I)]
    ends = [b.name for b in bones if not b.children and re.search(_END_BONE, _PREFIXES.sub("", b.name), re.I)]

    pts = [mw @ b.head_local for b in bones] + [mw @ b.tail_local for b in bones]
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    unit = bpy.context.scene.unit_settings.scale_length or 1.0
    height = (hi[2] - lo[2]) * unit
    orient = None
    if "upperarm_l" in roles and "upperarm_r" in roles:
        left = (mw @ by[roles["upperarm_l"]].head_local) - (mw @ by[roles["upperarm_r"]].head_local)
        hp = by.get(roles.get("head") or roles.get("neck") or "")
        bottom = pelvis or by.get(roles.get("thigh_l") or "")
        if hp is not None and bottom is not None:
            up = (mw @ hp.head_local) - (mw @ bottom.head_local)
            if left.length > 1e-6 and up.length > 1e-6:
                fwd = left.normalized().cross(up.normalized())
                orient = {"up": _axis_name(up), "left": _axis_name(left), "facing": _axis_name(fwd),
                          "blenderConvention": _axis_name(up) == "+Z" and _axis_name(fwd) == "-Y",
                          "note": "Blender's convention is up +Z, facing -Y, the character's left on +X"}
    off = []
    for b in bones:
        if len(b.children) != 1:
            continue
        to = b.children[0].head_local - b.head_local
        along = b.tail_local - b.head_local
        if to.length < 1e-6 or along.length < 1e-9:
            continue
        deg = math.degrees(along.angle(to))
        if deg > _TOWARD_CHILD_DEG:
            off.append({"bone": b.name, "child": b.children[0].name, "offDeg": round(deg, 2)})
    depth = 0
    for b in bones:
        d, p = 1, b.parent
        while p is not None:
            d, p = d + 1, p.parent
        depth = max(depth, d)
    notes = []
    if len(styles) > 1:
        notes.append("more than one side style (%s): a mirror, a flip or a retarget pairs by one"
                     % ", ".join(sorted(styles)))
    if humanoid and not 0.3 <= height <= 3.0:
        notes.append("a humanoid %.3f m tall is outside 0.3-3 m: check the scene unit scale or the armature's scale "
                     "(bl_apply_transform)" % height)
    if off:
        notes.append("%d bone(s) point away from their one child - bl_set_bone_rest tails, then recalcRoll" % len(off))
    return {
        "object": obj.name, "boneCount": len(bones), "deformBoneCount": sum(1 for b in bones if b.use_deform),
        "roots": [b.name for b in bones if b.parent is None][:limit], "depth": depth,
        "naming": {"prefixes": prefixes, "sideStyles": styles, "unsidedBones": unsided,
                   "mixedSideStyles": len(styles) > 1},
        "humanoid": humanoid, "roles": roles, "rolesMissing": missing, "rolesAmbiguous": ambiguous,
        "chains": chains, "twistBones": twist[:limit], "twistBoneCount": len(twist),
        "endBones": ends[:limit], "endBoneCount": len(ends),
        "heightMetres": round(height, 6),
        "boundsWorld": {"min": [round(x, 6) for x in lo], "max": [round(x, 6) for x in hi]},
        "unitScale": unit, "orientation": orient,
        "tailsNotTowardChild": off[:limit], "tailsNotTowardChildCount": len(off),
        "notes": notes,
    }


OPS = {
    "rig_weight_report": op_rig_weight_report,
    "rig_audit": op_rig_audit,
    "rig_clear_pose": op_rig_clear_pose,
    "rig_weight_repair": op_rig_weight_repair,
    "rig_deform_test": op_rig_deform_test,
    "rig_skeleton_profile": op_rig_skeleton_profile,
    "weights_smooth": op_weights_smooth,
}
