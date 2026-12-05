"""Engine hand-off checks the hand-off ops did not make: a rig against Unity's Humanoid avatar, one action split into the
clips an engine imports, a glTF file against the glTF 2.0 rules, a USD stage read without importing it, and an export
imported straight back to see what the format kept (2026-11-29).

WHAT THIS IS FOR. export_mesh, export_scene, export_actions and uefn_check write and read back what THEY wrote. Three
questions had no tool: will Unity's Humanoid avatar take this rig (its 15 required bones and their hierarchy), is a
glTF or USD file someone hands over sound before it is imported, and what does a format lose of THIS object when it
goes out and comes back. One action holding several moves (idle, walk, run on one timeline) also had no route to the
one-file-per-clip hand-off, because export_actions writes one file per ACTION.

  unity_humanoid_check  an armature's bones mapped to Unity's human bones (by name, or a map), the 15 Unity requires,
                        each mapped bone under its human parent's, the rest pose against a T-pose. Read-only.
  anim_clip_split       one action into named clips, each a trimmed copy with its own frame range (by ranges or by the
                        action's pose markers); the source is left as it was
  gltf_validate         a .gltf / .glb file against the rules of the glTF 2.0 specification this op checks, each finding
                        naming the rule and the JSON path. Read-only; reads the file, never the scene.
  usd_stage_report      a .usd / .usda / .usdc / .usdz stage opened with Blender's own USD library (pxr), not imported:
                        up axis, meters per unit, default prim, prims, meshes, bounds, unresolved assets. Read-only.
  io_roundtrip_check    objects exported through export_mesh (FBX) or export_scene (the rest), imported back with
                        import_mesh / import_scene, compared property by property, and the imported copies removed

THE DATA PATH. The humanoid check reads Bone.head_local (armature space) and the bone tree; nothing is written. A clip
is Action.copy() trimmed by ops_drivers' anim_action_trim, so a clip's motion inside its range is the source's exactly
(anim_action_trim's maxDeviation says by how much it moved). The file checks read the file's bytes (gltf_validate:
json, struct and numpy) or pxr's stage; the open .blend is not touched. The round trip writes the file, imports it into
the open scene, measures, then deletes every object and datablock the import added (set difference) - the reply's
cleanup block reads back that the file holds what it held before.

UNITS. Lengths are Blender units unless a field says otherwise; usd_stage_report gives the stage's own units and meters
(metersPerUnit). Angles are degrees.

WHAT IS NOT CLAIMED. Whether Unity, Unreal or any viewer accepts a file is the engine's to say; every rule here names
its source - a specification, an engine's published API, or this op's own design choice - and engine-side acceptance is
measured in the engine suites, not here.
"""
import base64
import json
import math
import os
import re
import shutil
import struct
import tempfile

import bpy

from .ops_common import MifOpError, get_object, reject_unknown, take, take_bool, take_float, take_int


def _r(v, places=6):
    return None if v is None else round(float(v), places)


def _list_limit(params, tail, default=50):
    n = take_int(params, "listLimit", default=default)
    if n < 1 or n > 2000:
        raise MifOpError("listLimit is 1-2000, got %d. %s" % (n, tail))
    return n


# ============================================================================================ unity_humanoid_check

# Unity's human bones this check maps: (name, human parent, required). The REQUIRED set and the parent of each are
# Unity's (HumanTrait.RequiredBone and HumanTrait.GetParentBone in the Unity scripting API; the Avatar Mapping tab draws
# the required ones as solid circles). FINGERS (2026-12-02, found 2026-11-29 - they were named in notChecked): each
# finger's three phalanges, Unity's Proximal, Intermediate and Distal, optional, the Proximal's human parent the Hand and
# each next one's the one before (HumanTrait.GetParentBone), so the same hierarchy rule holds them.
_HUMAN = (
    ("Hips", None, True),
    ("LeftUpperLeg", "Hips", True), ("RightUpperLeg", "Hips", True),
    ("LeftLowerLeg", "LeftUpperLeg", True), ("RightLowerLeg", "RightUpperLeg", True),
    ("LeftFoot", "LeftLowerLeg", True), ("RightFoot", "RightLowerLeg", True),
    ("LeftToes", "LeftFoot", False), ("RightToes", "RightFoot", False),
    ("Spine", "Hips", True), ("Chest", "Spine", False), ("UpperChest", "Chest", False),
    ("Neck", "UpperChest", False), ("Head", "Neck", True),
    ("LeftShoulder", "UpperChest", False), ("RightShoulder", "UpperChest", False),
    ("LeftUpperArm", "LeftShoulder", True), ("RightUpperArm", "RightShoulder", True),
    ("LeftLowerArm", "LeftUpperArm", True), ("RightLowerArm", "RightUpperArm", True),
    ("LeftHand", "LeftLowerArm", True), ("RightHand", "RightLowerArm", True),
    ("LeftEye", "Head", False), ("RightEye", "Head", False), ("Jaw", "Head", False),
) + tuple((side + finger + phal, side + (finger + prev if prev else "Hand"), False)
          for side in ("Left", "Right") for finger in ("Thumb", "Index", "Middle", "Ring", "Little")
          for prev, phal in ((None, "Proximal"), ("Proximal", "Intermediate"), ("Intermediate", "Distal")))
_HUMAN_PARENT = {h: p for h, p, _r_ in _HUMAN}
_HUMAN_REQUIRED = [h for h, _p, req in _HUMAN if req]
# THE NAME GUESS - a design choice, not Unity's: the bone's name with a rig prefix and its side taken off (ops_retarget's
# _PREFIXES and _SIDES, the ones retarget_action's AUTO map uses), letters and digits only, looked up here.
_SIDELESS = {"hips": "Hips", "pelvis": "Hips", "hip": "Hips", "chest": "Chest", "upperchest": "UpperChest",
             "neck": "Neck", "neck01": "Neck", "neck1": "Neck", "head": "Head", "jaw": "Jaw"}
_SIDED = {"shoulder": "Shoulder", "clavicle": "Shoulder", "collar": "Shoulder", "upperarm": "UpperArm", "arm": "UpperArm",
          "lowerarm": "LowerArm", "forearm": "LowerArm", "hand": "Hand", "wrist": "Hand", "upperleg": "UpperLeg",
          "upleg": "UpperLeg", "thigh": "UpperLeg", "lowerleg": "LowerLeg", "leg": "LowerLeg", "shin": "LowerLeg",
          "calf": "LowerLeg", "foot": "Foot", "ankle": "Foot", "toe": "Toes", "toes": "Toes", "toebase": "Toes",
          "ball": "Toes", "eye": "Eye"}
_SPINE = re.compile(r"^spine\d*$")
# A FINGER BONE'S NAME, side and prefix off (the same design choice as the rest of the guess): Mixamo's HandIndex1,
# Rigify's f_index.01 and thumb.01, the UE mannequin's index_01, or Unity's own IndexProximal; 1, 2 and 3 are the
# Proximal, Intermediate and Distal phalanges (a 4th, Mixamo's end bone, and a 0 or metacarpal are not mapped).
_FINGER = re.compile(r"^(?:hand|f)?(thumb|index|middle|ring|pinky|little)(?:finger)?(?:0?([123])|(proximal|intermediate|"
                     r"distal))$")
_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
_PHALANX = {"1": "Proximal", "2": "Intermediate", "3": "Distal", "proximal": "Proximal",
            "intermediate": "Intermediate", "distal": "Distal"}
_TPOSE_DEFAULT = 10.0       # design choice: degrees a limb may sit off the T-pose before it is named

UNITY_HUMANOID_CHECK_PARAMS = ("object", "name", "map", "tPoseTolerance")


def _human_guess(bone_name):
    """(kind, side): kind is a human bone without its side, 'SPINE' for a spine chain bone, or None."""
    from .ops_retarget import _PREFIXES, _SIDES          # noqa: PLC0415 - the one rig-name normaliser
    s = _PREFIXES.sub("", bone_name)
    side = ""
    for rx, tag in _SIDES:
        if rx.search(s):
            side = tag
            s = rx.sub(" ", s)
            break
    base = re.sub(r"[^a-z0-9]", "", s.lower())
    if side:
        m = _FINGER.match(base)
        if m:
            finger = "Little" if m.group(1) == "pinky" else m.group(1).capitalize()
            return finger + _PHALANX[m.group(2) or m.group(3)], side
        kind = _SIDED.get(base)
        return (kind, side) if kind else (None, None)
    if _SPINE.match(base):
        return "SPINE", ""
    return _SIDELESS.get(base), ""


def _depth(bone):
    n = 0
    while bone.parent is not None:
        bone, n = bone.parent, n + 1
    return n


def _under(bone, ancestor):
    b = bone.parent
    while b is not None:
        if b == ancestor:
            return True
        b = b.parent
    return False


def _angle(a, b):
    la = math.sqrt(sum(x * x for x in a))
    lb = math.sqrt(sum(x * x for x in b))
    if la < 1e-12 or lb < 1e-12:
        return None
    c = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (la * lb)))
    return math.degrees(math.acos(c))


def op_unity_humanoid_check(params):
    """Check an armature against Unity's Humanoid avatar: every bone mapped to a human bone by name (or a map), the 15
    bones Unity requires, each mapped bone under its human parent's bone, and the rest pose against a T-pose. Read-only.
    Fingers too since 2026-12-02: the three phalanges of each (LeftIndexProximal ... RightLittleDistal), optional, held
    to the same hierarchy rule; fingersMapped counts them.

    params:
      object / name (str)    the armature
      map (dict)             {UnityHumanBone: blenderBone} - wins over the name guess for each bone it names
      tPoseTolerance (float) degrees an upper arm may sit off the side axis, or an upper leg off straight down, before
                             the T-pose finding (default 10, a design choice)
    """
    tail = "NOTHING was measured."
    reject_unknown(params, UNITY_HUMANOID_CHECK_PARAMS, "unity_humanoid_check")
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "ARMATURE":
        raise MifOpError("'%s' is a %s - unity_humanoid_check reads an ARMATURE. %s" % (obj.name, obj.type, tail))
    bones = obj.data.bones
    if not len(bones):
        raise MifOpError("armature '%s' has no bones. %s" % (obj.name, tail))
    tol = take_float(params, "tPoseTolerance", default=_TPOSE_DEFAULT)
    if not 0.0 < tol <= 90.0:
        raise MifOpError("tPoseTolerance is degrees above 0 and at most 90, got %g. %s" % (tol, tail))
    raw_map = params.get("map")
    given = {}
    if raw_map is not None:
        if not isinstance(raw_map, dict):
            raise MifOpError("map is {UnityHumanBone: blenderBone}, got %s. %s" % (type(raw_map).__name__, tail))
        bad = sorted(k for k in raw_map if k not in _HUMAN_PARENT)
        if bad:
            raise MifOpError("map names %s, which are not human bones this check maps: %s. %s"
                             % (bad, ", ".join(h for h, _p, _q in _HUMAN), tail))
        missing = sorted("%s -> %s" % (k, v) for k, v in raw_map.items() if not isinstance(v, str) or v not in bones)
        if missing:
            raise MifOpError("map points at bones '%s' does not have: %s. %s" % (obj.name, missing, tail))
        given = dict(raw_map)

    # THE GUESS: deform bones first, then the bone highest in the tree, for each human bone
    cand = {}
    spine = []
    for b in bones:
        kind, side = _human_guess(b.name)
        if kind is None:
            continue
        if kind == "SPINE":
            spine.append(b)
            continue
        human = ("Left" if side == "L" else "Right" if side == "R" else "") + kind
        if human in _HUMAN_PARENT:
            cand.setdefault(human, []).append(b)
    spine.sort(key=lambda b: (_depth(b), b.name))
    for human, b in zip(("Spine", "Chest", "UpperChest"), spine):
        cand.setdefault(human, []).insert(0, b)
    mapping, alternatives = {}, {}
    for human, bs in cand.items():
        bs = sorted(bs, key=lambda b: (not b.use_deform, _depth(b), b.name)) if human not in ("Spine", "Chest",
                                                                                            "UpperChest") else bs
        mapping[human] = (bs[0].name, "guess")
        if len(bs) > 1:
            alternatives[human] = [b.name for b in bs[1:]][:10]
    for human, bname in given.items():
        mapping[human] = (bname, "map")

    findings = []
    for human in _HUMAN_REQUIRED:
        if human not in mapping:
            findings.append({"check": "requiredBoneMissing", "severity": "fail", "unityBone": human,
                             "message": "no bone maps to %s, one of the 15 Unity requires - name one in map" % human,
                             "rule": "Unity's Humanoid avatar requires Hips, Spine, Head and both UpperLeg, LowerLeg, "
                                     "Foot, UpperArm, LowerArm and Hand (HumanTrait.RequiredBone)"})
    used = {}
    for human, (bname, _how) in mapping.items():
        used.setdefault(bname, []).append(human)
    for bname, humans in sorted(used.items()):
        if len(humans) > 1:
            findings.append({"check": "boneMappedTwice", "severity": "fail", "bone": bname, "unityBones": sorted(humans),
                             "message": "'%s' is mapped to %s - one transform cannot be two human bones"
                                        % (bname, " and ".join(sorted(humans))),
                             "rule": "each Unity human bone is its own transform"})
    for human, (bname, _how) in sorted(mapping.items()):
        parent = _HUMAN_PARENT[human]
        while parent is not None and parent not in mapping:
            parent = _HUMAN_PARENT[parent]
        if parent is None:
            continue
        pb = mapping[parent][0]
        if pb == bname:
            continue
        if not _under(bones[bname], bones[pb]):
            findings.append({"check": "hierarchy", "severity": "fail", "unityBone": human, "bone": bname,
                             "humanParent": parent, "parentBone": pb,
                             "message": "'%s' (%s) is not under '%s' (%s) in the bone tree" % (bname, human, pb, parent),
                             "rule": "a human bone's transform lies under its human parent's (HumanTrait.GetParentBone; "
                                     "skipped optional bones pass to the next mapped one up)"})
    poses = []

    def head(h):
        return tuple(bones[mapping[h][0]].head_local) if h in mapping else None

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        for upper, lower, want, what in (("UpperArm", "LowerArm", (sign, 0.0, 0.0), "arm out to the side"),
                                         ("UpperLeg", "LowerLeg", (0.0, 0.0, -1.0), "leg straight down")):
            a, b = head(side + upper), head(side + lower)
            if a is None or b is None or a == b:
                continue
            off = _angle([q - p for p, q in zip(a, b)], want)
            row = {"limb": side + upper, "degreesOff": _r(off, 3), "wanted": what, "follows": off is not None
                   and off <= tol}
            poses.append(row)
            if off is not None and off > tol:
                findings.append({"check": "notTPose", "severity": "warn", "unityBone": side + upper,
                                 "bone": mapping[side + upper][0], "measured": _r(off, 3), "limit": tol,
                                 "message": "%s's rest is %.1f degrees off %s" % (side + upper, off, what),
                                 "rule": "Unity's avatar configuration expects the rest pose in a T-pose (its Enforce "
                                         "T-Pose fixes one in the importer); the tolerance is this op's design choice"})
    hips = head("Hips")
    for human, (bname, _how) in sorted(mapping.items()):
        if hips is None or not human.startswith(("Left", "Right")) or human.endswith("Eye"):
            continue
        x = bones[bname].head_local[0] - hips[0]
        if abs(x) > 1e-6 and (x > 0) != human.startswith("Left"):
            findings.append({"check": "sideAcross", "severity": "warn", "unityBone": human, "bone": bname,
                             "measured": _r(x), "message": "%s ('%s') sits on the %s of the hips" % (
                                 human, bname, "+X" if x > 0 else "-X"),
                             "rule": "Blender's convention: a character faces -Y with its left on +X; a Left bone on "
                                     "-X makes a mirrored avatar (this op's reading of the names, not Unity's)"})
    counts = {}
    for f in findings:
        counts[f["severity"]] = counts.get(f["severity"], 0) + 1
    rows = [{"unityBone": h, "bone": mapping[h][0] if h in mapping else None,
             "from": mapping[h][1] if h in mapping else None, "required": req} for h, _p, req in _HUMAN]
    return {"object": obj.name, "boneCount": len(bones), "mapping": rows,
            "requiredMapped": sum(1 for h in _HUMAN_REQUIRED if h in mapping), "requiredCount": len(_HUMAN_REQUIRED),
            "alternatives": alternatives or None, "unmappedSpineBones": [b.name for b in spine[3:]] or None,
            "pose": poses, "tPoseTolerance": tol, "findings": findings, "counts": counts,
            "follows": not any(f["severity"] == "fail" for f in findings),
            "fingersMapped": sum(1 for h in mapping if h.replace("Left", "", 1).replace("Right", "", 1)
                                 .startswith(_FINGERS)),
            "notChecked": ["Unity's own Avatar Configure: muscle limits and retarget quality are measured in Unity"],
            "rule": "the 15 required bones and the human hierarchy are Unity's (HumanTrait); the name guess and the "
                    "T-pose tolerance are this op's; export with bl_export_mesh profile unity"}


# =================================================================================================== anim_clip_split

ANIM_CLIP_SPLIT_PARAMS = ("action", "object", "name", "clips", "fromMarkers", "startAt")


def op_anim_clip_split(params):
    """Split one action into clips: each a copy of the action trimmed to its range (anim_action_trim), named, with its
    own manual frame range and a fake user, so export_actions writes one file per clip. The source is not changed.

    params:
      action (str) | object (str)   the action, or the object playing it
      clips (list)                  [{name, frameStart, frameEnd}]
      fromMarkers (bool)            or one clip per pose marker of the action, named after it, from its frame to the
                                    next marker's (the last to the action's last key) - clips meet on a frame, a
                                    design choice: a loop's last pose is the next clip's first
      startAt (float)               the frame every clip is moved to start at (default: each keeps the source's frames)
    """
    # the object's alias, declared here where param_reach reads this op's aliases (_action_from reads it too)
    take(params, "object", "name", default=None, kind=str)
    from .ops_drivers import _action_from, _bags, op_anim_action_trim     # noqa: PLC0415 - the one trim
    tail = "NOTHING was changed."
    reject_unknown(params, ANIM_CLIP_SPLIT_PARAMS, "anim_clip_split")
    act = _action_from(params, tail)
    if getattr(act, "library", None) is not None:
        raise MifOpError("action '%s' is linked from another file. %s" % (act.name, tail))
    bags = _bags(act)
    keys = sorted(kp.co[0] for _o, fc, _s in bags for kp in fc.keyframe_points)
    if not keys:
        raise MifOpError("action '%s' has no keys. %s" % (act.name, tail))
    start_at = take_float(params, "startAt", default=None)
    from_markers = take_bool(params, "fromMarkers", default=False)
    raw = params.get("clips")
    if (raw is not None) == from_markers:
        raise MifOpError("pass clips [{name, frameStart, frameEnd}] or fromMarkers true, one of them. %s" % tail)
    plan = []
    if from_markers:
        marks = sorted(act.pose_markers, key=lambda m: m.frame)
        if not marks:
            raise MifOpError("action '%s' has no pose markers - add them (a marker per clip start) or pass clips. %s"
                             % (act.name, tail))
        for i, m in enumerate(marks):
            end = float(marks[i + 1].frame) if i + 1 < len(marks) else keys[-1]
            plan.append((m.name, float(m.frame), end))
    else:
        if not isinstance(raw, list) or not raw:
            raise MifOpError("clips is a non-empty list of {name, frameStart, frameEnd}. %s" % tail)
        for i, c in enumerate(raw):
            if not isinstance(c, dict):
                raise MifOpError("clips[%d] is {name, frameStart, frameEnd}, got %r. %s" % (i, c, tail))
            extra = sorted(str(k) for k in c if k not in ("name", "frameStart", "frameEnd"))
            if extra:
                raise MifOpError("clips[%d]: unknown key(s) %s - a clip takes name, frameStart, frameEnd. %s"
                                 % (i, ", ".join(extra), tail))
            plan.append((take(c, "name", required=True, kind=str), take_float(c, "frameStart", required=True),
                         take_float(c, "frameEnd", required=True)))
    seen = set()
    for name, lo, hi in plan:
        if not name.strip():
            raise MifOpError("a clip name is empty. %s" % tail)
        if name in seen:
            raise MifOpError("two clips are named '%s'. %s" % (name, tail))
        seen.add(name)
        if bpy.data.actions.get(name) is not None:
            raise MifOpError("an action named '%s' already exists - Blender would name the clip '%s.001'. Pick another "
                             "name. %s" % (name, name, tail))
        if hi <= lo:
            raise MifOpError("clip '%s': frameEnd (%g) must be after frameStart (%g). %s" % (name, hi, lo, tail))
        if hi < keys[0] or lo > keys[-1]:
            raise MifOpError("clip '%s' (%g-%g) is outside every key of '%s' (%g-%g). %s"
                             % (name, lo, hi, act.name, keys[0], keys[-1], tail))
    src_keys = len(keys)
    made, rows = [], []
    try:
        for name, lo, hi in plan:
            c = act.copy()
            c.name = name
            made.append(c)
            c.use_fake_user = True
            outside = any(k < lo - 1e-4 or k > hi + 1e-4 for k in keys)
            if outside or start_at is not None:
                tr = op_anim_action_trim({"action": c.name, "frameStart": lo, "frameEnd": hi, "shiftTo": start_at})
            else:
                c.use_frame_range = True
                c.frame_start, c.frame_end = lo, hi
                tr = {"maxDeviation": 0.0, "shiftedBy": 0.0}
            off = float(tr.get("shiftedBy") or 0.0)
            for m in list(c.pose_markers):
                # A CLIP'S MARKERS run from its start to BEFORE its end: the next clip's marker on the shared frame is
                # the next clip's
                if m.frame < lo - 1e-4 or m.frame > hi - 1e-4:
                    c.pose_markers.remove(m)
                elif off:
                    m.frame = int(round(m.frame + off))
            ck = sum(len(fc.keyframe_points) for _o, fc, _s in _bags(c))
            rows.append({"name": c.name, "range": [lo, hi], "frameRange": [_r(c.frame_range[0], 4),
                                                                              _r(c.frame_range[1], 4)],
                         "manualRange": bool(c.use_frame_range), "keys": ck, "curves": len(_bags(c)),
                         "shiftedBy": off, "maxDeviation": tr.get("maxDeviation"),
                         "markers": [m.name for m in c.pose_markers], "fakeUser": bool(c.use_fake_user)})
    except Exception:
        for c in made:
            bpy.data.actions.remove(c)
        raise
    after = sum(len(fc.keyframe_points) for _o, fc, _s in _bags(act))
    return {"source": act.name, "sourceKeys": src_keys, "sourceKeysAfter": after, "sourceUnchanged": after == src_keys,
            "clips": rows, "clipCount": len(rows), "from": "markers" if from_markers else "clips",
            "next": "bl_export_actions writes each clip to its own FBX, its take named after the clip",
            "rule": "a clip is the source action copied and trimmed by bl_anim_action_trim: a Bezier cut at an end is "
                    "split exactly, so the motion inside the range is the source's (maxDeviation)"}


# ===================================================================================================== gltf_validate

GLTF_VALIDATE_PARAMS = ("file", "filepath", "path", "listLimit", "checkData")
_CT = {5120: ("b", 1, "BYTE"), 5121: ("B", 1, "UNSIGNED_BYTE"), 5122: ("h", 2, "SHORT"), 5123: ("H", 2, "UNSIGNED_SHORT"),
       5125: ("I", 4, "UNSIGNED_INT"), 5126: ("f", 4, "FLOAT")}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_UNIT_TOL = 0.0005          # design choice: how far a NORMAL's length may be from 1, and a TANGENT's w from +-1
_SUM_TOL = 0.001            # design choice: how far a vertex's WEIGHTS may sum from 1
_MINMAX_REL = 1e-6          # design choice: float32 data against the JSON's decimal min / max
_SPEC = "glTF 2.0 specification"


class _Findings:
    def __init__(self, limit):
        self.limit, self.errors, self.warnings, self.by_code = limit, [], [], {}
        self.n = {"error": 0, "warning": 0}

    def add(self, severity, code, where, message, rule):
        self.by_code[code] = self.by_code.get(code, 0) + 1
        self.n[severity] += 1
        bucket = self.errors if severity == "error" else self.warnings
        if len(bucket) < self.limit:
            bucket.append({"code": code, "path": where, "message": message, "rule": rule})


def _gltf_load(path, fnd):
    """(doc, bin_chunk or None, container) - doc None when the file cannot be read as glTF."""
    with open(path, "rb") as fh:
        data = fh.read()
    if path.lower().endswith(".glb"):
        if len(data) < 12:
            fnd.add("error", "glbHeader", "", "%d bytes - a GLB header is 12" % len(data), _SPEC + ", Binary glTF Layout")
            return None, None, "glb"
        magic, ver, length = struct.unpack_from("<III", data, 0)
        if magic != 0x46546C67:
            fnd.add("error", "glbHeader", "", "the magic is 0x%08X, not 'glTF'" % magic, _SPEC + ", Binary glTF Layout")
            return None, None, "glb"
        if ver != 2:
            fnd.add("error", "glbHeader", "", "GLB version %d, not 2" % ver, _SPEC + ", Binary glTF Layout")
        if length != len(data):
            fnd.add("error", "glbLength", "", "the header says %d bytes and the file has %d" % (length, len(data)),
                    _SPEC + ", Binary glTF Layout: the header's length MUST be the file's")
        off, chunks = 12, []
        while off + 8 <= len(data):
            clen, ctype = struct.unpack_from("<II", data, off)
            chunks.append((ctype, data[off + 8:off + 8 + clen]))
            if off + 8 + clen > len(data):
                fnd.add("error", "glbChunk", "", "a chunk runs %d bytes past the end" % (off + 8 + clen - len(data)),
                        _SPEC + ", Chunks")
            off += 8 + clen + ((-clen) % 4 if clen % 4 else 0)
        if not chunks or chunks[0][0] != 0x4E4F534A:
            fnd.add("error", "glbChunk", "", "the first chunk is not JSON", _SPEC + ", Chunks: the first chunk MUST be "
                    "JSON")
            return None, None, "glb"
        text = chunks[0][1]
        binc = next((c for t, c in chunks[1:] if t == 0x004E4942), None)
    else:
        text, binc = data, None
    try:
        doc = json.loads(text.decode("utf-8").rstrip(" \x00"))
    except (UnicodeDecodeError, ValueError) as exc:
        fnd.add("error", "jsonParse", "", "the JSON does not parse: %s" % exc, _SPEC + ", JSON encoding (UTF-8)")
        return None, binc, "glb" if binc is not None or path.lower().endswith(".glb") else "gltf"
    if not isinstance(doc, dict):
        fnd.add("error", "jsonParse", "", "the JSON's top level is not an object", _SPEC + ", glTF Basics")
        return None, binc, "gltf"
    return doc, binc, "glb" if path.lower().endswith(".glb") else "gltf"


def _arr(doc, key):
    v = doc.get(key)
    return v if isinstance(v, list) else []


def _ref(fnd, doc, key, idx, where):
    """True when idx is an index into doc[key]; else an indexOutOfRange error."""
    n = len(_arr(doc, key))
    if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < n:
        fnd.add("error", "indexOutOfRange", where, "%r is not an index into %s (%d entries)" % (idx, key, n),
                _SPEC + ", Indices and Names: an index MUST point at an existing object")
        return False
    return True


def _accessor_data(np, doc, buffers, i, good_sparse=None):
    """(array (count, ncomp)) of accessor i, or None (data missing, or a sparse accessor not in good_sparse).

    A SPARSE accessor (2026-12-02) reads as the spec says a reader sees it: its bufferView's data, or zeros without one,
    with sparse.values written at sparse.indices - only when _gltf_sparse found its indices and values whole."""
    a = doc["accessors"][i]
    sparse = a.get("sparse")
    if sparse is not None and (good_sparse is None or i not in good_sparse):
        return None
    code, size, _n = _CT[a["componentType"]]
    nc = _NCOMP[a["type"]]
    if a.get("bufferView") is None:
        if sparse is None:
            return None
        base = np.zeros((int(a["count"]), nc), dtype=np.dtype("<" + code))
    else:
        bv = doc["bufferViews"][a["bufferView"]]
        buf = buffers.get(bv.get("buffer"))
        if buf is None:
            return None
        stride = bv.get("byteStride") or size * nc
        off = int(bv.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
        base = np.ndarray(shape=(int(a["count"]), nc), dtype=np.dtype("<" + code), buffer=buf, offset=off,
                          strides=(stride, size))
    if sparse is None:
        return base
    out = np.array(base)
    idx = _sparse_part(np, doc, buffers, sparse["indices"], _CT[sparse["indices"]["componentType"]], 1,
                       int(sparse["count"]))
    vals = _sparse_part(np, doc, buffers, sparse["values"], (code, size, _n), nc, int(sparse["count"]))
    out[idx[:, 0].astype("i8")] = vals
    return out


def _sparse_part(np, doc, buffers, part, ct, nc, count):
    """sparse.indices or sparse.values as (count, nc) - tightly packed, as the spec has them."""
    bv = doc["bufferViews"][part["bufferView"]]
    off = int(bv.get("byteOffset", 0)) + int(part.get("byteOffset", 0))
    return np.ndarray(shape=(count, nc), dtype=np.dtype("<" + ct[0]), buffer=buffers[bv["buffer"]], offset=off)


def _gltf_sparse(np, doc, buffers, fnd, check_data):
    """The sparse accessors' rules (glTF 2.0, Sparse Accessors) -> {accessor index} whose indices and values are whole.

    FOUND 2026-11-29, BUILT 2026-12-02 (it was in notChecked): sparse.count 1..count; indices an unsigned SCALAR type,
    values the accessor's own; each part's bufferView in range, without byteStride or target, and holding count
    elements; with checkData the indices strictly increasing and below the accessor's count."""
    good = set()
    for i, a in enumerate(_arr(doc, "accessors")):
        sp = a.get("sparse")
        if sp is None or a.get("componentType") not in _CT or a.get("type") not in _NCOMP:
            continue
        where = "accessors[%d].sparse" % i
        rule = _SPEC + ", Sparse Accessors"
        n = sp.get("count") if isinstance(sp, dict) else None
        if not isinstance(n, int) or isinstance(n, bool) or n < 1 or not isinstance(a.get("count"), int) \
                or n > a["count"]:
            fnd.add("error", "sparseCount", where + ".count", "%r is not 1 to the accessor's count %r" % (
                n, a.get("count")), rule + ": sparse.count MUST be at least 1 and at most the accessor's count")
            continue
        whole = True
        for part in ("indices", "values"):
            pw = "%s.%s" % (where, part)
            q = sp.get(part)
            if not isinstance(q, dict) or not _ref(fnd, doc, "bufferViews", q.get("bufferView"), pw + ".bufferView"):
                whole = False
                continue
            if part == "indices":
                ct = q.get("componentType")
                if ct not in (5121, 5123, 5125):
                    fnd.add("error", "sparseIndicesType", pw + ".componentType", "%r is not UNSIGNED_BYTE, "
                            "UNSIGNED_SHORT or UNSIGNED_INT" % ct, rule + ": indices MUST be an unsigned integer type")
                    whole = False
                    continue
                esize = _CT[ct][1]
            else:
                esize = _CT[a["componentType"]][1] * _NCOMP[a["type"]]
            bv = doc["bufferViews"][q["bufferView"]]
            for k in ("byteStride", "target"):
                if bv.get(k) is not None:
                    fnd.add("error", "sparseBufferView", pw + ".bufferView", "bufferViews[%d] defines %s" % (
                        q["bufferView"], k), rule + ": the buffer view of sparse %s MUST NOT define byteStride or "
                        "target" % part)
            need = int(q.get("byteOffset", 0)) + n * esize
            if need > int(bv.get("byteLength", 0)):
                fnd.add("error", "sparseOutOfView", pw, "%d %s need %d bytes of a %d-byte buffer view" % (
                    n, part, need, bv.get("byteLength", 0)), rule + ": the %s MUST fit their buffer view" % part)
                whole = False
            elif bv.get("buffer") not in buffers or int(bv.get("byteOffset", 0)) + int(bv.get("byteLength", 0)) > len(
                    buffers[bv["buffer"]]):
                whole = False
        if not whole:
            continue
        if check_data:
            idx = _sparse_part(np, doc, buffers, sp["indices"], _CT[sp["indices"]["componentType"]], 1, n)[:, 0]
            idx = idx.astype("i8")
            if n > 1 and not bool((idx[1:] > idx[:-1]).all()):
                k = int(np.argmax(~(idx[1:] > idx[:-1])))
                fnd.add("error", "sparseIndicesOrder", where + ".indices", "index %d (%d) is not above the one before "
                        "(%d)" % (k + 1, int(idx[k + 1]), int(idx[k])), rule + ": indices MUST strictly increase")
                continue
            if int(idx.max()) >= a["count"]:
                fnd.add("error", "sparseIndexPastCount", where + ".indices", "index %d of an accessor of %d" % (
                    int(idx.max()), a["count"]), rule + ": an index MUST be less than the accessor's count")
                continue
        good.add(i)
    return good


# Animation channel paths and the output type each takes (glTF 2.0, Animations): rotation a quaternion, weights one
# SCALAR a morph target, translation and scale VEC3.
_ANIM_PATH_TYPE = {"translation": "VEC3", "rotation": "VEC4", "scale": "VEC3", "weights": "SCALAR"}


def _gltf_animations(np, doc, buffers, fnd, check_data, good_acc, good_sparse):
    """The animation samplers' rules (glTF 2.0, Animations). FOUND 2026-11-29, BUILT 2026-12-02 (it was in notChecked).

    Each channel's sampler and target node in range and its path known; each sampler's interpolation LINEAR, STEP or
    CUBICSPLINE; its input a FLOAT SCALAR with min and max; its output's type the channel's path takes and its count the
    input's (times three for CUBICSPLINE, times the morph target count for weights). With checkData the input times start
    at 0 or later, strictly increase, and match the declared min and max."""
    rule = _SPEC + ", Animations"
    for ai, an in enumerate(_arr(doc, "animations")):
        samplers = an.get("samplers") if isinstance(an.get("samplers"), list) else []
        for si, sm in enumerate(samplers):
            where = "animations[%d].samplers[%d]" % (ai, si)
            interp = sm.get("interpolation", "LINEAR")
            if interp not in ("LINEAR", "STEP", "CUBICSPLINE"):
                fnd.add("error", "samplerInterpolation", where + ".interpolation", "%r" % interp,
                        rule + ": interpolation is LINEAR, STEP or CUBICSPLINE")
            ii = sm.get("input")
            if not _ref(fnd, doc, "accessors", ii, where + ".input"):
                continue
            ia = doc["accessors"][ii]
            if ia.get("componentType") != 5126 or ia.get("type") != "SCALAR":
                fnd.add("error", "samplerInputType", where + ".input", "accessors[%d] is %r %r" % (
                    ii, ia.get("componentType"), ia.get("type")), rule + ": the input MUST be a FLOAT SCALAR (seconds)")
                continue
            if ia.get("min") is None or ia.get("max") is None:
                fnd.add("error", "samplerInputMinMax", where + ".input", "accessors[%d] has no min and max" % ii,
                        rule + ": an animation input accessor MUST define min and max")
            if check_data and (ii in good_acc or ii in good_sparse):
                t = _accessor_data(np, doc, buffers, ii, good_sparse)
                if t is not None:
                    t = t[:, 0].astype("f8")
                    if float(t[0]) < 0.0:
                        fnd.add("error", "samplerInputNegative", where + ".input", "the first time is %g" % float(t[0]),
                                rule + ": times start at 0.0 or later")
                    if len(t) > 1 and not bool((t[1:] > t[:-1]).all()):
                        k = int(np.argmax(~(t[1:] > t[:-1])))
                        fnd.add("error", "samplerInputOrder", where + ".input", "time %d (%g) is not after time %d (%g)"
                                % (k + 1, float(t[k + 1]), k, float(t[k])), rule + ": times MUST strictly increase")
                    for key, got in (("min", float(t.min())), ("max", float(t.max()))):
                        want = ia.get(key)
                        if isinstance(want, list) and len(want) == 1 and abs(got - float(want[0])) > \
                                _MINMAX_REL * max(1.0, abs(float(want[0]))):
                            fnd.add("error", "minMaxMismatch", "accessors[%d].%s" % (ii, key), "declares %s, the data's "
                                    "is %s" % (_r(want[0]), _r(got)), _SPEC + ", Accessors: min and max MUST be the "
                                    "data's own")
            if not _ref(fnd, doc, "accessors", sm.get("output"), where + ".output"):
                continue
        for ci, ch in enumerate(an.get("channels") or []):
            where = "animations[%d].channels[%d]" % (ai, ci)
            si = ch.get("sampler")
            if not isinstance(si, int) or isinstance(si, bool) or not 0 <= si < len(samplers):
                fnd.add("error", "indexOutOfRange", where + ".sampler", "%r is not an index into this animation's "
                        "samplers (%d)" % (si, len(samplers)), rule + ": a channel's sampler MUST be one of its "
                        "animation's")
                continue
            tgt = ch.get("target") if isinstance(ch.get("target"), dict) else {}
            path = tgt.get("path")
            if path not in _ANIM_PATH_TYPE:
                fnd.add("error", "channelPath", where + ".target.path", "%r" % path,
                        rule + ": path is translation, rotation, scale or weights")
                continue
            node = tgt.get("node")
            if node is not None and not _ref(fnd, doc, "nodes", node, where + ".target.node"):
                continue
            sm = samplers[si]
            ii, oi = sm.get("input"), sm.get("output")
            n_acc = len(_arr(doc, "accessors"))
            if not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < n_acc for x in (ii, oi)):
                continue
            ia, oa = doc["accessors"][ii], doc["accessors"][oi]
            want_t = _ANIM_PATH_TYPE[path]
            if oa.get("type") != want_t:
                fnd.add("error", "samplerOutputType", "animations[%d].samplers[%d].output" % (ai, si), "accessors[%d] "
                        "is %r and the channel animates %s (%s)" % (oi, oa.get("type"), path, want_t),
                        rule + ": the output's type is the target path's")
                continue
            per = 1
            if path == "weights" and node is not None:
                mesh = doc["nodes"][node].get("mesh")
                if isinstance(mesh, int) and 0 <= mesh < len(_arr(doc, "meshes")):
                    prims = doc["meshes"][mesh].get("primitives") or [{}]
                    per = max(1, len(prims[0].get("targets") or []))
            per *= 3 if sm.get("interpolation", "LINEAR") == "CUBICSPLINE" else 1
            if isinstance(ia.get("count"), int) and oa.get("count") != ia["count"] * per:
                fnd.add("error", "samplerOutputCount", "animations[%d].samplers[%d].output" % (ai, si),
                        "%r outputs for %d input times (%s%s wants %d)" % (
                            oa.get("count"), ia["count"], sm.get("interpolation", "LINEAR"),
                            ", %d morph targets" % (per // (3 if per % 3 == 0 and sm.get("interpolation") ==
                                                            "CUBICSPLINE" else 1)) if path == "weights" else "",
                            ia["count"] * per),
                        rule + ": the output holds one value a time (three for CUBICSPLINE: in-tangent, value, "
                        "out-tangent), times the morph target count for weights")


def op_gltf_validate(params):
    """Check a .gltf or .glb file against the glTF 2.0 rules this op knows, each finding with its rule and JSON path:
    the GLB header and chunks, asset.version, every index, buffers, buffer views and accessors in range, POSITION's
    min and max, indices, unit normals, weights summing to 1, the node tree, images and extensionsRequired. Read-only.
    Since 2026-12-02 also animation samplers and channels (interpolation, input times rising from 0 with their min and
    max, output type and count against the channel's path) and sparse accessors (count, indices and values in their
    buffer views, indices rising and in range; their data read with the values in place).

    params:
      file / filepath / path (str)   the .gltf or .glb
      checkData (bool)               read the accessors' data too (min / max, indices, normals, weights; default true)
      listLimit (int)                findings listed per severity (default 50); counts are exact
    """
    tail = "NOTHING was read."
    reject_unknown(params, GLTF_VALIDATE_PARAMS, "gltf_validate")
    raw = take(params, "file", "filepath", "path", required=True, kind=str)
    path = os.path.abspath(bpy.path.abspath(raw))
    if os.path.splitext(path)[1].lower() not in (".gltf", ".glb"):
        raise MifOpError("'%s' is not a .gltf or .glb. %s" % (raw, tail))
    if not os.path.isfile(path):
        raise MifOpError("no such file: %s. %s" % (path, tail))
    limit = _list_limit(params, tail)
    check_data = take_bool(params, "checkData", default=True)
    import numpy as np                                         # noqa: PLC0415 - bundled with Blender
    fnd = _Findings(limit)
    doc, binc, container = _gltf_load(path, fnd)
    counts = {}
    if doc is not None:
        _gltf_rules(np, doc, binc, path, fnd, check_data, counts)
    return {"file": path, "container": container, "bytes": os.path.getsize(path), "valid": fnd.n["error"] == 0,
            "errorCount": fnd.n["error"], "warningCount": fnd.n["warning"],
            "errors": fnd.errors, "warnings": fnd.warnings, "findingCounts": fnd.by_code, "counts": counts,
            "generator": ((doc or {}).get("asset") or {}).get("generator") if isinstance((doc or {}).get("asset"), dict)
            else None, "extensionsUsed": (doc or {}).get("extensionsUsed"),
            "extensionsRequired": (doc or {}).get("extensionsRequired"), "dataChecked": check_data and doc is not None,
            "notChecked": ["the contents of extensions",
                           "morph target data ranges", "image bytes beyond their presence"],
            "rule": "each finding names the rule of the %s it applies; the tolerances (unit normals %g, weight sums %g, "
                    "min/max %g relative) are this op's design choices" % (_SPEC, _UNIT_TOL, _SUM_TOL, _MINMAX_REL)}


def _gltf_rules(np, doc, binc, path, fnd, check_data, counts):
    asset = doc.get("asset")
    if not isinstance(asset, dict) or not isinstance(asset.get("version"), str):
        fnd.add("error", "assetVersion", "asset", "asset.version is missing", _SPEC + ", asset: version is required")
    elif not re.match(r"^2\.\d+$", asset["version"]):
        fnd.add("error", "assetVersion", "asset.version", "version %r is not 2.x" % asset["version"],
                _SPEC + ", asset.version")
    used = doc.get("extensionsUsed") or []
    for e in doc.get("extensionsRequired") or []:
        if e not in used:
            fnd.add("error", "extensionRequiredNotUsed", "extensionsRequired", "%s is required but not in extensionsUsed"
                    % e, _SPEC + ", Specifying Extensions: extensionsRequired MUST be a subset of extensionsUsed")
    folder = os.path.dirname(path)
    buffers = {}
    for i, b in enumerate(_arr(doc, "buffers")):
        where = "buffers[%d]" % i
        bl = b.get("byteLength")
        if not isinstance(bl, int) or bl < 1:
            fnd.add("error", "bufferLength", where, "byteLength %r is not a positive integer" % bl, _SPEC + ", Buffers")
            continue
        uri, got = b.get("uri"), None
        if uri is None:
            if i == 0 and binc is not None:
                got = binc
            else:
                fnd.add("error", "bufferNoData", where, "no uri and no GLB binary chunk", _SPEC + ", GLB-stored Buffer")
        elif uri.startswith("data:"):
            try:
                got = base64.b64decode(uri.split(",", 1)[1])
            except (ValueError, IndexError):
                fnd.add("error", "bufferUri", where, "the data URI does not decode", _SPEC + ", URIs")
        else:
            from urllib.parse import unquote                   # noqa: PLC0415
            fp = os.path.join(folder, unquote(uri))
            if not os.path.isfile(fp):
                fnd.add("error", "bufferFileMissing", where + ".uri", "'%s' is not beside the file" % uri, _SPEC + ", URIs")
            else:
                with open(fp, "rb") as fh:
                    got = fh.read()
        if got is not None:
            if len(got) < bl:
                fnd.add("error", "bufferTooShort", where, "byteLength %d, data %d bytes" % (bl, len(got)),
                        _SPEC + ", Buffers: the data MUST hold byteLength bytes")
            else:
                buffers[i] = got
    for i, v in enumerate(_arr(doc, "bufferViews")):
        where = "bufferViews[%d]" % i
        if not _ref(fnd, doc, "buffers", v.get("buffer"), where + ".buffer"):
            continue
        bl = _arr(doc, "buffers")[v["buffer"]].get("byteLength") or 0
        end = int(v.get("byteOffset", 0)) + int(v.get("byteLength", 0))
        if end > bl:
            fnd.add("error", "bufferViewOutOfBuffer", where, "ends at byte %d of a %d-byte buffer" % (end, bl),
                    _SPEC + ", Buffer Views: byteOffset + byteLength MUST fit the buffer")
        st = v.get("byteStride")
        if st is not None and (not isinstance(st, int) or st < 4 or st > 252 or st % 4):
            fnd.add("error", "byteStride", where + ".byteStride", "%r is not 4-252 in steps of 4" % st,
                    _SPEC + ", bufferView.byteStride")
    good_acc = set()
    for i, a in enumerate(_arr(doc, "accessors")):
        where = "accessors[%d]" % i
        if a.get("componentType") not in _CT or a.get("type") not in _NCOMP:
            fnd.add("error", "accessorType", where, "componentType %r / type %r" % (a.get("componentType"), a.get("type")),
                    _SPEC + ", Accessors")
            continue
        count = a.get("count")
        if not isinstance(count, int) or count < 1:
            fnd.add("error", "accessorCount", where, "count %r is not 1 or more" % count, _SPEC + ", Accessors")
            continue
        if a.get("bufferView") is None:
            if a.get("sparse") is None:
                good_acc.add(i)
            continue
        if not _ref(fnd, doc, "bufferViews", a.get("bufferView"), where + ".bufferView"):
            continue
        bv = doc["bufferViews"][a["bufferView"]]
        size = _CT[a["componentType"]][1]
        elem = size * _NCOMP[a["type"]]
        stride = bv.get("byteStride") or elem
        aoff = int(a.get("byteOffset", 0))
        if aoff % size or (int(bv.get("byteOffset", 0)) + aoff) % size:
            fnd.add("error", "accessorAlignment", where, "the data's offset is not a multiple of %d" % size,
                    _SPEC + ", Data Alignment")
        need = aoff + stride * (count - 1) + elem
        if need > int(bv.get("byteLength", 0)):
            fnd.add("error", "accessorOutOfView", where, "needs %d bytes of a %d-byte buffer view" % (need, bv.get(
                "byteLength", 0)), _SPEC + ", Accessors: the data MUST fit the buffer view")
            continue
        if bv.get("buffer") in buffers and int(bv.get("byteOffset", 0)) + int(bv.get("byteLength", 0)) <= len(
                buffers[bv["buffer"]]) and a.get("sparse") is None:
            good_acc.add(i)
    # SPARSE ACCESSORS (2026-12-02): checked, and read with their values in place wherever data is checked
    good_sparse = _gltf_sparse(np, doc, buffers, fnd, check_data)
    good_acc |= good_sparse
    nverts = ntris = nprims = 0
    for mi, m in enumerate(_arr(doc, "meshes")):
        for pi, p in enumerate(m.get("primitives") or []):
            nprims += 1
            where = "meshes[%d].primitives[%d]" % (mi, pi)
            attrs = p.get("attributes") or {}
            vcount = None
            for sem, ai in sorted(attrs.items()):
                if not _ref(fnd, doc, "accessors", ai, "%s.attributes.%s" % (where, sem)):
                    continue
                a = doc["accessors"][ai]
                if vcount is None:
                    vcount = a.get("count")
                elif a.get("count") != vcount:
                    fnd.add("error", "attributeCountMismatch", "%s.attributes.%s" % (where, sem), "count %r, the "
                            "primitive's others %r" % (a.get("count"), vcount), _SPEC + ", Meshes: every attribute "
                            "accessor of a primitive MUST have the same count")
                if sem == "POSITION" and (a.get("min") is None or a.get("max") is None):
                    fnd.add("error", "positionMinMax", "%s.attributes.POSITION" % where, "accessors[%d] has no %s" % (
                        ai, "min and max" if a.get("min") is None and a.get("max") is None else
                        "min" if a.get("min") is None else "max"),
                            _SPEC + ", Meshes: a POSITION accessor MUST define min and max")
                if check_data and ai in good_acc:
                    _attr_data(np, doc, buffers, ai, sem, where, fnd, good_sparse)
            if "POSITION" not in attrs:
                fnd.add("warning", "noPosition", where, "no POSITION attribute: nothing is drawn",
                        _SPEC + ", Meshes: without POSITION the behavior is undefined")
            nverts += vcount or 0
            ix = p.get("indices")
            mode = p.get("mode", 4)
            if ix is not None and _ref(fnd, doc, "accessors", ix, where + ".indices"):
                a = doc["accessors"][ix]
                if a.get("componentType") not in (5121, 5123, 5125) or a.get("type") != "SCALAR":
                    fnd.add("error", "indicesType", where + ".indices", "componentType %r type %r" % (
                        a.get("componentType"), a.get("type")), _SPEC + ", Meshes: indices MUST be unsigned SCALAR")
                elif check_data and ix in good_acc and vcount:
                    d = _accessor_data(np, doc, buffers, ix, good_sparse)
                    if d is not None:
                        hi = int(d.max())
                        if hi >= vcount:
                            fnd.add("error", "indexPastVertices", where + ".indices", "index %d of %d vertices" % (
                                hi, vcount), _SPEC + ", Meshes: an index MUST be less than the attributes' count")
                        restart = {5121: 255, 5123: 65535, 5125: 4294967295}[a["componentType"]]
                        if int((d == restart).sum()):
                            fnd.add("error", "primitiveRestart", where + ".indices", "holds %d, the restart value" %
                                    restart, _SPEC + ", Meshes: indices MUST NOT hold the component's maximum value")
                n = a.get("count") or 0
                if mode == 4:
                    ntris += n // 3
                    if n % 3:
                        fnd.add("error", "triangleCount", where + ".indices", "%d indices is not whole triangles" % n,
                                _SPEC + ", Meshes: TRIANGLES takes 3 indices a triangle")
            elif mode == 4 and vcount:
                ntris += vcount // 3
            if p.get("material") is not None:
                _ref(fnd, doc, "materials", p.get("material"), where + ".material")
    parents = {}
    for ni, n in enumerate(_arr(doc, "nodes")):
        for k in ("mesh", "skin", "camera"):
            if n.get(k) is not None:
                _ref(fnd, doc, k + ("es" if k == "mesh" else "s"), n.get(k), "nodes[%d].%s" % (ni, k))
        for c in n.get("children") or []:
            if _ref(fnd, doc, "nodes", c, "nodes[%d].children" % ni):
                if c in parents:
                    fnd.add("error", "nodeTwoParents", "nodes[%d]" % c, "a child of nodes[%d] and nodes[%d]" % (
                        parents[c], ni), _SPEC + ", Nodes: the hierarchy MUST be a set of disjoint strict trees")
                parents.setdefault(c, ni)
    for ni in range(len(_arr(doc, "nodes"))):
        seen, cur = set(), ni
        while cur in parents:
            if cur in seen:
                fnd.add("error", "nodeCycle", "nodes[%d]" % ni, "its parents loop back to it",
                        _SPEC + ", Nodes: no cycles")
                break
            seen.add(cur)
            cur = parents[cur]
    if doc.get("scene") is not None:
        _ref(fnd, doc, "scenes", doc.get("scene"), "scene")
    for si, s in enumerate(_arr(doc, "scenes")):
        for r in s.get("nodes") or []:
            if _ref(fnd, doc, "nodes", r, "scenes[%d].nodes" % si) and r in parents:
                fnd.add("error", "sceneNodeNotRoot", "scenes[%d].nodes" % si, "nodes[%d] is a child of nodes[%d]" % (
                    r, parents[r]), _SPEC + ", Scenes: a scene's nodes MUST be root nodes")
    for ti, t in enumerate(_arr(doc, "textures")):
        if t.get("source") is not None:
            _ref(fnd, doc, "images", t.get("source"), "textures[%d].source" % ti)
        if t.get("sampler") is not None:
            _ref(fnd, doc, "samplers", t.get("sampler"), "textures[%d].sampler" % ti)
    from urllib.parse import unquote                           # noqa: PLC0415
    for ii, im in enumerate(_arr(doc, "images")):
        where = "images[%d]" % ii
        if im.get("uri") is None and im.get("bufferView") is None:
            fnd.add("error", "imageNoSource", where, "neither uri nor bufferView", _SPEC + ", Images")
        if im.get("bufferView") is not None:
            _ref(fnd, doc, "bufferViews", im.get("bufferView"), where + ".bufferView")
            if im.get("mimeType") is None:
                fnd.add("error", "imageMimeType", where, "a bufferView image with no mimeType",
                        _SPEC + ", Images: mimeType MUST be defined when bufferView is")
        mt = im.get("mimeType")
        if mt is not None and mt not in ("image/png", "image/jpeg") and not used:
            fnd.add("warning", "imageMimeType", where + ".mimeType", "%s needs an extension; the core takes image/png "
                    "and image/jpeg" % mt, _SPEC + ", Images")
        uri = im.get("uri")
        if isinstance(uri, str) and not uri.startswith("data:") and not os.path.isfile(os.path.join(folder,
                                                                                                    unquote(uri))):
            fnd.add("error", "imageFileMissing", where + ".uri", "'%s' is not beside the file" % uri, _SPEC + ", URIs")
    _gltf_animations(np, doc, buffers, fnd, check_data, good_acc, good_sparse)
    counts.update({"sparseAccessors": sum(1 for a in _arr(doc, "accessors") if a.get("sparse") is not None),
                   "animationSamplers": sum(len(an.get("samplers") or []) for an in _arr(doc, "animations")),
                   "meshes": len(_arr(doc, "meshes")), "primitives": nprims, "vertices": nverts, "triangles": ntris,
                   "nodes": len(_arr(doc, "nodes")), "materials": len(_arr(doc, "materials")),
                   "textures": len(_arr(doc, "textures")), "images": len(_arr(doc, "images")),
                   "animations": len(_arr(doc, "animations")), "skins": len(_arr(doc, "skins")),
                   "accessors": len(_arr(doc, "accessors")), "buffers": len(_arr(doc, "buffers"))})


def _attr_data(np, doc, buffers, ai, sem, where, fnd, good_sparse=None):
    d = _accessor_data(np, doc, buffers, ai, good_sparse)
    if d is None:
        return
    a = doc["accessors"][ai]
    path = "%s.attributes.%s" % (where, sem)
    for key, got in (("min", d.min(axis=0)), ("max", d.max(axis=0))):
        want = a.get(key)
        if isinstance(want, list) and len(want) == d.shape[1]:
            bad = [k for k in range(d.shape[1]) if abs(float(got[k]) - float(want[k])) >
                   _MINMAX_REL * max(1.0, abs(float(want[k])))]
            if bad:
                fnd.add("error", "minMaxMismatch", "accessors[%d].%s" % (ai, key), "declares %s, the data's is %s" % (
                    [_r(want[k]) for k in bad], [_r(float(got[k])) for k in bad]),
                        _SPEC + ", Accessors: min and max MUST be the data's own")
    if a.get("componentType") != 5126:
        if sem.startswith("WEIGHTS_") and a.get("normalized"):
            scale = 255.0 if a["componentType"] == 5121 else 65535.0
            sums = d.astype("f8").sum(axis=1) / scale
        else:
            return
    elif sem == "NORMAL":
        ln = np.sqrt((d.astype("f8") ** 2).sum(axis=1))
        bad = int((np.abs(ln - 1.0) > _UNIT_TOL).sum())
        if bad:
            fnd.add("error", "normalNotUnit", path, "%d of %d normals are not unit length (worst %.6f)" % (
                bad, len(ln), float(ln[np.argmax(np.abs(ln - 1.0))])), _SPEC + ", Meshes: NORMAL is a unit XYZ vector")
        return
    elif sem == "TANGENT" and d.shape[1] == 4:
        bad = int((np.abs(np.abs(d[:, 3].astype("f8")) - 1.0) > _UNIT_TOL).sum())
        if bad:
            fnd.add("error", "tangentW", path, "%d tangents have w other than +1 or -1" % bad,
                    _SPEC + ", Meshes: TANGENT's w is +1 or -1")
        return
    elif sem.startswith("WEIGHTS_"):
        sums = d.astype("f8").sum(axis=1)
    else:
        return
    bad = int((np.abs(sums - 1.0) > _SUM_TOL).sum())
    if bad:
        fnd.add("error", "weightsSum", path, "%d of %d vertices' weights do not sum to 1" % (bad, len(sums)),
                _SPEC + ", Skinned Mesh Attributes: the weights of a vertex MUST sum to 1")


# ================================================================================================== usd_stage_report

USD_STAGE_REPORT_PARAMS = ("file", "filepath", "path", "listLimit")


def _layer_deps(layer):
    for name in ("GetCompositionAssetDependencies", "GetExternalReferences"):
        fn = getattr(layer, name, None)
        if fn is not None:
            try:
                return [str(x) for x in fn()]
            except Exception:                                   # noqa: BLE001 - a pxr version without it
                continue
    return []


def op_usd_stage_report(params):
    """Open a USD stage with Blender's own USD library and report it without importing: up axis and meters per unit
    (and whether each is authored), the default prim, time codes, prims by type, every mesh's points, faces, triangles,
    UV sets, material and size, the stage's bounds, skeletons, and asset paths or layers that do not resolve. Read-only.

    params:
      file / filepath / path (str)   a .usd, .usda, .usdc or .usdz
      listLimit (int)                meshes and findings listed (default 50); counts are exact
    """
    tail = "NOTHING was read."
    reject_unknown(params, USD_STAGE_REPORT_PARAMS, "usd_stage_report")
    raw = take(params, "file", "filepath", "path", required=True, kind=str)
    path = os.path.abspath(bpy.path.abspath(raw))
    if os.path.splitext(path)[1].lower() not in (".usd", ".usda", ".usdc", ".usdz"):
        raise MifOpError("'%s' is not a .usd, .usda, .usdc or .usdz. %s" % (raw, tail))
    if not os.path.isfile(path):
        raise MifOpError("no such file: %s. %s" % (path, tail))
    limit = _list_limit(params, tail)
    try:
        from pxr import Sdf, Usd, UsdGeom, UsdShade               # noqa: PLC0415
    except ImportError as exc:
        raise MifOpError("this Blender (%s) has no USD Python library (pxr: %s). %s"
                         % (bpy.app.version_string, exc, tail))
    try:
        stage = Usd.Stage.Open(path)
    except Exception as exc:                                    # noqa: BLE001 - pxr raises Tf.ErrorException
        raise MifOpError("USD could not open %s: %s. %s" % (path, str(exc).strip()[:400], tail))
    if stage is None:
        raise MifOpError("USD could not open %s. %s" % (path, tail))
    findings = []

    def add(sev, code, where, msg, rule):
        findings.append({"severity": sev, "code": code, "prim": where, "message": msg, "rule": rule})

    up_auth, mpu_auth = stage.HasAuthoredMetadata("upAxis"), stage.HasAuthoredMetadata("metersPerUnit")
    up, mpu = str(UsdGeom.GetStageUpAxis(stage)), float(UsdGeom.GetStageMetersPerUnit(stage))
    if not mpu_auth:
        add("warn", "metersPerUnitNotAuthored", None, "metersPerUnit is not authored, so it reads %g (USD's fallback, "
            "centimeters)" % mpu, "UsdGeom: an unauthored metersPerUnit is 0.01")
    if not up_auth:
        add("info", "upAxisNotAuthored", None, "upAxis is not authored, so it reads %s (USD's fallback)" % up,
            "UsdGeom: an unauthored upAxis falls back to the plugin's default, Y")
    dp = stage.GetDefaultPrim()
    if not dp:
        add("warn", "noDefaultPrim", None, "no defaultPrim: a reference or payload to this file that names no prim "
            "composes nothing", "USD composition: a reference without a prim path targets the layer's defaultPrim")
    by_type, meshes, skel = {}, [], 0
    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    tot_pts = tot_tris = nmesh = nmat = 0
    unresolved = []
    for prim in stage.Traverse():
        t = str(prim.GetTypeName()) or "(untyped)"
        by_type[t] = by_type.get(t, 0) + 1
        if t == "Material":
            nmat += 1
        if t == "Skeleton":
            skel += 1
        for attr in prim.GetAttributes():
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                v = attr.Get()
                if v is not None and v.path and not v.resolvedPath:
                    unresolved.append({"prim": str(prim.GetPath()), "attribute": attr.GetName(), "asset": v.path})
        if not prim.IsA(UsdGeom.Mesh):
            continue
        nmesh += 1
        m = UsdGeom.Mesh(prim)
        pts = m.GetPointsAttr().Get() or []
        fvc = m.GetFaceVertexCountsAttr().Get() or []
        tris = sum(max(int(n) - 2, 0) for n in fvc)
        tot_pts += len(pts)
        tot_tris += tris
        if not len(pts):
            add("warn", "emptyMesh", str(prim.GetPath()), "a Mesh with no points", "UsdGeom.Mesh: points hold the shape")
        uvs = [p.GetPrimvarName() for p in UsdGeom.PrimvarsAPI(prim).GetPrimvars()
               if str(p.GetTypeName()).startswith(("texCoord2", "float2"))]
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        rng = bbc.ComputeWorldBound(prim).ComputeAlignedRange()
        size = None if rng.IsEmpty() else [_r(x) for x in (rng.GetMax() - rng.GetMin())]
        if len(meshes) < limit:
            meshes.append({"prim": str(prim.GetPath()), "points": len(pts), "faces": len(fvc), "triangles": tris,
                           "uvSets": uvs, "material": str(mat.GetPath()) if mat else None, "size": size,
                           "skinned": bool(prim.HasAPI(_skel_binding())) if _skel_binding() else None})
        if not mat:
            add("info", "meshWithoutMaterial", str(prim.GetPath()), "no material bound",
                "UsdShade: an unbound mesh renders with the importer's default")
    for u in unresolved:
        add("warn", "unresolvedAsset", u["prim"], "%s = @%s@ does not resolve" % (u["attribute"], u["asset"]),
            "Ar: an asset path that resolves to nothing loads nothing")
    layer = stage.GetRootLayer()
    missing_layers = []
    base = os.path.dirname(layer.realPath or path)
    for dep in _layer_deps(layer):
        if dep and not os.path.isfile(dep if os.path.isabs(dep) else os.path.join(base, dep)):
            missing_layers.append(dep)
            add("error", "missingLayer", None, "@%s@ (a sublayer, reference or payload) is not on disk" % dep,
                "USD composition: a layer that does not open contributes nothing")
    rng = bbc.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    bounds = None if rng.IsEmpty() else {"min": [_r(x) for x in rng.GetMin()], "max": [_r(x) for x in rng.GetMax()],
                                         "size": [_r(x) for x in (rng.GetMax() - rng.GetMin())]}
    times = None
    if stage.HasAuthoredTimeCodeRange():
        times = {"start": stage.GetStartTimeCode(), "end": stage.GetEndTimeCode(),
                 "timeCodesPerSecond": stage.GetTimeCodesPerSecond(), "framesPerSecond": stage.GetFramesPerSecond()}
    sev = {}
    for f in findings:
        sev[f["severity"]] = sev.get(f["severity"], 0) + 1
    return {"file": path, "format": os.path.splitext(path)[1].lower().lstrip("."),
            "usdVersion": ".".join(str(x) for x in Usd.GetVersion()) if hasattr(Usd, "GetVersion") else None,
            "upAxis": {"value": up, "authored": bool(up_auth)},
            "metersPerUnit": {"value": mpu, "authored": bool(mpu_auth)},
            "defaultPrim": str(dp.GetPath()) if dp else None, "timeCodes": times,
            "primCount": sum(by_type.values()), "primsByType": by_type, "meshCount": nmesh, "meshes": meshes,
            "totalPoints": tot_pts, "totalTriangles": tot_tris, "materialCount": nmat, "skeletonCount": skel,
            "bounds": bounds, "sizeMeters": [_r(x * mpu) for x in bounds["size"]] if bounds else None,
            "unresolvedAssets": unresolved[:limit], "missingLayers": missing_layers[:limit],
            "findings": findings[:limit], "findingCounts": sev,
            "follows": not any(f["severity"] == "error" for f in findings),
            "rule": "read with Blender's bundled USD library (pxr): the stage as composed, bounds from UsdGeom.BBoxCache "
                    "at the default time in stage units; nothing is imported (bl_import_scene does that)"}


def _skel_binding():
    try:
        from pxr import UsdSkel                                # noqa: PLC0415
        return UsdSkel.BindingAPI
    except ImportError:
        return None


# ================================================================================================ io_roundtrip_check

IO_ROUNDTRIP_CHECK_PARAMS = ("objects", "object", "name", "format", "file", "tolerance")
_RT_FORMATS = (".fbx", ".glb", ".gltf", ".obj", ".usd", ".usda", ".usdc", ".abc", ".ply", ".stl")
_RT_MESH_ONLY = (".obj", ".ply", ".stl")
_RT_TOL = 1e-4               # design choice: a size may differ by this share of the object's largest side
_SUFFIX = re.compile(r"\.\d{3}$")
_RT_DATA = ("meshes", "materials", "images", "actions", "armatures", "textures", "node_groups", "collections",
            "cameras", "lights", "curves")


def _rt_measure(obj, deps):
    """What a round trip compares, off the EVALUATED object in world space (what an exporter writes)."""
    row = {"type": obj.type}
    if obj.type == "ARMATURE":
        row["bones"] = len(obj.data.bones)
        row["boneNames"] = sorted(b.name for b in obj.data.bones)
        return row
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        ws = [ev.matrix_world @ v.co for v in me.vertices]
        if ws:
            lo = [min(v[i] for v in ws) for i in range(3)]
            hi = [max(v[i] for v in ws) for i in range(3)]
            row["size"] = [_r(hi[i] - lo[i]) for i in range(3)]
            row["center"] = [_r((hi[i] + lo[i]) / 2) for i in range(3)]
        row["triangles"] = len(me.loop_triangles)
        row["uvLayers"] = [u.name for u in me.uv_layers]
        used = sorted({p.material_index for p in me.polygons})
        slots = [s.material.name if s.material else None for s in obj.material_slots]
        row["materials"] = [_SUFFIX.sub("", slots[i]) if i < len(slots) and slots[i] else None for i in used]
    finally:
        ev.to_mesh_clear()
    keys = obj.data.shape_keys
    row["shapeKeys"] = [k.name for k in keys.key_blocks][1:] if keys else []
    row["vertexGroups"] = sorted(g.name for g in obj.vertex_groups)
    row["armature"] = next((m.object.name for m in obj.modifiers if m.type == "ARMATURE" and m.object), None)
    return row


def op_io_roundtrip_check(params):
    """Export objects to a format, import the file back into this scene, and compare each object with what came back -
    size and position, triangles, UV layers, materials, shape keys, vertex groups and bones - then remove everything
    the import added. FBX goes through export_mesh and import_mesh, every other format through export_scene and
    import_scene, so the file is the one those ops write.

    params:
      objects (list) | object (str)  the meshes (and armatures) to send
      format (str)                   fbx (default), glb, gltf, obj, usd, usda, usdc, abc, ply or stl
      file (str)                     where to write it and keep it (default a temporary file, removed after)
      tolerance (float)              how much of an object's largest side its size or center may move (default 1e-4,
                                     a design choice)
    """
    tail = "NOTHING was written."
    reject_unknown(params, IO_ROUNDTRIP_CHECK_PARAMS, "io_roundtrip_check")
    # object read before the test, so a malformed object is refused whether or not objects came too
    one = take(params, "object", "name", kind=str)
    if params.get("objects") is not None and one is not None:
        raise MifOpError("pass objects or object, not both. %s" % tail)
    names = params.get("objects")
    if names is None:
        if one is None:
            raise MifOpError("pass objects (a list) or object (a name). %s" % tail)
        names = [one]
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise MifOpError("objects is a non-empty list of object names. %s" % tail)
    objs = [get_object(n) for n in names]
    bad = [o.name for o in objs if o.type not in ("MESH", "ARMATURE")]
    if bad:
        raise MifOpError("%s are not meshes or armatures - this compares meshes and rigs. %s" % (bad, tail))
    fmt = str(take(params, "format", default="fbx", kind=str)).lower().lstrip(".")
    ext = "." + fmt
    if ext not in _RT_FORMATS:
        raise MifOpError("format is one of %s, got %r. %s" % (", ".join(e[1:] for e in _RT_FORMATS), fmt, tail))
    if ext in _RT_MESH_ONLY and any(o.type == "ARMATURE" for o in objs):
        raise MifOpError("%s carries mesh geometry only - leave the armatures out. %s" % (fmt.upper(), tail))
    tol = take_float(params, "tolerance", default=_RT_TOL)
    if not 0.0 < tol < 1.0:
        raise MifOpError("tolerance is a share above 0 and below 1, got %g. %s" % (tol, tail))
    keep_file = params.get("file") is not None
    tmp = None
    if keep_file:
        path = os.path.abspath(bpy.path.abspath(take(params, "file", kind=str)))
        if os.path.splitext(path)[1].lower() != ext:
            raise MifOpError("file '%s' does not end in %s, the format asked for. %s" % (path, ext, tail))
    else:
        tmp = tempfile.mkdtemp(prefix="mif_roundtrip_")
        path = os.path.join(tmp, "roundtrip" + ext)
    deps = bpy.context.evaluated_depsgraph_get()
    source = {o.name: _rt_measure(o, deps) for o in objs}
    from .ops_io import op_export_scene, op_import_scene       # noqa: PLC0415
    from .ops_mesh import op_export_mesh, op_import_mesh        # noqa: PLC0415
    try:
        if ext == ".fbx":
            types = ["MESH", "ARMATURE"] if any(o.type == "ARMATURE" or source[o.name].get("armature")
                                                for o in objs) else ["MESH"]
            wrote = op_export_mesh({"objects": [o.name for o in objs], "file": path, "objectTypes": types})
        else:
            wrote = op_export_scene({"file": path, "objects": [o.name for o in objs]})
        bytes_ = os.path.getsize(path) if os.path.isfile(path) else 0
        objs_before, data_before = set(bpy.data.objects), {k: set(getattr(bpy.data, k)) for k in _RT_DATA}
        try:
            if ext in (".fbx", ".glb", ".gltf"):
                op_import_mesh({"file": path, "clearScene": False})
            else:
                op_import_scene({"file": path})
            created = [o for o in bpy.data.objects if o not in objs_before]
            deps = bpy.context.evaluated_depsgraph_get()
            back = {}
            for o in created:
                if o.type in ("MESH", "ARMATURE"):
                    back.setdefault(_SUFFIX.sub("", o.name), []).append((o.name, _rt_measure(o, deps)))
        finally:
            cleanup = _rt_cleanup(objs_before, data_before)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    rows, lost = [], []
    lone = [v for vs in back.values() for v in vs]
    for name, src in source.items():
        got = back.get(name) or back.get(_SUFFIX.sub("", name))
        if not got and len(source) == 1 and len(lone) == 1:
            got = lone                                         # STL / PLY name the object after the file
        if not got:
            rows.append({"object": name, "importedAs": None, "kept": False, "compare": []})
            lost.append({"object": name, "property": "object", "why": "nothing of that name came back"})
            continue
        imp_name, imp = got[0]
        cmp = _rt_compare(src, imp, tol)
        for c in cmp:
            if c["kept"] is False:
                lost.append({"object": name, "property": c["property"], "source": c["source"],
                             "imported": c["imported"]})
        rows.append({"object": name, "importedAs": imp_name, "kept": all(c["kept"] is not False for c in cmp),
                     "compare": cmp})
    return {"format": fmt, "file": path if keep_file else None, "fileKept": keep_file, "bytes": bytes_,
            "exportedWith": "bl_export_mesh" if ext == ".fbx" else "bl_export_scene",
            "importedWith": "bl_import_mesh" if ext in (".fbx", ".glb", ".gltf") else "bl_import_scene",
            "objects": rows, "lost": lost, "allKept": not lost, "tolerance": tol,
            "exportNotes": {k: wrote.get(k) for k in ("notCarried", "shapeKeysDropped", "warnings") if wrote.get(k)}
            or None, "cleanup": cleanup,
            "rule": "each property is read off the evaluated object in world space before the export and off the "
                    "imported copy after; a property the source has and the copy lacks is lost; a vertex count is not "
                    "compared (formats split vertices at seams), triangles are"}


def _rt_compare(src, imp, tol):
    out = []
    if src["type"] == "ARMATURE" or imp["type"] == "ARMATURE":
        out.append({"property": "bones", "source": src.get("bones"), "imported": imp.get("bones"),
                    "kept": src.get("boneNames") == imp.get("boneNames")})
        return out
    side = max(src.get("size") or [0.0]) or 1.0
    for key in ("size", "center"):
        a, b = src.get(key), imp.get(key)
        ok = a is not None and b is not None and all(abs(x - y) <= tol * side for x, y in zip(a, b))
        out.append({"property": key, "source": a, "imported": b, "kept": ok})
    out.append({"property": "triangles", "source": src.get("triangles"), "imported": imp.get("triangles"),
                "kept": src.get("triangles") == imp.get("triangles")})
    out.append({"property": "uvLayers", "source": len(src.get("uvLayers") or []),
                "imported": len(imp.get("uvLayers") or []), "names": imp.get("uvLayers"),
                "kept": len(imp.get("uvLayers") or []) >= len(src.get("uvLayers") or [])})
    for key in ("materials", "shapeKeys"):
        a, b = src.get(key) or [], imp.get(key) or []
        out.append({"property": key, "source": a, "imported": [_SUFFIX.sub("", x) if x else x for x in b],
                    "kept": None if not a else [_SUFFIX.sub("", x) if x else x for x in b] == a})
    a, b = src.get("vertexGroups") or [], imp.get("vertexGroups") or []
    out.append({"property": "vertexGroups", "source": len(a), "imported": len(b),
                "kept": None if not a else set(a) <= set(b)})
    return out


def _rt_cleanup(objs_before, data_before):
    """Delete every object and datablock the import added; read the counts back."""
    from .ops_scene import _delete                              # noqa: PLC0415 - the rigid-body-safe delete
    created = [o for o in bpy.data.objects if o not in objs_before]
    removed = len(created)
    if created:
        _delete(created, False)
    left = {}
    for _ in range(3):                                          # a mesh frees its materials, a material its images
        for k in _RT_DATA:
            coll = getattr(bpy.data, k)
            for idb in [x for x in coll if x not in data_before[k]]:
                if idb.users == 0 or k == "collections":
                    try:
                        coll.remove(idb)
                    except (ReferenceError, RuntimeError):
                        pass
    for k in _RT_DATA:
        extra = [x.name for x in getattr(bpy.data, k) if x not in data_before[k]]
        if extra:
            left[k] = extra[:20]
    return {"objectsRemoved": removed, "objectsLeft": len([o for o in bpy.data.objects if o not in objs_before]),
            "dataLeft": left or None, "clean": not left and all(o in objs_before for o in bpy.data.objects)}


OPS = {
    "unity_humanoid_check": op_unity_humanoid_check,
    "anim_clip_split": op_anim_clip_split,
    "gltf_validate": op_gltf_validate,
    "usd_stage_report": op_usd_stage_report,
    "io_roundtrip_check": op_io_roundtrip_check,
}
