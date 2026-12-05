# Copyright 2026 Mifsopo. All Rights Reserved.
"""Larger builders over the generic plugin ops (the internal notes, "Larger builders: ragdolls, vehicles, user rigs, erosion and
symbol renames").

    rbx_ragdoll              BallSocketConstraints with cone and twist limits on a rig's joints, a NoCollisionConstraint
                             per joined pair and a getup ModuleScript, one batch; a physics step on a copy proves it
    rbx_vehicle_build        wheels on sprung prismatic struts, steering servos, motor hinges, a VehicleSeat and its
                             drive script around a body model, one batch; a physics step on a copy proves it rests on
                             its wheels and that the throttle the script sets drives it
    rbx_rig_from_user        a rig from a Roblox user's avatar or an outfit (HumanoidDescription), one undo group
    rbx_terrain_erode        thermal erosion passes over a region's drawn heights, through domain_terrain2's writer
    rbx_script_rename_symbol a Luau-aware rename of a local, function, module export or attribute name across scripts,
                             through save_audit's tokenizer; writes as rbx_script_replace's (replace_log, revertId)

Nothing here talks to the plugin with an op of its own: reads go through read_many (domain_geo._many), writes through
the plugin's batch op (one recording, all or nothing) or one undo group, stepping through the step_physics op on a copy
inside an undo group that is cancelled (a cancelled step can leave stepped parts off their pivots, RB3138, so the built
model is never the one stepped), terrain through domain_terrain2.commit, and script writes through rbx_script_write.

NEVER RAISE: every failure is {"ok": False, ...}.
"""
import functools
import hashlib
import math
import re
import time
from typing import Any

from mif_roblox import domain_anim_data as AD  # noqa: E402 - tools.py imports this module after these
from mif_roblox import domain_edit as E  # noqa: E402
from mif_roblox import domain_geo as G  # noqa: E402
from mif_roblox import domain_motion as DM  # noqa: E402
from mif_roblox import domain_terrain2 as TR  # noqa: E402
from mif_roblox import domain_ui_physics as DU  # noqa: E402
from mif_roblox import domain_world as W  # noqa: E402
from mif_roblox import requires as RQ  # noqa: E402
from mif_roblox import save_audit as SA  # noqa: E402
from mif_roblox import tools as T  # noqa: E402
from mif_roblox import values as V  # noqa: E402

__all__ = []

SCRATCH = ["Workspace", "MifScratch"]
MAX_RIG_PARTS = 60           # parts one ragdoll or its proof steps
MAX_BODY_PARTS = 80          # body parts one vehicle welds
GRAVITY = 196.2


def _tool(fn):
    """Export fn, never raise, and post its verdict to the panel's journal as tools._reports does."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except DU._Refused as exc:
            out = dict(exc.answer)
        except Exception as exc:  # noqa: BLE001 - never raise
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        T._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


# domain_motion's vector helpers, looked up at call time: imported first, domain_motion is still half-made while this
# module loads (through tools.py), so binding them at import raised AttributeError.


def _num(*a, **kw):
    return DM._num(*a, **kw)


def _vec(*a, **kw):
    return DM._vec(*a, **kw)


def _r(*a, **kw):
    return DM._r(*a, **kw)


def _add(*a, **kw):
    return DM._add(*a, **kw)


def _sub(*a, **kw):
    return DM._sub(*a, **kw)


def _mul(*a, **kw):
    return DM._mul(*a, **kw)


def _dot(*a, **kw):
    return DM._dot(*a, **kw)


def _len(*a, **kw):
    return DM._len(*a, **kw)


def _unit(*a, **kw):
    return DM._unit(*a, **kw)


def _cross(*a, **kw):
    return DM._cross(*a, **kw)


def _col(*a, **kw):
    return DM._col(*a, **kw)


def _rot_cols(*a, **kw):
    return DM._rot_cols(*a, **kw)



def _int(x, lo, hi):
    return isinstance(x, int) and not isinstance(x, bool) and lo <= x <= hi


def _angle(a, b):
    """Degrees between two directions."""
    ua, ub = _unit(a), _unit(b)
    if ua is None or ub is None:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(ua, ub)))))


def _frame(x_axis, hint):
    """A rotation whose X axis is x_axis and whose Y axis is as near hint as it can be (row-major)."""
    x = _unit(x_axis)
    y = _unit(_sub(hint, _mul(x, _dot(hint, x))))
    if y is None:
        for h in ([0, 0, -1], [1, 0, 0], [0, 1, 0]):
            y = _unit(_sub(h, _mul(x, _dot(h, x))))
            if y is not None:
                break
    z = _cross(x, y)
    return _rot_cols(x, y, z)


def _rel(a, b):
    """b in a's frame (CFrames {position, rotation})."""
    return G.cf_mul(G.cf_inv(a), b)


def _rot_deg(rot):
    """The angle of a row-major rotation, in degrees."""
    c = max(-1.0, min(1.0, (rot[0] + rot[4] + rot[8] - 1) / 2))
    return math.degrees(math.acos(c))


def _swing_twist(rel_rot):
    """(swing, twist) in degrees of a relative rotation about its X axis: the swing is the X axis' angle, the twist the
    rotation left about X once the swing is taken out (quaternion swing-twist)."""
    swing = _angle([1, 0, 0], _col(rel_rot, 0))
    w, x, _y, _z = DM._quat(rel_rot)
    twist = math.degrees(2 * math.atan2(x, w))
    if twist > 180:
        twist -= 360
    elif twist < -180:
        twist += 360
    return swing, twist


def _parts_under(root_parts, limit):
    """Every BasePart at or under root_parts: [path list]. Raises _Refused past limit."""
    rows, total, cut = DM._query(root_parts, "BasePart", limit)
    if cut:
        raise DU._Refused(_no("%s holds %d parts; this tool takes at most %d" % (V.join_path(root_parts), total, limit),
                              refusedRule="budget"))
    return [r["path"] for r in rows]


def _cframes(paths, props=("CFrame", "Size")):
    rows = DM._many([{"target": p} for p in paths], props=list(props))
    out = []
    for p, row in zip(paths, rows):
        if row.get("error"):
            raise DU._Refused(_no("%s did not read: %s" % (V.join_path(p), row.get("error"))))
        out.append(row.get("values") or {})
    return out


def _place_gate(parts, what):
    DM._gate([parts], what)


def _sha(s):
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def _compile(path, src):
    from mif_roblox import luau_syntax
    bad = luau_syntax.refusal(path, src)
    if bad:
        raise DU._Refused(_no("the script this tool would write does not compile (line %s: %s); nothing was written"
                              % (bad.get("line"), bad.get("message")), refusedRule="syntax"))


def _step(parts, steps, dt):
    r = T._rbx("step_physics", parts=parts, count=steps, dt=dt, timeout=240)
    if not r.get("ok"):
        return None, r
    rows = {}
    for p, row in zip(parts, r.get("after") or []):
        rows[tuple(p)] = (G._cf(row.get("cframe")), G._v3(row.get("velocity")))
    if len(rows) != len(parts):
        return None, dict(r, ok=False, error="step_physics answered %d of %d parts" % (len(rows), len(parts)))
    return rows, None


def _set(target, props, what):
    r = T._rbx("set_props", target=list(target), props=props)
    if not r.get("ok"):
        raise DU._Refused(dict(r, ok=False, error="%s: %s" % (what, r.get("error"))))
    return r


# How far above its original a proof's copy is stepped. A copy stepped where it was cloned shares its space with the
# original, whose parts the solver still meets though they are not stepped (measured on 0.748: a block on a plate
# there sank 0.6 studs, or fell through; 500 studs up it rested at 0.02, RB3182).
LIFT = 500.0


def _lift(copy):
    pv = DU._call(copy, "GetPivot")
    cf = G._cf(pv.get("value")) if pv.get("ok") else None
    if cf is None:
        raise DU._Refused(_no("the proof copy's pivot did not read: %s" % pv.get("error")))
    cf["position"][1] += LIFT
    r = DU._call(copy, "PivotTo", [cf])
    if not r.get("ok"):
        raise DU._Refused(dict(r, ok=False, error="lifting the proof copy: %s" % r.get("error")))


def _cancel_and_check(grp, copy, originals, before):
    """Cancel the proof's group; then the copy must be gone and every original part on its pivot from before."""
    cancelled = grp.cancel()
    gone = not T._rbx("resolve", target=copy).get("ok")
    moved = []
    if originals:
        now = _cframes(originals, props=("CFrame",))
        for p, b, n in zip(originals, before, now):
            a, c = G._cf(b.get("CFrame")), G._cf(n.get("CFrame"))
            if a is None or c is None or G.cf_err(a, c) > 1e-3:
                moved.append(V.join_path(p))
    return {"cancelled": cancelled, "copyGone": gone, "originalMoved": moved[:20],
            "placeAsBefore": bool(cancelled and gone and not moved)}


# ================================================================ rbx_ragdoll
# Cone (UpperAngle), twist lower and upper, in degrees, by joint name: about what a body bends. The ragdoll's own
# attachments put each joint's X axis along the limb (joint to the child part's centre), so the cone is the limb's
# swing and the twist its roll.
RAGDOLL_LIMITS = {
    "Neck": (40, -45, 45), "Waist": (25, -30, 30),
    "LeftShoulder": (95, -60, 60), "RightShoulder": (95, -60, 60), "LeftElbow": (75, -10, 10),
    "RightElbow": (75, -10, 10), "LeftWrist": (35, -20, 20), "RightWrist": (35, -20, 20),
    "LeftHip": (60, -25, 25), "RightHip": (60, -25, 25), "LeftKnee": (75, -5, 5), "RightKnee": (75, -5, 5),
    "LeftAnkle": (30, -10, 10), "RightAnkle": (30, -10, 10),
    "Left Shoulder": (95, -60, 60), "Right Shoulder": (95, -60, 60), "Left Hip": (60, -25, 25),
    "Right Hip": (60, -25, 25),
}
DEFAULT_LIMIT = (45, -30, 30)
ROOT_JOINTS = ("Root", "RootJoint")          # HumanoidRootPart's own: kept rigid, the ragdoll swings on the torso
RAGDOLL_FOLDER = "MifRagdoll"
RAGDOLL_MODULE = "Ragdoll"
LIMB_TOL = 12.0              # degrees past a limit the solver is allowed in the proof (it pushes back, it does not clamp)
GAP_TOL = 0.25               # studs a ball socket's two ends may part in the proof
STAND_TOL = (0.15, 6.0)      # studs and degrees: a joint back in its pose after getup


def ragdoll_source(joints, limp, stand):
    """The getup ModuleScript: Ragdoll.set(character, true) disables the listed joints and lets the limbs collide;
    Ragdoll.set(character, false) enables them, puts each part's CanCollide back and stands the Humanoid up."""
    def lua_set(d):
        return "{ %s }" % ", ".join('["%s"] = %s' % (k, "true" if v else "false") for k, v in sorted(d.items()))
    return "\n".join([
        "--!strict",
        "-- Made by MifBridge's rbx_ragdoll. Ragdoll.set(character, true) lets the rig fall limp on the",
        "-- BallSocketConstraints in its MifRagdoll folder; Ragdoll.set(character, false) puts its joints back and stands",
        "-- the Humanoid up. Call it where the character's parts are owned (the server for an NPC).",
        "local Ragdoll = {}",
        "",
        "local JOINTS = %s" % lua_set({j: True for j in joints}),
        "local LIMP_COLLIDE = %s" % lua_set(limp),
        "local STAND_COLLIDE = %s" % lua_set(stand),
        "",
        "function Ragdoll.set(character: Model, on: boolean)",
        "\tfor _, d in character:GetDescendants() do",
        "\t\tif (d:IsA(\"Motor6D\") or d:IsA(\"AnimationConstraint\")) and JOINTS[d.Name] then",
        "\t\t\t(d :: any).Enabled = not on",
        "\t\telseif d:IsA(\"BasePart\") then",
        "\t\t\tlocal want = if on then LIMP_COLLIDE[d.Name] else STAND_COLLIDE[d.Name]",
        "\t\t\tif want ~= nil then",
        "\t\t\t\td.CanCollide = want",
        "\t\t\tend",
        "\t\tend",
        "\tend",
        "\tlocal humanoid = character:FindFirstChildOfClass(\"Humanoid\")",
        "\tif humanoid then",
        "\t\thumanoid.PlatformStand = on",
        "\t\thumanoid:ChangeState(if on then Enum.HumanoidStateType.Physics else Enum.HumanoidStateType.GettingUp)",
        "\tend",
        "\tcharacter:SetAttribute(\"MifRagdolled\", on)",
        "end",
        "",
        "function Ragdoll.isRagdolled(character: Model): boolean",
        "\treturn character:GetAttribute(\"MifRagdolled\") == true",
        "end",
        "",
        "return Ragdoll",
        ""])


def _joint_frames(rig, joints):
    """For each joint {name, kind, path, part0, part1 (paths)}, its two frames in its parts' own spaces (Motor6D C0, C1;
    an AnimationConstraint's attachments' CFrames). Raises _Refused when a read fails."""
    out = []
    for nm, j in sorted(joints.items(), key=lambda kv: kv[1]["joint"]):
        p0, p1 = rig + [j["part0"]] if j["part0"] else None, rig + [j["part1"]]
        if j["kind"] == "Motor6D":
            v = _cframes([V.split_path(j["path"])], props=("C0", "C1", "Part0", "Part1"))[0]
            f0, f1 = G._cf(v.get("C0")), G._cf(v.get("C1"))
            p0 = DM._ref(v.get("Part0")) or p0
            p1 = DM._ref(v.get("Part1")) or p1
        else:
            v = _cframes([V.split_path(j["path"])], props=("Attachment0", "Attachment1"))[0]
            a0, a1 = DM._ref(v.get("Attachment0")), DM._ref(v.get("Attachment1"))
            if not a0 or not a1:
                raise DU._Refused(_no("%s has an attachment missing" % j["path"]))
            av = _cframes([a0, a1], props=("CFrame",))
            f0, f1 = G._cf(av[0].get("CFrame")), G._cf(av[1].get("CFrame"))
            p0, p1 = a0[:-1], a1[:-1]
        if f0 is None or f1 is None or not p0:
            raise DU._Refused(_no("the frames of joint %s did not read" % j["joint"]))
        out.append({"name": j["joint"], "kind": j["kind"], "path": V.split_path(j["path"]), "part0": list(p0),
                    "part1": list(p1), "f0": f0, "f1": f1})
    return out


@_tool
def rbx_ragdoll(rig: Any, joints: list = None, limits: dict = None, collision_group: str = None,
                proof_steps: int = 120, getup_steps: int = 45, dt: float = 1 / 60) -> dict:
    "Roblox Studio: a ragdoll set on a character rig, as one undo step, then proven by a physics step on a copy. rig is a Model with a Humanoid whose joints are Motor6Ds or the AnimationConstraints 0.748's rigs carry; joints names which to ragdoll (default every joint but the root's, Root or RootJoint, which keeps HumanoidRootPart on the torso). For each joint: two attachments named RagdollA_<joint> and RagdollB_<joint> at the joint, their X axis along the limb (joint to the child part's centre), a BallSocketConstraint named for the joint in a MifRagdoll folder with LimitsEnabled and TwistLimitsEnabled - cone UpperAngle and twist TwistLowerAngle, TwistUpperAngle by joint (Neck 40 and -45 to 45, shoulders 95 and -60 to 60, elbows 75 and -10 to 10, hips 60 and -25 to 25, knees 75 and -5 to 5...; limits {joint: [cone, twist_lower, twist_upper]} overrides) - and a NoCollisionConstraint between the two parts. The Humanoid gets BreakJointsOnDeath false and RequiresNeck false, and the getup path is a ModuleScript named Ragdoll in the rig: Ragdoll.set(character, true) disables those joints, lets the limbs collide (HumanoidRootPart not) and puts the Humanoid in Physics with PlatformStand; Ragdoll.set(character, false) enables them, puts each part's CanCollide back and changes the state to GettingUp (compile-checked before the write). collision_group, when given, is registered if it is not (PhysicsService, a place setting outside the undo step) and set as every rig part's CollisionGroup. A rig that already holds a MifRagdoll folder is refused. Read back: every constraint's attachments and limits, each pair of attachments at one world point, the Humanoid's two properties and the module's sha256. The proof (proof_steps 0-600 of dt seconds, default 120 of 1/60; 0 skips it) runs inside an undo group that is cancelled: a copy of the rig on an anchored ground plate, its joints disabled as Ragdoll.set does and its head pushed forward, is stepped (the step_physics op); it answers each joint's swing and twist against its limits (a limit may be passed by 12 degrees: the solver pushes back), the widest ball socket gap (0.25 studs at most), the head's drop, and no part under the ground; then getup_steps (1-600, default 45) with the joints enabled again, each joint's two frames back together within 0.15 studs and 6 degrees. After the cancel the copy must be gone and the rig's parts on their pivots."
    rp = V.split_path(rig) if isinstance(rig, (str, list)) else None
    if not rp:
        return _no("rig is the path of a character Model")
    if not _int(proof_steps, 0, 600) or not _int(getup_steps, 1, 600) or not (_num(dt) and 0 < dt <= 0.1):
        return _no("proof_steps is 0-600, getup_steps 1-600 and dt above 0 and at most 0.1")
    if joints is not None and (not isinstance(joints, list) or not joints or not all(isinstance(j, str) for j in joints)):
        return _no("joints is a list of joint names")
    if limits is not None:
        if not isinstance(limits, dict) or not all(
                isinstance(v, (list, tuple)) and len(v) == 3 and all(_num(x) for x in v) and 0 <= v[0] <= 180
                and -180 <= v[1] <= v[2] <= 180 for v in limits.values()):
            return _no("limits is {joint: [cone 0-180, twist_lower, twist_upper]} in degrees, lower at most upper")
    if collision_group is not None and (not isinstance(collision_group, str) or not 0 < len(collision_group) <= 100):
        return _no("collision_group is a group name")
    cat = DM._cat()
    r = T.rbx_get_props(rp, ["ClassName"])
    if not r.get("ok"):
        return dict(r, ok=False)
    if r.get("className") != "Model":
        return _no("%s is a %s, not a Model" % (V.join_path(rp), r.get("className")), refusedRule="wrong-class")
    DM._gate([rp], "rbx_ragdoll")
    if T._rbx("resolve", target=rp + [RAGDOLL_FOLDER]).get("ok"):
        return _no("%s already holds a %s folder: it is ragdolled" % (V.join_path(rp), RAGDOLL_FOLDER),
                   refusedRule="exists")
    hum = (T.rbx_find(class_name="Humanoid", root=V.join_path(rp), limit=1).get("matches") or [{}])[0].get("path")
    if not hum:
        return _no("%s has no Humanoid" % V.join_path(rp), refusedRule="no-humanoid")
    found, _root, err = AD.rig_joints(V.join_path(rp))
    if err:
        return dict(err, ok=False)
    if not found:
        return _no("%s has no Motor6D or AnimationConstraint joint" % V.join_path(rp), refusedRule="no-joints")
    frames = _joint_frames(rp, found)
    names = {f["name"] for f in frames}
    if joints is not None:
        unknown = sorted(set(joints) - names)
        if unknown:
            return _no("no joint named %s in the rig (it has %s)" % (", ".join(unknown), ", ".join(sorted(names))))
        frames = [f for f in frames if f["name"] in joints]
    else:
        frames = [f for f in frames if f["name"] not in ROOT_JOINTS]
    if limits:
        unknown = sorted(set(limits) - {f["name"] for f in frames})
        if unknown:
            return _no("limits names %s, not a joint being ragdolled" % ", ".join(unknown))
    if not frames:
        return _no("no joint left to ragdoll")
    parts = _parts_under(rp, MAX_RIG_PARTS)
    pv = _cframes(parts, props=("CFrame", "Size", "CanCollide", "Anchored"))
    world = {tuple(p): G._cf(v.get("CFrame")) for p, v in zip(parts, pv)}
    if any(c is None for c in world.values()):
        return _no("a rig part's CFrame did not read")
    folder = rp + [RAGDOLL_FOLDER]
    plan = [DM._create_op(cat, "Folder", rp, RAGDOLL_FOLDER, {})]
    built = []
    for f in frames:
        c0, c1 = world.get(tuple(f["part0"])), world.get(tuple(f["part1"]))
        if c0 is None or c1 is None:
            return _no("joint %s joins a part outside the rig" % f["name"])
        jw = G.cf_mul(c0, f["f0"])["position"]
        limb = _sub(c1["position"], jw)
        if _len(limb) < 0.05:
            limb = _mul(_col(c1["rotation"], 1), -1)
        rot = _frame(limb, _mul(_col(c1["rotation"], 2), -1))
        wf = {"position": jw, "rotation": rot}
        a0n, a1n = "RagdollA_" + f["name"], "RagdollB_" + f["name"]
        l0, l1 = _rel(c0, wf), _rel(c1, wf)
        plan.append(DM._create_op(cat, "Attachment", f["part0"], a0n, {"CFrame": l0}))
        plan.append(DM._create_op(cat, "Attachment", f["part1"], a1n, {"CFrame": l1}))
        cone, tlo, thi = (limits or {}).get(f["name"]) or RAGDOLL_LIMITS.get(f["name"], DEFAULT_LIMIT)
        bs = {"Attachment0": f["part0"] + [a0n], "Attachment1": f["part1"] + [a1n], "LimitsEnabled": True,
              "UpperAngle": cone, "TwistLimitsEnabled": True, "TwistLowerAngle": tlo, "TwistUpperAngle": thi,
              "Restitution": 0}
        plan.append(DM._create_op(cat, "BallSocketConstraint", folder, f["name"], bs))
        plan.append(DM._create_op(cat, "NoCollisionConstraint", folder, f["name"] + "_NoCollide",
                                  {"Part0": f["part0"], "Part1": f["part1"]}))
        built.append(dict(f, a0=f["part0"] + [a0n], a1=f["part1"] + [a1n], l0=l0, l1=l1, cone=cone, twist=[tlo, thi],
                          constraint=folder + [f["name"]], noCollide=folder + [f["name"] + "_NoCollide"]))
    stand = {p[-1]: bool(v.get("CanCollide")) for p, v in zip(parts, pv)}
    limp = {nm: nm != "HumanoidRootPart" for nm in stand}
    if len(set(p[-1] for p in parts)) != len(parts):
        return _no("two parts of the rig share a name; the getup module finds parts by name")
    src = ragdoll_source([f["name"] for f in built], limp, stand)
    _compile(V.join_path(rp + [RAGDOLL_MODULE]), src)
    if T._rbx("resolve", target=rp + [RAGDOLL_MODULE]).get("ok"):
        return _no("%s already holds a child named %s" % (V.join_path(rp), RAGDOLL_MODULE), refusedRule="exists")
    plan.append(DM._create_op(cat, "ModuleScript", rp, RAGDOLL_MODULE, {"Source": src}))
    hp = V.split_path(hum)
    hw, err = T._encode_props(cat, "Humanoid", {"BreakJointsOnDeath": False, "RequiresNeck": False})
    if err:
        return err
    plan.append({"op": "set_props", "args": {"target": hp, "props": hw}})
    group_note = None
    if collision_group:
        cg = T.rbx_collision_groups(register=[collision_group]) if not _group_known(collision_group) else {"ok": True}
        if not cg.get("ok"):
            return dict(cg, ok=False, error="registering collision group %s: %s" % (collision_group, cg.get("error")))
        group_note = "registered with PhysicsService (a place setting, not in the undo step)"
        gw, err = T._encode_props(cat, "BasePart", {"CollisionGroup": collision_group})
        if err:
            return err
        for p in parts:
            plan.append({"op": "set_props", "args": {"target": p, "props": gw}})
    out = {"rig": V.join_path(rp), "joints": [f["name"] for f in built], "folder": V.join_path(folder),
           "module": V.join_path(rp + [RAGDOLL_MODULE]), "instances": len(plan)}
    if collision_group:
        out["collisionGroup"] = {"name": collision_group, "parts": len(parts), "note": group_note}
    DM._batch(plan, "rbx_ragdoll")
    problems = _ragdoll_readback(built, hp, rp, src, parts if collision_group else None, collision_group)
    out.update(ok=not problems, verified=not problems, undoSteps=1)
    if problems:
        return dict(out, error="; ".join(problems[:10]))
    if proof_steps:
        out["proof"] = _ragdoll_proof(rp, hp, parts, pv, built, limp, proof_steps, getup_steps, dt)
        if not out["proof"].get("ok"):
            out.update(ok=False, error="the physics proof failed: %s" % out["proof"].get("error"))
    return out


def _group_known(name):
    r = T.rbx_call("PhysicsService", "IsCollisionGroupRegistered", [name])
    return bool(r.get("ok") and r.get("value") is True)


def _ragdoll_readback(built, hum, rig, src, parts, group):
    problems = []
    crow = DM._many([{"target": b["constraint"]} for b in built],
                    props=["Attachment0", "Attachment1", "LimitsEnabled", "UpperAngle", "TwistLimitsEnabled",
                           "TwistLowerAngle", "TwistUpperAngle"])
    nrow = DM._many([{"target": b["noCollide"]} for b in built], props=["Part0", "Part1"])
    aw = DM._many([{"target": x} for b in built for x in (b["a0"], b["a1"])], props=["WorldPosition"])
    for i, b in enumerate(built):
        v = crow[i].get("values") or {}
        if crow[i].get("error") or DM._ref(v.get("Attachment0")) != b["a0"] or DM._ref(v.get("Attachment1")) != b["a1"]:
            problems.append("%s does not read back its attachments" % V.join_path(b["constraint"]))
            continue
        lim = [v.get("UpperAngle"), v.get("TwistLowerAngle"), v.get("TwistUpperAngle")]
        if not (v.get("LimitsEnabled") is True and v.get("TwistLimitsEnabled") is True and all(_num(x) for x in lim)
                and all(abs(x - y) < 1e-3 for x, y in zip(lim, [b["cone"]] + b["twist"]))):
            problems.append("%s reads limits %s, sent %s" % (V.join_path(b["constraint"]), lim, [b["cone"]] + b["twist"]))
        n = nrow[i].get("values") or {}
        if DM._ref(n.get("Part0")) != b["part0"] or DM._ref(n.get("Part1")) != b["part1"]:
            problems.append("%s does not join %s and %s" % (V.join_path(b["noCollide"]), b["part0"][-1], b["part1"][-1]))
        p0 = G._v3((aw[2 * i].get("values") or {}).get("WorldPosition"))
        p1 = G._v3((aw[2 * i + 1].get("values") or {}).get("WorldPosition"))
        if p0 is None or p1 is None or _len(_sub(p0, p1)) > 1e-3:
            problems.append("joint %s: its two attachments are not at one point (%s, %s)" % (b["name"], p0, p1))
    h = T.rbx_get_props(hum, ["BreakJointsOnDeath", "RequiresNeck"])
    hv = h.get("values") or {}
    if not h.get("ok") or hv.get("BreakJointsOnDeath") is not False or hv.get("RequiresNeck") is not False:
        problems.append("the Humanoid reads %s" % (hv or h.get("error")))
    m = T._rbx("script_read", target=rig + [RAGDOLL_MODULE])
    if not m.get("ok") or _sha(m.get("source")) != _sha(src):
        problems.append("the Ragdoll module does not read back as written: %s" % (m.get("error") or "sha256 differs"))
    if parts:
        g = DM._many([{"target": p} for p in parts], props=["CollisionGroup"])
        off = [V.join_path(p) for p, row in zip(parts, g) if (row.get("values") or {}).get("CollisionGroup") != group]
        if off:
            problems.append("CollisionGroup is not %s on %s" % (group, ", ".join(off[:5])))
    return problems


def _ragdoll_proof(rig, hum, parts, pv, built, limp, steps, getup_steps, dt):
    """Step a copy: joints off, limbs colliding, head pushed, on a ground plate; then joints on again. Measured, never
    kept: the group is cancelled and the copy must be gone."""
    par, name = rig[:-1], rig[-1]
    cname = DU._free_name(par, name + "_RagdollProof")
    copy = par + [cname]
    rel = lambda p: copy + list(p[len(rig):])  # noqa: E731
    lows = [G.aabb(G._cf(v["CFrame"]), G._v3(v["Size"]))[0][1] for v in pv]
    ground_y = min(lows) + LIFT
    centre = [sum(G._cf(v["CFrame"])["position"][i] for v in pv) / len(pv) for i in range(3)]
    head = [p for p in parts if p[-1] == "Head"]
    out = {"steps": steps, "getupSteps": getup_steps, "seconds": _r(steps * dt), "groundY": _r(ground_y)}
    with DU._Group("MifBridge ragdoll proof") as grp:
        if not grp.open:
            return dict(grp.refused(), ok=False)
        cl = T._rbx("clone", target=rig, parent=par, name=cname)
        if not cl.get("ok"):
            return dict(cl, ok=False, cancelled=grp.cancel(), error="clone: %s" % cl.get("error"))
        try:
            _lift(copy)
            cat = DM._cat()
            gw, err = T._encode_props(cat, "Part", {"Anchored": True, "Size": [60, 1, 60], "CanCollide": True,
                                                   "CFrame": {"position": [centre[0], ground_y - 0.5, centre[2]],
                                                              "rotation": list(G.IDENT)}})
            if err:
                raise DU._Refused(err)
            g = T._rbx("create", parent=copy, className="Part", name="ProofGround", props=gw, tags=[])
            if not g.get("ok"):
                raise DU._Refused(dict(g, ok=False, error="the ground plate: %s" % g.get("error")))
            for b in built:
                _set(rel(b["path"]), {"Enabled": False}, "disabling %s" % b["name"])
            # As Ragdoll.set does, and both are needed under StepPhysics too (measured on 0.748): a Humanoid not
            # PlatformStanding holds its root at HipHeight (the limp copy rose 69 studs in 2 s, RB3180), and one not in
            # the Physics state sets its limbs' CanCollide back to false each step (they sank through the ground, RB3181).
            _set(rel(hum), {"PlatformStand": True}, "PlatformStand on the copy's Humanoid")
            _state(rel(hum), "Physics")
            for p in parts:
                _set(rel(p), {"Anchored": False, "CanCollide": bool(limp.get(p[-1]))}, "loosening %s" % p[-1])
            if head:
                _set(rel(head[0]), {"AssemblyLinearVelocity": {"$t": "Vector3", "v": [0.0, 0.0, -8.0]}}, "the push")
            # The ground goes in the stepped list too (anchored, it stays): StepPhysics solves only the parts it is
            # given, and a part left out is not a body they collide with (measured: the feet sank through it).
            cps = [rel(p) for p in parts] + [copy + ["ProofGround"]]
            after, err = _step(cps, steps, dt)
            if err:
                raise DU._Refused(dict(err, ok=False, error="step_physics: %s" % err.get("error")))
            rows, worst_gap, over = [], 0.0, []
            for b in built:
                c0, c1 = after[tuple(rel(b["part0"]))][0], after[tuple(rel(b["part1"]))][0]
                w0, w1 = G.cf_mul(c0, b["l0"]), G.cf_mul(c1, b["l1"])
                gap = _len(_sub(w0["position"], w1["position"]))
                swing, twist = _swing_twist(_rel(w0, w1)["rotation"])
                worst_gap = max(worst_gap, gap)
                past = max(0.0, swing - b["cone"], b["twist"][0] - twist, twist - b["twist"][1])
                if past > LIMB_TOL:
                    over.append(b["name"])
                rows.append({"joint": b["name"], "swing": _r(swing, 1), "twist": _r(twist, 1), "cone": b["cone"],
                             "twistLimits": b["twist"], "gap": _r(gap, 3), "past": _r(past, 1)})
            under = []
            for p in parts:
                cf = after[tuple(rel(p))][0]
                lo = G.aabb(cf, sizes_of(pv, parts, p))[0][1]
                if lo < ground_y - 0.5:
                    under.append(p[-1])
            drop = None
            if head:
                h0 = G._cf(pv[parts.index(head[0])]["CFrame"])["position"][1] + LIFT
                drop = h0 - after[tuple(rel(head[0]))][0]["position"][1]
            limp_ok = not over and worst_gap <= GAP_TOL and not under and (drop is None or drop > 0.5)
            out["limp"] = {"joints": rows, "maxGap": _r(worst_gap, 3), "pastLimits": over, "underGround": under,
                           "headDrop": _r(drop), "ok": limp_ok}
            # getup: the joints on again, CanCollide back
            for b in built:
                _set(rel(b["path"]), {"Enabled": True}, "enabling %s" % b["name"])
            _set(rel(hum), {"PlatformStand": False}, "PlatformStand off the copy's Humanoid")
            _state(rel(hum), "GettingUp")
            for p, v in zip(parts, pv):
                _set(rel(p), {"CanCollide": bool(v.get("CanCollide"))}, "CanCollide back on %s" % p[-1])
            after2, err = _step(cps, getup_steps, dt)
            if err:
                raise DU._Refused(dict(err, ok=False, error="step_physics (getup): %s" % err.get("error")))
            back, apart = [], []
            for b in built:
                c0, c1 = after2[tuple(rel(b["part0"]))][0], after2[tuple(rel(b["part1"]))][0]
                w0, w1 = G.cf_mul(c0, b["f0"]), G.cf_mul(c1, b["f1"])
                gap = _len(_sub(w0["position"], w1["position"]))
                ang = _rot_deg(_rel(w0, w1)["rotation"])
                good = gap <= STAND_TOL[0] and ang <= STAND_TOL[1]
                back.append({"joint": b["name"], "gap": _r(gap, 3), "angle": _r(ang, 2), "ok": good})
                if not good:
                    apart.append(b["name"])
            out["getup"] = {"joints": back, "notBack": apart, "ok": not apart}
        except DU._Refused as exc:
            chk = _cancel_and_check(grp, copy, parts, pv)
            return dict(exc.answer, ok=False, **chk, **out)
        chk = _cancel_and_check(grp, copy, parts, pv)
    out.update(chk)
    ok = out["limp"]["ok"] and out["getup"]["ok"] and chk["placeAsBefore"]
    out["ok"] = ok
    if not ok:
        why = []
        if not out["limp"]["ok"]:
            why.append("limp: past limits %s, gap %s, under ground %s, head drop %s" % (
                out["limp"]["pastLimits"], out["limp"]["maxGap"], out["limp"]["underGround"], out["limp"]["headDrop"]))
        if not out["getup"]["ok"]:
            why.append("getup: joints not back %s" % out["getup"]["notBack"])
        if not chk["placeAsBefore"]:
            why.append("the place is not as before (copy gone %s, moved %s)" % (chk["copyGone"], chk["originalMoved"]))
        out["error"] = "; ".join(why)
    return out


def _state(hum, state):
    r = T.rbx_call(hum, "ChangeState", [state])
    if not r.get("ok"):
        raise DU._Refused(dict(r, ok=False, error="Humanoid:ChangeState(%s): %s" % (state, r.get("error"))))


def sizes_of(pv, parts, p):
    return G._v3(pv[parts.index(p)]["Size"])


# ================================================================ rbx_vehicle_build
WHEELS = ("FL", "FR", "RL", "RR")
UP_X = [0, -1, 0, 1, 0, 0, 0, 0, 1]        # a frame whose X axis is the body's up (prismatic and steering axes)
PLASTIC = 0.7                               # Plastic's density: the new parts' mass, for the springs and motors
# The sign of a wheel hinge's AngularVelocity that rolls the vehicle forward (its -Z, LookVector) when both hinge
# attachments' X axes point to the vehicle's right, and of a steering hinge's TargetAngle that turns it right (seen
# from above, clockwise). Right-hand rule about +X rolls the wheel's bottom forward and the vehicle back, so forward
# is negative; about +Y a positive angle turns the nose left. Measured on 0.748 (RB3184: 45 studs forward and 41
# degrees right in 1.5 s), and the drive probe proves both on every build.
WHEEL_FORWARD = -1
STEER_RIGHT = -1


def _lua_num(x):
    return ("%.6g" % x) if isinstance(x, float) else str(x)


def drive_source(max_speed, radius, max_steer, driven, steered):
    return "\n".join([
        "--!strict",
        "-- Made by MifBridge's rbx_vehicle_build: the DriverSeat's throttle and steer drive the wheel hinges.",
        "local vehicle = script.Parent",
        "local seat = vehicle:WaitForChild(\"DriverSeat\") :: VehicleSeat",
        "local joints = vehicle:WaitForChild(\"Joints\")",
        "local MAX_SPEED = %s -- studs per second at full throttle" % _lua_num(max_speed),
        "local RADIUS = %s -- wheel radius, studs" % _lua_num(radius),
        "local MAX_STEER = %s -- degrees at full steer" % _lua_num(max_steer),
        "local WHEEL_FORWARD = %d -- AngularVelocity sign that rolls forward (hinge axes point right)" % WHEEL_FORWARD,
        "local STEER_RIGHT = %d -- TargetAngle sign that turns right" % STEER_RIGHT,
        "local DRIVEN = { %s }" % ", ".join('"Drive_%s"' % w for w in driven),
        "local STEERED = { %s }" % ", ".join('"Steer_%s"' % w for w in steered),
        "",
        "local function update()",
        "\tlocal spin = seat.ThrottleFloat * MAX_SPEED / RADIUS * WHEEL_FORWARD",
        "\tfor _, name in DRIVEN do",
        "\t\t(joints:WaitForChild(name) :: HingeConstraint).AngularVelocity = spin",
        "\tend",
        "\tfor _, name in STEERED do",
        "\t\t(joints:WaitForChild(name) :: HingeConstraint).TargetAngle = seat.SteerFloat * MAX_STEER * STEER_RIGHT",
        "\tend",
        "end",
        "",
        "seat:GetPropertyChangedSignal(\"ThrottleFloat\"):Connect(update)",
        "seat:GetPropertyChangedSignal(\"SteerFloat\"):Connect(update)",
        "update()",
        ""])


def vehicle_layout(lo, hi, radius, width, clearance, travel):
    """Positions in the body's own frame (X right, Y up, -Z forward) for a box lo-hi: {wheels: {name: centre}, chassis
    (centre, size), seat centre, ground top}. None and why when the body is too short for its wheels."""
    bx, bz = hi[0] - lo[0], hi[2] - lo[2]
    if bz < 4.4 * radius:
        return None, "the body is %.3g studs long; wheels of radius %.3g need at least %.3g" % (bz, radius, 4.4 * radius)
    y = lo[1] - clearance + radius
    xr, xl = hi[0] + width / 2 + 0.2, lo[0] - width / 2 - 0.2
    zf, zr = lo[2] + 1.1 * radius, hi[2] - 1.1 * radius
    cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
    return {"wheels": {"FL": [xl, y, zf], "FR": [xr, y, zf], "RL": [xl, y, zr], "RR": [xr, y, zr]},
            "chassis": ([cx, lo[1] + 0.25, cz], [bx, 0.5, bz]), "seat": [cx, hi[1] + 0.6, cz],
            "ground": lo[1] - clearance, "travel": travel}, None


def spring_tune(sprung_mass, g, travel, zeta=0.6):
    """Stiffness and damping for four springs that sag travel / 2 under the sprung mass: (k, c, sag)."""
    load = sprung_mass * g / 4.0
    sag = travel / 2.0
    k = load / sag
    c = 2 * zeta * math.sqrt(k * sprung_mass / 4.0)
    return k, c, sag


def _body_box(rows, pivot):
    """The body's box [lo, hi] in its pivot's frame, from every part's eight corners."""
    inv = G.cf_inv(pivot)
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    for v in rows:
        cf, s = G._cf(v.get("CFrame")), G._v3(v.get("Size"))
        if cf is None or s is None:
            raise DU._Refused(_no("a body part's CFrame or Size did not read"))
        for sx in (-0.5, 0.5):
            for sy in (-0.5, 0.5):
                for sz in (-0.5, 0.5):
                    w = G.cf_mul(cf, {"position": [sx * s[0], sy * s[1], sz * s[2]], "rotation": list(G.IDENT)})
                    p = G.cf_mul(inv, w)["position"]
                    lo = [min(a, b) for a, b in zip(lo, p)]
                    hi = [max(a, b) for a, b in zip(hi, p)]
    return lo, hi


@_tool
def rbx_vehicle_build(body: Any, name: str = None, wheel_radius: float = None, wheel_width: float = None,
                      clearance: float = None, travel: float = None, max_speed: float = 40.0,
                      max_steer: float = 30.0, drive: str = "rear", settle_steps: int = 120, drive_steps: int = 90,
                      dt: float = 1 / 60) -> dict:
    "Roblox Studio: a drivable chassis built around a body, as one undo step, then proven by a physics step on a copy. body is a Model of BaseParts (at most 80) or one BasePart; its pivot's -Z is forward, +X right and +Y up (a body tilted over 10 degrees is refused). A Model named name (default <body>Vehicle) is made beside it and the body moved into it, unanchored and welded (WeldConstraint) to an invisible Chassis plate in its bottom; four wheels FL, FR, RL, RR (Cylinder parts; wheel_radius defaults to the smaller of half the body's height and a sixth of its length, at least 0.5; wheel_width to 0.8 of the radius; friction 1.2) stand just outside its sides, 1.1 radius in from each end, their bottoms clearance (default half the radius) under the body's bottom. Each wheel hangs on a Strut on a PrismaticConstraint (Suspension_<w>, vertical, limits plus and minus travel, default half the radius) with a SpringConstraint (Spring_<w>) tuned so the sprung mass (the body's Mass, and Plastic's density for the chassis and seat) sags it half the travel, damping 0.6 of critical; the front wheels turn on a Knuckle on a servo HingeConstraint (Steer_<w>, vertical, limits plus and minus max_steer degrees, default 30); each wheel spins on a HingeConstraint (Drive_<w>) that is a Motor on the driven wheels (drive rear, front or all) and free on the others, its MotorMaxTorque enough for 0.6 g. A VehicleSeat named DriverSeat sits on top, welded, MaxSpeed max_speed (studs/s, 1-500, default 40), and a Script named Drive turns the seat's ThrottleFloat into each motor's AngularVelocity (throttle x max_speed / radius) and its SteerFloat into each servo's TargetAngle (compile-checked before the write). The constraints are in a Joints folder. Read back: every constraint's two attachments, each prismatic and hinge pair at one world point and each spring's ends one radius apart. The proof (settle_steps 0-600 of dt seconds, default 120 of 1/60; 0 skips it) runs inside an undo group that is cancelled: a copy on an anchored ground plate at the wheels' bottoms is stepped (the step_physics op) and must rest on its wheels - every wheel's bottom within 0.3 studs of the ground, no body part lower than 0.05 studs above it, the chassis tilted under 5 degrees and slower than 2 studs/s; then drive_steps (1-600, default 90) with the motors and servos set as the Drive script sets them for full throttle and full right steer: it must move forward at least 2 studs and turn right. After the cancel the copy must be gone and the built vehicle on its pivots."
    bp = V.split_path(body) if isinstance(body, (str, list)) else None
    if not bp:
        return _no("body is the path of a Model or BasePart")
    if drive not in ("rear", "front", "all"):
        return _no("drive is rear, front or all")
    for k, v, lo_, hi_ in (("max_speed", max_speed, 1, 500), ("max_steer", max_steer, 1, 60)):
        if not (_num(v) and lo_ <= v <= hi_):
            return _no("%s is %s-%s" % (k, lo_, hi_))
    for k, v in (("wheel_radius", wheel_radius), ("wheel_width", wheel_width), ("clearance", clearance),
                 ("travel", travel)):
        if v is not None and not (_num(v) and 0.05 <= v <= 50):
            return _no("%s is 0.05-50 studs" % k)
    if name is not None and (not isinstance(name, str) or not 0 < len(name) <= 100):
        return _no("name is a name of 1-100 characters")
    if not _int(settle_steps, 0, 600) or not _int(drive_steps, 1, 600) or not (_num(dt) and 0 < dt <= 0.1):
        return _no("settle_steps is 0-600, drive_steps 1-600 and dt above 0 and at most 0.1")
    cat = DM._cat()
    r = T.rbx_get_props(bp, ["ClassName"])
    if not r.get("ok"):
        return dict(r, ok=False)
    cls = r.get("className")
    if cls == "Model":
        parts = _parts_under(bp, MAX_BODY_PARTS)
    elif cls and cat.is_a(cls, "BasePart"):
        parts = [bp]
    else:
        return _no("%s is a %s, not a Model or BasePart" % (V.join_path(bp), cls), refusedRule="wrong-class")
    if not parts:
        return _no("%s holds no BasePart" % V.join_path(bp))
    par = bp[:-1]
    DM._gate([par], "rbx_vehicle_build")
    pvr = DU._call(bp, "GetPivot")
    pivot = G._cf(pvr.get("value")) if pvr.get("ok") else None
    if pivot is None:
        return _no("the pivot of %s did not read: %s" % (V.join_path(bp), pvr.get("error")))
    tilt = _angle(_col(pivot["rotation"], 1), [0, 1, 0])
    if tilt is None or tilt > 10:
        return _no("the body's pivot is tilted %s degrees off upright; pivot it upright first" % _r(tilt, 2))
    rows = _cframes(parts, props=("CFrame", "Size", "Mass"))
    lo, hi = _body_box(rows, pivot)
    R = wheel_radius or max(0.5, min((hi[1] - lo[1]) / 2, (hi[2] - lo[2]) / 6))
    Wd = wheel_width or 0.8 * R
    clear = R / 2 if clearance is None else clearance
    trav = R / 2 if travel is None else travel
    lay, why = vehicle_layout(lo, hi, R, Wd, clear, trav)
    if lay is None:
        return _no(why)
    g = T.rbx_get_props(["Workspace"], ["Gravity"])
    grav = (g.get("values") or {}).get("Gravity") if g.get("ok") else None
    grav = grav if _num(grav) and grav > 0 else GRAVITY
    body_mass = sum((v.get("Mass") or 0) for v in rows)
    csize = lay["chassis"][1]
    sprung = body_mass + PLASTIC * csize[0] * csize[1] * csize[2] + PLASTIC * 4
    total = sprung + 4 * (PLASTIC * math.pi * R * R * Wd + 2 * PLASTIC * 0.4 ** 3)
    k, c, sag = spring_tune(sprung, grav, trav)
    driven = {"rear": ["RL", "RR"], "front": ["FL", "FR"], "all": list(WHEELS)}[drive]
    steered = ["FL", "FR"]
    torque = 1.5 * total * 0.6 * grav * R / len(driven)
    steer_torque = 3 * total * grav * R
    if T._rbx("resolve", target=par).get("ok") is not True:
        return _no("the body's parent %s did not resolve" % V.join_path(par))
    vname = DU._free_name(par, name or (bp[-1] + "Vehicle"))
    model = par + [vname]
    joints = model + ["Joints"]

    def wcf(p, rot=None):
        """A frame in the body's space -> world."""
        return G.cf_mul(pivot, {"position": list(p), "rotation": list(rot or G.IDENT)})

    plan = [DM._create_op(cat, "Model", par, vname, {}), DM._create_op(cat, "Folder", model, "Joints", {})]

    def att(part_path, part_world, name_, world):
        plan.append(DM._create_op(cat, "Attachment", part_path, name_, {"CFrame": _rel(part_world, world)}))
        return part_path + [name_]

    chassis_w = wcf(lay["chassis"][0])
    chassis = model + ["Chassis"]
    plan.append(DM._create_op(cat, "Part", model, "Chassis", {"Size": csize, "CFrame": chassis_w, "Anchored": False,
                                                              "CanCollide": False, "Transparency": 1}))
    seat = model + ["DriverSeat"]
    plan.append(DM._create_op(cat, "VehicleSeat", model, "DriverSeat", {
        "Size": [2, 1, 2], "CFrame": wcf(lay["seat"]), "Anchored": False, "CanCollide": False, "MaxSpeed": max_speed,
        "Torque": torque, "TurnSpeed": 1}))
    plan.append({"op": "reparent", "args": {"target": list(bp), "parent": list(model)}})
    moved = [model + p[len(par):] for p in parts]
    unanchor, err = T._encode_props(cat, "BasePart", {"Anchored": False})
    if err:
        return err
    for i, p in enumerate(moved):
        plan.append({"op": "set_props", "args": {"target": p, "props": unanchor}})
        plan.append(DM._create_op(cat, "WeldConstraint", joints, "Weld_%02d" % (i + 1), {"Part0": chassis, "Part1": p}))
    plan.append(DM._create_op(cat, "WeldConstraint", joints, "Weld_Seat", {"Part0": chassis, "Part1": seat}))
    cons = []           # {path, a0, a1, want}: the distance the two ends are built apart
    for w in WHEELS:
        c_ = lay["wheels"][w]
        centre = wcf(c_)
        up = wcf(c_, UP_X)
        strut = model + ["Strut_" + w]
        plan.append(DM._create_op(cat, "Part", model, "Strut_" + w, {"Size": [0.4, 0.4, 0.4], "CFrame": centre,
                                                                     "Anchored": False, "CanCollide": False}))
        a0 = att(chassis, chassis_w, "Suspension_" + w, up)
        a1 = att(strut, centre, "Suspension", up)
        plan.append(DM._create_op(cat, "PrismaticConstraint", joints, "Suspension_" + w, {
            "Attachment0": a0, "Attachment1": a1, "LimitsEnabled": True, "LowerLimit": -trav, "UpperLimit": trav}))
        cons.append({"path": joints + ["Suspension_" + w], "a0": a0, "a1": a1, "want": 0.0})
        s0 = att(chassis, chassis_w, "SpringTop_" + w, wcf(_add(c_, [0, R, 0])))
        s1 = att(strut, centre, "SpringBottom", centre)
        plan.append(DM._create_op(cat, "SpringConstraint", joints, "Spring_" + w, {
            "Attachment0": s0, "Attachment1": s1, "FreeLength": R + sag, "Stiffness": k, "Damping": c,
            "Visible": True}))
        cons.append({"path": joints + ["Spring_" + w], "a0": s0, "a1": s1, "want": R})
        hub = strut
        if w in steered:
            hub = model + ["Knuckle_" + w]
            plan.append(DM._create_op(cat, "Part", model, "Knuckle_" + w, {"Size": [0.4, 0.4, 0.4], "CFrame": centre,
                                                                           "Anchored": False, "CanCollide": False}))
            k0 = att(strut, centre, "Steer", up)
            k1 = att(hub, centre, "Steer", up)
            plan.append(DM._create_op(cat, "HingeConstraint", joints, "Steer_" + w, {
                "Attachment0": k0, "Attachment1": k1, "ActuatorType": "Servo", "ServoMaxTorque": steer_torque,
                "AngularSpeed": 6, "TargetAngle": 0, "LimitsEnabled": True, "LowerAngle": -max_steer,
                "UpperAngle": max_steer}))
            cons.append({"path": joints + ["Steer_" + w], "a0": k0, "a1": k1, "want": 0.0})
        wheel = model + [w]
        plan.append(DM._create_op(cat, "Part", model, w, {
            "Shape": "Cylinder", "Size": [Wd, 2 * R, 2 * R], "CFrame": centre, "Anchored": False, "CanCollide": True,
            "Material": "SmoothPlastic", "CustomPhysicalProperties": {"density": PLASTIC, "friction": 1.2,
                                                                     "elasticity": 0.1, "frictionWeight": 1,
                                                                     "elasticityWeight": 1}}))
        d0 = att(hub, centre, "Axle", centre)
        d1 = att(wheel, centre, "Axle", centre)
        hp = {"Attachment0": d0, "Attachment1": d1}
        if w in driven:
            hp.update({"ActuatorType": "Motor", "MotorMaxTorque": torque, "AngularVelocity": 0})
        plan.append(DM._create_op(cat, "HingeConstraint", joints, "Drive_" + w, hp))
        cons.append({"path": joints + ["Drive_" + w], "a0": d0, "a1": d1, "want": 0.0})
    pw, err = T._encode_props(cat, "Model", {"PrimaryPart": chassis})
    if err:
        return err
    plan.append({"op": "set_props", "args": {"target": model, "props": pw}})
    src = drive_source(float(max_speed), round(R, 4), float(max_steer), driven, steered)
    _compile(V.join_path(model + ["Drive"]), src)
    plan.append(DM._create_op(cat, "Script", model, "Drive", {"Source": src}))
    out = {"model": V.join_path(model), "body": V.join_path(model + [bp[-1]]), "bodyParts": len(parts),
           "wheelRadius": _r(R), "wheelWidth": _r(Wd), "clearance": _r(clear), "travel": _r(trav),
           "drive": drive, "driven": driven, "steered": steered, "massSprung": _r(sprung, 3), "mass": _r(total, 3),
           "spring": {"stiffness": _r(k, 3), "damping": _r(c, 3), "freeLength": _r(R + sag), "sag": _r(sag)},
           "motorMaxTorque": _r(torque, 2), "servoMaxTorque": _r(steer_torque, 2), "instances": len(plan),
           "wheelForward": WHEEL_FORWARD, "steerRight": STEER_RIGHT}
    DM._batch(plan, "rbx_vehicle_build", timeout=240)
    problems = _vehicle_readback(cons)
    m = T._rbx("script_read", target=model + ["Drive"])
    if not m.get("ok") or _sha(m.get("source")) != _sha(src):
        problems.append("the Drive script does not read back as written: %s" % (m.get("error") or "sha256 differs"))
    out.update(ok=not problems, verified=not problems, undoSteps=1)
    if problems:
        return dict(out, error="; ".join(problems[:10]))
    if settle_steps:
        bodies = [chassis, seat] + moved + [model + ["Strut_" + w] for w in WHEELS] + \
                 [model + ["Knuckle_" + w] for w in steered] + [model + [w] for w in WHEELS]
        out["proof"] = _vehicle_proof(model, bodies, moved, chassis, lay, pivot, R, driven, steered, max_speed,
                                      max_steer, settle_steps, drive_steps, dt)
        if not out["proof"].get("ok"):
            out.update(ok=False, error="the physics proof failed: %s" % out["proof"].get("error"))
    return out


def _vehicle_readback(cons):
    problems = []
    crow = DM._many([{"target": x["path"]} for x in cons], props=["Attachment0", "Attachment1"])
    aw = DM._many([{"target": a} for x in cons for a in (x["a0"], x["a1"])], props=["WorldPosition"])
    for i, (x, row) in enumerate(zip(cons, crow)):
        v = row.get("values") or {}
        if row.get("error") or DM._ref(v.get("Attachment0")) != x["a0"] or DM._ref(v.get("Attachment1")) != x["a1"]:
            problems.append("%s does not read back its attachments" % V.join_path(x["path"]))
            continue
        p0 = G._v3((aw[2 * i].get("values") or {}).get("WorldPosition"))
        p1 = G._v3((aw[2 * i + 1].get("values") or {}).get("WorldPosition"))
        if p0 is None or p1 is None or abs(_len(_sub(p0, p1)) - x["want"]) > 1e-3:
            problems.append("%s: its ends are %s apart, built %s" % (
                V.join_path(x["path"]), None if p0 is None or p1 is None else _r(_len(_sub(p0, p1))), x["want"]))
    return problems


def _vehicle_proof(model, bodies, body_parts, chassis, lay, pivot, R, driven, steered, max_speed, max_steer,
                   settle_steps, drive_steps, dt):
    """Step a copy on a ground plate: settle, then the throttle and steer the Drive script sets. Measured, never kept."""
    par, name = model[:-1], model[-1]
    cname = DU._free_name(par, name + "_DriveProof")
    copy = par + [cname]
    rel = lambda p: copy + list(p[len(model):])  # noqa: E731
    before = _cframes(bodies, props=("CFrame", "Size"))
    gtop_w = G.cf_mul(pivot, {"position": [lay["chassis"][0][0], lay["ground"], lay["chassis"][0][2]],
                              "rotation": list(G.IDENT)})
    gtop_w["position"][1] += LIFT
    gy = gtop_w["position"][1]
    out = {"settleSteps": settle_steps, "driveSteps": drive_steps, "groundY": _r(gy)}
    with DU._Group("MifBridge vehicle proof") as grp:
        if not grp.open:
            return dict(grp.refused(), ok=False)
        cl = T._rbx("clone", target=model, parent=par, name=cname)
        if not cl.get("ok"):
            return dict(cl, ok=False, cancelled=grp.cancel(), error="clone: %s" % cl.get("error"))
        try:
            _lift(copy)
            cat = DM._cat()
            plate = G.cf_mul(gtop_w, {"position": [0, -0.5, 0], "rotation": list(G.IDENT)})
            gw, err = T._encode_props(cat, "Part", {"Anchored": True, "Size": [400, 1, 400], "CFrame": plate,
                                                   "CanCollide": True})
            if err:
                raise DU._Refused(err)
            gr = T._rbx("create", parent=copy, className="Part", name="ProofGround", props=gw, tags=[])
            if not gr.get("ok"):
                raise DU._Refused(dict(gr, ok=False, error="the ground plate: %s" % gr.get("error")))
            cps = [rel(p) for p in bodies] + [copy + ["ProofGround"]]     # stepped too, or nothing lands on it
            after, err = _step(cps, settle_steps, dt)
            if err:
                raise DU._Refused(dict(err, ok=False, error="step_physics (settle): %s" % err.get("error")))
            wheels = {w: _r(after[tuple(rel(model + [w]))][0]["position"][1] - R - gy, 3) for w in WHEELS}
            lows = [G.aabb(after[tuple(rel(p))][0], G._v3(before[bodies.index(p)]["Size"]))[0][1] - gy
                    for p in body_parts]
            ccf, cv = after[tuple(rel(chassis))]
            tilt = _angle(_col(ccf["rotation"], 1), _col(pivot["rotation"], 1))
            speed = _len(cv) if cv else None
            rest_ok = (all(abs(x) <= 0.3 for x in wheels.values()) and min(lows) >= 0.05 and tilt is not None
                       and tilt < 5 and speed is not None and speed < 2)
            out["rest"] = {"wheelBottomAboveGround": wheels, "bodyLowestAboveGround": _r(min(lows), 3),
                           "tilt": _r(tilt, 2), "speed": _r(speed, 3), "ok": rest_ok}
            spin = 1.0 * max_speed / R * WHEEL_FORWARD
            for w in driven:
                _set(rel(model + ["Joints", "Drive_" + w]), {"AngularVelocity": spin}, "throttle on Drive_" + w)
            for w in steered:
                _set(rel(model + ["Joints", "Steer_" + w]), {"TargetAngle": 1.0 * max_steer * STEER_RIGHT},
                     "steer on Steer_" + w)
            after2, err = _step(cps, drive_steps, dt)
            if err:
                raise DU._Refused(dict(err, ok=False, error="step_physics (drive): %s" % err.get("error")))
            ccf2 = after2[tuple(rel(chassis))][0]
            look0 = _mul(_col(ccf["rotation"], 2), -1)
            look1 = _mul(_col(ccf2["rotation"], 2), -1)
            moved = _dot(_sub(ccf2["position"], ccf["position"]), look0)
            yaw = math.degrees(math.atan2(-_cross(look0, look1)[1], _dot(look0, look1)))
            out["drive"] = {"throttle": 1, "steer": 1, "angularVelocity": _r(spin, 3),
                            "targetAngle": max_steer * STEER_RIGHT, "forward": _r(moved, 3),
                            "turnedRightDegrees": _r(yaw, 2), "ok": moved >= 2.0 and yaw > 0.5}
        except DU._Refused as exc:
            chk = _cancel_and_check(grp, copy, bodies, before)
            return dict(exc.answer, ok=False, **chk, **out)
        chk = _cancel_and_check(grp, copy, bodies, before)
    out.update(chk)
    out["ok"] = out["rest"]["ok"] and out["drive"]["ok"] and chk["placeAsBefore"]
    if not out["ok"]:
        why = []
        if not out["rest"]["ok"]:
            why.append("not resting on its wheels: %s" % {k: out["rest"][k] for k in out["rest"] if k != "ok"})
        if not out["drive"]["ok"]:
            why.append("the drive moved it %s studs forward and turned it %s degrees right" % (
                out["drive"]["forward"], out["drive"]["turnedRightDegrees"]))
        if not chk["placeAsBefore"]:
            why.append("the place is not as before (copy gone %s, moved %s)" % (chk["copyGone"], chk["originalMoved"]))
        out["error"] = "; ".join(why)
    return out


# ================================================================ rbx_rig_from_user
DESC_SCALES = ("HeightScale", "WidthScale", "DepthScale", "HeadScale", "BodyTypeScale", "ProportionScale")
DESC_ASSETS = ("Head", "Torso", "LeftArm", "RightArm", "LeftLeg", "RightLeg", "Face", "Shirt", "Pants",
               "GraphicTShirt", "IdleAnimation", "WalkAnimation", "RunAnimation", "JumpAnimation", "FallAnimation")
DESC_ACCESSORIES = ("HatAccessory", "HairAccessory", "FaceAccessory", "NeckAccessory", "ShouldersAccessory",
                    "FrontAccessory", "BackAccessory", "WaistAccessory")
DESC_COLORS = ("HeadColor", "TorsoColor", "LeftArmColor", "RightArmColor", "LeftLegColor", "RightLegColor")
DESC_FIELDS = DESC_SCALES + DESC_ASSETS + DESC_ACCESSORIES + DESC_COLORS


def _ids(s):
    return sorted(x.strip() for x in str(s or "").split(",") if x.strip() and x.strip() != "0")


def desc_diff(fetched, applied):
    """The fields of two HumanoidDescription reads that differ: scales within 1e-3, colours within 1/255, asset ids
    equal, accessory lists as sets of ids."""
    bad = {}
    for f in DESC_FIELDS:
        a, b = fetched.get(f), applied.get(f)
        if a == b:
            continue
        if f in DESC_SCALES:
            same = _num(a) and _num(b) and abs(a - b) <= 1e-3
        elif f in DESC_COLORS:
            va = (a or {}).get("v") if isinstance(a, dict) else None
            vb = (b or {}).get("v") if isinstance(b, dict) else None
            same = bool(va and vb and len(va) == len(vb) and all(abs(x - y) <= 1 / 255 for x, y in zip(va, vb)))
        elif f in DESC_ACCESSORIES:
            same = _ids(a) == _ids(b)
        else:
            same = (a or 0) == (b or 0)
        if not same:
            bad[f] = {"fetched": a, "applied": b}
    return bad


def _handle_of(r):
    v = r.get("value") if r.get("ok") else None
    return v.get("handle") if isinstance(v, dict) and isinstance(v.get("handle"), str) else None


def _desc_read(h):
    g = T._rbx("get_props", target={"handle": h}, props=list(DESC_FIELDS))
    if not g.get("ok"):
        raise DU._Refused(dict(g, ok=False, error="reading the HumanoidDescription: %s" % g.get("error")))
    return T._obj(g.get("values"))


@_tool
def rbx_rig_from_user(user_id: int = None, outfit_id: int = None, rig_type: str = "R15", name: str = None,
                      parent: Any = "Workspace.MifScratch", position: list = None) -> dict:
    "Roblox Studio: a character rig built from a Roblox user's avatar or a saved outfit, for fit and animation tests, as one undo step. user_id (Roblox's own account is 1) fetches Players:GetHumanoidDescriptionFromUserIdAsync, outfit_id Players:GetHumanoidDescriptionFromOutfitIdAsync - give one; both reach Roblox's web from Studio in edit mode (measured on 0.748), and a user or outfit that does not exist fails at that step. Then Players:CreateHumanoidModelFromDescriptionAsync with rig_type R15 or R6 makes the rig, named name (default User<id> or Outfit<id>, made free under parent) under parent (default Workspace.MifScratch) and, with position [x, y, z], pivoted there; the fetched description is placed in the place only for the call and removed after. Everything is in one undo group, so one rbx_undo removes the rig. Read back: Humanoid.RigType, every joint (Motor6D, or AnimationConstraint on the rigs 0.748 makes) against the joint set the rig type should have, the accessories the rig wears, and Humanoid:GetAppliedDescription against the fetched description field by field - the six scales, the body part, face, clothing and animation asset ids, the accessory lists (as sets of ids) and the six body colours; description answers the fetched fields. Nothing is uploaded or bought."
    if (user_id is None) == (outfit_id is None):
        return _no("give one of user_id or outfit_id")
    src_id = user_id if user_id is not None else outfit_id
    if not _int(src_id, 1, 2 ** 53):
        return _no("user_id or outfit_id is a positive whole number")
    if rig_type not in AD.RIG_JOINTS:
        return _no("rig_type is R15 or R6")
    if name is not None and (not isinstance(name, str) or not 0 < len(name) <= 100):
        return _no("name is a name of 1-100 characters")
    if position is not None and not _vec(position):
        return _no("position is [x, y, z]")
    pp = V.split_path(parent) if isinstance(parent, (str, list)) else None
    if not pp:
        return _no("parent is a path")
    DM._gate([pp], "rbx_rig_from_user")
    if not T._rbx("resolve", target=pp).get("ok"):
        if list(pp) != SCRATCH:
            return _no("parent %s is not in the place" % V.join_path(pp), refusedRule="not-found")
        _made, err = DU._ensure_scratch()
        if err:
            return err
    method = "GetHumanoidDescriptionFromUserIdAsync" if user_id is not None else "GetHumanoidDescriptionFromOutfitIdAsync"
    f = T.rbx_call("Players", method, [src_id], timeout=90)
    dh = _handle_of(f)
    if not dh:
        return dict(_no("Players:%s(%s) gave no description: %s" % (method, src_id, f.get("error") or f.get("value")),
                        step="fetch"), ran=True)
    fetched = _desc_read(dh)
    base = name or ("%s%d" % ("User" if user_id is not None else "Outfit", src_id))
    out = {"source": {"userId": user_id} if user_id is not None else {"outfitId": outfit_id}, "fetch": method,
           "description": {k: fetched.get(k) for k in DESC_FIELDS}}
    with DU._Group("MifBridge rig from user") as grp:
        if not grp.open:
            return dict(grp.refused(), **out)
        dpath, err = T._place_handle(dh, pp, base + "Description")
        if err:
            return dict(_no("placing the description: %s" % err, step="place"), cancelled=grp.cancel(), **out)
        m = T.rbx_call("Players", "CreateHumanoidModelFromDescriptionAsync", [dpath, rig_type], timeout=180)
        mh = _handle_of(m)
        if not mh:
            return dict(_no("CreateHumanoidModelFromDescriptionAsync: %s" % (m.get("error") or m.get("value")),
                            step="create"), cancelled=grp.cancel(), **out)
        rig, err = T._place_handle(mh, pp, base)
        if err:
            return dict(_no("placing the rig: %s" % err, step="place"), cancelled=grp.cancel(), **out)
        d = T.rbx_destroy(dpath)
        if not d.get("ok"):
            return dict(_no("removing the description: %s" % d.get("error")), cancelled=grp.cancel(), **out)
        if position is not None:
            pv = T.rbx_call(rig, "PivotTo", [{"position": list(position)}])
            if not pv.get("ok"):
                return dict(_no("PivotTo: %s" % pv.get("error")), cancelled=grp.cancel(), **out)
        committed = grp.end(True)
    out.update(path=rig, undoSteps=1 if (committed or {}).get("ok") else None)
    hum = (T.rbx_find(class_name="Humanoid", root=rig, limit=1).get("matches") or [{}])[0].get("path")
    if not hum:
        return dict(out, ok=False, ran=True, error="the rig has no Humanoid")
    hv = T.rbx_get_props(hum, ["RigType"])
    joints, _root, err = AD.rig_joints(rig)
    if err:
        return dict(err, ok=False, **out)
    names = sorted(j["joint"] for j in joints.values())
    missing = sorted(set(AD.RIG_JOINTS[rig_type]) - set(names))
    acc = T.rbx_find(class_name="Accessory", root=rig, limit=200).get("matches") or []
    ap = T.rbx_call(hum, "GetAppliedDescription", [])
    ah = _handle_of(ap)
    applied = _desc_read(ah) if ah else {}
    diff = desc_diff(fetched, applied) if ah else {"GetAppliedDescription": {"error": ap.get("error")}}
    problems = []
    if (hv.get("values") or {}).get("RigType") != rig_type:
        problems.append("Humanoid.RigType reads %s" % (hv.get("values") or {}).get("RigType"))
    if missing:
        problems.append("joints missing: %s" % ", ".join(missing))
    if diff:
        problems.append("the applied description differs in %s" % ", ".join(sorted(diff)))
    if out.get("undoSteps") != 1:
        problems.append("the undo group did not commit: %s" % (committed or {}).get("error"))
    out.update(ok=not problems, verified=not problems, ran=True, rigType=(hv.get("values") or {}).get("RigType"),
               jointCount=len(names), joints=names, accessories=sorted(a["path"].rsplit(".", 1)[-1] for a in acc),
               appliedMatches=not diff, differs=diff)
    if problems:
        out["error"] = "; ".join(problems)
    return out


# ================================================================ rbx_terrain_erode
def thermal_pass(hs, talus_deg, rate, fixed, diagonal=True):
    """One thermal erosion pass over [x][z] drawn heights (None: no ground, never touched): where a column stands
    above a neighbour by more than tan(talus) x their distance, rate of half the largest excess moves downhill,
    shared among the neighbours by their excess. fixed(i, k) columns neither give nor take. Volume is kept exactly.
    Returns (new heights, the height moved)."""
    nx, nz = len(hs), len(hs[0])
    tan = math.tan(math.radians(talus_deg))
    nb = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
    if diagonal:
        nb += [(-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
    delta = [[0.0] * nz for _ in range(nx)]
    moved = 0.0
    for i in range(nx):
        for k in range(nz):
            h = hs[i][k]
            if h is None or fixed(i, k):
                continue
            over, total, worst = [], 0.0, 0.0
            for di, dk, d in nb:
                a, b = i + di, k + dk
                if not (0 <= a < nx and 0 <= b < nz) or hs[a][b] is None or fixed(a, b):
                    continue
                ex = (h - hs[a][b]) - tan * d * TR.VOXEL
                if ex > 0:
                    over.append((a, b, ex))
                    total += ex
                    worst = max(worst, ex)
            if not over:
                continue
            amount = rate * worst / 2.0
            delta[i][k] -= amount
            moved += amount
            for a, b, ex in over:
                delta[a][b] += amount * ex / total
    out = [[None if hs[i][k] is None else hs[i][k] + delta[i][k] for k in range(nz)] for i in range(nx)]
    return out, moved


HYDRAULIC_EVAPORATION = 0.5      # of the standing water lost after each pass, so rain does not pile up for ever


def hydraulic_pass(hs, water, sed, rain, capacity, rate, fixed, diagonal=True):
    """One hydraulic erosion pass over [x][z] drawn heights in studs, with water and suspended sediment per column
    (same shape; 0 where there is no ground). Rain falls on every column that may change; water flows to lower
    neighbours by the drop of their water surfaces, at most half the largest drop and never more than the column holds,
    carrying its share of the sediment; a column whose outflow can carry more than it holds (capacity x outflow x the
    tangent of its steepest ground drop) cuts rate of the shortfall from its ground, no deeper than half that drop, and
    one that holds more drops rate of the excess; then HYDRAULIC_EVAPORATION of the water dries. fixed(i, k) columns and
    columns with no ground neither give nor take water or ground. Ground plus sediment is kept exactly.
    Returns (heights, water, sediment, ground cut this pass)."""
    nx, nz = len(hs), len(hs[0])
    nb = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
    if diagonal:
        nb += [(-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
    live = [[hs[i][k] is not None and not fixed(i, k) for k in range(nz)] for i in range(nx)]
    w = [[water[i][k] + rain if live[i][k] else 0.0 for k in range(nz)] for i in range(nx)]
    dw = [[0.0] * nz for _ in range(nx)]
    ds = [[0.0] * nz for _ in range(nx)]
    flow = [[0.0] * nz for _ in range(nx)]
    inflow = [[0.0] * nz for _ in range(nx)]
    tan_drop = [[0.0] * nz for _ in range(nx)]
    for i in range(nx):
        for k in range(nz):
            if not live[i][k]:
                continue
            h, ww = hs[i][k], w[i][k]
            lower, total, worst, steep = [], 0.0, 0.0, 0.0
            for di, dk, d in nb:
                a, b = i + di, k + dk
                if not (0 <= a < nx and 0 <= b < nz) or not live[a][b]:
                    continue
                drop = (h + ww) - (hs[a][b] + w[a][b])
                if drop > 0:
                    lower.append((a, b, drop))
                    total += drop
                    worst = max(worst, drop)
                steep = max(steep, (h - hs[a][b]) / (d * TR.VOXEL))
            tan_drop[i][k] = max(0.0, steep)
            if not lower or ww <= 0:
                continue
            moved = min(ww, worst / 2.0)
            share = sed[i][k] * moved / ww
            flow[i][k] = moved
            dw[i][k] -= moved
            ds[i][k] -= share
            for a, b, drop in lower:
                dw[a][b] += moved * drop / total
                ds[a][b] += share * drop / total
                inflow[a][b] += moved * drop / total
    out_h = [row[:] for row in hs]
    out_w = [[w[i][k] + dw[i][k] for k in range(nz)] for i in range(nx)]
    out_s = [[sed[i][k] + ds[i][k] for k in range(nz)] for i in range(nx)]
    cut = 0.0
    for i in range(nx):
        for k in range(nz):
            if not live[i][k]:
                continue
            cap = capacity * (flow[i][k] + inflow[i][k]) * tan_drop[i][k]
            held = out_s[i][k]
            if held < cap:
                lows = [hs[i + di][k + dk] for di, dk, _d in nb if 0 <= i + di < nx and 0 <= k + dk < nz
                        and live[i + di][k + dk]]
                room = max(0.0, (hs[i][k] - min(lows)) / 2.0) if lows else 0.0
                e = min(rate * (cap - held), room)
                out_h[i][k] -= e
                out_s[i][k] += e
                cut += e
            else:
                dpos = rate * (held - cap)
                out_h[i][k] += dpos
                out_s[i][k] -= dpos
            out_w[i][k] *= 1.0 - HYDRAULIC_EVAPORATION
    return out_h, out_w, out_s, cut


def _slopes(hs):
    n0, n2 = len(hs), len(hs[0])
    hm = [[hs[i][k] for i in range(n0)] for k in range(n2)]
    return [W._slope_deg(hm, i, k) for i in range(n0) for k in range(n2) if hs[i][k] is not None]


@_tool
def rbx_terrain_erode(region: dict, passes: int = 20, talus: float = 33.0, rate: float = 0.5, diagonal: bool = True,
                      material: str = None, keep_edges: bool = True, top: int = 40, dry_run: bool = True,
                      mode: str = "thermal", rain: float = 0.5, capacity: float = 1.0) -> dict:
    "Roblox Studio terrain: thermal erosion (or, with mode, hydraulic) on a region's ground - slopes steeper than the talus angle slump, material moving from each column to its lower neighbours until the slope settles - with a before/after height diff. region {min, max} in studs (aligned outward to the 4-stud grid) is read whole; each 4-stud column's ground is where Studio draws it. passes (1-500, default 20) of thermal erosion run on those heights: where a column stands above a neighbour (the 4 beside it, and with diagonal true, the default, the 4 corners at 1.41 x the distance) by more than tan(talus) x their distance (talus 5-80 degrees, default 33, about loose earth's angle of repose), rate (0.01-1, default 0.5) of half its largest excess moves downhill, shared by excess; the total height is kept exactly (a column moves only within the region). keep_edges true (the default) holds the region's outer ring of columns where they are, so the result meets the ground around it; columns with no ground are never touched. Raised columns take material (a terrain material; default each column's own top material). The diff answers columns changed (by more than 0.05 studs), the most cut and filled, the mean change, the height moved, the volume cut and filled in cubic studs (equal, as the volume is kept), the steepest slope and the columns steeper than talus before and after, and the top (0-500, default 40) columns by change as {x, z, before, after, change}. dry_run true (the default: run it first) writes nothing and also answers the cells and the box a write would take. Otherwise it is written through the terrain shaping writer: the smallest box holding every changed cell in one undo step, read back cell by cell, and terrain-only rays at up to 64 changed interior columns read the surface against the new heights. mode 'thermal' (the default) is the slumping above; 'hydraulic' rains instead: each pass rain (0.01-10 studs, default 0.5) of water falls on every column that may change, flows to lower neighbours by the drop of their water surfaces carrying its share of the sediment, a column whose outflow can carry more than it holds (capacity 0.01-10, default 1, x the outflow x the tangent of its steepest drop) cuts rate of the shortfall from its ground (never deeper than half that drop) and one holding more drops rate of the excess - so channels deepen where water runs fast and fans form where it slows - then half the water dries; the sediment still carried after the last pass settles where it is, so the volume is kept exactly. 'both' runs a hydraulic and then a thermal pass each time. hydraulic answers sedimentSettled (the height still in suspension at the end) and groundCut beside the diff. A column whose ground reaches the region's top refuses (read taller), and so does a new height under the region's bottom (read lower); a region with no ground, or erosion that changes nothing, fails."
    c0, c1, why = W._region_cells(region)
    if why:
        return _no(why)
    if not _int(passes, 1, 500):
        return _no("passes is 1-500")
    if not (_num(talus) and 5 <= talus <= 80) or not (_num(rate) and 0.01 <= rate <= 1):
        return _no("talus is 5-80 degrees and rate 0.01-1")
    for k, v in (("diagonal", diagonal), ("keep_edges", keep_edges), ("dry_run", dry_run)):
        if not isinstance(v, bool):
            return _no("%s is true or false" % k)
    if not _int(top, 0, 500):
        return _no("top is 0-500")
    if mode not in ("thermal", "hydraulic", "both"):
        return _no("mode is thermal, hydraulic or both")
    if not (_num(rain) and 0.01 <= rain <= 10) or not (_num(capacity) and 0.01 <= capacity <= 10):
        return _no("rain is 0.01-10 studs and capacity 0.01-10")
    if material is not None:
        bad = TR._material(material)
        if bad:
            return bad
    before, err = TR._read(c0, c1)
    if err:
        return err
    n = W._dims(before["mat"])
    hs, edges = TR.heights(before, c0)
    if edges:
        return _no("rbx_terrain_erode: %d column(s) have ground up to the region's top: raise region max y"
                   % len(edges), topEdge=edges[:20])
    if all(h is None for row in hs for h in row):
        return _no("no terrain in the region: nothing to erode")
    fixed = (lambda i, k: i in (0, n[0] - 1) or k in (0, n[2] - 1)) if keep_edges else (lambda i, k: False)
    cur, moved = hs, 0.0
    water = [[0.0] * n[2] for _ in range(n[0])]
    sed = [[0.0] * n[2] for _ in range(n[0])]
    ground_cut = 0.0
    for _p in range(passes):
        if mode in ("hydraulic", "both"):
            cur, water, sed, c = hydraulic_pass(cur, water, sed, rain, capacity, rate, fixed, diagonal)
            ground_cut += c
        if mode in ("thermal", "both"):
            cur, m = thermal_pass(cur, talus, rate, fixed, diagonal)
            moved += m
    settled = 0.0
    if mode != "thermal":
        for i in range(n[0]):
            for k in range(n[2]):
                if cur[i][k] is not None and sed[i][k]:
                    settled += sed[i][k]
                    cur[i][k] += sed[i][k]      # what is still carried after the last pass settles where it is
        moved += ground_cut
    diffs = []
    for i in range(n[0]):
        for k in range(n[2]):
            if hs[i][k] is not None:
                diffs.append((cur[i][k] - hs[i][k], i, k))
    changed = [d for d in diffs if abs(d[0]) > 0.05]
    sb, sa = _slopes(hs), _slopes(cur)
    area = TR.VOXEL * TR.VOXEL
    rows = sorted(diffs, key=lambda d: -abs(d[0]))[:top]
    out = {"region": W._studs(c0, c1), "columns": n[0] * n[2], "withGround": len(diffs), "passes": passes,
           "talus": talus, "rate": rate, "diagonal": diagonal, "keepEdges": keep_edges, "mode": mode,
           "diff": {"columnsChanged": len(changed), "maxCut": _r(-min(d[0] for d in diffs), 3),
                    "maxFill": _r(max(d[0] for d in diffs), 3),
                    "meanChange": _r(sum(abs(d[0]) for d in diffs) / len(diffs), 4), "heightMoved": _r(moved, 3),
                    "volumeCut": _r(-sum(d[0] for d in diffs if d[0] < 0) * area, 2),
                    "volumeFilled": _r(sum(d[0] for d in diffs if d[0] > 0) * area, 2),
                    "steepestBefore": _r(max(sb), 2), "steepestAfter": _r(max(sa), 2),
                    "overTalusBefore": sum(1 for s in sb if s > talus + 0.5),
                    "overTalusAfter": sum(1 for s in sa if s > talus + 0.5),
                    "top": [{"x": (c0[0] + i + 0.5) * TR.VOXEL, "z": (c0[2] + k + 0.5) * TR.VOXEL,
                             "before": _r(hs[i][k], 3), "after": _r(cur[i][k], 3), "change": _r(d, 3)}
                            for d, i, k in rows]}}
    if mode != "thermal":
        out.update(rain=rain, capacity=capacity, groundCut=_r(ground_cut, 3), sedimentSettled=_r(settled, 3))
    after = TR._copy(before)
    low = []
    for d, i, k in diffs:
        if abs(d) > 1e-3 and not TR.set_height(after, c0, i, k, cur[i][k], fill=material):
            low.append([(c0[0] + i + 0.5) * TR.VOXEL, (c0[2] + k + 0.5) * TR.VOXEL])
    if low:
        return dict(out, **_no("rbx_terrain_erode: %d column(s) would go under the region's bottom: lower region min y"
                               % len(low), bottomEdge=low[:20]))
    if dry_run:
        return dict(out, **TR.plan_reply(c0, before, after), ok=True, dryRun=True, written=False)
    if not changed:
        return dict(out, **_no("no column changes by more than 0.05 studs: nothing was written", ran=True))
    wrote, err = TR.commit(c0, before, after, "terrain erode", "rbx_terrain_erode")
    if err:
        return dict(err, **out)
    sure = [(i, k) for _d, i, k in changed if not fixed(i, k) and 0 < i < n[0] - 1 and 0 < k < n[2] - 1]
    peak = max(h for row in hs for h in row if h is not None) + 64
    rays, err = TR.surface_check(c0, cur, TR._spread(sure, TR.RAY_SAMPLES), peak)
    if err:
        return dict(err, **out, **wrote)
    return TR._finish(out, wrote, rays)


# ================================================================ rbx_script_rename_symbol
IDENT_RX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
STMT_KW = {"local", "if", "for", "while", "return", "function", "do", "repeat", "break", "continue", "end", "else",
           "elseif", "until"}
ATTR_METHODS = ("GetAttribute", "SetAttribute", "GetAttributeChangedSignal")
MAX_WRITES = 500


class Luau:
    """One script's tokens (save_audit's tokenizer, with spans), blocks, brackets and every local declaration's scope.
    A declaration is {tok, name, s0, s1, kind}: the name's token and the half-open token range it is visible in."""

    def __init__(self, path, source, class_name=None):
        self.sc = SA.Script(path, source, class_name)
        self.src, self.toks = self.sc.source, self.sc.toks
        self.node_at = {nd.start: nd for nd in self.sc.nodes}
        self.brk = self._brackets()
        self.decls = self._decls()

    def t(self, i):
        return self.toks[i] if 0 <= i < len(self.toks) else None

    def is_op(self, i, text):
        t = self.t(i)
        return t is not None and t.kind == "op" and t.text == text

    def _brackets(self):
        out, stack = [], []
        for t in self.toks:
            if t.kind == "op" and t.text in ")]}" and stack:
                stack.pop()
            out.append(stack[-1] if stack else None)
            if t.kind == "op" and t.text in "([{":
                stack.append(len(out) - 1)
        return out

    def terminal(self, i):
        t = self.t(i)
        if t is None:
            return False
        if t.kind in ("name", "num", "str"):
            return True
        if t.kind == "op":
            return t.text in (")", "]", "}", "...")
        return t.text in ("end", "true", "false", "nil")

    def expr_end(self, j):
        """The token index where an expression list starting at j ends: the next statement, a ; or a closing bracket."""
        depth, ifx, n = 0, 0, len(self.toks)
        while j < n:
            t = self.toks[j]
            if t.kind == "op" and t.text in "([{":
                depth += 1
            elif t.kind == "op" and t.text in ")]}":
                if depth == 0:
                    return j
                depth -= 1
            elif t.kind == "kw" and t.text == "function" and j in self.node_at and not (
                    depth == 0 and self.terminal(j - 1)):    # an anonymous function inside the expression: skip it
                j = (self.node_at[j].end or n) + 1
                continue
            elif depth == 0:
                if t.kind == "kw" and t.text == "if":
                    ifx += 1
                elif t.kind == "kw" and t.text in ("then", "elseif") and ifx:
                    pass
                elif t.kind == "kw" and t.text == "else" and ifx:
                    ifx -= 1
                elif t.kind == "op" and t.text == ";":
                    return j
                elif self.terminal(j - 1) and (t.kind == "name" or (t.kind == "kw" and t.text in STMT_KW)):
                    return j
            j += 1
        return n

    def _skip_annotation(self, j, line):
        """From a ':' after a declared name: the index of the ',' or '=' (or the statement's end) that follows its type."""
        depth = 0
        while j < len(self.toks):
            t = self.toks[j]
            if t.kind == "op" and t.text in "([{<":
                depth += 1
            elif t.kind == "op" and t.text in ")]}>":
                if depth == 0:
                    return j
                depth -= 1
            elif depth == 0 and t.kind == "op" and t.text in (",", "=", ";"):
                return j
            elif depth == 0 and t.kind == "kw" and t.text in ("in", "do"):
                return j
            elif depth == 0 and t.line != line and self.terminal(j - 1):
                return j
            j += 1
        return j

    def _names_list(self, j):
        """Declared names from j (a, b: T, c <const>): ([token indices], index after the list)."""
        names = []
        while self.t(j) is not None and self.t(j).kind == "name":
            names.append(j)
            j += 1
            if self.is_op(j, ":"):
                j = self._skip_annotation(j + 1, self.toks[j].line)
            if self.is_op(j, "<") and self.t(j + 1) is not None and self.t(j + 1).text in ("const", "close"):
                j += 3
            if self.is_op(j, ","):
                j += 1
                continue
            break
        return names, j

    def _decls(self):
        out, toks = [], self.toks
        for k, t in enumerate(toks):
            if t.kind != "kw":
                continue
            if t.text == "local":
                if self.t(k + 1) is not None and self.t(k + 1).text == "function" and self.t(k + 2) is not None \
                        and self.t(k + 2).kind == "name":
                    out.append({"tok": k + 2, "s0": k + 2, "s1": self.sc.container_end(k), "kind": "local function"})
                    continue
                names, j = self._names_list(k + 1)
                s0 = self.expr_end(j + 1) if self.is_op(j, "=") else j
                for nm in names:
                    out.append({"tok": nm, "s0": s0, "s1": self.sc.container_end(k), "kind": "local"})
            elif t.text == "function" and k in self.node_at:
                nd = self.node_at[k]
                j = k + 1
                if self.t(j) is not None and self.t(j).kind == "name":
                    j, _chain = self.sc.chain_fwd(j)
                    if self.is_op(j, ":"):
                        j += 2
                if self.is_op(j, "<"):
                    while self.t(j) is not None and not self.is_op(j, ">"):
                        j += 1
                    j += 1
                if not self.is_op(j, "("):
                    continue
                for p in range(j + 1, self.sc.match_paren(j)):
                    if self.brk[p] == j and toks[p].kind == "name" and (self.is_op(p - 1, "(") or self.is_op(p - 1, ",")):
                        out.append({"tok": p, "s0": p, "s1": (nd.end or len(toks)) + 1, "kind": "parameter"})
            elif t.text == "for" and k in self.node_at:
                nd = self.node_at[k]
                names, _j = self._names_list(k + 1)
                for nm in names:
                    out.append({"tok": nm, "s0": nd.body_start, "s1": (nd.end or len(toks)) + 1, "kind": "loop"})
        for d in out:
            d["name"] = toks[d["tok"]].text
            d["line"] = toks[d["tok"]].line
        return out

    def is_ref(self, k):
        """Token k is a name used as a variable: not a member (after . : ::), not a table key ({ k = ...})."""
        t = self.t(k)
        if t is None or t.kind != "name":
            return False
        p = self.t(k - 1)
        if p is not None and p.kind == "op" and p.text in (".", ":", "::"):
            return False
        if self.is_op(k + 1, "=") and p is not None and p.kind == "op" and p.text in ("{", ",", ";"):
            b = self.brk[k]
            if b is not None and self.toks[b].text == "{":
                return False
        return True

    def binding(self, k, name=None):
        """The declaration a variable token (or a position, with name) is bound to, or None (a global)."""
        name = name or self.toks[k].text
        best = None
        for d in self.decls:
            if d["name"] == name and (d["s0"] <= k < d["s1"] or d["tok"] == k):
                if best is None or d["s0"] > best["s0"] or d["tok"] == k:
                    best = d
                if d["tok"] == k:
                    return d
        return best

    def interpolations(self, name):
        """Variable uses of name inside backtick strings' {...}: [(string token index, absolute pos)]."""
        out = []
        rx = re.compile(r"(?<![\w.:])%s(?![\w])" % re.escape(name))
        for k, t in enumerate(self.toks):
            if t.kind != "str" or t.q != "`" or t.pos is None:
                continue
            raw = self.src[t.pos:t.end]
            for m in re.finditer(r"\{([^{}]*)\}", raw):
                for u in rx.finditer(m.group(1)):
                    out.append((k, t.pos + m.start(1) + u.start()))
        return out

    def member_after(self, k, name):
        """The token index of name when tokens k+1, k+2 are '.' or ':' and name, else None."""
        if (self.is_op(k + 1, ".") or self.is_op(k + 1, ":")) and self.t(k + 2) is not None \
                and self.t(k + 2).kind == "name" and self.t(k + 2).text == name:
            return k + 2
        return None

    def returned_table(self):
        """(name token index, None) when the chunk ends `return X`, (None, '{' index) for `return { ... }`."""
        for k in range(len(self.toks) - 1, -1, -1):
            t = self.toks[k]
            if t.kind == "kw" and t.text == "return" and not any(nd.kind == "function" for nd, _b in self.sc.containers(k)):
                nx = self.t(k + 1)
                if nx is not None and nx.kind == "name" and self.expr_end(k + 1) == k + 2:
                    return k + 1, None
                if self.is_op(k + 1, "{"):
                    return None, k + 1
                return None, None
        return None, None

    def keys_of(self, brace, name):
        """Keys equal to name directly in the table constructor at token brace: [(index, kind)] (a name key, or a
        ["name"] string key)."""
        out, close = [], self.sc.match_paren(brace)
        for k in range(brace + 1, close):
            if self.brk[k] != brace:
                continue
            t = self.toks[k]
            if t.kind == "name" and t.text == name and self.is_op(k + 1, "=") and not self.is_op(k + 1, "==") \
                    and (self.is_op(k - 1, "{") or self.is_op(k - 1, ",") or self.is_op(k - 1, ";")):
                out.append((k, "key"))
        for k in range(brace + 1, close):
            t = self.toks[k]
            if t.kind == "str" and t.text == name and self.is_op(k - 1, "[") and self.brk[k - 1] == brace \
                    and self.is_op(k + 1, "]") and self.is_op(k + 2, "="):
                out.append((k, "string key"))
        return out


def _site(lu, k, kind, pos=None):
    t = lu.toks[k]
    return {"line": t.line, "kind": kind, "text": lu.sc.line_text(t.line), "_k": k, "_pos": pos}


def _local_sites(lu, d):
    """Every token bound to declaration d, and its uses inside interpolated strings."""
    out = [_site(lu, d["tok"], "declaration")]
    for k in range(d["s0"], min(d["s1"], len(lu.toks))):
        t = lu.toks[k]
        if k != d["tok"] and t.kind == "name" and t.text == d["name"] and lu.is_ref(k) and lu.binding(k) is d:
            out.append(_site(lu, k, "reference"))
    for k, pos in lu.interpolations(d["name"]):
        if lu.binding(k, d["name"]) is d:
            out.append(_site(lu, k, "interpolation", pos))
    return out


def _global_sites(lu, name):
    out = []
    for k, t in enumerate(lu.toks):
        if t.kind == "name" and t.text == name and lu.is_ref(k) and lu.binding(k) is None:
            out.append(_site(lu, k, "definition" if k > 0 and lu.toks[k - 1].text == "function" else "reference"))
    for k, pos in lu.interpolations(name):
        if lu.binding(k, name) is None:
            out.append(_site(lu, k, "interpolation", pos))
    return out


def _uses_in(lu, name, a, b):
    """Lines where name is a variable (used or declared) in token range [a, b): a rename to name would collide there."""
    lines = sorted({lu.toks[k].line for k in range(a, min(b, len(lu.toks)))
                    if lu.toks[k].kind == "name" and lu.toks[k].text == name and lu.is_ref(k)}
                   | {lu.toks[k].line for k, _p in lu.interpolations(name) if a <= k < b})
    return lines


def _members(lu, holder_binding, holder_name, name):
    """Member uses holder.name / holder:name where holder is bound as holder_binding (a declaration, or None for a
    global): [site]. self:name( inside functions defined holder:... are included; self.name is answered apart."""
    out, unsure = [], []
    for k, t in enumerate(lu.toks):
        if t.kind != "name" or not lu.is_ref(k):
            continue
        if t.text == holder_name and lu.binding(k) is holder_binding:
            m = lu.member_after(k, name)
            if m is not None:
                out.append(_site(lu, m, "member"))
        elif t.text == "self":
            m = lu.member_after(k, name)
            if m is None:
                continue
            fn = lu.sc.enclosing_function(k)
            owner = fn.name if fn is not None else None
            if owner and owner.startswith(holder_name + ":"):
                if lu.is_op(k + 1, ":"):
                    out.append(_site(lu, m, "self method call"))
                else:
                    unsure.append(_site(lu, m, "self field"))
    return out, unsure


def _require_bindings(lu, script_path, module_path):
    """Where this script requires module_path: [(kind, token)] - ('bound', token of the variable assigned it) or
    ('direct', index of the closing paren of a require(...) used at once); and the unresolved requires' lines."""
    src = RQ.COMMENT.sub("", lu.src)
    counts = {}
    for m in RQ.LOCAL.finditer(src):
        counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    locals_ = {m.group(1): (m.group(2) if counts[m.group(1)] == 1 else None) for m in RQ.LOCAL.finditer(src)}
    hits, unresolved = [], []
    for k, t in enumerate(lu.toks):
        if not (t.kind == "name" and t.text == "require" and lu.is_ref(k) and lu.is_op(k + 1, "(")):
            continue
        close = lu.sc.match_paren(k + 1)
        if close >= len(lu.toks):
            continue
        arg = lu.src[lu.toks[k + 1].end:lu.toks[close].pos]
        target = RQ.resolve_expr(arg, list(script_path), locals_)
        if target is None:
            unresolved.append(t.line)
            continue
        if list(target) != list(module_path):
            continue
        if lu.is_op(close + 1, ".") or lu.is_op(close + 1, ":"):
            hits.append(("direct", close))
        elif lu.is_op(k - 1, "=") and lu.t(k - 2) is not None and lu.t(k - 2).kind == "name" \
                and lu.expr_end(k) == close + 1:
            hits.append(("bound", k - 2))
    return hits, unresolved


def _attr_sites(lu, name):
    out = []
    for k, t in enumerate(lu.toks):
        if t.kind == "name" and t.text in ATTR_METHODS and lu.is_op(k - 1, ":") and lu.is_op(k + 1, "("):
            s = lu.t(k + 2)
            if s is not None and s.kind == "str" and s.text == name and (lu.is_op(k + 3, ",") or lu.is_op(k + 3, ")")):
                out.append(_site(lu, k + 2, "attribute " + t.text))
    return out


def _apply(lu, sites, new):
    """The source with each site renamed: a name token, a use inside an interpolated string, or a string's text."""
    edits = []
    for s in sites:
        t = lu.toks[s["_k"]]
        if s["_pos"] is not None:
            edits.append((s["_pos"], None, None, s))
        elif t.kind == "str":
            raw = lu.src[t.pos:t.end]
            if len(raw) < 2 or raw[0] not in "\"'" or raw[1:-1] != t.text:
                return None, "line %d: the string %s has escapes or long brackets; rename it by hand" % (t.line, raw[:40])
            edits.append((t.pos + 1, t.end - 1, new, s))
        else:
            edits.append((t.pos, t.end, new, s))
    out = lu.src
    for a, b, rep, s in sorted(edits, key=lambda e: -e[0]):
        if rep is None:          # an interpolated use: the old name's length at its absolute position
            old = s["_old"]
            if out[a:a + len(old)] != old:
                return None, "line %d: the interpolated use did not read back" % lu.toks[s["_k"]].line
            out = out[:a] + new + out[a + len(old):]
        else:
            out = out[:a] + rep + out[b:]
    return out, None


def _valid_attr(name):
    return isinstance(name, str) and 0 < len(name) <= 100 and re.fullmatch(r"[A-Za-z0-9_]+", name) \
        and not name.startswith("RBX")


@_tool
def rbx_script_rename_symbol(kind: str, old: str, new: str, script: Any = None, line: int = None,
                             root: Any = "game", dry_run: bool = True, max_scripts: int = 5000) -> dict:
    "Roblox Studio: rename a local, function, module export or attribute name across every script that uses it, Luau-aware (MifBridge's Luau tokenizer: scopes, shadowing, members and table keys), not a text replace, and revert it. kind local: the local variable, local function, parameter or loop variable named old declared on line line of script, and every use it binds (a later local of the same name, an inner one that shadows it, a member a.old and a table key {old = ...} are other names and are left alone); uses inside backtick strings' {...} are renamed too. kind function: a function named old defined in script (on line line when given) - a local function as kind local, a global function (function old()) with every use of the global in that script, or a module's exported function (function M.old) as kind export. kind export: script is a ModuleScript ending return M (or return {...}): renamed are M.old and M:old in the module, the key old in M's table constructor or the returned one ([\"old\"] too), self:old() inside functions defined M:..., and in every script under root (default the whole game) that requires the module by a static path (as rbx_require_graph resolves them) V.old and V:old on the variable assigned require(...), and require(...).old; self.old inside M's methods is listed under notRenamed (a field, maybe not the method), and requires that do not resolve are counted in unresolvedRequires. kind attribute: every GetAttribute, SetAttribute and GetAttributeChangedSignal call whose first argument is the string old, in every script under root; the instances that hold the attribute keep its old name (rename it there with rbx_attributes). old and new are Luau names (attribute names: letters, digits and _, at most 100, not starting RBX); a new name already used where the rename reaches - the same scope, the module's members, the attribute calls - refuses the rename as a collision, naming the lines. dry_run true (the default) writes nothing and answers each script's sites (line, kind, the line's text) and its sha256. dry_run false: every new source is compile-checked (luau_syntax, as rbx_script_write) and its tokens counted again (the old name down and the new up by the sites renamed) before the first write; then, as rbx_script_replace, a record of every script before and after is written to the bridge's replace_log folder and read back, each script is written through rbx_script_write with expect_sha256 the sha256 this call read (a script edited in between is refused, never overwritten) and read back, and a failed write puts back the scripts written before it. STUDIO'S UNDO DOES NOT REACH SCRIPT EDITOR WRITES (RB3089), so the undo is rbx_script_replace(revert=revertId). max_scripts (1-20000, default 5000) caps the scripts read; a cut-short read refuses an apply. A rename that finds no site fails. Writes need the panel's write mode (scratch mode allows Workspace.MifScratch only, as rbx_script_write)."
    if kind not in ("local", "function", "export", "attribute"):
        return _no("kind is local, function, export or attribute")
    if kind == "attribute":
        if not _valid_attr(old) or not _valid_attr(new):
            return _no("an attribute name is letters, digits and _, at most 100, not starting RBX")
    else:
        for nm in (old, new):
            if not isinstance(nm, str) or not IDENT_RX.match(nm) or nm in SA.KEYWORDS:
                return _no("old and new are Luau names (a letter or _, then letters, digits or _; not a keyword): %r" % (nm,))
    if old == new:
        return _no("old and new are the same name")
    if not isinstance(dry_run, bool):
        return _no("dry_run is true or false")
    if not _int(max_scripts, 1, 20000):
        return _no("max_scripts is 1-20000")
    if line is not None and not _int(line, 1, 10 ** 7):
        return _no("line is a line number")
    sp = None
    if kind != "attribute":
        sp = V.split_path(script) if isinstance(script, (str, list)) else None
        if not sp:
            return _no("script is the path of the script that declares %s" % old)
        if kind == "local" and line is None:
            return _no("kind local needs line, the line old is declared on")
    rp = [] if root in ("game", None, "") else V.split_path(root)
    if rp is None:
        return _no("root is a path")
    sources, truncated = [], False
    if kind in ("export", "attribute", "function"):
        scan = T._rbx("script_scan", root=rp)
        if not scan.get("ok"):
            return scan
        sources = [s for s in scan.get("sources") or [] if isinstance(s, dict) and isinstance(s.get("source"), str)]
        truncated = bool(scan.get("truncated")) or len(sources) > max_scripts
        sources = sources[:max_scripts]
    if sp is not None and not any(list(s["path"]) == list(sp) for s in sources):
        rd = T._rbx("script_read", target=sp)
        if not rd.get("ok"):
            return dict(rd, ok=False, error="reading %s: %s" % (V.join_path(sp), rd.get("error")))
        sources.append({"path": list(sp), "className": rd.get("className"), "source": rd.get("source") or ""})
    if not sources:
        return _no("no scripts were read under %s: nothing was searched" % (V.join_path(rp) or "game"), ran=True)
    by = {tuple(s["path"]): s for s in sources}
    plan, why = _rename_plan(kind, old, new, sp, line, by)
    if plan is None:
        return dict(why, ran=True, ok=False, scanned=len(sources))
    out = {"ran": True, "dryRun": dry_run, "kind": plan["kind"], "old": old, "new": new, "scanned": len(sources),
           "truncated": truncated, "sites": sum(len(x["sites"]) for x in plan["scripts"]),
           "scripts": [{"path": V.join_path(x["path"]), "sha256": x["sha256"], "count": len(x["sites"]),
                        "sites": [{k: v for k, v in s.items() if not k.startswith("_")} for s in x["sites"]][:200]}
                       for x in plan["scripts"]],
           "notRenamed": plan.get("notRenamed") or [], "unresolvedRequires": plan.get("unresolved", 0)}
    if plan.get("note"):
        out["note"] = plan["note"]
    if not out["sites"]:
        return dict(out, ok=False, error="no site of %s was found: nothing to rename" % old)
    # build every new source and check it before anything is written
    changed = []
    for x in plan["scripts"]:
        lu = x["lu"]
        for s in x["sites"]:
            s["_old"] = old
        new_src, err = _apply(lu, x["sites"], new)
        if err:
            return dict(out, ok=False, refusedRule="unsupported", error=err)
        from mif_roblox import luau_syntax
        bad = luau_syntax.refusal(V.join_path(x["path"]), new_src)
        if bad:
            return dict(out, ok=False, refusedRule="syntax", script=V.join_path(x["path"]), line=bad.get("line"),
                        error="the rename would leave %s not compiling (line %s: %s); nothing was written"
                              % (V.join_path(x["path"]), bad.get("line"), bad.get("message")))
        if kind != "attribute":
            names = [s for s in x["sites"] if s["_pos"] is None]
            b0, b1 = _count_names(lu.src, old), _count_names(lu.src, new)
            a0, a1 = _count_names(new_src, old), _count_names(new_src, new)
            if a0 != b0 - len(names) or a1 != b1 + len(names):
                return dict(out, ok=False, refusedRule="recount", script=V.join_path(x["path"]),
                            error="after the rename %s holds %d %s and %d %s, expected %d and %d; nothing was written"
                                  % (V.join_path(x["path"]), a0, old, a1, new, b0 - len(names), b1 + len(names)))
        changed.append({"path": x["path"], "sha256": x["sha256"], "source": lu.src, "newSource": new_src})
    out["compiled"] = True
    if dry_run:
        return dict(out, ok=True)
    if truncated:
        return dict(out, ok=False, refusedRule="truncated",
                    error="the script read was cut short, so the rename could miss uses: narrow root")
    if len(changed) > MAX_WRITES:
        return dict(out, ok=False, refusedRule="budget", error="%d scripts would change; at most %d" % (len(changed), MAX_WRITES))
    rid = hashlib.sha256(("%s|rename|%s|%s|%r" % (time.time(), old, new, [c["sha256"] for c in changed]))
                         .encode("utf-8")).hexdigest()[:16]
    rec = {"id": rid, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "find": old, "replace": new, "pattern": False,
           "tool": "rbx_script_rename_symbol", "kind": plan["kind"],
           "scripts": [{"path": c["path"], "before": c["source"], "sha256Before": c["sha256"], "after": c["newSource"],
                        "sha256After": _sha(c["newSource"])} for c in changed]}
    try:
        record = E._write_record(rec)
    except Exception as exc:  # noqa: BLE001 - no record, no write: it is the only way back
        return dict(out, ok=False, error="the rename record could not be written (%s: %s), so nothing was written"
                                         % (type(exc).__name__, exc))
    written = []
    for c in changed:
        w = T.rbx_script_write(c["path"], c["newSource"], expect_sha256=c["sha256"])
        if not w.get("ok"):
            restored, skipped = E._restore([r for r in rec["scripts"] if V.join_path(r["path"]) in
                                            {x["path"] for x in written}])
            return dict(out, ok=False, failedAt=V.join_path(c["path"]), write=w, written=written, restored=restored,
                        skipped=skipped, revertId=rid, record=record,
                        error="writing %s failed (%s); the %d script(s) written before it were put back%s"
                              % (V.join_path(c["path"]), w.get("refusedRule") or w.get("error"), len(written),
                                 "" if not skipped else " except %d changed since" % len(skipped)))
        written.append({"path": V.join_path(c["path"]), "sha256Before": w.get("sha256Before"), "sha256": w.get("sha256"),
                        "verified": w.get("verified")})
    ok = all(x["verified"] for x in written)
    return dict(out, ok=ok, verified=ok, written=written, revertId=rid, record=record,
                undo="rbx_script_replace(revert=%r): Studio's undo does not reach script editor writes" % rid)


def _count_names(src, name):
    return sum(1 for t in SA.tokenize(src) if t.kind == "name" and t.text == name)


def _rename_plan(kind, old, new, sp, line, by):
    """{kind, scripts: [{path, sha256, lu, sites}], notRenamed, unresolved} or (None, failure)."""
    def one(path, sites, lu):
        return {"path": list(path), "sha256": _sha(lu.src), "lu": lu,
                "sites": sorted(sites, key=lambda x: (x["_k"], x["_pos"] or 0))}

    if kind == "attribute":
        scripts, clash = [], []
        for p, s in sorted(by.items()):
            lu = Luau(p, s["source"], s.get("className"))
            got = _attr_sites(lu, old)
            if _attr_sites(lu, new):
                clash.append("%s line %s" % (V.join_path(p), ", ".join(str(x["line"]) for x in _attr_sites(lu, new))))
            if got:
                scripts.append(one(p, got, lu))
        if clash:
            return None, _no("the attribute %s is already used: %s" % (new, "; ".join(clash[:10])), refusedRule="collision")
        return {"kind": "attribute", "scripts": scripts}, None
    src = by.get(tuple(sp))
    if src is None:
        return None, _no("%s is not a script that was read" % V.join_path(sp))
    lu = Luau(sp, src["source"], src.get("className"))
    if kind == "function":
        defs = []
        for k, t in enumerate(lu.toks):
            if t.kind == "kw" and t.text == "function" and (line is None or t.line == line):
                j, chain = lu.sc.chain_fwd(k + 1)
                if chain is None:
                    continue
                if lu.is_op(j, ":") and lu.t(j + 1) is not None:
                    chain = chain + ":" + lu.t(j + 1).text
                last = re.split(r"[.:]", chain)[-1]
                if last == old:
                    defs.append((k, chain))
        if not defs:
            return None, _no("no function named %s is defined in %s%s" % (old, V.join_path(sp),
                                                                           " on line %d" % line if line else ""))
        if len(defs) > 1:
            return None, _no("%d functions named %s are defined in %s (lines %s): give line" % (
                len(defs), old, V.join_path(sp), ", ".join(str(lu.toks[k].line) for k, _c in defs)), refusedRule="ambiguous")
        k, chain = defs[0]
        if "." in chain or ":" in chain:
            kind = "export"
        elif k > 0 and lu.toks[k - 1].text == "local":
            kind, line = "local", lu.toks[k].line
        else:
            sites = _global_sites(lu, old)
            clash = _uses_in(lu, new, 0, len(lu.toks)) + [d["line"] for d in lu.decls if d["name"] == new]
            if clash:
                return None, _no("%s is already a name in %s (lines %s)" % (new, V.join_path(sp), sorted(set(clash))[:10]),
                                 refusedRule="collision")
            return {"kind": "global function", "scripts": [one(sp, sites, lu)]}, None
    if kind == "local":
        ds = [d for d in lu.decls if d["name"] == old and d["line"] == line]
        if not ds:
            return None, _no("no local named %s is declared on line %d of %s" % (old, line, V.join_path(sp)))
        if len(ds) > 1:
            return None, _no("%d locals named %s are declared on line %d: rename it by hand" % (len(ds), old, line),
                             refusedRule="ambiguous")
        d = ds[0]
        clash = _uses_in(lu, new, d["tok"], d["s1"])
        if clash:
            return None, _no("%s is already a name where %s is visible (lines %s)" % (new, old, clash[:10]),
                             refusedRule="collision")
        return {"kind": d["kind"], "scripts": [one(sp, _local_sites(lu, d), lu)]}, None
    # export
    if src.get("className") not in (None, "ModuleScript"):
        return None, _no("%s is a %s; an export is a ModuleScript's" % (V.join_path(sp), src.get("className")))
    name_tok, brace = lu.returned_table()
    if name_tok is None and brace is None:
        return None, _no("%s does not end with return <table> or return {...}: its exports cannot be named"
                         % V.join_path(sp), refusedRule="no-exports")
    msites, unsure = [], []
    holder = lu.toks[name_tok].text if name_tok is not None else None
    hb = lu.binding(name_tok) if name_tok is not None else None
    if holder:
        msites, unsure = _members(lu, hb, holder, old)
        clash, _u = _members(lu, hb, holder, new)
        decl_brace = None
        if hb is not None:
            eq = hb["tok"] + 1
            while lu.t(eq) is not None and not lu.is_op(eq, "=") and lu.t(eq).line == lu.toks[hb["tok"]].line:
                eq += 1
            if lu.is_op(eq, "=") and lu.is_op(eq + 1, "{"):
                decl_brace = eq + 1
        if decl_brace is not None:
            msites += [_site(lu, k, kd) for k, kd in lu.keys_of(decl_brace, old)]
            clash += lu.keys_of(decl_brace, new)
    else:
        msites = [_site(lu, k, kd) for k, kd in lu.keys_of(brace, old)]
        clash = lu.keys_of(brace, new)
    if clash:
        return None, _no("the module already has %s" % new, refusedRule="collision")
    scripts = [one(sp, msites, lu)] if msites else []
    unresolved = 0
    for p, s in sorted(by.items()):
        if list(p) == list(sp):
            continue
        cl = Luau(p, s["source"], s.get("className"))
        hits, unr = _require_bindings(cl, p, sp)
        unresolved += len(unr)
        sites = []
        for how, k in hits:
            if how == "direct":
                m = cl.member_after(k, old)
                if m is not None:
                    sites.append(_site(cl, m, "member"))
                if cl.member_after(k, new) is not None:
                    return None, _no("%s line %d already uses %s on the module" % (V.join_path(p), cl.toks[k].line, new),
                                     refusedRule="collision")
            else:
                b = cl.binding(k)
                got, _u = _members(cl, b, cl.toks[k].text, old)
                bad, _u = _members(cl, b, cl.toks[k].text, new)
                if bad:
                    return None, _no("%s line %d already uses %s.%s" % (V.join_path(p), bad[0]["line"], cl.toks[k].text,
                                                                        new), refusedRule="collision")
                sites += got
        if sites:
            seen = set()
            sites = [x for x in sites if not (x["_k"] in seen or seen.add(x["_k"]))]
            scripts.append(one(p, sites, cl))
    nr = [{"path": V.join_path(sp), "line": x["line"], "kind": x["kind"], "text": x["text"],
           "why": "self.%s inside a method of %s may be a field of the object, not the method: rename it by hand if it "
                  "is the method" % (old, holder)} for x in unsure]
    return {"kind": "export", "scripts": scripts, "notRenamed": nr, "unresolved": unresolved}, None


def _register():
    """Join tools.TOOLS and PACK when this module finished loading after tools.py did (domain_ui2's way): imported
    first, it loads tools.py, whose own import line then finds this module half-made and takes no names from it."""
    if isinstance(vars(T).get("TOOLS"), dict):
        for n in __all__:
            if n not in T.TOOLS:
                setattr(T, n, globals()[n])
                T.TOOLS[n] = globals()[n]
        T.PACK["tools"] = sorted(T.TOOLS)


_register()
