# Copyright 2026 Mifsopo. All Rights Reserved.
"""Studio structure audits - Humanoids, hazards, network ownership, seats - and one writer, ambient sound zones
(lane rbxgrow-q).

The four audits read the place the way domain_audit2's do, through its one reader (_place: a saved .rbxlx / .rbxl
file, or the connected Studio's instances and read_many of the properties each audit needs, under
domain_audit.PLACE_SERVICES or one root) and its answer (_answer: findings by path, warn and info rows alone leave ok
true, nothing of the audit's kind read fails). Scripts come from domain_logic._audit_sources (script_scan, or the
file's) and are read with save_audit's tokenizer through script_audits (connections, function bodies, the shared
debounce rule); an expression is joined to the place's instances by domain_audit2._resolve_expr (script.Parent
chains, workspace paths, locals bound to them) and, here, by loops over CollectionService:GetTagged("Tag"),
X:GetChildren() / X:GetDescendants() and GetInstanceAddedSignal("Tag") handlers.

The enum numbers and defaults these audits need are added to domain_audit2's tables (ENUMS, DEFAULTS) at import, so
both routes keep answering one plain value. A new Humanoid's defaults were measured on Studio 0.748 (RB3240).

rbx_sound_zone writes in one batch (one recording, all or nothing): the zone Parts, their Sounds and a Script with
RunContext Client made with its Source by the create op, one undo step (RB3117; a Client-context Script made so is too,
RB3241). Read back after.
Read only (the audits). NEVER RAISE.
"""
import functools
import hashlib
import re
from typing import Any

from mif_roblox import domain_audit2 as A2
from mif_roblox import values as V

__all__ = []

# Enum numbers a place file stores (EnumItem.Value), and Roblox's default for a property a hand-written file leaves out.
A2.ENUMS.setdefault("DisplayDistanceType", {0: "Viewer", 1: "Subject", 2: "None"})
A2.ENUMS.setdefault("RigType", {0: "R6", 1: "R15"})
for _k, _v in {("Humanoid", "WalkSpeed"): 16.0, ("Humanoid", "JumpPower"): 50.0, ("Humanoid", "JumpHeight"): 7.2,
               ("Humanoid", "UseJumpPower"): True, ("Humanoid", "HipHeight"): 0.0, ("Humanoid", "Health"): 100.0,
               ("Humanoid", "MaxHealth"): 100.0, ("Humanoid", "BreakJointsOnDeath"): True,
               ("Humanoid", "RequiresNeck"): True, ("Humanoid", "DisplayDistanceType"): "Viewer",
               ("Humanoid", "RigType"): "R6", ("Seat", "Disabled"): False, ("VehicleSeat", "Disabled"): False,
               ("VehicleSeat", "MaxSpeed"): 25.0, ("VehicleSeat", "Torque"): 10.0}.items():
    A2.DEFAULTS.setdefault(_k, _v)

GRAVITY = 196.2
R15_LEGS = ("LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot")
R6_LEGS = ("Left Leg", "Right Leg")
HIP_TOL = 0.25              # studs: a HipHeight further than this from the legs' length floats or sinks the body
STATES = ("Running", "Jumping", "Climbing", "Swimming", "Freefall", "FallingDown", "GettingUp", "Ragdoll", "Seated",
          "Dead")
PART_PROPS = ["CFrame", "Size", "Anchored", "CanCollide", "CanTouch", "Transparency"]


def _T():
    from mif_roblox import tools as T
    return T


def _tool(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise
            from mif_roblox import domain_ui_physics as DU
            if isinstance(exc, DU._Refused):
                out = exc.answer
            else:
                out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__,
                                                                                      exc)}
        _T()._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


_no, _num, _j, _f, _r = A2._no, A2._num, A2._j, A2._f, A2._r


def _load(root, file, max_scripts, want, scripts=True, tags=False):
    """(cat, place, sources, None) or (None, None, None, refusal): the checks every audit here makes first."""
    bad = A2._check_root_file(root, file)
    if bad:
        return None, None, None, bad
    if not isinstance(max_scripts, int) or isinstance(max_scripts, bool) or not 1 <= max_scripts <= 20000:
        return None, None, None, _no("max_scripts is 1-20000")
    cat, err = _T()._catalog()
    if err:
        return None, None, None, err
    attrs = (lambda r: cat.classes.get(r["className"]) is not None and cat.is_a(r["className"], "BasePart")) \
        if tags else False
    place, refusal = A2._place(root, file, want, attrs=attrs)
    if place is None:
        return None, None, None, refusal
    sources = []
    if scripts:
        got, refusal = A2._scripts(root, file, max_scripts)
        if got is None:
            return None, None, None, refusal
        sources = got[0]
    return cat, place, sources, None


def _is_part(cat, r):
    return r is not None and cat.classes.get(r["className"]) is not None and cat.is_a(r["className"], "BasePart") \
        and r["className"] != "Terrain"


def _side(src):
    from mif_roblox import script_audits as SAU
    return SAU.side_of(src)


def _bottom(r):
    """The world Y of a part's lowest point (its rotated box), or None."""
    b = A2._box(r)
    if b is None:
        return None
    cf, size = b
    return cf[1] - sum(abs(cf[6 + i]) * size[i] / 2.0 for i in range(3))


def _top_point(r, h):
    b = A2._box(r)
    if b is None:
        return None
    cf, size = b
    top = A2._apply(cf, [0.0, size[1] / 2.0, 0.0])
    return [top[0], top[1] + h, top[2]]


def _solid_at(place, cat, pt, skip):
    """The first CanCollide part (not in skip, a set of path tuples) whose box holds pt, or None."""
    for q in place.rows:
        if tuple(q["path"]) in skip or not _is_part(cat, q) or q["props"].get("CanCollide") is not True:
            continue
        b = A2._box(q)
        if b and A2._inside(b, pt):
            return q
    return None


def _mentions(src, path, tags=()):
    """Whether a script names an instance: it sits inside it, or its text names it (its Name as a word) or one of its
    tags (in a string)."""
    sp = [str(x) for x in src["path"]]
    if sp[:len(path)] == list(path):
        return True
    text = src.get("source") or ""
    if re.search(r"(?<![\w])%s(?![\w])" % re.escape(path[-1]), text):
        return True
    return any(re.search(r"[\"']%s[\"']" % re.escape(t), text) for t in tags)


# ---------------------------------------------------------------- joining script expressions to the place
_FOR = re.compile(r"\bfor\s+\w+\s*,\s*(\w+)\s+in\s+(.+?)\s+do\b")
_PAIRS = re.compile(r"^i?pairs\s*\((.*)\)$")
_ADDED = re.compile(r"GetInstanceAddedSignal\s*\(\s*[\"'](.+?)[\"']\s*\)\s*:\s*Connect\s*\(\s*function\s*\(\s*(\w+)")
_TAGGED = re.compile(r"^[\w.]+\s*:\s*GetTagged\s*\(\s*[\"'](.+?)[\"']\s*\)$")
_KIDS = re.compile(r"^(.+?)\s*:\s*(GetChildren|GetDescendants)\s*\(\s*\)$")


class Joiner:
    """Joins an expression in one script to the place's instances. at(expr, line) -> ([row], how) - how is 'path',
    'tag X', 'children of P' or 'descendants of P' - or ([], None)."""

    def __init__(self, src, place, cat):
        self.place, self.cat = place, cat
        self.spath = [str(x) for x in src["path"]]
        self.lines = A2._local_binds(src.get("source") or "", self.spath)
        self.loops = []                 # (line, var, kind, value)
        for ln, code, binds in self.lines:
            for m in _FOR.finditer(code):
                var, expr = m.group(1), m.group(2).strip()
                pm = _PAIRS.match(expr)
                expr = pm.group(1).strip() if pm else expr
                t = _TAGGED.match(expr)
                if t:
                    self.loops.append((ln, var, "tag", t.group(1)))
                    continue
                k = _KIDS.match(expr)
                if k:
                    p = A2._resolve_expr(k.group(1), self.spath, binds)
                    if p:
                        self.loops.append((ln, var, "children" if k.group(2) == "GetChildren" else "descendants", p))
            for m in _ADDED.finditer(code):
                self.loops.append((ln, m.group(2), "tag", m.group(1)))

    def at(self, expr, line):
        binds = self.lines[line - 1][2] if 0 < line <= len(self.lines) else {}
        p = A2._resolve_expr(expr, self.spath, binds)
        if p:
            r = self.place.by.get(tuple(p))
            return ([r], "path") if r is not None else ([], None)
        head = expr.strip().split(".")[0]
        loop = None
        for lp in self.loops:
            if lp[1] == head and lp[0] <= line:
                loop = lp
        if loop is None or expr.strip() != head:
            return [], None
        _ln, _v, kind, val = loop
        if kind == "tag":
            return [r for r in self.place.rows if val in (r.get("tags") or [])], "tag %s" % val
        base = self.place.by.get(tuple(val))
        if base is None:
            return [], None
        rows = self.place.children(base) if kind == "children" else self.place.descendants(base)
        return rows, "%s of %s" % (kind, _j(val))


def _scripts_of(sources):
    from mif_roblox import script_audits as SAU
    return SAU._scripts(sources)


def _fn_text(sc, src, f):
    from mif_roblox import script_audits as SAU
    a, b = SAU._body(sc, f)
    if a >= b or a >= len(sc.toks):
        return "", 0
    first, last = sc.toks[a].line, sc.toks[min(b, len(sc.toks)) - 1].line
    lines = (src.get("source") or "").split("\n")
    return "\n".join(x.split("--", 1)[0] for x in lines[first - 1:last]), first


# ================================================================ rbx_humanoid_audit
@_tool
def rbx_humanoid_audit(root: Any = "game", file: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: an audit of every Humanoid that is not a player's (StarterPlayer's StarterCharacter is counted as playerCharacters and left out): NPCs, enemies, mannequins. Findings by path, each with kind, severity, why and fix: humanoid-no-model (its parent is not a Model: it drives nothing), no-root-part (the model has no BasePart named HumanoidRootPart: it cannot move or stand), hip-height-off (an R15 rig whose HipHeight differs by more than 0.25 studs from its root's bottom to its legs' lowest point, warn: it floats or sinks), hip-height-zero (R15 with no leg parts and HipHeight 0, warn: the root drags on the ground), hip-height-r6 (an R6 rig with HipHeight above 0, info: R6 stands on its legs), jump-field-ignored (JumpHeight set away from 7.2 while UseJumpPower is true, or JumpPower away from 50 while it is false, warn: the field tuned is the one Roblox ignores), cannot-jump (the jump field in use is 0, info), cannot-walk (WalkSpeed 0, info), health-over-max (Health above MaxHealth), max-health-zero (MaxHealth 0 or less), dead-at-start (Health 0 or less, warn), keeps-joints-on-death (BreakJointsOnDeath false, info: a ragdoll's choice), no-neck-needed (RequiresNeck false, info), display-none (DisplayDistanceType None, info: no name or health bar over it), display-subject (Subject, info), root-no-owner (an unanchored HumanoidRootPart that no script naming the model calls SetNetworkOwner on, warn: Roblox hands the NPC to a nearby player, whose client then moves it), states-disabled-by-script (a script naming the model calls SetStateEnabled(..., false), info) and, from Studio only, states-disabled (GetStateEnabled false for Running, Jumping, Climbing, Swimming, Freefall, FallingDown, GettingUp, Ragdoll, Seated or Dead, info, studioOnly). humanoids lists each with rig, walkSpeed, the jump in use and its height in studs (JumpPower squared over twice gravity 196.2, or JumpHeight), hipHeight and the hip height its legs give. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many of WalkSpeed, JumpPower, JumpHeight, UseJumpPower, HipHeight, Health, MaxHealth, BreakJointsOnDeath, RequiresNeck, DisplayDistanceType, RigType and each part's CFrame, Size and Anchored); the scripts the same way (script_scan, or the file's), at most max_scripts (1-20000, default 5000). ok false on humanoid-no-model, no-root-part, health-over-max and max-health-zero, and when no Humanoid is read. Static (cannotSee): what a script sets at run time, a HumanoidDescription applied in play and the Studio's own Workspace.Gravity are not read. Read only."
    want = {"Humanoid": ["WalkSpeed", "JumpPower", "JumpHeight", "UseJumpPower", "HipHeight", "Health", "MaxHealth",
                         "BreakJointsOnDeath", "RequiresNeck", "DisplayDistanceType", "RigType"],
            "BasePart": ["CFrame", "Size", "Anchored"]}
    cat, place, sources, refusal = _load(root, file, max_scripts, want)
    if refusal:
        return refusal
    hums = [r for r in place.rows if r["className"] == "Humanoid"]
    players = [r for r in hums if r["path"][0] in ("StarterPlayer", "Players")]
    hums = [r for r in hums if r not in players]
    findings, listed = [], []
    states = _states(hums) if place.origin == "studio" else {}
    for h in hums:
        p = h["props"]
        model = place.parent(h)
        rig = p.get("RigType")
        row = {"path": _j(h["path"]), "rig": rig, "walkSpeed": _r(p.get("WalkSpeed")), "hipHeight": _r(p.get("HipHeight"))}
        up = p.get("UseJumpPower") is not False
        jp, jh = p.get("JumpPower"), p.get("JumpHeight")
        if up and _num(jp):
            row["jump"] = {"uses": "JumpPower", "value": _r(jp), "height": _r(jp * jp / (2 * GRAVITY))}
        elif _num(jh):
            row["jump"] = {"uses": "JumpHeight", "value": _r(jh), "height": _r(jh)}
        listed.append(row)
        if model is None or model["className"] != "Model":
            _f(findings, "humanoid-no-model", None, h["path"], "its parent is %s, not a Model: a Humanoid drives the "
               "Model it is in" % (model["className"] if model else "nothing read"), "put it in the character's Model")
            continue
        kids = place.children(model)
        hrp = next((k for k in kids if k["path"][-1] == "HumanoidRootPart" and _is_part(cat, k)), None)
        if hrp is None:
            _f(findings, "no-root-part", None, model["path"], "no BasePart named HumanoidRootPart in the model: the "
               "Humanoid cannot move or stand", "add the root part (rbx_rig_create makes a whole rig)")
        legs = [k for k in kids if _is_part(cat, k) and k["path"][-1] in (R15_LEGS + R6_LEGS)]
        hip = p.get("HipHeight")
        if rig == "R15" and hrp is not None and _num(hip):
            lows = [x for x in (_bottom(k) for k in legs) if x is not None]
            rb = _bottom(hrp)
            if lows and rb is not None:
                need = rb - min(lows)
                row["hipHeightFromLegs"] = _r(need)
                if abs(hip - need) > HIP_TOL:
                    _f(findings, "hip-height-off", "warn", h["path"], "HipHeight %s while its legs reach %s studs below "
                       "the root: it %s" % (_r(hip), _r(need), "floats" if hip > need else "sinks into the ground"),
                       "set HipHeight to %s (rbx_humanoid hip_height)" % _r(need), hipHeight=_r(hip), legs=_r(need))
            elif not legs and hip <= 0:
                _f(findings, "hip-height-zero", "warn", h["path"], "an R15 Humanoid with no leg parts and HipHeight 0: "
                   "its root drags on the ground", "set HipHeight to the height its root should stand at")
        if rig == "R6" and _num(hip) and hip > 0:
            _f(findings, "hip-height-r6", "info", h["path"], "HipHeight %s on an R6 rig, which stands on its legs" %
               _r(hip), "set HipHeight 0 unless it is meant to hover")
        if up and _num(jh) and abs(jh - 7.2) > 0.01:
            _f(findings, "jump-field-ignored", "warn", h["path"], "JumpHeight %s is set while UseJumpPower is true: "
               "JumpPower %s decides the jump" % (_r(jh), _r(jp)), "set JumpPower, or UseJumpPower false")
        if not up and _num(jp) and abs(jp - 50) > 0.01:
            _f(findings, "jump-field-ignored", "warn", h["path"], "JumpPower %s is set while UseJumpPower is false: "
               "JumpHeight %s decides the jump" % (_r(jp), _r(jh)), "set JumpHeight, or UseJumpPower true")
        used = jp if up else jh
        if _num(used) and used <= 0:
            _f(findings, "cannot-jump", "info", h["path"], "%s is 0: it never jumps" % ("JumpPower" if up else
                                                                                       "JumpHeight"),
               "leave it if it is meant to stay on the ground")
        if _num(p.get("WalkSpeed")) and p["WalkSpeed"] <= 0:
            _f(findings, "cannot-walk", "info", h["path"], "WalkSpeed 0: MoveTo never moves it", "leave it for a "
               "standing NPC, else set a speed")
        hp, mx = p.get("Health"), p.get("MaxHealth")
        if _num(mx) and mx <= 0:
            _f(findings, "max-health-zero", None, h["path"], "MaxHealth %s: it dies on spawn" % _r(mx), "set MaxHealth "
               "above 0")
        elif _num(hp) and _num(mx) and hp > mx + 1e-6:
            _f(findings, "health-over-max", None, h["path"], "Health %s above MaxHealth %s: Roblox clamps it at the "
               "first change and the health bar reads wrong" % (_r(hp), _r(mx)), "set Health at most MaxHealth")
        if _num(hp) and hp <= 0:
            _f(findings, "dead-at-start", "warn", h["path"], "Health %s: it is dead when the game starts" % _r(hp),
               "set Health to MaxHealth")
        if p.get("BreakJointsOnDeath") is False:
            _f(findings, "keeps-joints-on-death", "info", h["path"], "BreakJointsOnDeath false: the body stays whole "
               "when it dies", "leave it for a ragdoll, else set it true")
        if p.get("RequiresNeck") is False:
            _f(findings, "no-neck-needed", "info", h["path"], "RequiresNeck false: losing its head does not kill it",
               "leave it if that is meant")
        if p.get("DisplayDistanceType") == "None":
            _f(findings, "display-none", "info", h["path"], "DisplayDistanceType None: no name or health bar over it",
               "leave it for scenery, else Viewer")
        elif p.get("DisplayDistanceType") == "Subject":
            _f(findings, "display-subject", "info", h["path"], "DisplayDistanceType Subject: its own Name and Health "
               "display distances decide who sees its bar", "Viewer lets each player's settings decide")
        mine = [s for s in sources if _mentions(s, model["path"], model.get("tags") or ())]
        if hrp is not None and hrp["props"].get("Anchored") is False \
                and not any("SetNetworkOwner" in (s.get("source") or "") for s in mine):
            _f(findings, "root-no-owner", "warn", hrp["path"], "an unanchored HumanoidRootPart no script that names "
               "the model sets an owner on: Roblox gives the NPC to a nearby player, whose client then moves it",
               "on the server, HumanoidRootPart:SetNetworkOwner(nil) once it is in Workspace")
        for s in mine:
            for m in re.finditer(r"SetStateEnabled\s*\(\s*Enum\.HumanoidStateType\.(\w+)\s*,\s*false", s.get("source")
                                 or ""):
                line = (s.get("source") or "")[:m.start()].count("\n") + 1
                _f(findings, "states-disabled-by-script", "info", h["path"], "%s line %d turns %s off" % (
                    _j(s["path"]), line, m.group(1)), "check it is turned back on where needed", script=_j(s["path"]),
                   line=line, other=m.group(1))
        off = states.get(tuple(h["path"]))
        if off:
            _f(findings, "states-disabled", "info", h["path"], "GetStateEnabled is false for %s" % ", ".join(off),
               "rbx_humanoid states turns them on again", studioOnly=True, states=off)
    out = A2._answer("rbx_humanoid_audit", place, findings, len(hums), "Humanoid that is not a player's",
                     {"humanoids": listed, "playerCharacters": len(players), "scripts": len(sources)})
    if place.origin == "file":
        out.setdefault("notChecked", []).append("states: a file stores no GetStateEnabled (Studio only)")
    return out


def _states(hums):
    """{path tuple: [state names disabled]} by read_many GetStateEnabled calls; an unread row is left out."""
    from mif_roblox import domain_geo as DG
    if not hums:
        return {}
    got, _route = DG._many([{"target": list(h.get("reach") or h["path"]),
                             "calls": [{"method": "GetStateEnabled", "args": [s]} for s in STATES]} for h in hums])
    out = {}
    for h, g in zip(hums, got or []):
        rets = g.get("returns") if isinstance(g, dict) else None
        if not isinstance(rets, list) or len(rets) != len(STATES):
            continue
        off = [s for s, ret in zip(STATES, rets) if isinstance(ret, list) and ret and V.decode(ret[0]) is False]
        if off:
            out[tuple(h["path"])] = off
    return out


# ================================================================ rbx_hazard_audit
KILL = re.compile(r"\.Health\s*=\s*0(?![\d.])|:\s*BreakJoints\s*\(|TakeDamage\s*\(\s*math\.huge|\.Health\s*=\s*-")
DAMAGE = re.compile(r":\s*TakeDamage\s*\(|\.Health\s*-=|\.Health\s*=\s*[\w.\[\]\"]*Health\s*-")


def _effect(sc, src, f, depth=1):
    """('kill' | 'damage' | None, line) of a handler: what its body does to a Humanoid, following the functions this
    script defines that it calls by name, one level down."""
    from mif_roblox import save_audit as SA
    from mif_roblox import script_audits as SAU
    text, first = _fn_text(sc, src, f)
    for rx, what in ((KILL, "kill"), (DAMAGE, "damage")):
        m = rx.search(text)
        if m:
            return what, first + text[:m.start()].count("\n")
    if depth > 0:
        a, b = SAU._body(sc, f)
        for _k, name, is_method in SAU._calls(sc, a, b):
            if is_method:
                continue
            for g in SA._functions_named(sc, name):
                if g is not f and g.end is not None:
                    e = _effect(sc, src, g, depth - 1)
                    if e[0]:
                        return e
    return None, None


@_tool
def rbx_hazard_audit(root: Any = "game", file: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: an audit of a place's hazards - parts whose Touched handler damages or kills - read statically and joined to the parts. A handler is damaging when its body (or a function this script defines that it calls by name) sets Humanoid.Health to 0 or below, calls BreakJoints or TakeDamage(math.huge) (effect kill), or calls TakeDamage, Health -= or Health = Health - (effect damage). Its part is joined by path (script.Parent chains, workspace.X paths, locals bound to them), by tag (a loop over CollectionService:GetTagged(\"Tag\"), or a GetInstanceAddedSignal(\"Tag\") handler) or by folder (a loop over X:GetChildren() or X:GetDescendants()). Findings by the part's path, each with kind, severity, why, fix, script and line: hazard-no-debounce (effect damage with no debounce - an if on a value the handler sets, a clock or an attribute read: it hits many times a second per limb), hazard-on-client (the handler runs in a LocalScript or a Client-context Script: the damage is one screen's, and an exploiter removes it), hazard-cantouch-false (the part's CanTouch is false: it never fires), hazard-buried (the part's centre and the point just above its top are inside another CanCollide part, warn: nobody reaches it), hazard-at-spawn (the hazard is a SpawnLocation, inside one, or fills the space 0.1 to 5 studs above a SpawnLocation's top centre: players die as they spawn) and hazard-unjoined (a damaging handler whose part this cannot name, info, in unjoined). hazards lists each joined part with its script, line, effect, debounce and joinedBy. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many of each part's CFrame, Size, Anchored, CanCollide, CanTouch and Transparency, and its tags); the scripts the same way (script_scan, or the file's), at most max_scripts (1-20000, default 5000). ok false on hazard-no-debounce, hazard-on-client, hazard-cantouch-false and hazard-at-spawn, and when no damaging Touched handler is read. Static (cannotSee): a handler passed through another module or a table, and damage done through a remote or a BindableEvent, are not followed. Read only."
    cat, place, sources, refusal = _load(root, file, max_scripts, {"BasePart": PART_PROPS}, tags=True)
    if refusal:
        return refusal
    from mif_roblox import script_audits as SAU
    scripts, bad = _scripts_of(sources)
    findings, hazards, unjoined, handlers = [], [], [], 0
    spawns = [r for r in place.rows if r["className"] == "SpawnLocation"]
    seen = set()
    for src, sc in scripts:
        joiner = None
        for chain, k, fns in SAU._connections(sc):
            if not chain.endswith(".Touched"):
                continue
            for fn in fns:
                effect, eline = _effect(sc, src, fn)
                if not effect:
                    continue
                handlers += 1
                line = sc.toks[k].line
                joiner = joiner or Joiner(src, place, cat)
                rows, how = joiner.at(chain[:-len(".Touched")], line)
                rows = [r for r in rows if _is_part(cat, r)]
                deb = SAU.debounced(sc, fn)
                spath = _j(src["path"])
                if not rows:
                    unjoined.append({"script": spath, "line": line, "chain": chain, "effect": effect})
                    _f(findings, "hazard-unjoined", "info", spath, "line %d connects a %s handler on %s, which this "
                       "cannot name in the place" % (line, effect, chain), "join it by tag (CollectionService) or "
                       "path so it can be checked", script=spath, line=line, other=chain)
                    continue
                for r in rows:
                    key = (tuple(r["path"]), spath, line)
                    if key in seen:
                        continue
                    seen.add(key)
                    hazards.append({"path": _j(r["path"]), "script": spath, "line": line, "effectLine": eline,
                                    "effect": effect, "debounce": deb, "joinedBy": how})
                    _hazard_checks(findings, place, cat, r, src, spath, line, effect, deb, spawns)
    out = A2._answer("rbx_hazard_audit", place, findings, handlers, "damaging Touched handler",
                     {"hazards": hazards, "unjoined": unjoined, "scripts": len(sources)})
    if bad:
        out["unreadable"] = bad
    return out


def _hazard_checks(findings, place, cat, r, src, spath, line, effect, deb, spawns):
    ex = {"script": spath, "line": line}
    if effect == "damage" and not deb:
        _f(findings, "hazard-no-debounce", None, r["path"], "%s line %d damages with no debounce: every limb that "
           "touches hits again, many times a second" % (spath, line), "keep a per-character cooldown (a table of "
           "os.clock times, or an attribute) and return early inside it", **ex)
    if _side(src) == "client":
        _f(findings, "hazard-on-client", None, r["path"], "%s (a client script) does the damage: it happens on one "
           "screen, and an exploiter deletes the script" % spath, "do the damage in a server Script", **ex)
    if r["props"].get("CanTouch") is False:
        _f(findings, "hazard-cantouch-false", None, r["path"], "CanTouch false: its Touched handler (%s line %d) never "
           "runs" % (spath, line), "set CanTouch true", **ex)
    b = A2._box(r)
    if b is not None:
        skip = {tuple(r["path"])}
        c = _solid_at(place, cat, b[0][:3], skip)
        above = _top_point(r, 0.25)
        if c is not None and above is not None and _solid_at(place, cat, above, skip) is not None:
            _f(findings, "hazard-buried", "warn", r["path"], "its centre and the point above its top are inside %s: "
               "nobody reaches it" % _j(c["path"]), "move it out, or delete it", other=_j(c["path"]), **ex)
    for s in spawns:
        n = len(s["path"])
        hit = r is s or r["path"][:n] == s["path"]
        if not hit and b is not None:
            for h in (0.1, 1.0, 3.0, 5.0):
                pt = _top_point(s, h)
                if pt is not None and A2._inside(b, pt):
                    hit = True
                    break
        if hit:
            _f(findings, "hazard-at-spawn", None, r["path"], "it is at %s, where players appear: they are hurt as "
               "they spawn" % _j(s["path"]), "move the hazard off the spawn", other=_j(s["path"]), **ex)


# ================================================================ rbx_ownership_audit
_MOVE_SET = re.compile(r"([\w.:\"()\[\]]+?)\.(CFrame|Position|AssemblyLinearVelocity|AssemblyAngularVelocity|Velocity)"
                       r"\s*=(?!=)")
_MOVE_CALL = re.compile(r"([\w.:\"()\[\]]+?)\s*:\s*(ApplyImpulse|ApplyAngularImpulse|PivotTo|SetPrimaryPartCFrame)\s*\(")
PHYSICS_MOVES = ("AssemblyLinearVelocity", "AssemblyAngularVelocity", "Velocity", "ApplyImpulse", "ApplyAngularImpulse")


def _parts_of(place, cat, r):
    return [r] if _is_part(cat, r) else [d for d in place.descendants(r) if _is_part(cat, d)]


def _anchored(place, cat, r):
    """True when the part (or any part of the model) is Anchored, False when every part reads False, else None."""
    ps = _parts_of(place, cat, r)
    vals = [p["props"].get("Anchored") for p in ps]
    if any(v is True for v in vals):
        return True
    return False if vals and all(v is False for v in vals) else None


@_tool
def rbx_ownership_audit(root: Any = "game", file: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: an audit of network ownership - who simulates each moving part - read from the scripts and joined to the place's tree (the live owner of each assembly is rbx_assembly_report's). Each SetNetworkOwner and SetNetworkOwnershipAuto call is read with its target (joined as rbx_hazard_audit joins: path, tag loop, folder loop) and argument; each script line that moves a part - .CFrame, .Position, .AssemblyLinearVelocity, .AssemblyAngularVelocity or .Velocity set, ApplyImpulse, ApplyAngularImpulse, PivotTo or SetPrimaryPartCFrame called - with its target. Findings by the target's path, each with kind, severity, why, fix, script and line: owner-call-on-client (SetNetworkOwner or SetNetworkOwnershipAuto in a LocalScript or Client-context Script: the server alone may call it, it errors), owner-on-anchored (the target is Anchored: the call errors), owner-on-model (the target is a Model or Folder: SetNetworkOwner is a BasePart's), owner-auto (SetNetworkOwnershipAuto, info: Roblox picks the nearest player again), client-moves-unowned (a client script moves an unanchored part no server script gives that player - SetNetworkOwner with a player on it, warn: the move shows on that screen alone unless Roblox happened to give it the part), client-moves-anchored (a client script moves an Anchored part, info: nobody else sees it, which is right for a client-only effect) and server-push-auto (a server script pushes an unanchored part by velocity or impulse with no SetNetworkOwner on it, warn: when Roblox hands the part to a nearby player, that client's simulation overrides the push). calls lists each ownership call, moves each moving line. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many of each part's Anchored, CFrame and Size, and its tags); the scripts the same way (script_scan, or the file's), at most max_scripts (1-20000, default 5000). ok false on owner-call-on-client, owner-on-anchored and owner-on-model, and when neither an ownership call nor a moving line joined to a part is read. Static (cannotSee): a seat's occupant gets the vehicle by Roblox's own rule and is not read, a target passed through a function's argument is not joined, and the run-time owner is not read here. Read only."
    cat, place, sources, refusal = _load(root, file, max_scripts, {"BasePart": ["Anchored", "CFrame", "Size"]}, tags=True)
    if refusal:
        return refusal
    scripts, bad = _scripts_of(sources)
    findings, calls, moves = [], [], []
    owned_by_player, owned_any = set(), set()
    pending = []
    for src, sc in scripts:
        joiner = Joiner(src, place, cat)
        spath, side = _j(src["path"]), _side(src)
        for k, t in enumerate(sc.toks):
            if t.kind != "name" or t.text not in ("SetNetworkOwner", "SetNetworkOwnershipAuto") \
                    or not sc.is_(k - 1, ":", "op") or not sc.is_(k + 1, "(", "op"):
                continue
            _s, chain = sc.chain_back(k - 2)
            close = sc.match_paren(k + 1)
            arg = " ".join(x.text for x in sc.toks[k + 2:close]).strip()
            rows, how = joiner.at(chain or "", t.line) if chain else ([], None)
            calls.append({"script": spath, "line": t.line, "call": t.text, "target": chain, "arg": arg or None,
                          "joined": [_j(r["path"]) for r in rows][:20], "joinedBy": how})
            ex = {"script": spath, "line": t.line}
            if side == "client":
                _f(findings, "owner-call-on-client", None, rows[0]["path"] if rows else spath, "%s line %d calls %s "
                   "from a client script: only the server may, it errors" % (spath, t.line, t.text),
                   "call it from a server Script", **ex)
            for r in rows:
                if t.text == "SetNetworkOwner" and side != "client":
                    owned_any.add(tuple(r["path"]))
                    if arg and arg != "nil":
                        owned_by_player.add(tuple(r["path"]))
                if not _is_part(cat, r):
                    if cat.classes.get(r["className"]) and (cat.is_a(r["className"], "Model")
                                                            or r["className"] == "Folder"):
                        _f(findings, "owner-on-model", None, r["path"], "%s line %d calls %s on a %s: it is a "
                           "BasePart's method" % (spath, t.line, t.text, r["className"]), "call it on the model's "
                           "PrimaryPart (or each assembly's root part)", **ex)
                    continue
                if r["props"].get("Anchored") is True:
                    _f(findings, "owner-on-anchored", None, r["path"], "%s line %d calls %s on an Anchored part: it "
                       "errors (anchored parts have no owner)" % (spath, t.line, t.text), "unanchor it first, or drop "
                       "the call", **ex)
                if t.text == "SetNetworkOwnershipAuto":
                    _f(findings, "owner-auto", "info", r["path"], "%s line %d gives it back to Roblox's choice: the "
                       "nearest player simulates it" % (spath, t.line), "leave it if that is meant", **ex)
        for ln, code, _b in joiner.lines:
            for rx in (_MOVE_SET, _MOVE_CALL):
                for m in rx.finditer(code):
                    rows, how = joiner.at(m.group(1), ln)
                    rows = [r for r in rows if _is_part(cat, r) or (cat.classes.get(r["className"])
                                                                    and cat.is_a(r["className"], "Model"))]
                    for r in rows:
                        moves.append({"script": spath, "line": ln, "path": _j(r["path"]), "how": m.group(2),
                                      "side": side, "joinedBy": how})
                        pending.append((r, src, spath, side, ln, m.group(2)))
    seen = set()
    for r, src, spath, side, ln, how in pending:
        key = (tuple(r["path"]), spath, ln)
        if key in seen:
            continue
        seen.add(key)
        anch = _anchored(place, cat, r)
        ps = {tuple(p["path"]) for p in _parts_of(place, cat, r)} | {tuple(r["path"])}
        ex = {"script": spath, "line": ln}
        if side == "client":
            if anch is True:
                _f(findings, "client-moves-anchored", "info", r["path"], "%s line %d moves this Anchored part from a "
                   "client script: no other player sees it" % (spath, ln), "right for a client-only effect; move it "
                   "on the server when everyone must see it", **ex)
            elif anch is False and not (ps & owned_by_player):
                _f(findings, "client-moves-unowned", "warn", r["path"], "%s line %d moves this unanchored part from a "
                   "client script and no server script gives that player ownership: the move shows on one screen "
                   "unless Roblox happened to hand it the part" % (spath, ln), "on the server, part:SetNetworkOwner"
                   "(player) for the player who drives it, or move it on the server", **ex)
        elif side == "server" and how in PHYSICS_MOVES and anch is False and not (ps & owned_any):
            _f(findings, "server-push-auto", "warn", r["path"], "%s line %d pushes this unanchored part (%s) on the "
               "server and nothing sets its owner: a nearby player's client may simulate it and override the push" % (
                   spath, ln, how), "part:SetNetworkOwner(nil) on the server before pushing it", **ex)
    out = A2._answer("rbx_ownership_audit", place, findings, len(calls) + len(seen), "ownership call or moving line "
                     "joined to a part", {"calls": calls, "moves": moves[:500], "scripts": len(sources)})
    if bad:
        out["unreadable"] = bad
    return out


# ================================================================ rbx_seat_audit
DRIVE_WORDS = re.compile(r"\b(ThrottleFloat|SteerFloat|Throttle|Steer)\b")


@_tool
def rbx_seat_audit(root: Any = "game", file: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: an audit of a place's Seats and VehicleSeats. Findings by path, each with kind, severity, why and fix: seat-disabled (Disabled true, info: nobody sits), seat-decor-sittable (a Seat not Disabled, CanTouch true, that is invisible - Transparency 1 - or inside a model or folder named like decor, detail, props, trim, foliage, vfx or effect, warn: a player brushing past is sat down), seat-walk-through (CanCollide false, CanTouch true and not Disabled, info: walking through it sits a player), seat-inside-geometry (a CanCollide part other than the seat's own children fills the point 1 or 2.5 studs above the seat's top centre, where a sitter's body goes: the sitter is stuck in it), vehicleseat-anchored (Anchored true, warn: the vehicle cannot move), vehicleseat-no-power (MaxSpeed or Torque 0, info), vehicleseat-no-drive (no script inside the seat's model - or, when the model holds none, no script naming the model - reads Throttle, ThrottleFloat, Steer or SteerFloat, warn: a driver sits and nothing moves, unless the vehicle uses legacy motor hinges) and vehicleseat-occupant-unhandled (the scripts that drive it never read Occupant, warn: nothing reacts to the driver getting in or out - a vehicle keeps its last throttle and nobody is given or loses control). seats lists each with its class, model and drive scripts. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many of Disabled, MaxSpeed, Torque and each part's CFrame, Size, Anchored, CanCollide, CanTouch and Transparency); the scripts the same way (script_scan, or the file's), at most max_scripts (1-20000, default 5000). ok false on seat-inside-geometry, and when no Seat or VehicleSeat is read. Static (cannotSee): a seat a script makes or disables at run time, and an occupant in play, are not read. Read only."
    want = {"Seat": ["Disabled"], "VehicleSeat": ["Disabled", "MaxSpeed", "Torque"], "BasePart": PART_PROPS}
    cat, place, sources, refusal = _load(root, file, max_scripts, want)
    if refusal:
        return refusal
    seats = [r for r in place.rows if r["className"] in ("Seat", "VehicleSeat")]
    findings, listed = [], []
    for s in seats:
        p = s["props"]
        on = p.get("Disabled") is not True
        model = None
        for n in range(len(s["path"]) - 1, 0, -1):
            a = place.by.get(tuple(s["path"][:n]))
            if a is not None and a["className"] == "Model":
                model = a
                break
        row = {"path": _j(s["path"]), "className": s["className"], "model": _j(model["path"]) if model else None}
        listed.append(row)
        if not on:
            _f(findings, "seat-disabled", "info", s["path"], "Disabled true: nobody sits here", "set Disabled false, or "
               "say what turns it on")
        if s["className"] == "Seat" and on and p.get("CanTouch") is not False:
            decor = any(A2.DECOR_NAMES.search(x) for x in s["path"][1:-1])
            invisible = _num(p.get("Transparency")) and p["Transparency"] >= 0.999
            if decor or invisible:
                _f(findings, "seat-decor-sittable", "warn", s["path"], "a %s seat that sits whoever touches it" % (
                   "invisible" if invisible else "decorative"), "set Disabled true (or CanTouch false) on a seat "
                   "that is only for looks")
            if p.get("CanCollide") is False:
                _f(findings, "seat-walk-through", "info", s["path"], "CanCollide false with CanTouch true: walking "
                   "through it sits a player", "set CanCollide true, or Disabled true")
        skip = {tuple(s["path"])} | {tuple(d["path"]) for d in place.descendants(s)}
        for h in (1.0, 2.5):
            pt = _top_point(s, h)
            hit = _solid_at(place, cat, pt, skip) if pt is not None else None
            if hit is not None:
                _f(findings, "seat-inside-geometry", None, s["path"], "%s fills the space %s studs above its top, where "
                   "a sitter's body goes" % (_j(hit["path"]), _r(h)), "move the seat or the part",
                   other=_j(hit["path"]))
                break
        if s["className"] != "VehicleSeat":
            continue
        if p.get("Anchored") is True:
            _f(findings, "vehicleseat-anchored", "warn", s["path"], "Anchored true: the vehicle cannot move",
               "unanchor it and weld it to the chassis")
        if (_num(p.get("MaxSpeed")) and p["MaxSpeed"] <= 0) or (_num(p.get("Torque")) and p["Torque"] <= 0):
            _f(findings, "vehicleseat-no-power", "info", s["path"], "MaxSpeed %s, Torque %s: the seat's own drive "
               "does nothing" % (_r(p.get("MaxSpeed")), _r(p.get("Torque"))), "set them, or drive it by script")
        owner = model["path"] if model else s["path"]
        # the scripts inside the vehicle's model first; only when it holds none, the scripts naming the model
        within = [x for x in sources if [str(y) for y in x["path"]][:len(owner)] == list(owner)]
        drive = [x for x in (within or [x for x in sources if _mentions(x, owner)])
                 if DRIVE_WORDS.search(x.get("source") or "")]
        row["driveScripts"] = [_j(x["path"]) for x in drive]
        if on and not drive:
            _f(findings, "vehicleseat-no-drive", "warn", s["path"], "no script inside its model or naming it reads "
               "Throttle or Steer: a driver sits and nothing moves", "add a drive script (rbx_vehicle_build makes one)")
        elif drive and not any(re.search(r"\bOccupant\b", x.get("source") or "") for x in drive):
            _f(findings, "vehicleseat-occupant-unhandled", "warn", s["path"], "its drive script(s) %s never read "
               "Occupant: nothing reacts to the driver getting in or out" % ", ".join(row["driveScripts"]),
               "connect GetPropertyChangedSignal(\"Occupant\"): give the driver ownership, stop the motors when empty")
    return A2._answer("rbx_seat_audit", place, findings, len(seats), "Seat or VehicleSeat",
                      {"seats": listed, "scripts": len(sources)})


# ================================================================ rbx_sound_zone (a writer)
FADER = "SoundZoneFader"
FADER_MARK = "-- MifBridge rbx_sound_zone"
_FADER_SRC = FADER_MARK + """: fades between ambient sound zones by the character's position (made by MifBridge)
local CollectionService = game:GetService("CollectionService")
local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local SoundService = game:GetService("SoundService")
local TAG = %(tag)s
local FADE = %(fade)s
local player = Players.LocalPlayer
local bank = Instance.new("Folder")
bank.Name = "MifSoundZones"
bank.Parent = SoundService
local zones = {}

local function add(part)
	if zones[part] or not part:IsA("BasePart") then
		return
	end
	local template = part:FindFirstChildWhichIsA("Sound")
	if not template then
		return
	end
	local sound = template:Clone()
	sound.Name = part.Name
	sound.Volume = 0
	sound.Looped = true
	sound.Parent = bank
	zones[part] = { sound = sound, target = template.Volume }
end

local function remove(part)
	local z = zones[part]
	if z then
		z.sound:Destroy()
		zones[part] = nil
	end
end

for _, part in CollectionService:GetTagged(TAG) do
	add(part)
end
CollectionService:GetInstanceAddedSignal(TAG):Connect(add)
CollectionService:GetInstanceRemovedSignal(TAG):Connect(remove)

local function inside(part, pos)
	local q = part.CFrame:PointToObjectSpace(pos)
	local h = part.Size / 2
	local shape = part:IsA("Part") and part.Shape or Enum.PartType.Block
	if shape == Enum.PartType.Ball then
		return q.Magnitude <= math.min(h.X, h.Y, h.Z)
	elseif shape == Enum.PartType.Cylinder then
		return math.abs(q.X) <= h.X and math.sqrt(q.Y * q.Y + q.Z * q.Z) <= math.min(h.Y, h.Z)
	end
	return math.abs(q.X) <= h.X and math.abs(q.Y) <= h.Y and math.abs(q.Z) <= h.Z
end

-- the smallest zone holding the character wins, so a cave inside a forest plays the cave
RunService.Heartbeat:Connect(function(dt)
	local character = player.Character
	local root = character and character:FindFirstChild("HumanoidRootPart")
	local best, bestSize = nil, math.huge
	if root then
		for part in zones do
			if part.Parent and inside(part, root.Position) then
				local size = part.Size.X * part.Size.Y * part.Size.Z
				if size < bestSize then
					best, bestSize = part, size
				end
			end
		end
	end
	for part, z in zones do
		local want = (part == best) and z.target or 0
		local step = (FADE > 0) and (z.target * dt / FADE) or math.huge
		local v = z.sound.Volume
		if v < want then
			v = math.min(want, v + step)
		elseif v > want then
			v = math.max(want, v - step)
		end
		z.sound.Volume = v
		if v > 0 and not z.sound.Playing then
			z.sound:Play()
		elseif v <= 0 and z.sound.Playing then
			z.sound:Stop()
		end
	end
end)
"""


def fader_source(tag, fade):
    """The client fader's Luau for a tag and a fade time (seconds)."""
    return _FADER_SRC % {"tag": '"%s"' % tag.replace("\\", "\\\\").replace('"', '\\"'), "fade": repr(float(fade))}


def _sound_id(x):
    if isinstance(x, int) and not isinstance(x, bool) and x > 0:
        return "rbxassetid://%d" % x
    if isinstance(x, str) and re.match(r"^(rbxassetid://\d+|rbxasset://\S+)$", x.strip()):
        return x.strip()
    return None


def _zone_size(z):
    s = z["size"]
    return s[0] * s[1] * s[2]


@_tool
def rbx_sound_zone(zones: list, folder: Any = "Workspace.MifScratch.SoundZones", tag: str = "SoundZone",
                   fade: float = 1.5, points: list = None, replace: bool = False) -> dict:
    "Roblox Studio: ambient sound zones - a forest, a cave, a shop - as tagged Parts each holding a Sound, and one client script that fades between them by where the character stands, made in one undo step (the plugin's batch: one recording, all or nothing). zones is a list of 1-50 {name, position [x, y, z] or cframe {position, rotation}, size [x, y, z], shape? Block (default), Ball or Cylinder, sound_id (an asset id number, or an rbxassetid:// or rbxasset:// content id), volume? 0-10 (default 0.5)}; each becomes a Part named name under folder (default Workspace.MifScratch.SoundZones, made when missing) with Anchored true, CanCollide, CanTouch and CanQuery false, CastShadow false, Transparency 1 and the CollectionService tag tag (default SoundZone), holding a Sound named Ambient (SoundId, Volume volume, Looped true, Playing false: the template, silent on the server). Beside them a Script named SoundZoneFader with RunContext Client (it runs on each client where it is, under Workspace) made with its Source in the create, so the source is in the same undo step: it clones each tagged zone's Sound into SoundService (not positional) at volume 0, follows zones added and removed by tag, and each frame raises the sound of the smallest zone holding the character's HumanoidRootPart (by the part's own shape) to its volume and lowers every other one to 0, over fade seconds (0-10, default 1.5; 0 switches at once), playing a sound while it is heard and stopping it at 0. The script is compiled before anything is sent. A zone whose name is already in folder is refused unless replace is true, which removes the old one in the same step; a SoundZoneFader MifBridge wrote (its first line is the marker) is replaced, one it did not write is refused. Read back: every zone's CFrame, Size, Shape, Anchored, CanCollide, CanTouch, CanQuery, Transparency and tags, each Sound's SoundId, Volume, Looped and Playing, and the script's RunContext and its source by sha256. points ([x, y, z] or {name, position}, up to 500) answers for each the zones it is inside and the one heard there (the smallest, as the script picks). Nothing is played in Studio. Writes outside Workspace.MifScratch: Full mode, or MifBridge's own scratch place."
    from mif_roblox import domain_geo as G
    from mif_roblox import domain_level as DL
    from mif_roblox import domain_space as DS
    from mif_roblox import domain_ui_physics as DU
    from mif_roblox import luau_syntax as LS
    T = _T()
    if not isinstance(zones, list) or not 1 <= len(zones) <= 50:
        return _no("zones is a list of 1-50 {name, position | cframe, size, shape?, sound_id, volume?}")
    plain, sounds = [], []
    for i, z in enumerate(zones):
        if not isinstance(z, dict) or set(z) - {"name", "position", "cframe", "size", "shape", "sound_id", "volume"}:
            return _no("zone %d is {name, position | cframe, size, shape?, sound_id, volume?}" % (i + 1))
        sid = _sound_id(z.get("sound_id"))
        if sid is None:
            return _no("zone %d: sound_id is an asset id number or an rbxassetid:// content id" % (i + 1))
        vol = z.get("volume", 0.5)
        if not _num(vol) or not 0 < vol <= 10:
            return _no("zone %d: volume is above 0 and at most 10" % (i + 1))
        plain.append({k: v for k, v in z.items() if k not in ("sound_id", "volume")})
        sounds.append((sid, float(vol)))
    bad = DS._zone_check(plain)
    if bad:
        return bad
    if any(z["name"] == FADER for z in plain):
        return _no("%s is the fader script's name: give the zone another" % FADER)
    if not isinstance(tag, str) or not re.match(r"^[A-Za-z0-9_ -]{1,60}$", tag):
        return _no("tag is a CollectionService tag name: 1-60 letters, digits, space, - or _")
    if not _num(fade) or not 0 <= fade <= 10:
        return _no("fade is 0-10 seconds")
    if not isinstance(replace, bool):
        return _no("replace is true or false")
    pts, bad = DS._points(points)
    if bad:
        return bad
    fparts = V.split_path(folder)
    if not fparts or len(fparts) < 2 or fparts[0] != "Workspace":
        return _no("folder is a path under Workspace", refusedRule="type")
    src = fader_source(tag, fade)
    bad = LS.refusal(V.join_path(fparts + [FADER]), src)
    if bad:
        return dict(bad, error="the fader template does not compile: %s" % bad.get("error"))
    gate = DL._write_gate([fparts], "rbx_sound_zone")
    if gate:
        return gate
    cat = T._catalog()[0]
    plan, have = [], []
    if DU._exists(fparts):
        have = list(DU._children(fparts))
    else:
        if not DU._exists(fparts[:-1]):
            return _no("%s does not exist" % V.join_path(fparts[:-1]), refusedRule="not-found")
        plan.append({"op": "create", "args": {"className": "Folder", "parent": fparts[:-1], "name": fparts[-1],
                                              "props": {}, "tags": []}})
    taken = [z["name"] for z in plain if z["name"] in have]
    if taken and not replace:
        return _no("%s already in %s: replace true makes them again" % (", ".join(taken[:10]), V.join_path(fparts)),
                   refusedRule="exists")
    for nm in taken + ([FADER] if FADER in have else []):
        if have.count(nm) > 1:
            return _no("%s has %d children named %s" % (V.join_path(fparts), have.count(nm), nm))
    fader_was = FADER in have
    if fader_was:
        sr = T.rbx_script_read(V.join_path(fparts + [FADER]))
        if not (sr.get("ok") and isinstance(sr.get("source"), str) and sr["source"].startswith(FADER_MARK)):
            return _no("%s is there and MifBridge did not write it: remove it with rbx_destroy first" %
                       V.join_path(fparts + [FADER]), refusedRule="exists")
    for nm in taken + ([FADER] if fader_was else []):
        plan.append({"op": "destroy", "args": {"target": fparts + [nm]}})
    want = []
    for z, (sid, vol) in zip(plain, sounds):
        cf = G._cf(z["cframe"]) if "cframe" in z else {"position": list(z["position"]), "rotation": list(G.IDENT)}
        shape = z.get("shape", "Block")
        wire, err = T._encode_props(cat, "Part", {"Anchored": True, "CanCollide": False, "CanTouch": False,
                                                  "CanQuery": False, "CastShadow": False, "Transparency": 1,
                                                  "Shape": shape, "Size": list(z["size"])})
        if err:
            return err
        wire["CFrame"] = G._wcf(cf)
        swire, err = T._encode_props(cat, "Sound", {"SoundId": sid, "Volume": vol, "Looped": True, "Playing": False})
        if err:
            return err
        path = fparts + [z["name"]]
        plan.append({"op": "create", "args": {"className": "Part", "parent": fparts, "name": z["name"], "props": wire,
                                              "tags": [tag]}})
        plan.append({"op": "create", "args": {"className": "Sound", "parent": path, "name": "Ambient", "props": swire,
                                              "tags": []}})
        want.append({"name": z["name"], "path": path, "wire": wire, "swire": swire, "cframe": cf, "shape": shape,
                     "size": list(z["size"]), "soundId": sid, "volume": vol})
    rc, err = T._encode_props(cat, "Script", {"RunContext": "Client"})
    if err:
        return err
    plan.append({"op": "create", "args": {"className": "Script", "parent": fparts, "name": FADER,
                                          "props": dict(rc, Source=src), "tags": []}})
    r = DL._batch(plan)
    if not r.get("ok"):
        return DL._batch_failed(r, "the sound zones")
    rows, route = G._many([{"target": w["path"], "props": ["CFrame", "Size", "Shape", "Anchored", "CanCollide",
                                                           "CanTouch", "CanQuery", "Transparency"],
                            "calls": [{"method": "GetTags", "args": []}]} for w in want]
                          + [{"target": w["path"] + ["Ambient"], "props": ["SoundId", "Volume", "Looped", "Playing"]}
                             for w in want]
                          + [{"target": fparts + [FADER], "props": ["RunContext"]}])
    if rows is None:
        return dict(route, ok=False, verified=False, undoSteps=1, error="made, and the read-back failed: %s" %
                    route.get("error"))
    mismatch = []
    n = len(want)
    for w, row, srow in zip(want, rows[:n], rows[n:2 * n]):
        vals = row.get("values") or {}
        if row.get("error") is not None or srow.get("error") is not None:
            mismatch.append({"zone": w["name"], "error": row.get("error") or srow.get("error")})
            continue
        got_tags = V.decode(((row.get("returns") or [[None]])[0] or [None])[0]) or []
        for k in ("CFrame", "Size", "Shape", "Anchored", "CanCollide", "CanTouch", "CanQuery", "Transparency"):
            if not V.same(w["wire"][k], vals.get(k)):
                mismatch.append({"zone": w["name"], "property": k, "sent": V.decode(w["wire"][k]),
                                 "readBack": V.decode(vals.get(k))})
        if tag not in got_tags:
            mismatch.append({"zone": w["name"], "property": "tags", "sent": [tag], "readBack": got_tags})
        svals = srow.get("values") or {}
        for k in ("SoundId", "Volume", "Looped", "Playing"):
            if not V.same(w["swire"][k], svals.get(k)):
                mismatch.append({"zone": w["name"] + ".Ambient", "property": k, "sent": V.decode(w["swire"][k]),
                                 "readBack": V.decode(svals.get(k))})
    frc = V.decode((rows[2 * n].get("values") or {}).get("RunContext"))
    frc = str(frc.get("v") if isinstance(frc, dict) else frc or "").rsplit(".", 1)[-1]
    sr = T.rbx_script_read(V.join_path(fparts + [FADER]))
    sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    script = {"path": V.join_path(fparts + [FADER]), "runContext": frc, "sha256": sr.get("sha256"),
              "verified": sr.get("sha256") == sha and frc == "Client", "replaced": fader_was}
    if not script["verified"]:
        mismatch.append({"zone": FADER, "property": "RunContext and Source", "sent": ["Client", sha],
                         "readBack": [frc, sr.get("sha256")]})
    point_rows = []
    for p in pts:
        ins = [w for w in want if DS.inside(p["position"], w["cframe"], w["size"], w["shape"])]
        heard = min(ins, key=_zone_size)["name"] if ins else None
        point_rows.append({"name": p["name"], "position": p["position"], "zones": [w["name"] for w in ins],
                           "heard": heard})
    ok = not mismatch
    out = {"ok": ok, "verified": ok, "ran": True, "folder": V.join_path(fparts), "tag": tag, "fade": float(fade),
           "made": len(want), "replaced": taken, "undoSteps": 1, "script": script,
           "zones": [{"name": w["name"], "path": V.join_path(w["path"]), "shape": w["shape"], "soundId": w["soundId"],
                      "volume": w["volume"]} for w in want], "points": point_rows}
    if mismatch:
        out.update(mismatch=mismatch[:30], error="%d value(s) read back differing" % len(mismatch))
    return out

