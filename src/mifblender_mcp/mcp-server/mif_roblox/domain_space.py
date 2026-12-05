# Copyright 2026 Mifsopo. All Rights Reserved.
"""Spatial checks without a play test, over the generic plugin ops.

rbx_reachability samples the walkable area and asks PathfindingService, in edit mode, whether each sample can be
walked to from each spawn; rbx_camera_clearance casts a third-person camera's boom at named spots the way Roblox's
popper judges an occluder; rbx_zone_set makes zone volumes (Parts tagged for CollectionService) in one undo step with
an overlap report; rbx_lighting_sweep captures one view across ClockTime values and lighting presets inside a
cancelled undo group, Lighting read again after; rbx_screenshot_diff compares captures with baseline PNGs; and
rbx_anim_audit lists every animation id the place's scripts and Animation instances can play.

Nothing here talks to the plugin with an op of its own: casts, overlaps and path computes go through read_many
(PathfindingService's Path:ComputeAsync passes the plugin's read fence: measured on 0.748, RB3150), writes through the
plugin's batch op (one recording, all or nothing) and captures through rbx_screenshot.

NEVER RAISE: every failure is {"ok": False, ...}.
"""
import functools
import math
import os
import re
from typing import Any

from mif_roblox import domain_geo as G  # noqa: E402 - tools.py imports this module after these
from mif_roblox import domain_level as DL  # noqa: E402
from mif_roblox import domain_ui_physics as DU  # noqa: E402
from mif_roblox import tools as T  # noqa: E402
from mif_roblox import values as V  # noqa: E402

__all__ = []

SCRATCH = ["Workspace", "MifScratch"]
MAX_TREE = 5000              # parts read to find a root's box, spawns or zones
MAX_SAMPLES = 2500           # walkable samples one reachability run computes paths to
MAX_COMPUTES = 2000          # spawn x target path computes in one run (about 0.1 s each on 0.748, RB3150)
COMPUTE_CHUNK = 60           # path computes per read_many request (two items each)
FLOOR_TOL = 0.05             # studs: a column's next cast starts this far below the surface it hit
HEADROOM_LIFT = 0.05         # studs: a sample's headroom box starts this far over its surface (a thin part on it is seen)
DEFAULT_AGENT = {"AgentRadius": 2.0, "AgentHeight": 5.0, "AgentCanJump": True}   # PathfindingService's own defaults
ROOT_ABOVE_FLOOR = 3.0       # studs: an R15 HumanoidRootPart's centre over the floor (HipHeight 2 + half its 2-stud height)
HEAD_ABOVE_ROOT = 1.5        # studs: the camera's focus over the root part (Roblox's camera subject offset for a Humanoid)
HEAD_TOP = 5.5               # studs over the floor: the top of a default R15 character's head
POPPER_TRANSPARENCY = 0.25   # Roblox's popper ignores parts this transparent or more, CanCollide false ones and trusses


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


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _vec(x, n=3):
    return isinstance(x, (list, tuple)) and len(x) == n and all(_num(v) for v in x)


def _r(x, n=3):
    return G._r(x, n)


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _mul(a, k):
    return [x * k for x in a]


def _len(a):
    return math.sqrt(sum(x * x for x in a))


def _unit(a):
    n = _len(a)
    return [x / n for x in a] if n > 1e-9 else None


def _enum(x):
    """An enum read back (decoded 'Success', 'Enum.PathStatus.Success', or a wire EnumItem) as its item name."""
    if isinstance(x, dict):
        x = x.get("v") if x.get("$t") == "EnumItem" else x.get("name")
    return str(x).split(".")[-1] if x is not None else None


def _path_of(x):
    """A decoded instance (a dotted path string or a list) as a dotted path, or None."""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return V.join_path(x)
    if isinstance(x, dict) and x.get("$t") == "Instance":
        return V.join_path(x.get("path") or [])
    return None


def _hit(row, i=0):
    """The i-th call's first return in a read_many row, decoded: a RaycastResult as {instance, position, normal,
    distance} with lists, or None for no hit."""
    rets = row.get("returns") or []
    w = (rets[i] or [None])[0] if len(rets) > i and rets[i] else None
    if not isinstance(w, dict) or w.get("$t") == "nil":
        return None
    d = V.decode(w)
    if not isinstance(d, dict):
        return None
    pos, nrm = G._v3(w.get("position")), G._v3(w.get("normal"))
    if pos is None or not _num(d.get("distance")):
        return None
    return {"instance": _path_of(d.get("instance")), "position": pos, "normal": nrm or [0.0, 1.0, 0.0],
            "distance": float(d["distance"])}


def _found(row, i=0):
    """The i-th call's Instances return in a read_many row as dotted paths."""
    rets = row.get("returns") or []
    w = (rets[i] or [None])[0] if len(rets) > i and rets[i] else None
    out = []
    for x in G._items(w):
        p = _path_of(V.decode(x))
        if p:
            out.append(p)
    return out


def _params(kind, filter_type, paths, **kw):
    """A wire RaycastParams or OverlapParams, or raises _Refused."""
    v = dict({"filterType": filter_type, "filter": [V.join_path(p) if isinstance(p, list) else p for p in paths]}, **kw)
    w, why = V.encode(kind, v, T._catalog()[0].enums)
    if why:
        raise DU._Refused(_no(why, refusedRule="type"))
    return w


def _rows(items, what):
    """read_many over items (domain_geo._many); raises _Refused when the read or any row failed."""
    rows, route = G._many(items)
    if rows is None:
        raise DU._Refused(dict(route, ok=False, error="%s did not read: %s" % (what, route.get("error"))))
    for row in rows:
        if row.get("error") is not None:
            raise DU._Refused(_no("%s: a row failed: %s" % (what, row.get("error")), ran=True,
                                  refusedRule=row.get("refusedRule") or "failed"))
    return rows


def _target_paths(xs, what, lo=1, hi=200):
    paths, err = G._paths(xs, what, lo, hi)
    if err:
        raise DU._Refused(err)
    return paths


def _boxes_of(paths):
    """[{path, cframe, size, box, className}] for parts (ExtentsCFrame, ExtentsSize) and models (GetBoundingBox)."""
    cat = T._catalog()[0]
    classes, err = G._classes(paths)
    if err:
        raise DU._Refused(err)
    for p in paths:
        c = classes[tuple(p)]
        if not (cat.is_a(c, "BasePart") or cat.is_a(c, "Model")):
            raise DU._Refused(_no("%s is a %s: give parts or models" % (V.join_path(p), c), refusedRule="type"))
    boxes, err = DL._boxes(cat, paths, classes)
    if err:
        raise DU._Refused(err)
    return [dict(b, path=V.join_path(p), className=classes[tuple(p)]) for p, b in zip(paths, boxes)]


def _parts_under(root, class_name="BasePart", limit=MAX_TREE):
    """Every instance of class_name under root (a path), as query matches."""
    rparts = V.split_path(root)
    if not rparts:
        raise DU._Refused(_no("root is a path", refusedRule="type"))
    if not DU._exists(rparts):
        raise DU._Refused(_no("%s does not exist" % V.join_path(rparts), refusedRule="not-found"))
    ms, total, err = DL._query_all(rparts, limit, class_name)
    if err:
        raise DU._Refused(err)
    if total is not None and total > limit:
        raise DU._Refused(_no("more than %d %s under %s" % (limit, class_name, V.join_path(rparts)), refusedRule="too-many"))
    return ms


# ---------------------------------------------------------------- the agent
def agent_from(character=None, agent=None):
    """(agent parameters for CreatePath, where each came from, max slope in degrees). character is a rig Model with a
    Humanoid: its box gives AgentRadius (half the larger of X and Z) and AgentHeight, its Humanoid AgentCanJump (a jump
    above 0) and MaxSlopeAngle. Without it: PathfindingService's defaults, and StarterPlayer's jump for AgentCanJump.
    agent overrides any key."""
    out, src, slope = dict(DEFAULT_AGENT), {k: "PathfindingService default" for k in DEFAULT_AGENT}, 89.0
    slope_src = "Humanoid default"
    if character is not None:
        cp = V.split_path(character)
        if not cp:
            raise DU._Refused(_no("character is the path of a rig Model", refusedRule="type"))
        b = _boxes_of([cp])[0]
        if b["className"] != "Model":
            raise DU._Refused(_no("character is a rig Model, got a %s" % b["className"], refusedRule="type"))
        hum = None
        for m in _parts_under(character, "Humanoid", 50):
            hum = DL._reach(m)
            break
        if hum is None:
            raise DU._Refused(_no("%s has no Humanoid" % V.join_path(cp), refusedRule="type"))
        hv = _rows([{"target": hum, "props": ["UseJumpPower", "JumpPower", "JumpHeight", "MaxSlopeAngle"]}],
                   "the Humanoid")[0].get("values") or {}
        jump = V.decode(hv.get("JumpPower")) if V.decode(hv.get("UseJumpPower")) else V.decode(hv.get("JumpHeight"))
        out.update(AgentRadius=round(max(b["size"][0], b["size"][2]) / 2, 3), AgentHeight=round(b["size"][1], 3),
                   AgentCanJump=bool(_num(jump) and jump > 0))
        src.update(AgentRadius="half the larger of the character's box X and Z", AgentHeight="the character's box Y",
                   AgentCanJump="its Humanoid's %s" % ("JumpPower" if V.decode(hv.get("UseJumpPower")) else "JumpHeight"))
        if _num(V.decode(hv.get("MaxSlopeAngle"))):
            slope, slope_src = float(V.decode(hv.get("MaxSlopeAngle"))), "its Humanoid's MaxSlopeAngle"
    else:
        sp = T._rbx("get_props", target=["StarterPlayer"], props=["CharacterUseJumpPower", "CharacterJumpPower",
                                                                  "CharacterJumpHeight", "CharacterMaxSlopeAngle"])
        if sp.get("ok"):
            v = {k: V.decode(x) for k, x in (sp.get("values") or {}).items()}
            jump = v.get("CharacterJumpPower") if v.get("CharacterUseJumpPower") else v.get("CharacterJumpHeight")
            if _num(jump):
                out["AgentCanJump"], src["AgentCanJump"] = jump > 0, "StarterPlayer's character jump"
            if _num(v.get("CharacterMaxSlopeAngle")):
                slope, slope_src = float(v["CharacterMaxSlopeAngle"]), "StarterPlayer.CharacterMaxSlopeAngle"
    for k, v in (agent or {}).items():
        out[k], src[k] = v, "given"
    return out, dict(src, MaxSlopeAngle=slope_src), slope


def _agent_check(agent):
    if agent is None:
        return None
    if not isinstance(agent, dict):
        return _no("agent is an object of CreatePath parameters")
    for k, v in agent.items():
        kind = DU._AGENT_KEYS.get(k)
        ok = (kind == "num" and _num(v) and v > 0) or (kind == "bool" and isinstance(v, bool)) or (
            kind == "costs" and isinstance(v, dict) and all(isinstance(a, str) and (_num(b) or b == "inf")
                                                            for a, b in v.items()))
        if not ok:
            return _no("agent %s: keys are %s (Costs an object of label to number, or \"inf\")" % (
                k, ", ".join(DU._AGENT_KEYS)))
    return None


class _Path:
    """One PathfindingService Path for a whole run (CreatePath is sent as a read: the Path lives outside the place, as
    rbx_path does), released after."""

    def __init__(self, agent):
        self.agent, self.handle = agent, None

    def __enter__(self):
        a = dict(self.agent)
        if isinstance(a.get("Costs"), dict):
            a["Costs"] = {k: (math.inf if v == "inf" else v) for k, v in a["Costs"].items()}
        w, why = V.encode("Dictionary", a)
        if why:
            raise DU._Refused(_no(why, refusedRule="type"))
        made = T._rbx("call", target=["PathfindingService"], method="CreatePath", args=[w], argc=1, readOnly=True,
                      yields=False, callTimeout=30, timeout=45)
        ret = V.decode((made.get("returns") or [None])[0]) if made.get("ok") else None
        self.handle = ret.get("handle") if isinstance(ret, dict) else None
        if not self.handle:
            raise DU._Refused(dict(made, ok=False, step="CreatePath",
                                   error=made.get("error") or "CreatePath returned %r" % (ret,)))
        return self

    def statuses(self, pairs):
        """[status] for each (start, finish): Path:ComputeAsync then Path.Status, in read_many chunks."""
        out = []
        for i in range(0, len(pairs), COMPUTE_CHUNK):
            items = []
            for s, f in pairs[i:i + COMPUTE_CHUNK]:
                items.append({"target": {"handle": self.handle}, "props": [],
                              "calls": [{"method": "ComputeAsync", "args": [G._wv3(s), G._wv3(f)], "argc": 2}]})
                items.append({"target": {"handle": self.handle}, "props": ["Status"], "calls": []})
            r = T._rbx("read_many", items=items, timeout=300)
            if not r.get("ok"):
                raise DU._Refused(dict(r, ok=False, step="ComputeAsync", error="the path computes failed: %s" % r.get(
                    "error")))
            got = r.get("items") or []
            if len(got) != len(items):
                raise DU._Refused(_no("read_many answered %d rows for %d items" % (len(got), len(items)), ran=True))
            for j in range(0, len(got), 2):
                comp, st = G._many_row(got[j]), G._many_row(got[j + 1])
                if comp.get("error") is not None:
                    out.append("ComputeFailed: %s" % comp.get("error"))
                elif st.get("error") is not None:
                    out.append("StatusUnread: %s" % st.get("error"))
                else:
                    out.append(_enum(V.decode((st.get("values") or {}).get("Status"))))
        return out

    def __exit__(self, *exc):
        if self.handle:
            T.rbx_release_handle(self.handle)
        return False


# ---------------------------------------------------------------- rbx_reachability
def grid_columns(lo, hi, step):
    """(x, z, i, k) cell centres of a step grid over the box's footprint."""
    nx, nz = max(1, int(math.floor((hi[0] - lo[0]) / step))), max(1, int(math.floor((hi[2] - lo[2]) / step)))
    ox, oz = lo[0] + ((hi[0] - lo[0]) - (nx - 1) * step) / 2, lo[2] + ((hi[2] - lo[2]) - (nz - 1) * step) / 2
    return [(ox + i * step, oz + k * step, i, k) for i in range(nx) for k in range(nz)]


def pockets(samples, rise):
    """Group samples ({i, k, y}) into pockets: grid neighbours (8-way) whose heights differ by rise studs or less."""
    parent = list(range(len(samples)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    at = {}
    for n, s in enumerate(samples):
        at.setdefault((s["i"], s["k"]), []).append(n)
    for n, s in enumerate(samples):
        for di in (-1, 0, 1):
            for dk in (-1, 0, 1):
                for m in at.get((s["i"] + di, s["k"] + dk), []):
                    if m != n and abs(samples[m]["y"] - s["y"]) <= rise:
                        parent[find(m)] = find(n)
    groups = {}
    for n in range(len(samples)):
        groups.setdefault(find(n), []).append(samples[n])
    return sorted(groups.values(), key=lambda g: -len(g))


def _area_box(area, root):
    if (area is None) == (root is None):
        raise DU._Refused(_no("give area {min, max} or root, one of them"))
    if area is not None:
        if not isinstance(area, dict) or not _vec(area.get("min")) or not _vec(area.get("max")) or set(area) - {"min", "max"}:
            raise DU._Refused(_no("area is {min: [x, y, z], max: [x, y, z]}"))
        lo, hi = [min(a, b) for a, b in zip(area["min"], area["max"])], [max(a, b) for a, b in zip(area["min"], area["max"])]
        return lo, hi, "area"
    ms = _parts_under(root)
    if not ms:
        raise DU._Refused(_no("no part under %s: nothing to sample" % root))
    rows = _rows([{"target": DL._reach(m), "props": ["ExtentsCFrame", "ExtentsSize"]} for m in ms], "the parts under root")
    boxes = []
    for row in rows:
        cf, sz = G._cf((row.get("values") or {}).get("ExtentsCFrame")), G._v3((row.get("values") or {}).get("ExtentsSize"))
        if cf and sz:
            boxes.append(G.aabb(cf, sz))
    lo, hi = G._box_union(boxes)
    return lo, hi, "the parts under %s" % root


def _spawn_points(spawns, ignore):
    """[{name, top, path?}] for spawns (paths of parts, or [x, y, z] points), or every SpawnLocation under Workspace."""
    if spawns is None:
        ms = _parts_under("Workspace", "SpawnLocation", 200)
        if not ms:
            raise DU._Refused(_no("no SpawnLocation under Workspace: give spawns (paths or [x, y, z] points)", ran=True))
        spawns = [V.join_path(DL._reach(m)) for m in ms]
    if not isinstance(spawns, list) or not 1 <= len(spawns) <= 50:
        raise DU._Refused(_no("spawns is a list of 1-50 paths or [x, y, z] points"))
    out = []
    paths = [s for s in spawns if not _vec(s)]
    boxes = {b["path"]: b for b in _boxes_of(_target_paths(paths, "spawns", 1, 50))} if paths else {}
    for s in spawns:
        if _vec(s):
            out.append({"name": "point %s" % _r(list(s)), "point": list(s)})
        else:
            b = boxes[V.join_path(V.split_path(s))]
            lo, hi = b["box"]
            out.append({"name": b["path"], "path": b["path"], "top": [(lo[0] + hi[0]) / 2, hi[1], (lo[2] + hi[2]) / 2]})
    points = [o for o in out if "point" in o]
    if points:
        rp = _params("RaycastParams", "Exclude", ignore, respectCanCollide=True, ignoreWater=True)
        rows = _rows([{"target": ["Workspace"], "calls": [{"method": "Raycast", "args": [
            G._wv3(o["point"]), G._wv3([0, -200, 0]), rp]}]} for o in points], "the spawn points' floor casts")
        for o, row in zip(points, rows):
            h = _hit(row)
            if h is None:
                raise DU._Refused(_no("nothing under the spawn point %s within 200 studs" % _r(o["point"]), ran=True))
            o["top"] = h["position"]
    return out


@_tool
def rbx_reachability(area: dict = None, root: Any = None, spawns: list = None, step: float = 4.0, levels: int = 2,
                     objectives: list = None, character: Any = None, agent: dict = None, ignore: list = None,
                     min_pocket: int = 2) -> dict:
    "Roblox Studio: where a character can walk to, with no play test. The walkable area of area {min, max} (a world box) or of root (the box of every part under a path) is sampled on a step-stud grid (default 4): each column is cast straight down (`WorldRoot:Raycast`, CanCollide respected, water ignored) and every surface hit, up to levels deep (default 2: a roof and the floor under it), whose normal is within the slope limit (the Humanoid's MaxSlopeAngle) and that has the agent's height of headroom (`WorldRoot:GetPartBoundsInBox`) is a sample. From each spawn (spawns: paths of parts, whose top centre is the start, or [x, y, z] points dropped onto the floor; default every SpawnLocation under Workspace) one PathfindingService Path (`PathfindingService:CreatePath` with the agent parameters) is computed to every sample (`Path:ComputeAsync`, then `Path.Status`) - measured on Studio 0.748 to answer in edit mode through read_many (RB3150). The agent: character (a rig Model) gives AgentRadius (half the larger of its box X and Z), AgentHeight (its box Y), AgentCanJump (its Humanoid's jump above 0) and the slope limit; without it PathfindingService's defaults (radius 2, height 5, can jump; StarterPlayer's character jump decides AgentCanJump); agent {AgentRadius, AgentHeight, AgentCanJump, AgentCanClimb, WaypointSpacing, Costs} overrides any (agentFrom says where each came from). Samples no spawn reaches are grouped into pockets (grid neighbours within the agent's height of each other); pockets of fewer than min_pocket samples (default 2) are counted as strays, not listed. A spawn is blocked when parts (ignore excluded) fill its standing box (2 x AgentRadius wide, AgentHeight tall, `WorldRoot:GetPartBoundsInBox`) or when every path from it fails to start (FailStartNotEmpty). objectives (paths of parts or models, or [x, y, z] points) are each computed from every spawn: the box's bottom centre is dropped onto the floor below. ignore (paths) is left out of every cast and overlap. Findings: spawn-blocked and objective-unreachable fail; pocket warns (a roof or a closed room may be meant to be out of reach). ok false on a finding that fails or when no sample is walkable: nothing sampled is not clean. cannotSee says what PathfindingService does not model (its jump is its own, not the Humanoid's JumpHeight; ladders only with AgentCanClimb). Read only: the Path lives outside the place and is released."
    for name, v, lo, hi in (("step", step, 0.5, 64), ("levels", levels, 1, 6), ("min_pocket", min_pocket, 1, 1000)):
        if not _num(v) or not lo <= v <= hi or (name != "step" and not isinstance(v, int)):
            return _no("%s is %s-%s" % (name, lo, hi))
    bad = _agent_check(agent)
    if bad:
        return bad
    ign = _target_paths(ignore, "ignore", 0, 200) if ignore is not None else []
    lo, hi, area_from = _area_box(area, root)
    cols = grid_columns(lo, hi, step)
    if len(cols) > MAX_SAMPLES:
        return _no("a %g-stud grid over %s x %s studs is %d columns, past %d: give a larger step or a smaller area" % (
            step, _r(hi[0] - lo[0]), _r(hi[2] - lo[2]), len(cols), MAX_SAMPLES), refusedRule="too-many")
    ag, ag_from, slope = agent_from(character, agent)
    spawn_pts = _spawn_points(spawns, ign)
    cos_slope = math.cos(math.radians(min(max(slope, 0.0), 89.9)))
    height = float(ag.get("AgentHeight") or 5.0)
    radius = float(ag.get("AgentRadius") or 2.0)
    rp = _params("RaycastParams", "Exclude", ign, respectCanCollide=True, ignoreWater=True)
    op_ = _params("OverlapParams", "Exclude", ign, respectCanCollide=True)
    # columns cast down level by level: each next cast starts just under the surface the last one hit, so the floor under
    # a roof is found (a cast never sees the part it starts inside)
    top_y = hi[1] + 1.0
    depth = (hi[1] - lo[1]) + 2.0
    samples, steep, covered = [], 0, 0
    active = [(c, top_y) for c in cols]
    for _level in range(levels):
        if not active:
            break
        rows = _rows([{"target": ["Workspace"], "calls": [{"method": "Raycast", "args": [
            G._wv3([c[0], y0, c[1]]), G._wv3([0, -(depth - (top_y - y0)), 0]), rp]}]} for c, y0 in active
            if depth - (top_y - y0) > 0.1], "the column casts")
        nxt = []
        live = [(c, y0) for c, y0 in active if depth - (top_y - y0) > 0.1]
        for (c, _y0), row in zip(live, rows):
            h = _hit(row)
            if h is None:
                continue
            nxt.append((c, h["position"][1] - FLOOR_TOL))
            if h["normal"][1] < cos_slope:
                steep += 1
                continue
            samples.append({"i": c[2], "k": c[3], "x": c[0], "z": c[1], "y": h["position"][1], "on": h["instance"]})
        active = nxt
    if samples:
        rows = _rows([{"target": ["Workspace"], "calls": [{"method": "GetPartBoundsInBox", "args": [
            G._wcf({"position": [s["x"], s["y"] + HEADROOM_LIFT + (height - HEADROOM_LIFT) / 2, s["z"]],
                    "rotation": G.IDENT}),
            G._wv3([1.0, height - HEADROOM_LIFT, 1.0]), op_]}]} for s in samples], "the headroom checks")
        keep = []
        for s, row in zip(samples, rows):
            if _found(row):
                covered += 1
            else:
                keep.append(s)
        samples = keep
    base = {"area": {"min": _r(lo), "max": _r(hi), "from": area_from}, "step": step, "levels": levels,
            "columns": len(cols), "agent": ag, "agentFrom": ag_from, "maxSlopeAngle": slope,
            "cannotSee": ["PathfindingService's jump is its own model, not the Humanoid's JumpHeight or JumpPower: "
                          "rbx_jump_check measures a jump", "a ladder (TrussPart) is climbed only with AgentCanClimb",
                          "a surface narrower than the grid step between two columns may be missed",
                          "doors, moving platforms and scripts that open a way only at run time"]}
    if not samples:
        return dict(base, ok=False, ran=True, walkable=0, steep=steep, noHeadroom=covered,
                    error="no walkable sample in the area: nothing sampled is not clean")
    if len(samples) * len(spawn_pts) + len(objectives or []) * len(spawn_pts) > MAX_COMPUTES:
        return dict(base, ok=False, ran=True, refusedRule="too-many",
                    error="%d samples x %d spawns is past %d path computes: a larger step or fewer spawns" % (
                        len(samples), len(spawn_pts), MAX_COMPUTES))
    # each spawn's standing box, the spawn part itself left out
    rows = _rows([{"target": ["Workspace"], "calls": [{"method": "GetPartBoundsInBox", "args": [
        G._wcf({"position": [sp["top"][0], sp["top"][1] + 0.1 + height / 2, sp["top"][2]], "rotation": G.IDENT}),
        G._wv3([2 * radius, height, 2 * radius]),
        _params("OverlapParams", "Exclude", ign + ([V.split_path(sp["path"])] if sp.get("path") else []),
                respectCanCollide=True)]}]} for sp in spawn_pts], "the spawn boxes")
    for sp, row in zip(spawn_pts, rows):
        sp["inside"] = _found(row)[:10]
    goals = []
    obj_rows = []
    if objectives is not None:
        if not isinstance(objectives, list) or not 1 <= len(objectives) <= 50:
            return _no("objectives is a list of 1-50 paths or [x, y, z] points")
        opaths = [o for o in objectives if not _vec(o)]
        oboxes = {b["path"]: b for b in _boxes_of(_target_paths(opaths, "objectives", 1, 50))} if opaths else {}
        for o in objectives:
            if _vec(o):
                obj_rows.append({"objective": _r(list(o)), "point": list(o)})
            else:
                b = oboxes[V.join_path(V.split_path(o))]
                blo, bhi = b["box"]
                obj_rows.append({"objective": b["path"], "point": [(blo[0] + bhi[0]) / 2, blo[1] + 0.1, (blo[2] + bhi[2]) / 2],
                                 "top": [(blo[0] + bhi[0]) / 2, bhi[1], (blo[2] + bhi[2]) / 2],
                                 "self": V.split_path(b["path"])})
        rows = _rows([{"target": ["Workspace"], "calls": [{"method": "Raycast", "args": [
            G._wv3(o["point"]), G._wv3([0, -50, 0]),
            _params("RaycastParams", "Exclude", ign + ([o["self"]] if o.get("self") else []), respectCanCollide=True,
                    ignoreWater=True)]}]} for o in obj_rows], "the objectives' floor casts")
        for o, row in zip(obj_rows, rows):
            h = _hit(row)
            o["floor"] = h["position"] if h else o.get("top")   # nothing under it: a floor itself, stood on top
            goals.append(o)
    pairs = []
    for sp in spawn_pts:
        st = _add(sp["top"], [0, 0.5, 0])
        for s in samples:
            pairs.append((st, [s["x"], s["y"] + 0.5, s["z"]]))
        for o in goals:
            pairs.append((st, _add(o["floor"] or o["point"], [0, 0.5, 0])))
    with _Path(ag) as path:
        sts = path.statuses(pairs)
    broken = [x for x in sts if x and (x.startswith("ComputeFailed") or x.startswith("StatusUnread"))]
    if broken and len(broken) == len(sts):
        return dict(base, ok=False, ran=True, error="no path compute answered: %s" % broken[0])
    n = 0
    reached = [False] * len(samples)
    findings = []
    obj_status = [[] for _ in goals]
    spawn_rows = []
    for sp in spawn_pts:
        mine = sts[n:n + len(samples)]
        n += len(samples)
        for j, s in enumerate(mine):
            sm = samples[j]
            # a sample under the spawn's own footprint is where the agent already stands (a path to its own start answers
            # NoPath)
            if s == "Success" or (abs(sm["x"] - sp["top"][0]) <= radius and abs(sm["z"] - sp["top"][2]) <= radius
                                   and abs(sm["y"] - sp["top"][1]) <= 1.0):
                reached[j] = True
        for j in range(len(goals)):
            obj_status[j].append({"spawn": sp["name"], "status": sts[n + j]})
        n += len(goals)
        start_fail = sum(1 for s in mine if s == "FailStartNotEmpty")
        row = {"spawn": sp["name"], "start": _r(sp["top"]), "reached": sum(1 for s in mine if s == "Success"),
               "statuses": _counts(mine)}
        if sp["inside"] or (mine and start_fail == len(mine)):
            row["blocked"] = sp["inside"] or "every path failed to start (FailStartNotEmpty)"
            findings.append({"kind": "spawn-blocked", "severity": "fail", "spawn": sp["name"],
                             "why": "parts fill its standing box: %s" % ", ".join(sp["inside"]) if sp["inside"]
                             else "every path from it failed to start (FailStartNotEmpty)",
                             "fix": "move the spawn or the parts so the agent's %g x %g x %g box above it is clear" % (
                                 2 * radius, height, 2 * radius)})
        spawn_rows.append(row)
    obj_out = []
    for o, st in zip(goals, obj_status):
        ok_any = any(x["status"] == "Success" for x in st)
        obj_out.append({"objective": o["objective"], "floor": _r(o["floor"]) if o["floor"] else None,
                        "reachable": ok_any, "from": st})
        if not ok_any:
            findings.append({"kind": "objective-unreachable", "severity": "fail", "objective": o["objective"],
                             "why": "no spawn has a path to it (%s)" % ", ".join(sorted({x["status"] or "?" for x in st})),
                             "fix": "bridge the gap, or check it with rbx_jump_check when a jump is the way"})
    lost = [s for s, ok_ in zip(samples, reached) if not ok_]
    groups = pockets(lost, height)
    listed = [g for g in groups if len(g) >= min_pocket]
    strays = sum(len(g) for g in groups if len(g) < min_pocket)
    pk = []
    for g in listed[:50]:
        ys = [s["y"] for s in g]
        pk.append({"samples": len(g), "center": _r([sum(s["x"] for s in g) / len(g), sum(ys) / len(g),
                                                    sum(s["z"] for s in g) / len(g)]),
                   "min": _r([min(s["x"] for s in g), min(ys), min(s["z"] for s in g)]),
                   "max": _r([max(s["x"] for s in g), max(ys), max(s["z"] for s in g)]),
                   "on": sorted({s["on"] for s in g if s["on"]})[:5]})
        findings.append({"kind": "pocket", "severity": "warn", "samples": len(g), "center": pk[-1]["center"],
                         "why": "%d walkable sample(s) no spawn reaches" % len(g),
                         "fix": "open a way in, or leave it if it is meant to be out of reach"})
    fails = [f for f in findings if f["severity"] == "fail"]
    out = dict(base, ok=not fails, ran=True, clean=not findings, walkable=len(samples), steep=steep, noHeadroom=covered,
               reachable=sum(reached), unreachable=len(lost), pockets=pk, strays=strays, spawns=spawn_rows,
               objectives=obj_out, findings=findings[:200], computes=len(pairs),
               computeErrors=broken[:5] if broken else [])
    if fails:
        out["error"] = "; ".join("%s: %s" % (f.get("spawn") or f.get("objective"), f["kind"]) for f in fails[:10])
    return out


def _counts(xs):
    out = {}
    for x in xs:
        k = (x or "?").split(":")[0]
        out[k] = out.get(k, 0) + 1
    return out


# ---------------------------------------------------------------- rbx_camera_clearance
DEFAULT_ZOOM = 12.5          # studs: the distance Roblox's default third-person camera starts at
DEFAULT_PITCH = 15.0         # degrees the boom rises behind the head: a starting value chosen, not measured


def _look(rot):
    return [-rot[2], -rot[5], -rot[8]]


def boom(focus, facing, zoom, pitch):
    """The camera point behind a player at focus looking along facing (flattened): back along -facing, raised by pitch
    degrees, zoom studs out. -> (camera point, unit boom direction) or (None, None) for a vertical facing."""
    f = _unit([facing[0], 0.0, facing[2]])
    if f is None:
        return None, None
    p = math.radians(pitch)
    d = [-f[0] * math.cos(p), math.sin(p), -f[2] * math.cos(p)]
    return _add(focus, _mul(d, zoom)), d


def _spot_check(spots):
    if not isinstance(spots, list) or not 1 <= len(spots) <= 20:
        return _no("spots is a list of 1-20 {name?, part, stand?} or {name?, position, facing | look_at}")
    for i, s in enumerate(spots):
        if not isinstance(s, dict) or set(s) - {"name", "part", "stand", "position", "facing", "look_at"}:
            return _no("spot %d is {name?, part, stand?} or {name?, position, facing | look_at}" % (i + 1))
        if ("part" in s) == ("position" in s):
            return _no("spot %d gives part (stand before it, facing it) or position, one of them" % (i + 1))
        if "position" in s and (not _vec(s["position"]) or (s.get("facing") is None) == (s.get("look_at") is None)
                                or not _vec(s.get("facing") or s.get("look_at"))):
            return _no("spot %d: position [x, y, z] with facing [x, y, z] or look_at [x, y, z]" % (i + 1))
        if "stand" in s and not (_num(s["stand"]) and 0 <= s["stand"] <= 100):
            return _no("spot %d: stand is 0-100 studs in front of the part" % (i + 1))
    return None


def _occluder(path, cat):
    """(True, None) when Roblox's popper treats the part as an occluder: Transparency under 0.25, CanCollide, not a
    TrussPart; else (False, why)."""
    g = T._rbx("get_props", target=V.split_path(path), props=["Transparency", "CanCollide"])
    if not g.get("ok"):
        return True, "its Transparency and CanCollide did not read: taken as an occluder"
    v = {k: V.decode(x) for k, x in (g.get("values") or {}).items()}
    if cat.is_a(g.get("className") or "", "TrussPart"):
        return False, "a TrussPart"
    if _num(v.get("Transparency")) and v["Transparency"] >= POPPER_TRANSPARENCY:
        return False, "Transparency %s" % _r(v["Transparency"])
    if v.get("CanCollide") is False:
        return False, "CanCollide false"
    return True, None


def _spot_plans(spots):
    parts = [s["part"] for s in spots if "part" in s]
    boxes = {b["path"]: b for b in _boxes_of(_target_paths(parts, "spot parts", 1, 20))} if parts else {}
    plans = []
    for i, s in enumerate(spots):
        if "part" in s:
            b = boxes[V.join_path(V.split_path(s["part"]))]
            look = _look(b["pivot"]["rotation"])
            rot = b["cframe"]["rotation"]
            half = [x / 2 for x in b["size"]]
            depth = sum(abs(look[0] * rot[j] + look[1] * rot[3 + j] + look[2] * rot[6 + j]) * half[j] for j in range(3))
            at = _add(b["cframe"]["position"], _mul(look, depth + float(s.get("stand", 4.0))))
            plans.append({"name": s.get("name") or b["path"], "from": at, "facing": _mul(look, -1), "part": b["path"]})
        else:
            facing = list(s["facing"]) if s.get("facing") is not None else _sub(s["look_at"], s["position"])
            plans.append({"name": s.get("name") or "spot%d" % (i + 1), "from": list(s["position"]), "facing": facing})
    return plans


def _sweep(focus, d, length, camera_radius, ign, cat):
    """The popper's distance: Spherecast along the boom, passing through what the popper would not stop at.
    -> (distance, the stopping hit or None, [passed through])."""
    skip, passed = list(ign), []
    for _k in range(12):
        row = _rows([{"target": ["Workspace"], "calls": [{"method": "Spherecast", "args": [
            G._wv3(focus), camera_radius, G._wv3(_mul(d, length)),
            _params("RaycastParams", "Exclude", skip, respectCanCollide=True, ignoreWater=True)]}]}], "the boom sweep")[0]
        hit = _hit(row)
        if hit is None:
            return length, None, passed
        occ, why = _occluder(hit["instance"], cat)
        if occ:
            return hit["distance"], hit, passed
        passed.append({"part": hit["instance"], "why": why})
        skip.append(V.split_path(hit["instance"]))
    return length, None, passed


def _hanging(focus, radius, floor, cam_y, ign):
    near = _found(_rows([{"target": ["Workspace"], "calls": [{"method": "GetPartBoundsInRadius", "args": [
        G._wv3(focus), radius, _params("OverlapParams", "Exclude", ign, maxParts=200)]}]}], "the parts near the focus")[0])
    hang = []
    if near:
        nb = _rows([{"target": V.split_path(x), "props": ["ExtentsCFrame", "ExtentsSize"]} for x in near],
                   "the near parts' boxes")
        for x, row in zip(near, nb):
            cf, sz = G._cf((row.get("values") or {}).get("ExtentsCFrame")), G._v3((row.get("values") or {}).get("ExtentsSize"))
            if not cf or not sz:
                continue
            lo, hi = G.aabb(cf, sz)
            if floor + HEAD_TOP < lo[1] < cam_y:
                hang.append({"part": x, "bottom": _r(lo[1]), "underCamera": _r(cam_y - lo[1]),
                             "overhead": lo[0] <= focus[0] <= hi[0] and lo[2] <= focus[2] <= hi[2]})
    hang.sort(key=lambda z: z["bottom"])
    return hang


@_tool
def rbx_camera_clearance(spots: list, zoom: float = None, pitch: float = DEFAULT_PITCH, radius: float = 12.0,
                         camera_radius: float = 0.4, max_shortfall: float = 2.0, ignore: list = None) -> dict:
    "Roblox Studio: will the third-person camera fit at these spots - edit-mode casts, no play test. spots is a list of 1-20 {name?, part, stand?} (stand studs, default 4, out from the part's front face - its pivot's LookVector, the -Z side - facing it) or {name?, position, facing | look_at} (where the player stands, and a direction or a point to face). Each spot's floor is found by `WorldRoot:Raycast` straight down; the player's root is 3 studs over it (an R15 HumanoidRootPart) and the camera's focus 1.5 over that. The boom runs back from the focus, away from the way the player faces, raised pitch degrees (default 15, a starting value chosen, not measured), zoom studs out (default 12.5, Roblox's starting camera distance, held within `StarterPlayer.CameraMinZoomDistance` and `StarterPlayer.CameraMaxZoomDistance`). It is swept by `WorldRoot:Spherecast` of camera_radius studs (default 0.4) from the focus; a hit Roblox's popper would not stop at (Transparency 0.25 or more, CanCollide false, a TrussPart: the PlayerModule's rule) is passed through and the sweep cast again. distance is how far out the camera gets before the popper pulls it in; shortfall is zoom less that, against the open-air boom, and a spot fails past max_shortfall studs (default 2). hanging lists every part within radius studs of the focus (default 12, `WorldRoot:GetPartBoundsInRadius`) whose bottom is over a default character's head (5.5 studs over the floor) and under the camera's height - lamps, signs and ceilings the camera passes under or into - with overhead true for one over the player. ignore (paths) is left out of every cast. ok false on a spot past its shortfall or with no floor under it. Read only."
    bad = _spot_check(spots)
    if bad:
        return bad
    for name, v, lo, hi in (("pitch", pitch, -80, 80), ("radius", radius, 0.5, 200), ("camera_radius", camera_radius, 0.05, 5),
                            ("max_shortfall", max_shortfall, 0, 400)):
        if not _num(v) or not lo <= v <= hi:
            return _no("%s is %s-%s" % (name, lo, hi))
    if zoom is not None and not (_num(zoom) and 0.5 <= zoom <= 400):
        return _no("zoom is 0.5-400 studs")
    ign = _target_paths(ignore, "ignore", 0, 200) if ignore is not None else []
    cat = T._catalog()[0]
    sp = T._rbx("get_props", target=["StarterPlayer"], props=["CameraMinZoomDistance", "CameraMaxZoomDistance"])
    zmin, zmax = 0.5, 400.0
    if sp.get("ok"):
        v = {k: V.decode(x) for k, x in (sp.get("values") or {}).items()}
        zmin = v["CameraMinZoomDistance"] if _num(v.get("CameraMinZoomDistance")) else zmin
        zmax = v["CameraMaxZoomDistance"] if _num(v.get("CameraMaxZoomDistance")) else zmax
    want = DEFAULT_ZOOM if zoom is None else float(zoom)
    use = min(max(want, zmin), zmax)
    plans = _spot_plans(spots)
    rp = _params("RaycastParams", "Exclude", ign, respectCanCollide=True, ignoreWater=True)
    rows = _rows([{"target": ["Workspace"], "calls": [{"method": "Raycast", "args": [
        G._wv3(_add(p["from"], [0, 0.1, 0])), G._wv3([0, -100, 0]), rp]}]} for p in plans], "the floor casts")
    out_spots, fails = [], []
    for p, row in zip(plans, rows):
        h = _hit(row)
        if h is None:
            out_spots.append({"name": p["name"], "ok": False, "error": "no floor within 100 studs under %s" % _r(p["from"])})
            fails.append("%s: no floor" % p["name"])
            continue
        floor = h["position"][1]
        focus = [p["from"][0], floor + ROOT_ABOVE_FLOOR + HEAD_ABOVE_ROOT, p["from"][2]]
        cam, d = boom(focus, p["facing"], use, pitch)
        if cam is None:
            out_spots.append({"name": p["name"], "ok": False, "error": "facing is straight up or down"})
            fails.append("%s: facing" % p["name"])
            continue
        dist, stop, passed = _sweep(focus, d, use, camera_radius, ign, cat)
        short = use - dist
        row = {"name": p["name"], "stand": _r(p["from"]), "floor": _r(floor), "focus": _r(focus), "camera": _r(cam),
               "zoom": _r(use), "distance": _r(dist), "shortfall": _r(short), "stoppedBy": stop["instance"] if stop else None,
               "passedThrough": passed, "hanging": _hanging(focus, radius, floor, cam[1], ign)[:30],
               "ok": short <= max_shortfall}
        if p.get("part"):
            row["part"] = p["part"]
        if short > max_shortfall:
            row["error"] = "the camera is pulled in %s studs (to %s of %s) by %s" % (
                _r(short), _r(dist), _r(use), stop["instance"] if stop else "?")
            fails.append("%s: shortfall %s" % (p["name"], _r(short)))
        out_spots.append(row)
    out = {"ok": not fails, "ran": True, "spots": out_spots, "zoomWanted": want, "zoom": use,
           "zoomLimits": [zmin, zmax], "pitch": pitch, "cameraRadius": camera_radius, "maxShortfall": max_shortfall,
           "model": "edit-mode casts standing in for a play client: an R15 character's heights, the popper's occluder "
                    "rule and a sphere for the near plane; rbx_play_probe is the run-time proof"}
    if fails:
        out["error"] = "; ".join(fails[:10])
    return out


# ---------------------------------------------------------------- rbx_zone_set
SHAPES = ("Block", "Ball", "Cylinder")


def inside(point, cf, size, shape="Block"):
    """True when a world point is inside a zone part of that CFrame, Size and Shape (Ball: the smallest axis's sphere;
    Cylinder: along the part's X, Roblox's axis)."""
    r, p = cf["rotation"], cf["position"]
    d = _sub(point, p)
    loc = [r[0] * d[0] + r[3] * d[1] + r[6] * d[2], r[1] * d[0] + r[4] * d[1] + r[7] * d[2],
           r[2] * d[0] + r[5] * d[1] + r[8] * d[2]]
    if shape == "Ball":
        return _len(loc) <= min(size) / 2 + 1e-6
    if shape == "Cylinder":
        return abs(loc[0]) <= size[0] / 2 + 1e-6 and math.hypot(loc[1], loc[2]) <= min(size[1], size[2]) / 2 + 1e-6
    return all(abs(loc[i]) <= size[i] / 2 + 1e-6 for i in range(3))


def _zone_check(zones):
    if not isinstance(zones, list) or not 1 <= len(zones) <= 200:
        return _no("zones is a list of 1-200 {name, position | cframe, size, shape?, tags?}")
    names = []
    for i, z in enumerate(zones):
        if not isinstance(z, dict) or set(z) - {"name", "position", "cframe", "size", "shape", "tags"}:
            return _no("zone %d is {name, position | cframe, size, shape?, tags?}" % (i + 1))
        if not isinstance(z.get("name"), str) or not re.match(r"^[A-Za-z0-9_ -]{1,60}$", z["name"]):
            return _no("zone %d: name is 1-60 letters, digits, space, - or _" % (i + 1))
        names.append(z["name"])
        if ("position" in z) == ("cframe" in z):
            return _no("zone %s: give position [x, y, z] or cframe {position, rotation}, one of them" % z["name"])
        if "position" in z and not _vec(z["position"]):
            return _no("zone %s: position is [x, y, z]" % z["name"])
        if "cframe" in z and G._cf(z["cframe"]) is None:
            return _no("zone %s: cframe is {position: [x, y, z], rotation: [9 numbers]}" % z["name"])
        if not _vec(z.get("size")) or not all(0 < s <= 2048 for s in z["size"]):
            return _no("zone %s: size is [x, y, z], each 0-2048 studs" % z["name"])
        if z.get("shape", "Block") not in SHAPES:
            return _no("zone %s: shape is %s" % (z["name"], ", ".join(SHAPES)))
        tags = z.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(t, str) and t for t in tags):
            return _no("zone %s: tags is a list of names" % z["name"])
    if len(set(names)) != len(names):
        return _no("two zones share a name")
    return None


def _points(points):
    pts = []
    if points is None:
        return pts, None
    if not isinstance(points, list) or not 1 <= len(points) <= 500:
        return None, _no("points is a list of 1-500 [x, y, z] or {name, position}")
    for i, p in enumerate(points):
        if _vec(p):
            pts.append({"name": "point%d" % (i + 1), "position": list(p)})
        elif isinstance(p, dict) and _vec(p.get("position")) and set(p) <= {"name", "position"}:
            pts.append({"name": str(p.get("name") or "point%d" % (i + 1)), "position": list(p["position"])})
        else:
            return None, _no("point %d is [x, y, z] or {name, position}" % (i + 1))
    return pts, None


@_tool
def rbx_zone_set(zones: list, folder: Any = "Workspace.MifScratch.Zones", tag: str = "Zone", visible: bool = False,
                 points: list = None, replace: bool = False) -> dict:
    "Roblox Studio: zone volumes - the trigger areas PvP, safe and warp zones are made of - as anchored Parts tagged for CollectionService, made in one undo step (the plugin's batch: one recording, all or nothing). zones is a list of 1-200 {name, position [x, y, z] or cframe {position, rotation}, size [x, y, z], shape? Block (default), Ball or Cylinder, tags? more tags}; each becomes a Part named name under folder (default Workspace.MifScratch.Zones, made when missing) with Anchored true, CanCollide false, CanTouch true, CanQuery true, CastShadow false, Transparency 1 (0.7 with visible true) and the tag tag (default Zone) plus its own tags (`CollectionService` tags given at the create, read back by `Instance:GetTags`). A zone whose name is already in folder is refused unless replace is true, which removes the old one in the same step. Read back: every zone's CFrame, Size, Shape, CanCollide, Transparency and tags. Then the overlap report: for each zone `WorldRoot:GetPartsInPart` with an Include filter of the zones made (overlaps, each pair once) and again with folder excluded (contents: the place's parts inside it, up to 50 - a spawn inside a PvP zone shows here). points ([x, y, z] or {name, position}, up to 500) answers for each the zones it is inside by each zone's own shape (its CFrame and Size, worked here): which zone a player standing there enters. Writes outside Workspace.MifScratch: Full mode, or MifBridge's own scratch place."
    bad = _zone_check(zones)
    if bad:
        return bad
    if not isinstance(tag, str) or not tag:
        return _no("tag is a CollectionService tag name")
    if not isinstance(visible, bool) or not isinstance(replace, bool):
        return _no("visible and replace are true or false")
    pts, bad = _points(points)
    if bad:
        return bad
    fparts = V.split_path(folder)
    if not fparts or len(fparts) < 2 or fparts[0] != "Workspace":
        return _no("folder is a path under Workspace", refusedRule="type")
    gate = DL._write_gate([fparts], "rbx_zone_set")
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
    taken = [z["name"] for z in zones if z["name"] in have]
    if taken and not replace:
        return _no("%s already in %s: replace true makes them again" % (", ".join(taken[:10]), V.join_path(fparts)),
                   refusedRule="exists")
    for nm in taken:
        if have.count(nm) > 1:
            return _no("%s has %d children named %s" % (V.join_path(fparts), have.count(nm), nm))
        plan.append({"op": "destroy", "args": {"target": fparts + [nm]}})
    want = []
    for z in zones:
        cf = G._cf(z["cframe"]) if "cframe" in z else {"position": list(z["position"]), "rotation": list(G.IDENT)}
        props = {"Anchored": True, "CanCollide": False, "CanTouch": True, "CanQuery": True, "CastShadow": False,
                 "Transparency": 0.7 if visible else 1, "Shape": z.get("shape", "Block"), "Size": list(z["size"])}
        wire, err = T._encode_props(cat, "Part", props)
        if err:
            return err
        wire["CFrame"] = G._wcf(cf)
        tags = [tag] + [t for t in z.get("tags", []) if t != tag]
        plan.append({"op": "create", "args": {"className": "Part", "parent": fparts, "name": z["name"], "props": wire,
                                              "tags": tags}})
        want.append({"name": z["name"], "cframe": cf, "size": list(z["size"]), "shape": z.get("shape", "Block"),
                     "tags": tags, "path": fparts + [z["name"]], "wire": wire})
    r = DL._batch(plan)
    if not r.get("ok"):
        return DL._batch_failed(r, "the zones")
    rows = _rows([{"target": w["path"], "props": ["CFrame", "Size", "Shape", "CanCollide", "Transparency"],
                   "calls": [{"method": "GetTags", "args": []}]} for w in want], "the zones read back")
    mismatch = []
    for w, row in zip(want, rows):
        vals = row.get("values") or {}
        got_tags = V.decode(((row.get("returns") or [[None]])[0] or [None])[0]) or []
        for k in ("CFrame", "Size", "Shape", "CanCollide", "Transparency"):
            if not V.same(w["wire"][k], vals.get(k)):
                mismatch.append({"zone": w["name"], "property": k, "sent": V.decode(w["wire"][k]),
                                 "readBack": V.decode(vals.get(k))})
        if sorted(got_tags) != sorted(w["tags"]):
            mismatch.append({"zone": w["name"], "property": "tags", "sent": w["tags"], "readBack": got_tags})
    inc = _params("OverlapParams", "Include", [w["path"] for w in want])
    exc = _params("OverlapParams", "Exclude", [fparts], maxParts=50)
    orows = _rows([{"target": ["Workspace"], "calls": [
        {"method": "GetPartsInPart", "args": [G._inst(w["path"]), inc]},
        {"method": "GetPartsInPart", "args": [G._inst(w["path"]), exc]}]} for w in want], "the overlap report")
    pairs, contents = set(), {}
    for w, row in zip(want, orows):
        me = V.join_path(w["path"])
        for o in _found(row, 0):
            if o != me:
                pairs.add(tuple(sorted((w["name"], o.split(".")[-1]))))
        contents[w["name"]] = _found(row, 1)
    point_rows = [{"name": p["name"], "position": p["position"],
                   "zones": [w["name"] for w in want if inside(p["position"], w["cframe"], w["size"], w["shape"])]}
                  for p in pts]
    ok = not mismatch
    out = {"ok": ok, "verified": ok, "ran": True, "folder": V.join_path(fparts), "tag": tag, "made": len(want),
           "replaced": taken, "undoSteps": 1,
           "zones": [{"name": w["name"], "path": V.join_path(w["path"]), "shape": w["shape"], "tags": w["tags"],
                      "contents": contents.get(w["name"], [])} for w in want],
           "overlaps": [{"a": a, "b": b} for a, b in sorted(pairs)], "points": point_rows}
    if mismatch:
        out.update(mismatch=mismatch[:30], error="%d value(s) read back differing" % len(mismatch))
    return out


# ---------------------------------------------------------------- captures, shared
def _view_check(views, what="views", hi=12):
    if not isinstance(views, list) or not 1 <= len(views) <= hi:
        return _no("%s is a list of 1-%d {name, position, look_at, fov?}" % (what, hi))
    names = []
    for i, c in enumerate(views):
        if not isinstance(c, dict) or not G._vec(c.get("position")) or not G._vec(c.get("look_at")) \
                or set(c) - {"position", "look_at", "fov", "name"}:
            return _no("%s %d is {name, position: [x, y, z], look_at: [x, y, z], fov?}" % (what, i + 1))
        if c.get("fov") is not None and not (_num(c["fov"]) and 1 <= c["fov"] <= 120):
            return _no("%s %d: fov is 1-120 degrees" % (what, i + 1))
        nm = c.get("name") or "view%d" % (i + 1)
        if not isinstance(nm, str) or not re.match(r"^[A-Za-z0-9_-]{1,40}$", nm):
            return _no("%s %d: name goes in a file name: 1-40 letters, digits, - and _" % (what, i + 1))
        names.append(nm)
    if len(set(names)) != len(names):
        return _no("two %s share a name" % what)
    return None


def _cam(v):
    cam = {"position": list(v["position"]), "look_at": list(v["look_at"])}
    if v.get("fov") is not None:
        cam["fov"] = v["fov"]
    return cam


def _capture(v, max_width, name, folder):
    """One edit-mode capture through rbx_screenshot -> (file, width, height, rgba) or raises _Refused."""
    from mif_roblox import domain_showcase as SC
    from mif_roblox import png as P
    s = SC._shot(_cam(v), max_width, name, folder)
    if not s.get("ok"):
        raise DU._Refused(dict(s, ok=False, error="the capture %s failed: %s" % (name, s.get("error"))))
    with open(s["file"], "rb") as fh:
        w, h, rgba = P.decode_rgba(fh.read())
    return s["file"], w, h, rgba


def contact_sheet(frames, cols, gap=4):
    """Frames [(width, height, rgba)] of one size laid out cols to a row with gap black pixels between -> (width,
    height, rgba)."""
    w, h = frames[0][0], frames[0][1]
    rows = (len(frames) + cols - 1) // cols
    sw, sh = cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap
    out = bytearray(b"\x00\x00\x00\xff" * (sw * sh))
    for n, (fw, fh, px) in enumerate(frames):
        if (fw, fh) != (w, h):
            raise ValueError("frame %d is %d x %d, the first %d x %d" % (n, fw, fh, w, h))
        ox, oy = (n % cols) * (w + gap), (n // cols) * (h + gap)
        for y in range(h):
            at = ((oy + y) * sw + ox) * 4
            out[at:at + w * 4] = px[y * w * 4:(y + 1) * w * 4]
    return sw, sh, bytes(out)


def _write_png(path, w, h, rgba):
    from mif_roblox import png as P
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(P.encode_rgba(w, h, rgba))
    return path


# ---------------------------------------------------------------- rbx_lighting_sweep
SWEEP_ROOTS = (["Lighting"], ["Workspace", "Terrain"])
SKIP_PROPS = {"Parent", "Name", "Archivable"}


def _writable(cat, cls):
    out = []
    for name, (_owner, row) in sorted(cat.members_of(cls).items()):
        if row[0] != "P" or name in SKIP_PROPS or "Deprecated" in (row[4] or []) or "Hidden" in (row[4] or []):
            continue
        if cat.write_refusal(cls, name) is None:
            out.append(name)
    return out


def lighting_state():
    """Every writable property of Lighting, each instance under it, and the Clouds under Workspace.Terrain: {path:
    {className, values}}. Raises _Refused when the read fails."""
    cat = T._catalog()[0]
    insts = [(["Lighting"], "Lighting")]
    for m in _parts_under("Lighting", None, 500):
        insts.append((DL._reach(m), m.get("className")))
    for m in _parts_under("Workspace.Terrain", "Clouds", 20):
        insts.append((DL._reach(m), "Clouds"))
    items = [{"target": p, "props": _writable(cat, c), "calls": []} for p, c in insts]
    r = T._rbx("read_many", items=items, timeout=120)
    if not r.get("ok") or len(r.get("items") or []) != len(items):
        raise DU._Refused(dict(r, ok=False, error="Lighting did not read: %s" % (r.get("error") or "rows short")))
    out = {}
    for (p, c), row in zip(insts, r["items"]):
        out[V.join_path(p)] = {"className": c, "values": (row or {}).get("values") or {}}
    return out


def state_diff(before, after):
    """[{path, change, property?, before?, after?}] between two lighting_state reads."""
    out = []
    for p in sorted(set(before) | set(after)):
        if p not in after:
            out.append({"path": p, "change": "removed"})
        elif p not in before:
            out.append({"path": p, "change": "added", "className": after[p]["className"]})
        else:
            a, b = before[p]["values"], after[p]["values"]
            for k in sorted(set(a) | set(b)):
                if not V.same(a.get(k), b.get(k)):
                    out.append({"path": p, "change": "property", "property": k, "before": V.decode(a.get(k)),
                                "after": V.decode(b.get(k))})
    return out


def _restore(before, diff):
    """Put back what a cancelled group left changed: properties set back, added instances removed. -> problems."""
    problems = []
    for d in diff:
        if d["change"] == "added":
            r = T.rbx_destroy(d["path"])
            if not r.get("ok"):
                problems.append("%s: %s" % (d["path"], r.get("error")))
        elif d["change"] == "property":
            r = T._rbx("set_props", target=V.split_path(d["path"]),
                       props={d["property"]: before[d["path"]]["values"][d["property"]]})
            if not r.get("ok"):
                problems.append("%s.%s: %s" % (d["path"], d["property"], r.get("error")))
        else:
            problems.append("%s was removed and cannot be made again here" % d["path"])
    return problems


def _look_check(looks):
    from mif_roblox import domain_world as W
    out = []
    if looks is None:
        return [None], None
    if not isinstance(looks, list) or not 1 <= len(looks) <= 8:
        return None, _no("presets is a list of 1-8 preset names (%s) or {name, preset?, lighting?, atmosphere?, sky?, "
                         "clouds?, effects?}" % ", ".join(W.PRESETS))
    for i, x in enumerate(looks):
        if isinstance(x, str):
            if x not in W.PRESETS:
                return None, _no("preset %r is not one of %s" % (x, ", ".join(W.PRESETS)))
            out.append({"name": x, "preset": x})
        elif isinstance(x, dict) and isinstance(x.get("name"), str) and re.match(r"^[A-Za-z0-9_-]{1,30}$", x["name"]) \
                and not set(x) - {"name", "preset", "lighting", "atmosphere", "sky", "clouds", "effects"} \
                and (x.get("preset") is None or x["preset"] in W.PRESETS):
            out.append(dict(x))
        else:
            return None, _no("presets %d is a preset name or {name (letters, digits, - and _), preset?, lighting?, "
                             "atmosphere?, sky?, clouds?, effects?}" % (i + 1))
    return out, None


@_tool
def rbx_lighting_sweep(camera: dict = None, clock_times: list = None, presets: list = None, max_width: int = 400,
                       folder: str = None, sheet: bool = True) -> dict:
    "Roblox Studio: one view captured across times of day and lighting looks, then Lighting put back exactly. camera {position, look_at, fov?} frames the view (default the editor camera's own). clock_times (default [6, 9, 12, 15, 18, 21]; 1-12 hours, 0 to below 24) are set as `Lighting.ClockTime`; presets (1-8, default none: the place's own look) are rbx_lighting_set's preset names (day, dusk, night, interior) or {name, preset?, lighting?, atmosphere?, sky?, clouds?, effects?} looks as rbx_lighting_set takes them. Every look x time is set (rbx_lighting_set, then ClockTime) and captured in edit mode through rbx_screenshot (max_width 64-1280, default 400; the person's camera put back; Studio draws nothing while its window is minimized, RB1037, and the Studio rbx_launch started for this port is restored without activation) - at most 48 frames. All of it runs inside one undo group that is cancelled; then every writable property of Lighting, of each instance under it and of the Clouds under Workspace.Terrain is read again against the read before (lighting_state), anything still changed is set back or removed, and restored true says the two reads match. frames lists each look, clock time, file and mean luminance (Rec. 709); with sheet (default true) one contact sheet PNG, a row per look and a column per time, is written to folder (default the screenshots folder) and named. A failed or blank capture fails the sweep (and still restores). Writes Lighting while it runs: Full mode, or MifBridge's own scratch place."
    times = [6, 9, 12, 15, 18, 21] if clock_times is None else clock_times
    if not isinstance(times, list) or not 1 <= len(times) <= 12 or not all(_num(t) and 0 <= t < 24 for t in times):
        return _no("clock_times is a list of 1-12 hours, each 0 to below 24")
    looks, bad = _look_check(presets)
    if bad:
        return bad
    if len(looks) * len(times) > 48:
        return _no("%d looks x %d times is past 48 frames" % (len(looks), len(times)))
    if not isinstance(max_width, int) or isinstance(max_width, bool) or not 64 <= max_width <= 1280:
        return _no("max_width is 64-1280 pixels")
    if not isinstance(sheet, bool):
        return _no("sheet is true or false")
    if folder is not None and not isinstance(folder, str):
        return _no("folder is a path on this machine")
    if camera is None:
        cur = T._rbx("get_props", target=["Workspace", "CurrentCamera"], props=["CFrame", "FieldOfView"])
        cf = G._cf((cur.get("values") or {}).get("CFrame")) if cur.get("ok") else None
        if cf is None:
            return _no("the editor camera's CFrame did not read: %s" % (cur.get("error") or "no value"), ran=True)
        p, look = cf["position"], _look(cf["rotation"])
        camera = {"position": p, "look_at": _add(p, _mul(look, 10))}
    bad = _view_check([dict(camera, name="sweep")], "camera", 1)
    if bad:
        return bad
    gate = DL._write_gate([["Lighting"]], "rbx_lighting_sweep")
    if gate:
        return gate
    from mif_roblox import domain_looks as LK
    from mif_roblox import domain_showcase as SC
    from mif_roblox import domain_world as W
    before = lighting_state()
    frames, problems, pix = [], [], []
    cancelled, window = False, None
    try:
        with SC._Window() as win, DU._Group("MifBridge lighting sweep") as grp:
            if not grp.open:
                return grp.refused()
            for li, lk in enumerate(looks):
                if lk is not None:
                    args = {k: v for k, v in lk.items() if k != "name"}
                    r = W.rbx_lighting_set(**args)
                    if not r.get("ok"):
                        problems.append("look %s did not set: %s" % (lk["name"], r.get("error")))
                        break
                for t in times:
                    r = T._rbx("set_props", target=["Lighting"], props={"ClockTime": float(t)})
                    if not r.get("ok"):
                        problems.append("ClockTime %s did not set: %s" % (t, r.get("error")))
                        break
                    nm = "sweep_%s_%s" % (lk["name"] if lk else "place", str(t).replace(".", "_"))
                    try:
                        f, w, h, rgba = _capture(camera, max_width, nm, folder)
                    except DU._Refused as exc:
                        problems.append(exc.answer.get("error"))
                        break
                    hist = LK.histogram(w, h, rgba)
                    frames.append({"look": lk["name"] if lk else "place", "clockTime": t, "file": f, "size": [w, h],
                                   "meanLuminance": hist.get("mean"), "row": li})
                    pix.append((w, h, rgba))
                if problems:
                    break
            cancelled = grp.cancel()
        window = win.info()
    finally:
        after = lighting_state()
        diff = state_diff(before, after)
        fixed = _restore(before, diff) if diff else []
        final = state_diff(before, lighting_state()) if diff else []
    out = {"ran": True, "camera": _cam(camera), "clockTimes": times, "looks": [lk["name"] if lk else "place" for lk in looks],
           "frames": frames, "window": window, "groupCancelled": cancelled,
           "leftChangedByCancel": diff[:30], "restored": not final, "restoreProblems": fixed + final[:10]}
    if sheet and pix and not problems:
        try:
            sw, sh, srgba = contact_sheet(pix, len(times))
            base = os.path.dirname(frames[0]["file"]) if folder is None else folder
            out["sheet"] = {"file": _write_png(os.path.join(base, "lighting_sweep_sheet.png"), sw, sh, srgba),
                            "size": [sw, sh], "rows": out["looks"], "columns": times}
        except (OSError, ValueError) as exc:
            problems.append("the contact sheet was not written: %s" % exc)
    if final:
        problems.append("Lighting is not as it was: %d value(s) differ after the restore" % len(final))
    out["ok"] = not problems and bool(frames)
    if problems or not frames:
        out["error"] = "; ".join(problems) or "no frame was captured"
    return out


# ---------------------------------------------------------------- rbx_screenshot_diff
def image_diff(a, b, tolerance):
    """Two frames (width, height, rgba) of one size compared pixel by pixel: a pixel changed when any of R, G, B
    differs by more than tolerance (0-255). -> {changed, share, meanAbs, maxAbs, box} and the diff image's rgba (changed
    pixels red, the rest the current frame at a third of its brightness)."""
    (w, h, pa), (_w2, _h2, pb) = a, b
    changed, total_abs, worst = 0, 0, 0
    lo, hi = [w, h], [-1, -1]
    out = bytearray(len(pb))
    for i in range(w * h):
        j = 4 * i
        d = max(abs(pa[j] - pb[j]), abs(pa[j + 1] - pb[j + 1]), abs(pa[j + 2] - pb[j + 2]))
        total_abs += d
        worst = max(worst, d)
        if d > tolerance:
            changed += 1
            x, y = i % w, i // w
            lo, hi = [min(lo[0], x), min(lo[1], y)], [max(hi[0], x), max(hi[1], y)]
            out[j:j + 4] = b"\xff\x00\x00\xff"
        else:
            out[j], out[j + 1], out[j + 2], out[j + 3] = pb[j] // 3, pb[j + 1] // 3, pb[j + 2] // 3, 255
    n = w * h
    return {"changed": changed, "share": round(changed / n, 6) if n else 0.0, "meanAbs": round(total_abs / n, 3) if n else 0.0,
            "maxAbs": worst, "box": {"min": lo, "max": hi} if changed else None}, bytes(out)


def _read_png(path):
    from mif_roblox import png as P
    with open(path, "rb") as fh:
        return P.decode_rgba(fh.read())


@_tool
def rbx_screenshot_diff(baseline_folder: str, views: list = None, files: list = None, tolerance: int = 16,
                        max_changed: float = 0.01, max_width: int = 640, update: bool = False, out_folder: str = None) -> dict:
    "Roblox: compare views with stored baseline PNGs, for UI and store-art regressions. baseline_folder holds one <name>.png per view. views (1-12 {name, position, look_at, fov?}) are captured in edit mode in the connected Studio through rbx_screenshot (max_width 64-1920, default 640; the person's camera put back; Studio draws nothing while its window is minimized, RB1037, and the Studio rbx_launch started for this port is restored without activation); or files (1-50 {name, file}: PNGs already on this machine) are compared with no Studio. Each frame is held against <baseline_folder>/<name>.png pixel by pixel (8-bit RGB or RGBA PNGs, mif_roblox.png): a pixel changed when any of R, G, B differs by more than tolerance (0-255, default 16); a view fails when the changed share is over max_changed (0-1, default 0.01) or its size differs from the baseline's. Each answer row has changed, share, meanAbs, maxAbs, the changed box and a diff image (changed pixels red over the frame at a third of its brightness) written to out_folder (default baseline_folder/diff) with the current frame beside it. A view with no baseline is written as its baseline and answered new; nothing compared fails (ok false) unless update is true. update true writes every frame as the new baseline after comparing: a changed view is answered accepted and does not fail. Writes only PNG files; the place is not changed."
    if not isinstance(baseline_folder, str) or not baseline_folder:
        return _no("baseline_folder is a folder on this machine")
    if (views is None) == (files is None):
        return _no("give views (captured in Studio) or files (PNGs on this machine), one of them")
    if not isinstance(tolerance, int) or isinstance(tolerance, bool) or not 0 <= tolerance <= 255:
        return _no("tolerance is 0-255")
    if not _num(max_changed) or not 0 <= max_changed <= 1:
        return _no("max_changed is a share, 0-1")
    if not isinstance(max_width, int) or isinstance(max_width, bool) or not 64 <= max_width <= 1920:
        return _no("max_width is 64-1920 pixels")
    if not isinstance(update, bool):
        return _no("update is true or false")
    if out_folder is not None and not isinstance(out_folder, str):
        return _no("out_folder is a folder on this machine")
    out_dir = out_folder or os.path.join(baseline_folder, "diff")
    if files is not None:
        if not isinstance(files, list) or not 1 <= len(files) <= 50:
            return _no("files is a list of 1-50 {name, file}")
        for i, f in enumerate(files):
            if not isinstance(f, dict) or set(f) != {"name", "file"} or not isinstance(f["file"], str) \
                    or not isinstance(f["name"], str) or not re.match(r"^[A-Za-z0-9_-]{1,40}$", f["name"]):
                return _no("files %d is {name (letters, digits, - and _), file}" % (i + 1))
            if not os.path.isfile(f["file"]):
                return _no("files %d: %s is not a file" % (i + 1, f["file"]))
        if len({f["name"] for f in files}) != len(files):
            return _no("two files share a name")
    else:
        bad = _view_check(views)
        if bad:
            return bad
    rows, problems = [], []
    from mif_roblox import domain_showcase as SC
    window = None
    with SC._Window() as win:
        for item in (files or views):
            name = item.get("name") or "view%d" % (len(rows) + 1)
            row = {"name": name}
            try:
                if files is not None:
                    cur_file = item["file"]
                    cur = _read_png(cur_file)
                else:
                    cur_file, w, h, rgba = _capture(item, max_width, "diff_%s" % name, out_dir)
                    cur = (w, h, rgba)
            except DU._Refused as exc:
                row.update(ok=False, error=exc.answer.get("error"))
                problems.append("%s: %s" % (name, row["error"]))
                rows.append(row)
                continue
            except (OSError, ValueError) as exc:
                row.update(ok=False, error="the frame did not read: %s" % exc)
                problems.append("%s: %s" % (name, row["error"]))
                rows.append(row)
                continue
            base_file = os.path.join(baseline_folder, "%s.png" % name)
            row.update(current=cur_file, baseline=base_file, size=[cur[0], cur[1]])
            if not os.path.isfile(base_file):
                _write_png(base_file, *cur)
                row.update(ok=True, status="new", note="no baseline: this frame was written as it")
                rows.append(row)
                continue
            try:
                base = _read_png(base_file)
            except (OSError, ValueError) as exc:
                row.update(ok=False, status="baseline-unread", error="the baseline did not read: %s" % exc)
                problems.append("%s: %s" % (name, row["error"]))
                rows.append(row)
                continue
            if (base[0], base[1]) != (cur[0], cur[1]):
                row.update(ok=False, status="size-differs", baselineSize=[base[0], base[1]],
                           error="the frame is %d x %d, the baseline %d x %d" % (cur[0], cur[1], base[0], base[1]))
                problems.append("%s: %s" % (name, row["error"]))
            else:
                stats, drgba = image_diff(base, cur, tolerance)
                row.update(stats)
                row["diff"] = _write_png(os.path.join(out_dir, "%s_diff.png" % name), cur[0], cur[1], drgba)
                row["ok"] = stats["share"] <= max_changed
                row["status"] = "same" if row["ok"] else ("accepted" if update else "changed")
                if not row["ok"] and update:
                    row["ok"] = True
                elif not row["ok"]:
                    problems.append("%s: %.4f%% of pixels changed, past %.4f%%" % (name, 100 * stats["share"],
                                                                                  100 * max_changed))
            if update:
                _write_png(base_file, *cur)
                row["baselineUpdated"] = True
            rows.append(row)
        window = win.info()
    compared = [r for r in rows if r.get("status") in ("same", "changed", "accepted", "size-differs")]
    out = {"ran": True, "views": rows, "compared": len(compared), "new": sum(1 for r in rows if r.get("status") == "new"),
           "tolerance": tolerance, "maxChanged": max_changed, "baselineFolder": baseline_folder, "outFolder": out_dir,
           "window": window if views is not None else None}
    if not compared and not update and not problems:
        problems.append("nothing was compared: %d baseline(s) written now; run again to compare" % out["new"])
    out["ok"] = not problems and (bool(compared) or update)
    if problems:
        out["error"] = "; ".join(problems[:10])
    return out


# ---------------------------------------------------------------- rbx_anim_audit
ANIM_LINE = re.compile(r"anim", re.I)
LOAD_SITE = re.compile(r":\s*LoadAnimation\s*\(")
HUMANOID_LOAD = re.compile(r"[Hh]umanoid\w*\s*:\s*LoadAnimation\s*\(")
VAR_ID = re.compile(r"(\w+)\.AnimationId\s*=\s*[\"'](?:rbxassetid://|https?://www\.roblox\.com/asset/?\?id=)(\d+)")
VAR_LOAD = re.compile(r"(?:local\s+)?(\w+)\s*=\s*[\w.:\[\]\"'()]*?:\s*LoadAnimation\s*\(\s*(\w+)\s*\)")
PRIORITY_SET = re.compile(r"(\w+)\.Priority\s*=\s*Enum\.AnimationPriority\.(\w+)")
ROBLOX_ID = 1                # Roblox's own user id: its animations play in every experience
MAX_IDS = 100                # ids checked against Marketplace and KeyframeSequenceProvider in one run


def scan_animation_sources(sources, asset_re=None):
    """The static half of rbx_anim_audit over [{path, source}] -> {ids: {id: [{path, line, text}]} (ids on lines that
    mention an animation), loads: [{path, line, humanoid, track, anim, id}], prios: [{path, line, track, priority, id}]}.
    Within one script, `A.AnimationId = "rbxassetid://N"`, `T = x:LoadAnimation(A)` and `T.Priority = Enum....X` tie
    track T to id N, so a priority is known for that id."""
    from mif_roblox import domain_looks as LK
    rx = asset_re or LK.ASSET_ID
    ids, loads, prios = {}, [], []
    for s in sources:
        path = s.get("path")
        path = V.join_path(path) if isinstance(path, list) else str(path)
        var_id, track_anim = {}, {}
        for ln, line in enumerate((s.get("source") or "").splitlines(), 1):
            code = line.split("--", 1)[0]
            if ANIM_LINE.search(code):
                for m in rx.finditer(code):
                    ids.setdefault(int(m.group(1)), []).append({"path": path, "line": ln, "text": code.strip()[:120]})
            for m in VAR_ID.finditer(code):
                var_id[m.group(1)] = int(m.group(2))
            if LOAD_SITE.search(code):
                m = VAR_LOAD.search(code)
                row = {"path": path, "line": ln, "humanoid": bool(HUMANOID_LOAD.search(code)), "text": code.strip()[:120]}
                if m:
                    track_anim[m.group(1)] = m.group(2)
                    row.update(track=m.group(1), anim=m.group(2), id=var_id.get(m.group(2)))
                loads.append(row)
            for m in PRIORITY_SET.finditer(code):
                anim = track_anim.get(m.group(1))
                prios.append({"path": path, "line": ln, "track": m.group(1), "priority": m.group(2),
                              "id": var_id.get(anim) if anim else None})
    return {"ids": ids, "loads": loads, "prios": prios}


def priority_findings(scan, per_id):
    """Findings from priorities: priority-conflict (one id set to two or more priorities), set-over-asset (a set priority
    other than the clip's own) and same-priority-loops (two looped clips one script loads at the same priority, the set
    one or else the clip's own)."""
    out, set_for = [], {}
    for p in scan["prios"]:
        if p["id"]:
            set_for.setdefault(p["id"], {}).setdefault(p["priority"], []).append("%s:%d" % (p["path"], p["line"]))
    for i, ps in sorted(set_for.items()):
        if len(ps) > 1:
            out.append({"kind": "priority-conflict", "severity": "warn", "id": i, "sites": ps,
                        "why": "set to %s at different sites" % ", ".join(sorted(ps)), "fix": "give the clip one priority"})
        own = (per_id.get(i) or {}).get("priority")
        for pr, sites in sorted(ps.items()):
            if own and pr != own:
                out.append({"kind": "set-over-asset", "severity": "info", "id": i, "sites": sites,
                            "why": "the clip's own priority is %s; %s sets %s" % (own, sites[0], pr),
                            "fix": "none needed if meant"})
    by_script = {}
    for ld in scan["loads"]:
        if ld.get("id"):
            by_script.setdefault(ld["path"], {})[ld["id"]] = None
    for p in scan["prios"]:
        if p["id"] and p["path"] in by_script and p["id"] in by_script[p["path"]]:
            by_script[p["path"]][p["id"]] = p["priority"]
    for path, idmap in sorted(by_script.items()):
        groups = {}
        for i, pr in sorted(idmap.items()):
            info = per_id.get(i) or {}
            eff = pr or info.get("priority")
            if info.get("loop") and eff:
                groups.setdefault(eff, []).append(i)
        for pr, lst in sorted(groups.items()):
            if len(lst) > 1:
                out.append({"kind": "same-priority-loops", "severity": "warn", "path": path, "priority": pr, "ids": lst,
                            "why": "%d looped clips at %s loaded in one script blend by weight when both play" % (len(lst), pr),
                            "fix": "stop one before playing the other, or give them different priorities"})
    return out


def _anim_info(i):
    """{exists, type, creator, loads, priority, loop} for one id: MarketplaceService:GetProductInfoAsync (public), then
    KeyframeSequenceProvider:GetKeyframeSequenceAsync for the clip's Priority and Loop and whether it holds a Keyframe. An id
    that does not exist can come back as an empty KeyframeSequence (Priority Action, Loop true: a new one's defaults), so
    a clip with no keyframe does not load."""
    from mif_roblox import domain_looks as LK
    info = {}
    r = T.rbx_call("MarketplaceService", "GetProductInfoAsync", [i, "Asset"], timeout=60)
    rec = r.get("value") if r.get("ok") and isinstance(r.get("value"), dict) else None
    if rec:
        c = rec.get("Creator") if isinstance(rec.get("Creator"), dict) else {}
        info.update(exists=True, name=rec.get("Name"), type=LK.ASSET_TYPES.get(rec.get("AssetTypeId"), rec.get("AssetTypeId")),
                    creator={"id": c.get("CreatorTargetId") or c.get("Id"), "type": c.get("CreatorType"),
                             "name": c.get("Name")})
    else:
        info.update(exists=False, infoError=r.get("error") or "no record")
    k = T.rbx_call("KeyframeSequenceProvider", "GetKeyframeSequenceAsync", ["rbxassetid://%d" % i], timeout=60)
    h = (k.get("value") or {}).get("handle") if k.get("ok") and isinstance(k.get("value"), dict) else None
    if not h:
        info.update(loads=False, loadError=k.get("error") or "no KeyframeSequence")
        return info
    # the handle is kept, never released: the provider answers one cached instance per id, and release_handle Destroys
    # it, after which every later call answers that destroyed, empty sequence (RB903, as rbx_anim_preview keeps it)
    rows, route = G._many([{"target": {"handle": h}, "props": ["Priority", "Loop"],
                            "calls": [{"method": "FindFirstChildOfClass", "args": ["Keyframe"]}]}])
    row = (rows or [{}])[0]
    if rows is None or row.get("error") is not None:
        info.update(loads=False, loadError="the clip did not read: %s" % (row.get("error") or route.get("error")))
        return info
    v = row.get("values") or {}
    first = ((row.get("returns") or [[None]])[0] or [None])[0]
    has = isinstance(first, dict) and first.get("$t") not in (None, "nil")
    info.update(loads=has, priority=_enum(V.decode(v.get("Priority"))) if has else None,
                loop=bool(V.decode(v.get("Loop"))) if has else None)
    if not has:
        info["loadError"] = "an empty KeyframeSequence came back (no Keyframe)"
    return info


def _id_findings(i, info, owner, where):
    out = []
    if not info.get("exists") and not info.get("loads"):
        out.append({"kind": "missing", "severity": "fail", "id": i, "path": where,
                    "why": "no Marketplace record (%s) and no clip loads (%s)" % (info.get("infoError"), info.get("loadError")),
                    "fix": "replace the id with one that exists"})
    elif info.get("exists") and info.get("type") != "Animation":
        out.append({"kind": "not-animation", "severity": "fail", "id": i, "path": where,
                    "why": "id %d is a %s, not an Animation" % (i, info.get("type")), "fix": "use the Animation's own id"})
    elif info.get("exists"):
        cid, ctype = (info.get("creator") or {}).get("id"), (info.get("creator") or {}).get("type")
        if cid == ROBLOX_ID:
            pass
        elif not owner["id"]:
            out.append({"kind": "owner-unknown", "severity": "info", "id": i, "path": where,
                        "why": "the place is not published (CreatorId 0): whether %s %s may play it cannot be checked"
                               % (ctype, cid), "fix": "audit again on the published place"})
        elif cid != owner["id"] or str(ctype) != str(owner["type"]):
            out.append({"kind": "foreign-owner", "severity": "fail", "id": i, "path": where,
                        "why": "made by %s %s (%s); the experience is %s %s's" % (
                            ctype, cid, (info.get("creator") or {}).get("name"), owner["type"], owner["id"]),
                        "fix": "upload the clip under the experience's owner and use that id"})
        if not info.get("loads"):
            out.append({"kind": "wont-load", "severity": "warn", "id": i, "path": where,
                        "why": "the clip did not load for this account: %s" % info.get("loadError"),
                        "fix": "check its permissions for the experience's owner"})
    return out


@_tool
def rbx_anim_audit(root: Any = "game", check: bool = True, max_scripts: int = 5000) -> dict:
    "Roblox Studio: every animation id the place can play, and whether each can. Read statically under root ('game' reads the place's own services; or a path): every Animation instance's `Animation.AnimationId`, every rbxassetid:// or asset ?id= literal on a script line that mentions an animation (script_scan, up to max_scripts scripts, comments skipped), every `:LoadAnimation(` site (one called on a name that starts Humanoid or humanoid is flagged: Humanoid:LoadAnimation is deprecated for `Animator:LoadAnimation`) and every `.Priority = Enum.AnimationPriority.<item>` a script sets; within one script `A.AnimationId = \"rbxassetid://N\"`, `T = x:LoadAnimation(A)` and `T.Priority = ...` tie that priority to id N. With check (default true), up to 100 ids are read: `MarketplaceService:GetProductInfoAsync` (a public read: exists, asset type, creator) and `KeyframeSequenceProvider:GetKeyframeSequenceAsync` (whether the clip loads for this Studio's account - it holds a Keyframe - with its own Priority and Loop; an empty sequence is not a load; the clip lives outside the place and is kept, not released: releasing it destroys the provider's cached copy for the rest of the session, RB903). Findings: missing (fail: no Marketplace record and no clip loads), not-animation (fail: an asset of another type), foreign-owner (fail: the creator is neither the experience's, game.CreatorId and CreatorType, nor Roblox - a clip plays only in its owner's experiences; on an unpublished place, CreatorId 0, it is owner-unknown, info), wont-load (warn: a record but no clip loads for this account), humanoid-load (warn), priority-conflict (warn: one id set to two priorities), same-priority-loops (warn: two looped clips one script loads at one priority) and set-over-asset (info: a set priority other than the clip's own). A root with no animation id and no LoadAnimation site fails: nothing found is not clean. Read only."
    from mif_roblox import domain_logic as DLG
    from mif_roblox import domain_looks as LK
    if not isinstance(check, bool):
        return _no("check is true or false")
    got, refusal = DLG._audit_sources(root, None, None, max_scripts)
    if got is None:
        return refusal
    sources, _origin, truncated, _where = got
    scan = scan_animation_sources(sources)
    inst, inst_trunc, err = LK.collect(root, ["Animation"])
    if err:
        return err
    inst_ids = {}
    if inst:
        rows = _rows([{"target": x["reach"], "props": ["AnimationId"]} for x in inst], "the Animation instances")
        for x, row in zip(inst, rows):
            i = LK.asset_id(V.decode((row.get("values") or {}).get("AnimationId")) or "")
            if i:
                inst_ids.setdefault(i, []).append(x["path"])
    all_ids = sorted(set(scan["ids"]) | set(inst_ids))
    if not all_ids and not scan["loads"]:
        return _no("no animation id and no LoadAnimation site under %s: nothing found is not clean" % (root or "game"),
                   ran=True, scriptsRead=len(sources))
    g = T._rbx("get_props", target=[], props=["CreatorId", "CreatorType"])
    gv = {k: V.decode(x) for k, x in (g.get("values") or {}).items()} if g.get("ok") else {}
    owner = {"id": gv.get("CreatorId"), "type": _enum(gv.get("CreatorType"))}
    findings, per_id, rows_out = [], {}, []
    for n, i in enumerate(all_ids):
        uses = [dict(u, kind="script") for u in scan["ids"].get(i, [])] + [
            {"path": p, "kind": "Animation"} for p in inst_ids.get(i, [])]
        row = {"id": i, "uses": len(uses), "where": uses[:8]}
        if check and n < MAX_IDS:
            info = _anim_info(i)
            per_id[i] = info
            row.update(info)
            findings += _id_findings(i, info, owner, uses[0]["path"] if uses else None)
        rows_out.append(row)
    for ld in scan["loads"]:
        if ld["humanoid"]:
            findings.append({"kind": "humanoid-load", "severity": "warn", "path": "%s:%d" % (ld["path"], ld["line"]),
                             "why": "Humanoid:LoadAnimation is deprecated", "fix": "load through the Humanoid's Animator"})
    findings += priority_findings(scan, per_id)
    fails = [f for f in findings if f["severity"] == "fail"]
    counts = {}
    for f in findings:
        counts[f["kind"]] = counts.get(f["kind"], 0) + 1
    out = {"ok": not fails, "ran": True, "root": "game" if root in (None, "game") else root, "scriptsRead": len(sources),
           "truncated": bool(truncated or inst_trunc), "ids": rows_out, "loadSites": scan["loads"][:200],
           "prioritySets": scan["prios"][:200], "animationInstances": sum(len(v) for v in inst_ids.values()),
           "experienceOwner": owner, "checked": min(len(all_ids), MAX_IDS) if check else 0,
           "notChecked": max(0, len(all_ids) - MAX_IDS) if check else len(all_ids), "counts": counts,
           "findings": findings[:300],
           "cannotSee": ["an id built at run time (string joins, a table read from a DataStore) is not read",
                         "a track whose Animation comes from another script or an instance path is not tied to its id"]}
    if fails:
        out["error"] = "%d animation fault(s): %s" % (len(fails), ", ".join(sorted({f["kind"] for f in fails})))
    return out


T._join_late(__all__, globals())
