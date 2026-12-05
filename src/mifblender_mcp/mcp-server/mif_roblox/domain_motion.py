# Copyright 2026 Mifsopo. All Rights Reserved.
"""Physics and animation over the generic plugin ops (the internal notes, "Physics and animation: assemblies, constraints, chains,
ballistics, clips, tweens and grips").

Physics: rbx_assembly_report (what the solver sees as one body), rbx_constraint_audit (constraints that cannot do what
they say), rbx_chain_build (ropes, chains, bridges and springs between two points, with a settle test) and
rbx_ballistics (a projectile arc solved for a target and flown by Studio's solver). Animation: rbx_anim_inspect,
rbx_anim_markers, rbx_anim_seam and rbx_anim_mirror over a KeyframeSequence, rbx_tween_preview over TweenService, and
rbx_tool_grip for Tool.Grip.

Nothing here talks to the plugin with an op of its own: reads go through read_many (domain_geo._many), writes through
the plugin's batch op or rbx_batch (one recording, all or nothing), stepping through the step_physics op, and a clip is
read with domain_anim_data.read_sequence and built with rbx_keyframes_set. Every write is one undo step and is read
back; a check that only measures (the settle test, the flown arc, the tween stills, the held tool) runs inside an undo
group that is cancelled, and the place is read again to prove it is as it was.

NEVER RAISE: every failure is {"ok": False, ...}.
"""
import functools
import math
import time
from typing import Any

from mif_roblox import domain_anim_data as AD  # noqa: E402 - tools.py imports this module after these
from mif_roblox import domain_geo as G  # noqa: E402
from mif_roblox import domain_ui_physics as DU  # noqa: E402
from mif_roblox import tools as T  # noqa: E402
from mif_roblox import values as V  # noqa: E402

__all__ = []

SCRATCH = ["Workspace", "MifScratch"]
MAX_PARTS = 5000             # parts one assembly report reads
MAX_CONSTRAINTS = 2000       # constraints one audit reads
PAGE = 500                   # the query op's largest page
MAX_LINKS = 60               # chain links: the settle test steps every link in one rbx_physics_step (100 parts at most)
MAX_SAMPLES = 64             # arc samples and tween samples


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


def _r(x, n=4):
    return G._r(x, n)


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _mul(a, k):
    return [x * k for x in a]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _len(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _len(a)
    return [x / n for x in a] if n > 1e-9 else None


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _col(rot, i):
    """Column i of a row-major 3x3 rotation: the frame's X (0), Y (1) or Z (2) axis in world space."""
    return [rot[i], rot[3 + i], rot[6 + i]]


def _rot_cols(x, y, z):
    """A row-major rotation whose columns are x, y and z."""
    return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]


def _key(p):
    return G._key(p)


def _path(p):
    return V.join_path(p) if isinstance(p, list) else p


def _root(root):
    if root in ("game", "", None):
        return []
    parts = V.split_path(root)
    if parts is None:
        raise DU._Refused(_no("root is a dot path from game ('Workspace.Level') or a list of names, got %r" % (root,),
                              refusedRule="type"))
    return parts


def _query(root_parts, class_name, limit):
    """Every instance of class_name under root_parts by the query op's pages: (rows [{path, className}], total, cut).
    Raises _Refused when a page fails: a partial list read as the whole would report a clean place."""
    rows, page, total = [], 0, 0
    while True:
        q = T._rbx("query", root=root_parts, className=class_name, page=page, pageSize=PAGE)
        if not q.get("ok"):
            raise DU._Refused(dict(q, ok=False, error="the query of %s under %s failed: %s" % (
                class_name, V.join_path(root_parts) or "game", q.get("error"))))
        total = q.get("total") or 0
        for m in q.get("matches") or []:
            if len(rows) >= limit:
                return rows, total, True
            rows.append({"path": list(m["path"]), "className": m.get("className")})
        if not q.get("more"):
            return rows, total, False
        page += 1


def _many(items, props=None, calls=None):
    rows, route = G._many(items, props, calls)
    if rows is None:
        raise DU._Refused(dict(route, ok=False, error="read_many failed: %s" % route.get("error")))
    return rows


def _ref(w):
    """A wire Instance value -> its path list, or None for nil."""
    if isinstance(w, dict) and w.get("$t") == "Instance" and isinstance(w.get("path"), list):
        return list(w["path"])
    return None


def _cat():
    cat, err = T._catalog()
    if err:
        raise DU._Refused(err)
    return cat


def _gate(paths, what):
    """None when the panel's mode lets a write touch paths (domain_geo's scratch rule), else raises the refusal."""
    ping = G._ping()
    if not ping.get("ok"):
        raise DU._Refused(dict(ping, ok=False))
    bad = G._scratch_refusal(ping, paths, what)
    if bad:
        raise DU._Refused(bad)
    return ping


def _create_op(cat, cls, parent, name, props):
    wire, err = T._encode_props(cat, cls, props) if props else ({}, None)
    if err:
        raise DU._Refused(err)
    return {"op": "create", "args": {"className": cls, "parent": list(parent), "name": name, "props": wire, "tags": []}}


def _batch(plan, what, timeout=180):
    r = T._rbx("batch", ops=plan, timeout=timeout)
    if not r.get("ok"):
        raise DU._Refused(dict(r, ok=False, verified=False, undoSteps=0, error="%s: %s%s" % (
            what, r.get("error"), " (Studio cancelled the batch, nothing was changed)" if r.get("cancelled") else "")))
    return r


# ================================================================ rbx_assembly_report
ASSEMBLY_PROPS = ["Anchored", "AssemblyRootPart", "AssemblyMass", "AssemblyCenterOfMass", "Mass", "Massless",
                  "AssemblyLinearVelocity"]


def _region_of(p, cell, regions):
    if regions:
        for name, (lo, hi) in regions.items():
            if all(lo[i] <= p[i] <= hi[i] for i in range(3)):
                return name
        return "outside"
    return "%d,%d" % (math.floor(p[0] / cell), math.floor(p[2] / cell))


@_tool
def rbx_assembly_report(root: Any = "Workspace", cell: float = 64, regions: dict = None, top: int = 50,
                        limit: int = MAX_PARTS) -> dict:
    "Roblox Studio: what the physics solver sees under root (default Workspace): every BasePart (Terrain left out, up to limit, default 5000) grouped into assemblies by BasePart.AssemblyRootPart, each with its part count, BasePart.AssemblyMass, BasePart.AssemblyCenterOfMass, anchored or not (any part Anchored anchors the whole assembly), AssemblyLinearVelocity, and its network owner when Studio can read it (BasePart:GetNetworkOwner on the root of an unanchored assembly: nil reads as the server; GetNetworkOwnershipAuto beside it; an anchored assembly has no owner). Unanchored assemblies are counted by region: the cell-stud grid on x and z (cell, default 64) or, with regions {name: [[min x, y, z], [max x, y, z]]}, by those boxes (outside for the rest), each with its count and mass. The top heaviest assemblies are listed (top, default 50). Totals sum AssemblyMass once per assembly, never per part. Read only; no part under root fails."
    rparts = _root(root)
    if not (_num(cell) and cell > 0):
        return _no("cell is a positive number of studs")
    if regions is not None:
        if not isinstance(regions, dict) or not regions or not all(
                isinstance(k, str) and isinstance(v, list) and len(v) == 2 and _vec(v[0]) and _vec(v[1])
                for k, v in regions.items()):
            return _no("regions maps a name to [[min x, y, z], [max x, y, z]]")
        regions = {k: ([min(a, b) for a, b in zip(*v)], [max(a, b) for a, b in zip(*v)]) for k, v in regions.items()}
    if not (isinstance(top, int) and 0 <= top <= 1000):
        return _no("top is 0-1000")
    if not (isinstance(limit, int) and 1 <= limit <= MAX_PARTS):
        return _no("limit is 1-%d" % MAX_PARTS)
    found, total, cut = _query(rparts, "BasePart", limit)
    found = [f for f in found if f["className"] != "Terrain"]
    if not found:
        return {"ok": False, "scanned": total, "root": V.join_path(rparts) or "game",
                "error": "no BasePart under %s: nothing read is not an empty world" % (V.join_path(rparts) or "game")}
    rows = _many([{"target": f["path"]} for f in found], props=ASSEMBLY_PROPS)
    asm, errors = {}, []
    for f, row in zip(found, rows):
        if row.get("error"):
            errors.append({"path": V.join_path(f["path"]), "error": row["error"]})
            continue
        v = row.get("values") or {}
        rk = _key(_ref(v.get("AssemblyRootPart")) or f["path"])
        a = asm.setdefault(rk, {"root": V.join_path(list(rk)), "parts": 0, "anchored": False, "partPaths": []})
        a["parts"] += 1
        a["anchored"] = a["anchored"] or v.get("Anchored") is True
        if len(a["partPaths"]) < 10:
            a["partPaths"].append(V.join_path(f["path"]))
        if tuple(f["path"]) == rk or "mass" not in a:
            a["mass"] = v.get("AssemblyMass")
            a["centerOfMass"] = _r(G._v3(v.get("AssemblyCenterOfMass")))
            a["velocity"] = _r(G._v3(v.get("AssemblyLinearVelocity")))
    loose = [k for k, a in asm.items() if not a["anchored"]]
    owners = {}
    if loose:
        orows = _many([{"target": list(k)} for k in loose], calls=[{"method": "GetNetworkOwner", "args": []}])
        arows = _many([{"target": list(k)} for k in loose], calls=[{"method": "GetNetworkOwnershipAuto", "args": []}])
        for k, o, au in zip(loose, orows, arows):
            if o.get("error"):
                owners[k] = {"networkOwner": None, "networkOwnerError": o["error"]}
                continue
            w = ((o.get("returns") or [[None]])[0] or [None])[0]
            who = _ref(w)
            owners[k] = {"networkOwner": "server" if who is None else V.join_path(who),
                         "networkOwnershipAuto": None if au.get("error") else ((au.get("returns") or [[None]])[0] or [None])[0]}
    by_region = {}
    for k in loose:
        a = asm[k]
        a.update(owners.get(k, {}))
        com = a.get("centerOfMass")
        if com:
            reg = _region_of(com, cell, regions)
            b = by_region.setdefault(reg, {"count": 0, "mass": 0.0})
            b["count"] += 1
            b["mass"] = _r(b["mass"] + (a["mass"] if _num(a.get("mass")) else 0.0))
            if not regions:
                ix, iz = (int(x) for x in reg.split(","))
                b["box"] = [[ix * cell, iz * cell], [(ix + 1) * cell, (iz + 1) * cell]]
    allv = list(asm.values())
    unanch = [a for a in allv if not a["anchored"]]
    heavy = sorted(unanch, key=lambda a: -(a["mass"] if _num(a.get("mass")) else 0))
    return {"ok": not errors, "root": V.join_path(rparts) or "game", "parts": sum(a["parts"] for a in allv),
            "assemblies": len(allv), "anchoredAssemblies": len(allv) - len(unanch), "unanchoredAssemblies": len(unanch),
            "unanchoredMass": _r(sum(a["mass"] for a in unanch if _num(a.get("mass")))),
            "byRegion": dict(sorted(by_region.items(), key=lambda kv: -kv[1]["count"])),
            "regionKind": "boxes" if regions else "grid %g studs on x and z" % cell,
            "heaviest": heavy[:top], "anchored": [a["root"] for a in allv if a["anchored"]][:top],
            "truncated": cut, "scanned": total, "errors": errors[:50],
            "error": "%d parts could not be read" % len(errors) if errors else None}


# ================================================================ rbx_constraint_audit
COINCIDENT = ("BallSocketConstraint", "HingeConstraint", "UniversalConstraint", "RigidConstraint")
ON_AXIS = ("PrismaticConstraint", "CylindricalConstraint")
ALWAYS_ONE = ("VectorForce", "Torque", "LinearVelocity", "AngularVelocity")
MAYBE_ONE = ("AlignPosition", "AlignOrientation")
DRIVES = {"AlignPosition": "position", "LinearVelocity": "position", "AlignOrientation": "orientation",
          "AngularVelocity": "orientation"}
CLASS_PROPS = {"RopeConstraint": ["Length"], "RodConstraint": ["Length"],
               "SpringConstraint": ["LimitsEnabled", "MinLength", "MaxLength", "FreeLength"],
               "HingeConstraint": ["ActuatorType"], "PrismaticConstraint": ["ActuatorType"],
               "CylindricalConstraint": ["ActuatorType"], "AlignPosition": ["Mode"], "AlignOrientation": ["Mode"]}
PROBLEMS = ("missing", "far", "anchored-ends", "same-assembly", "fighting")


def _enum(w):
    """An enum property as read_many answers it (a wire EnumItem) -> its item name."""
    d = V.decode(w) if isinstance(w, dict) else w
    if isinstance(d, dict):
        d = d.get("v") or d.get("name")
    return d.rsplit(".", 1)[-1] if isinstance(d, str) else d


def _two_needed(cls, vals):
    if cls in ALWAYS_ONE:
        return False
    if cls in MAYBE_ONE:
        return _enum(vals.get("Mode")) != "OneAttachment"
    return True


@_tool
def rbx_constraint_audit(root: Any = "Workspace", tolerance: float = 0.05, limit: int = MAX_CONSTRAINTS) -> dict:
    "Roblox Studio: every Constraint under root (default Workspace, up to limit, default 2000) checked for what keeps it from working. missing: Constraint.Attachment0 empty, Attachment1 empty where the class needs two (a VectorForce, Torque, LinearVelocity, AngularVelocity, or an AlignPosition/AlignOrientation in OneAttachment mode needs one), or an attachment that is not under a BasePart. far: the attachments are further apart than the class holds them - a ball socket, hinge, universal or rigid constraint's two ends more than tolerance studs apart (default 0.05), a rope's ends further than Length, a rod's not at Length, a spring with limits outside MinLength-MaxLength, a prismatic or cylindrical end off its attachment0's X axis. anchored-ends: every end's assembly is anchored, so it can move nothing. same-assembly: both ends in one assembly (welded together), so it holds nothing. fighting: two enabled movers driving the same assembly the same way (AlignPosition or LinearVelocity; AlignOrientation or AngularVelocity), two motor or servo hinges between one pair of assemblies, or two rods between one pair at different lengths. disabled (Enabled false) and inactive (Enabled but not Constraint.Active) are listed as info. Each row has the attachments' distance and every finding; ok is false when any missing, far, anchored-ends, same-assembly or fighting is found. Read only; no constraint under root fails."
    rparts = _root(root)
    if not (_num(tolerance) and 0 < tolerance <= 10):
        return _no("tolerance is above 0 and at most 10 studs")
    if not (isinstance(limit, int) and 1 <= limit <= MAX_CONSTRAINTS):
        return _no("limit is 1-%d" % MAX_CONSTRAINTS)
    cat = _cat()
    found, total, cut = _query(rparts, "Constraint", limit)
    if not found:
        return {"ok": False, "scanned": total, "root": V.join_path(rparts) or "game",
                "error": "no Constraint under %s: nothing read is not a clean audit" % (V.join_path(rparts) or "game")}
    items = []
    for f in found:
        extra = [p for p in CLASS_PROPS.get(f["className"], []) if cat.property_type(f["className"], p)]
        items.append({"target": f["path"], "props": ["Enabled", "Active", "Attachment0", "Attachment1"] + extra})
    rows = _many(items)
    atts = {}
    for row in rows:
        v = row.get("values") or {}
        for k in ("Attachment0", "Attachment1"):
            p = _ref(v.get(k))
            if p:
                atts[tuple(p)] = None
    alist = list(atts)
    arows = _many([{"target": list(a)} for a in alist], props=["WorldCFrame", "Parent"]) if alist else []
    parts = {}
    for a, row in zip(alist, arows):
        v = row.get("values") or {}
        par = _ref(v.get("Parent"))
        atts[a] = {"cf": G._cf(v.get("WorldCFrame")), "part": tuple(par) if par else None, "error": row.get("error")}
        if par:
            parts[tuple(par)] = None
    plist = list(parts)
    crow = _many([{"target": list(p)} for p in plist], props=["Anchored", "AssemblyRootPart"]) if plist else []
    for p, row in zip(plist, crow):
        v = row.get("values") or {}
        parts[p] = None if row.get("error") else {"anchored": v.get("Anchored") is True,
                                                  "assembly": tuple(_ref(v.get("AssemblyRootPart")) or p),
                                                  "className": row.get("className")}
    # Anchored by assembly: an assembly is anchored when any of its parts is; only the parts read here are known.
    anchored_asm = {x["assembly"] for x in parts.values() if x and x["anchored"]}
    out_rows, counts = [], {}

    def add(row, kind, detail):
        row["findings"].append({"kind": kind, "detail": detail})
        counts[kind] = counts.get(kind, 0) + 1

    drives, hinges, rods = {}, {}, {}
    for f, row in zip(found, rows):
        res = {"path": V.join_path(f["path"]), "className": f["className"], "findings": []}
        out_rows.append(res)
        if row.get("error"):
            res["error"] = row["error"]
            continue
        v = row.get("values") or {}
        cls = f["className"]
        res.update(enabled=v.get("Enabled"), active=v.get("Active"))
        ends = []
        for k in ("Attachment0", "Attachment1"):
            p = _ref(v.get(k))
            if p is None:
                if k == "Attachment0" or _two_needed(cls, v):
                    add(res, "missing", "%s is empty" % k)
                ends.append(None)
                continue
            a = atts.get(tuple(p)) or {}
            info = parts.get(a.get("part")) if a.get("part") else None
            if not info or not cat.is_a(info.get("className") or "", "BasePart"):
                add(res, "missing", "%s (%s) is not under a BasePart" % (k, V.join_path(p)))
                ends.append(None)
                continue
            ends.append({"att": V.join_path(p), "cf": a.get("cf"), "part": a["part"], "assembly": info["assembly"],
                         "anchored": info["assembly"] in anchored_asm})
        if v.get("Enabled") is False:
            add(res, "disabled", "Enabled is false")
        elif v.get("Active") is False:
            add(res, "inactive", "Enabled but not Active: Studio's solver does not hold it now")
        live = [e for e in ends if e]
        if len(live) == 2 and live[0]["cf"] and live[1]["cf"]:
            p0, p1 = live[0]["cf"]["position"], live[1]["cf"]["position"]
            d = _len(_sub(p1, p0))
            res["distance"] = _r(d)
            if cls in COINCIDENT and d > tolerance:
                add(res, "far", "the ends are %.4g studs apart; a %s holds them together" % (d, cls))
            elif cls == "RopeConstraint" and _num(v.get("Length")) and d > v["Length"] + tolerance:
                add(res, "far", "the ends are %.4g studs apart, past the rope's Length %.4g" % (d, v["Length"]))
            elif cls == "RodConstraint" and _num(v.get("Length")) and abs(d - v["Length"]) > tolerance:
                add(res, "far", "the ends are %.4g studs apart; the rod holds them at Length %.4g" % (d, v["Length"]))
            elif cls == "SpringConstraint" and v.get("LimitsEnabled") and _num(v.get("MinLength")) and _num(v.get("MaxLength")) \
                    and not v["MinLength"] - tolerance <= d <= v["MaxLength"] + tolerance:
                add(res, "far", "the ends are %.4g studs apart, outside MinLength %.4g to MaxLength %.4g" % (
                    d, v["MinLength"], v["MaxLength"]))
            elif cls in ON_AXIS:
                ax = _col(live[0]["cf"]["rotation"], 0)
                off = _sub(p1, p0)
                perp = _len(_sub(off, _mul(ax, _dot(off, ax))))
                res["offAxis"] = _r(perp)
                if perp > tolerance:
                    add(res, "far", "attachment1 is %.4g studs off attachment0's X axis" % perp)
        if live and len(live) == len([e for e in ends]) and all(e["anchored"] for e in live) and \
                (len(live) == 2 or not _two_needed(cls, v)):
            add(res, "anchored-ends", "every end is in an anchored assembly (%s)" % ", ".join(
                V.join_path(list(e["assembly"])) for e in live))
        elif len(live) == 2 and live[0]["assembly"] == live[1]["assembly"]:
            add(res, "same-assembly", "both ends are in the assembly of %s: welded together, it holds nothing" %
                V.join_path(list(live[0]["assembly"])))
        working = v.get("Enabled") is not False and live and not any(
            x["kind"] in ("missing", "anchored-ends", "same-assembly") for x in res["findings"])
        if working:
            if cls in DRIVES:
                drives.setdefault((live[0]["assembly"], DRIVES[cls]), []).append(res)
            pair = tuple(sorted([live[0]["assembly"], live[1]["assembly"]])) if len(live) == 2 else None
            if cls == "HingeConstraint" and pair and _enum(v.get("ActuatorType")) in ("Motor", "Servo"):
                hinges.setdefault(pair, []).append(res)
            if cls == "RodConstraint" and pair and _num(v.get("Length")):
                rods.setdefault(pair, []).append((res, v["Length"]))
    for (asm_k, way), lst in drives.items():
        if len(lst) > 1:
            for res in lst:
                add(res, "fighting", "%d enabled movers drive the %s of the assembly of %s: %s" % (
                    len(lst), way, V.join_path(list(asm_k)), ", ".join(x["path"] for x in lst)))
    for pair, lst in hinges.items():
        if len(lst) > 1:
            for res in lst:
                add(res, "fighting", "%d motor or servo hinges join the same two assemblies: %s" % (
                    len(lst), ", ".join(x["path"] for x in lst)))
    for pair, lst in rods.items():
        if len(lst) > 1 and max(x[1] for x in lst) - min(x[1] for x in lst) > tolerance:
            for res, _l in lst:
                add(res, "fighting", "rods of lengths %s join the same two assemblies" % sorted(x[1] for x in lst))
    bad = [r for r in out_rows if r.get("error") or any(x["kind"] in PROBLEMS for x in r["findings"])]
    return {"ok": not bad, "root": V.join_path(rparts) or "game", "constraints": len(out_rows), "counts": counts,
            "problems": len(bad), "rows": out_rows, "truncated": cut, "scanned": total, "tolerance": tolerance,
            "error": "%d of %d constraints cannot do what they say: %s" % (len(bad), len(out_rows), ", ".join(
                "%s %d" % (k, counts[k]) for k in PROBLEMS if counts.get(k))) if bad else None}


# ================================================================ rbx_chain_build
# SpringConstraint.Stiffness defaults to 0, which holds nothing (RB3132): measured, a spring chain of defaults fell 305 studs in a
# 2 s settle, and one at a fixed Stiffness 2000 on 0.4-stud balls blew up (the step is far too long for that spring).
# When props name neither, each spring is tuned to its node's mass m (Plastic, 0.7 per cubic stud): a 4 Hz spring,
# k = m (2 pi 4)^2, damped at 0.7 of critical, c = 2 (0.7) m (2 pi 4).
SPRING_HZ = 4.0
SPRING_ZETA = 0.7
PLASTIC_DENSITY = 0.7
CHAIN_KINDS = {"rope": "RopeConstraint", "chain": "BallSocketConstraint", "bridge": "HingeConstraint",
               "spring": "SpringConstraint"}


def _end_point(cat, x, what):
    """(world point, part path or None) for a [x, y, z] point or a BasePart path (its Position)."""
    if _vec(x):
        return list(x), None
    p = V.split_path(x) if isinstance(x, (str, list)) else None
    if not p:
        raise DU._Refused(_no("%s is [x, y, z] or a part path" % what))
    r = T.rbx_get_props(p, ["Position"])
    if not r.get("ok"):
        raise DU._Refused(dict(r, ok=False, error="%s: %s" % (what, r.get("error"))))
    cls = r.get("className")
    if not cls or not cat.is_a(cls, "BasePart"):
        raise DU._Refused(_no("%s is a %s, not a BasePart" % (what, cls), refusedRule="wrong-class"))
    pos = r["values"]["Position"]
    return [pos["x"], pos["y"], pos["z"]], p


def chain_points(a, b, n, slack):
    """n + 1 joint points from a to b hanging as a parabola whose length is slack times the straight span (gravity -Y):
    arc ~ L (1 + 8/3 (h/L)^2) gives the sag h. Equal steps along the span; each link spans two neighbours."""
    d = _sub(b, a)
    L = _len(d)
    h = L * math.sqrt(3.0 * (slack - 1.0) / 8.0) if slack > 1 else 0.0
    pts = []
    for i in range(n + 1):
        t = i / n
        p = _add(a, _mul(d, t))
        p[1] -= 4.0 * h * t * (1.0 - t)
        pts.append(p)
    return pts, h


def _frame_along(p, q, side):
    """A CFrame at the midpoint of p-q whose Z axis runs p to q, X axis as near side as it can be: (cf, length)."""
    z = _unit(_sub(q, p))
    x = _unit(_sub(side, _mul(z, _dot(side, z)))) or _unit(_cross([0, 1, 0], z)) or [1, 0, 0]
    y = _cross(z, x)
    return {"position": _mul(_add(p, q), 0.5), "rotation": _rot_cols(x, y, z)}, _len(_sub(q, p))


def _local(cf, world_point):
    """A world point in a frame's own coordinates."""
    off = _sub(world_point, cf["position"])
    return [_dot(off, _col(cf["rotation"], i)) for i in range(3)]


@_tool
def rbx_chain_build(start: Any, finish: Any, kind: str = "chain", links: int = 10, slack: float = 1.05,
                    thickness: float = 0.4, width: float = 4, parent: Any = "Workspace.MifScratch", name: str = None,
                    props: dict = None, settle_steps: int = 120, dt: float = 1 / 60) -> dict:
    "Roblox Studio: a rope, chain, bridge or spring hung between two points, as one undo step, then a settle test. start and finish are [x, y, z] (an anchored 1-stud anchor part is made there) or a BasePart path (the end hangs on that part at its Position). links (2-60) parts are laid along a parabola whose length is slack (1-2, default 1.05) times the span, then joined end to end and to the anchors: kind rope, small balls joined by RopeConstraints of each gap's length; chain, links thickness thick joined by BallSocketConstraints at their shared ends; bridge, planks width wide and thickness thick joined by HingeConstraints across the span (attachments' X axis horizontal, square to it), a 0.05-stud gap between planks; spring, balls joined by SpringConstraints at FreeLength the gap. props are the constraint class's own (Stiffness, Damping, Restitution...), typed by the catalog. Everything goes in a Model (name, default the kind) under parent (default Workspace.MifScratch). Read back: every part, attachment and constraint by path, each constraint's Attachment0 and Attachment1, and every pair of joined attachments at the same world point (rope and spring: at their gap). The settle test (settle_steps 0-600 of dt seconds, default 120 of 1/60; 0 skips it) steps a copy of the model (the step_physics op) inside an undo group that is cancelled, so the chain is left as built and its undo step stays the only one: it answers each link's speed at the end, the lowest point's sag below the anchors' line, and the widest joint gap (chain and bridge: between joined ends; rope and spring: past the rope's length); settled is every link slower than 1 stud/s with no joint open past 0.1 studs."
    cat = _cat()
    if kind not in CHAIN_KINDS:
        return _no("kind is rope, chain, bridge or spring")
    if not (isinstance(links, int) and not isinstance(links, bool) and 2 <= links <= MAX_LINKS):
        return _no("links is 2-%d" % MAX_LINKS)
    if not (_num(slack) and 1 <= slack <= 2):
        return _no("slack is 1-2 (the chain's length over the span)")
    if not (_num(thickness) and 0.05 <= thickness <= 10) or not (_num(width) and 0.1 <= width <= 50):
        return _no("thickness is 0.05-10 studs and width 0.1-50")
    if not (isinstance(settle_steps, int) and 0 <= settle_steps <= 600) or not (_num(dt) and 0 < dt <= 0.1):
        return _no("settle_steps is 0-600 and dt above 0 and at most 0.1")
    cname = CHAIN_KINDS[kind]
    if props is not None:
        if not isinstance(props, dict) or set(props) & {"Attachment0", "Attachment1"}:
            return _no("props are the %s's own (the attachments are made here)" % cname)
        _w, err = T._encode_props(cat, cname, props) if props else (None, None)
        if err:
            return err
    par = V.split_path(parent)
    if not par:
        return _no("parent is a path")
    a, apart = _end_point(cat, start, "start")
    b, bpart = _end_point(cat, finish, "finish")
    span = _len(_sub(b, a))
    if span < 0.5:
        return _no("start and finish are %.3g studs apart: at least 0.5" % span)
    _gate([par], "rbx_chain_build")
    if not T._rbx("resolve", target=par).get("ok"):
        if list(par) == SCRATCH:
            made, err = DU._ensure_scratch()
            if err:
                return err
        else:
            return _no("parent %s is not in the place" % V.join_path(par), refusedRule="not-found")
    mname = DU._free_name(par, name or kind.capitalize())
    model = list(par) + [mname]
    pts, sag0 = chain_points(a, b, links, slack)
    side = _unit(_cross([0, 1, 0], _sub(b, a))) or [1, 0, 0]
    plan = [_create_op(cat, "Model", par, mname, {})]
    nodes = []          # every joined body: {"path", "cf", "size", "end"} ; anchors first and last
    for tag, p, ex in (("AnchorA", a, apart), ("AnchorB", b, bpart)):
        if ex is None:
            cf = {"position": p, "rotation": list(G.IDENT)}
            plan.append(_create_op(cat, "Part", model, tag, {"Anchored": True, "Size": [1, 1, 1], "CFrame": cf,
                                                               "CanCollide": False, "Material": "Metal"}))
            nodes.append({"path": model + [tag], "cf": cf, "anchor": True})
        else:
            pv = DU._call(ex, "GetPivot")
            cf = G._cf(pv.get("value")) if pv.get("ok") else None
            if cf is None:
                return _no("the pivot of %s could not be read: %s" % (V.join_path(ex), pv.get("error")))
            nodes.append({"path": list(ex), "cf": cf, "anchor": True, "given": True})
    anchor_a, anchor_b = nodes
    bodies = []
    if kind in ("rope", "spring"):
        for i in range(1, links):
            cf = {"position": pts[i], "rotation": list(G.IDENT)}
            nm = "Node%02d" % i
            plan.append(_create_op(cat, "Part", model, nm, {"Shape": "Ball", "Size": [thickness] * 3, "CFrame": cf,
                                                            "Anchored": False, "CanCollide": False,
                                                            "Material": "Plastic"}))
            bodies.append({"path": model + [nm], "cf": cf})
    else:
        for i in range(links):
            cf, ln = _frame_along(pts[i], pts[i + 1], side)
            nm = ("Plank%02d" if kind == "bridge" else "Link%02d") % (i + 1)
            size = [width, thickness, max(0.05, ln - 0.1)] if kind == "bridge" else [thickness, thickness, ln]
            plan.append(_create_op(cat, "Part", model, nm, {"Size": size, "CFrame": cf, "Anchored": False,
                                                            "CanCollide": kind == "bridge",
                                                            "Material": "WoodPlanks" if kind == "bridge" else "Metal"}))
            bodies.append({"path": model + [nm], "cf": cf})
    chain = [anchor_a] + bodies + [anchor_b]
    joints = []
    for j in range(len(chain) - 1):
        n0, n1 = chain[j], chain[j + 1]
        if kind in ("rope", "spring"):
            w0, w1 = n0["cf"]["position"] if not n0.get("given") else a, n1["cf"]["position"] if not n1.get("given") else b
        else:
            w0 = w1 = pts[j]
            if j == len(chain) - 2:
                w0 = w1 = pts[-1]
        rot = _rot_cols(side, [0, 1, 0], _cross(side, [0, 1, 0])) if kind == "bridge" else list(G.IDENT)
        an = ["J%02d_A0" % (j + 1), "J%02d_A1" % (j + 1)]
        locs = []
        for nd, w, nm in ((n0, w0, an[0]), (n1, w1, an[1])):
            loc = G.cf_mul(G.cf_inv(nd["cf"]), {"position": w, "rotation": rot})
            locs.append(loc)
            plan.append(_create_op(cat, "Attachment", nd["path"], nm, {"CFrame": loc}))
        gap = _len(_sub(w1, w0))
        cprops = dict(props or {})
        if kind == "rope":
            cprops.setdefault("Length", gap)
            cprops.setdefault("Visible", True)
        elif kind == "spring":
            cprops.setdefault("FreeLength", gap)
            m = PLASTIC_DENSITY * 4.0 / 3.0 * math.pi * (thickness / 2.0) ** 3
            w = 2 * math.pi * SPRING_HZ
            cprops.setdefault("Stiffness", m * w * w)
            cprops.setdefault("Damping", 2 * SPRING_ZETA * m * w)
            cprops.setdefault("Visible", True)
        cprops["Attachment0"] = n0["path"] + [an[0]]
        cprops["Attachment1"] = n1["path"] + [an[1]]
        jn = "Joint%02d" % (j + 1)
        plan.append(_create_op(cat, cname, model, jn, cprops))
        joints.append({"path": model + [jn], "a0": n0["path"] + [an[0]], "a1": n1["path"] + [an[1]], "gap": gap,
                       "length": cprops.get("Length"), "n0": n0, "n1": n1, "l0": locs[0], "l1": locs[1]})
    out = {"kind": kind, "model": V.join_path(model), "links": len(bodies), "joints": len(joints),
           "span": _r(span), "slack": slack, "builtSag": _r(sag0), "instances": len(plan)}
    _batch(plan, "rbx_chain_build")
    # Read back: every joint's ends and the attachments' world points.
    crow = _many([{"target": j["path"]} for j in joints], props=["Attachment0", "Attachment1", "Enabled"])
    aw = _many([{"target": x} for j in joints for x in (j["a0"], j["a1"])], props=["WorldPosition"])
    problems, worst = [], 0.0
    for i, (j, row) in enumerate(zip(joints, crow)):
        v = row.get("values") or {}
        if row.get("error") or _ref(v.get("Attachment0")) != j["a0"] or _ref(v.get("Attachment1")) != j["a1"]:
            problems.append("%s does not read back its attachments: %s" % (V.join_path(j["path"]), row.get("error") or v))
            continue
        p0, p1 = G._v3((aw[2 * i].get("values") or {}).get("WorldPosition")), G._v3((aw[2 * i + 1].get("values") or {}).get("WorldPosition"))
        if p0 is None or p1 is None:
            problems.append("%s: an attachment's WorldPosition did not read" % V.join_path(j["path"]))
            continue
        err = abs(_len(_sub(p1, p0)) - j["gap"])
        worst = max(worst, err)
        if err > 1e-3:
            problems.append("%s: its ends are %.4g studs apart, built at %.4g" % (V.join_path(j["path"]), _len(_sub(p1, p0)), j["gap"]))
    out.update(ok=not problems, verified=not problems, undoSteps=1, maxJointError=_r(worst, 6))
    if problems:
        return dict(out, error="; ".join(problems[:10]))
    if settle_steps:
        st = _settle(model, bodies, settle_steps, dt)
        after = st.get("after") or {}
        speeds = [_len(v) for _cf, v in after.values() if v]
        lows = [cf["position"][1] for cf, _v in after.values() if cf]
        line_low = min(a[1], b[1])
        gaps = []
        for j in joints:
            c0 = (after.get(tuple(j["n0"]["path"])) or (None,))[0] or j["n0"]["cf"]
            c1 = (after.get(tuple(j["n1"]["path"])) or (None,))[0] or j["n1"]["cf"]
            d = _len(_sub(G.cf_mul(c1, j["l1"])["position"], G.cf_mul(c0, j["l0"])["position"]))
            # chain and bridge: joined ends should meet; rope: past its Length is open; spring: stretch is reported
            gaps.append(d - (j["length"] if kind == "rope" else (j["gap"] if kind == "spring" else 0)))
        open_gap = max(gaps + [0.0])
        settled = bool(st.get("ok")) and bool(speeds) and max(speeds) < 1.0 and (kind == "spring" or open_gap <= 0.1)
        out["settle"] = {"ok": bool(st.get("ok")), "steps": st.get("steps"), "seconds": _r(settle_steps * dt),
                         "maxSpeed": _r(max(speeds)) if speeds else None,
                         "sag": _r(line_low - min(lows)) if lows else None, "maxJointGap": _r(open_gap),
                         "settled": bool(settled), "copyGone": st.get("copyGone"), "error": st.get("error")}
        if not st.get("ok"):
            out.update(ok=False, error="the settle test failed: %s" % st.get("error"))
    return out


def _settle(model, bodies, steps, dt):
    """Step a copy of the built model, never the model: inside an undo group that is cancelled after, the model is
    cloned beside itself and the copy's links stepped (the step_physics op). Measured: a cancelled step does not always
    put stepped parts back (4 of 8 chain links were left off, RB3138), and rbx_physics_step then pivots them back one
    PivotTo each - undo steps after the build's. A cancelled clone is simply gone. -> {ok, after {model-relative path:
    (cframe, velocity)}, copyGone}."""
    par, name = model[:-1], model[-1]
    cname = DU._free_name(par, name + "_Settle")
    copy = par + [cname]
    after = {}
    with DU._Group("MifBridge chain settle") as grp:
        if not grp.open:
            return grp.refused()
        cl = T._rbx("clone", target=model, parent=par, name=cname)
        if not cl.get("ok"):
            return dict(cl, ok=False, cancelled=grp.cancel())
        parts = [copy + x["path"][len(model):] for x in bodies]
        r = T._rbx("step_physics", parts=parts, count=steps, dt=dt, timeout=180)
        if not r.get("ok"):
            return dict(r, ok=False, cancelled=grp.cancel(), error="step_physics: %s" % r.get("error"))
        for x, row in zip(bodies, r.get("after") or []):
            after[tuple(x["path"])] = (G._cf(row.get("cframe")), G._v3(row.get("velocity")))
        cancelled = grp.cancel()
    gone = not T._rbx("resolve", target=copy).get("ok")
    ok = cancelled and gone and len(after) == len(bodies)
    return {"ok": ok, "after": after, "steps": r.get("steps"), "copyGone": gone,
            "error": None if ok else "the settle copy %s after the cancel" % ("is still there" if not gone else "did not step")}


# ================================================================ rbx_ballistics
def solve_arc(origin, target, g, speed=None, angle=None, flight_time=None, arc="low"):
    """The launch velocity that carries a point from origin to target under gravity g (studs/s^2, down -Y), no drag.
    One of speed (two angles, arc low or high), angle (degrees above horizontal) or flight_time; none gives the least
    speed. -> ({velocity, speed, angle, time, both?}, error)."""
    d = _sub(target, origin)
    x = math.hypot(d[0], d[2])
    y = d[1]
    if flight_time is not None:
        t = flight_time
        v = [d[0] / t, (y + 0.5 * g * t * t) / t, d[2] / t]
        return {"velocity": v, "speed": _len(v), "angle": math.degrees(math.atan2(v[1], math.hypot(v[0], v[2]))),
                "time": t}, None
    if x < 1e-6:
        return None, "the target is straight above or below the origin: give flight_time"
    hdir = [d[0] / x, 0.0, d[2] / x]

    def vel(sp, th):
        return [hdir[0] * sp * math.cos(th), sp * math.sin(th), hdir[2] * sp * math.cos(th)]

    def tof(sp, th):
        return x / (sp * math.cos(th))

    if speed is not None:
        v2 = speed * speed
        disc = v2 * v2 - g * (g * x * x + 2 * y * v2)
        vmin = math.sqrt(g * (y + math.hypot(x, y)))
        if disc < 0:
            return None, "speed %.4g cannot reach the target: the least speed that does is %.4g" % (speed, vmin)
        lo = math.atan((v2 - math.sqrt(disc)) / (g * x))
        hi = math.atan((v2 + math.sqrt(disc)) / (g * x))
        th = lo if arc == "low" else hi
        both = [{"arc": k, "angle": math.degrees(t), "time": tof(speed, t)} for k, t in (("low", lo), ("high", hi))]
        return {"velocity": vel(speed, th), "speed": speed, "angle": math.degrees(th), "time": tof(speed, th),
                "both": both, "leastSpeed": vmin}, None
    if angle is not None:
        th = math.radians(angle)
        den = 2 * math.cos(th) ** 2 * (x * math.tan(th) - y)
        if den <= 0 or abs(math.cos(th)) < 1e-9:
            return None, "at %.4g degrees the arc never comes down onto the target (aim above the line to it)" % angle
        sp = math.sqrt(g * x * x / den)
        return {"velocity": vel(sp, th), "speed": sp, "angle": angle, "time": tof(sp, th)}, None
    th = math.atan((y + math.hypot(x, y)) / x)
    sp = math.sqrt(g * (y + math.hypot(x, y)))
    return {"velocity": vel(sp, th), "speed": sp, "angle": math.degrees(th), "time": tof(sp, th), "least": True}, None


def arc_point(origin, v, g, t):
    return [origin[0] + v[0] * t, origin[1] + v[1] * t - 0.5 * g * t * t, origin[2] + v[2] * t]


@_tool
def rbx_ballistics(origin: list, target: Any, speed: float = None, angle: float = None, flight_time: float = None,
                   arc: str = "low", gravity: float = None, samples: int = 16, obstacles: bool = True,
                   ignore: list = None, check: bool = True, dt: float = 1 / 240, size: float = 1) -> dict:
    "Roblox Studio: a projectile arc from origin ([x, y, z]) to target ([x, y, z] or a part path, its Position), solved in closed form under gravity (default Workspace.Gravity, down -Y, no drag). Give one of speed (studs/s: the two angles that reach the target, arc low or high picks one, and the least speed that reaches it), angle (degrees above horizontal: the speed it takes) or flight_time (seconds: the velocity); none gives the least-speed shot. Answers the launch velocity, speed, angle, time of flight, apex and samples points along the arc (2-64, default 16). obstacles casts a ray along every arc segment (WorldRoot:Raycast, the instances in ignore left out) and answers the first hit before the target as blocked. check flies it in Studio: inside an undo group that is cancelled after, a ball size studs wide (CanCollide off, so obstacles are judged by the rays) is made under Workspace.MifScratch with that AssemblyLinearVelocity and stepped (the step_physics op, dt default 1/240) in chunks; each chunk's position is compared with the arc at the time its own fall says has passed, (vy0 - vy) / g, since StepPhysics' clock runs short of steps times dt (measured: 26.5 of 30 steps at 1/60, RB3130). Answers the flown points, the largest error from the arc, the miss distance at the time of flight, and whether the ball is gone after the cancel."
    if not _vec(origin):
        return _no("origin is [x, y, z]")
    given = [k for k, v in (("speed", speed), ("angle", angle), ("flight_time", flight_time)) if v is not None]
    if len(given) > 1:
        return _no("give one of speed, angle or flight_time (or none, for the least speed)")
    if speed is not None and not (_num(speed) and speed > 0):
        return _no("speed is above 0")
    if angle is not None and not (_num(angle) and -89.9 <= angle <= 89.9):
        return _no("angle is -89.9 to 89.9 degrees")
    if flight_time is not None and not (_num(flight_time) and 0 < flight_time <= 60):
        return _no("flight_time is above 0 and at most 60 seconds")
    if arc not in ("low", "high"):
        return _no("arc is low or high")
    if not (isinstance(samples, int) and 2 <= samples <= MAX_SAMPLES):
        return _no("samples is 2-%d" % MAX_SAMPLES)
    if not (_num(dt) and 1 / 1000 <= dt <= 0.1) or not (_num(size) and 0.05 <= size <= 20):
        return _no("dt is 1/1000-0.1 seconds and size 0.05-20 studs")
    cat = _cat()
    tgt, _tp = _end_point(cat, target, "target")
    if gravity is None:
        gv = T.rbx_get_props("Workspace", ["Gravity"])
        if not gv.get("ok"):
            return gv
        gravity = gv["values"]["Gravity"]
    if not (_num(gravity) and gravity > 0):
        return _no("gravity is above 0 (studs/s^2)")
    sol, why = solve_arc(origin, tgt, gravity, speed, angle, flight_time, arc)
    if why:
        return _no(why, refusedRule="unreachable")
    v, tf = sol["velocity"], sol["time"]
    ts = [tf * i / (samples - 1) for i in range(samples)]
    pts = [arc_point(origin, v, gravity, t) for t in ts]
    t_apex = v[1] / gravity
    out = {"ok": True, "origin": origin, "target": _r(tgt), "gravity": gravity, "velocity": _r(v), "speed": _r(sol["speed"]),
           "angle": _r(sol["angle"]), "time": _r(tf), "both": sol.get("both"), "leastSpeed": _r(sol.get("leastSpeed")),
           "apex": _r(arc_point(origin, v, gravity, t_apex)) if 0 < t_apex < tf else _r(max(pts, key=lambda p: p[1])),
           "samples": [{"t": _r(t), "position": _r(p)} for t, p in zip(ts, pts)]}
    if obstacles:
        filt = []
        for x in ignore or []:
            p = V.split_path(x)
            if not p:
                return _no("ignore is a list of instance paths")
            filt.append(V.join_path(p))
        rp, err = V.encode("RaycastParams", {"filterType": "Exclude", "filter": filt}, cat.enums)
        if err:
            return _no("RaycastParams: %s" % err)
        calls = [{"method": "Raycast", "args": [G._wv3(p), G._wv3(_sub(q, p)), rp]} for p, q in zip(pts, pts[1:])]
        rows = _many([{"target": ["Workspace"], "calls": calls}])
        rets = rows[0].get("returns") or []
        blocked = None
        for i, r in enumerate(rets):
            hit = V.decode((r or [None])[0]) if r else None
            if isinstance(hit, dict) and hit.get("position"):
                hp = G._v3(hit["position"]) or _xyz(hit["position"])
                if hp and _len(_sub(hp, tgt)) > size:
                    blocked = {"segment": i, "t": _r(ts[i]), "position": _r(hp), "instance": hit.get("instance"),
                               "normal": hit.get("normal")}
                    break
        out["blocked"] = blocked
        out["clear"] = blocked is None
    if check:
        out["flown"] = _fly(cat, origin, v, gravity, tf, tgt, dt, size, min(samples, 16))
        if not out["flown"].get("ok"):
            out.update(ok=False, error="the flight check failed: %s" % out["flown"].get("error"))
    return out


def _xyz(v):
    return DU._xyz(v)


def _fly(cat, origin, v, g, tf, tgt, dt, size, chunks):
    _gate([SCRATCH], "rbx_ballistics check")
    name = DU._free_name(SCRATCH, "MifBallistic")
    path = SCRATCH + [name]
    flown, worst, miss = [], 0.0, None
    with DU._Group("MifBridge ballistics check") as grp:
        if not grp.open:
            return grp.refused()
        mk = T._rbx("create", **_create_op(cat, "Part", SCRATCH, name, {
            "Shape": "Ball", "Size": [size] * 3, "CFrame": {"position": list(origin)}, "Anchored": False,
            "CanCollide": False, "AssemblyLinearVelocity": list(v)})["args"])
        if not mk.get("ok"):
            return dict(mk, ok=False, cancelled=grp.cancel())
        steps = max(1, int(math.ceil(tf / dt / chunks)))
        t_eff, last = 0.0, (0.0, list(origin))
        for _i in range(chunks * 3):
            r = T._rbx("step_physics", parts=[path], count=steps, dt=dt, timeout=120)
            if not r.get("ok"):
                return dict(r, ok=False, cancelled=grp.cancel(), error="step_physics: %s" % r.get("error"))
            st = (r.get("after") or [{}])[0]
            cf, vel = G._cf(st.get("cframe")), G._v3(st.get("velocity"))
            if cf is None or vel is None:
                return dict(_no("step_physics answered no state"), cancelled=grp.cancel())
            t_eff = (v[1] - vel[1]) / g
            want = arc_point(origin, v, g, t_eff)
            e = _len(_sub(cf["position"], want))
            worst = max(worst, e)
            flown.append({"t": _r(t_eff), "position": _r(cf["position"]), "arc": _r(want), "error": _r(e)})
            if t_eff >= tf:
                t0, p0 = last
                k = (tf - t0) / (t_eff - t0) if t_eff > t0 else 1.0
                at = _add(p0, _mul(_sub(cf["position"], p0), k))
                miss = _len(_sub(at, tgt))
                break
            last = (t_eff, cf["position"])
        cancelled = grp.cancel()
    gone = not T._rbx("resolve", target=path).get("ok")
    ok = miss is not None and gone and cancelled
    return {"ok": ok, "points": flown, "maxArcError": _r(worst), "miss": _r(miss), "stepsPerChunk": steps, "dt": dt,
            "cancelled": cancelled, "ballGone": gone,
            "error": None if ok else ("the ball never reached the time of flight" if miss is None else
                                      "the ball is still in the place after the cancel")}


# ================================================================ clips: shared
def _seq(target):
    """(path parts, read_sequence's answer) for a KeyframeSequence, or raises the refusal."""
    parts = V.split_path(target) if isinstance(target, (str, list)) else None
    if not parts:
        raise DU._Refused(_no("target is a KeyframeSequence path"))
    r = T._rbx("resolve", target=parts)
    if not r.get("ok"):
        raise DU._Refused(dict(r, ok=False))
    if r.get("className") != "KeyframeSequence":
        raise DU._Refused(_no("%s is a %s: this reads a KeyframeSequence (a published animation's keys are not in the "
                              "place)" % (V.join_path(parts), r.get("className")), refusedRule="wrong-class"))
    seq, err = AD.read_sequence(parts)
    if err:
        raise DU._Refused(dict(err, ok=False))
    if not seq["keyframes"]:
        raise DU._Refused(_no("%s has no Keyframe: nothing to read" % V.join_path(parts), refusedRule="empty"))
    return parts, seq


def _flat(poses, chain=()):
    """Every pose in a nested tree: [(joint name, chain of names from the keyframe, pose)]."""
    out = []
    for name, p in poses.items():
        c = list(chain) + [name]
        out.append((name, c, p))
        out.extend(_flat(p.get("children") or {}, c))
    return out


def _rot_angle(ra, rb):
    """Degrees between two row-major rotations: atan2 of the difference D = Ra^T Rb's skew part over (trace - 1) / 2.
    acos of the trace alone reads 0.017 degrees between two float32 copies of one rotation (measured on a read-back
    pose); the skew part keeps a small angle to float precision."""
    d = [sum(ra[3 * k + i] * rb[3 * k + j] for k in range(3)) for i in range(3) for j in range(3)]
    sn = 0.5 * math.sqrt((d[7] - d[5]) ** 2 + (d[2] - d[6]) ** 2 + (d[3] - d[1]) ** 2)
    cs = (d[0] + d[4] + d[8] - 1.0) / 2.0
    return math.degrees(math.atan2(sn, cs))


def _keyed(p):
    return _num(p.get("weight")) and p["weight"] > 0


def seam_of(seq, tolerance=1e-3, angle_tolerance=0.1):
    """The loop seam: each joint keyed (weight > 0) in the first and last keyframes, its position gap (studs) and
    rotation gap (degrees) between them; joints keyed at only one end listed apart."""
    kfs = seq["keyframes"]
    first, last = kfs[0], kfs[-1]
    f = {n: (c, p) for n, c, p in _flat(first["poses"]) if _keyed(p)}
    la = {n: (c, p) for n, c, p in _flat(last["poses"]) if _keyed(p)}
    rows = []
    for n in sorted(set(f) & set(la)):
        a, b = f[n][1]["cframe"], la[n][1]["cframe"]
        dp, da = _len(_sub(a[:3], b[:3])), _rot_angle(a[3:], b[3:])
        rows.append({"joint": n, "position": _r(dp, 6), "degrees": _r(da, 4),
                     "open": dp > tolerance or da > angle_tolerance})
    worst_p = max([r["position"] for r in rows] + [0.0])
    worst_a = max([r["degrees"] for r in rows] + [0.0])
    return {"first": first["name"], "firstTime": first["time"], "last": last["name"], "lastTime": last["time"],
            "joints": rows, "maxPosition": worst_p, "maxDegrees": worst_a,
            "open": [r["joint"] for r in rows if r["open"]],
            "onlyAtStart": sorted(set(f) - set(la)), "onlyAtEnd": sorted(set(la) - set(f)),
            "closed": len(kfs) > 1 and not any(r["open"] for r in rows) and not (set(f) ^ set(la))}


def _markers(seq):
    return [{"keyframe": k["name"], "time": k["time"], "name": n, "value": v}
            for k in seq["keyframes"] for n, v in sorted(k["markers"].items())]


DEFAULT_KF = ("Keyframe",)


def _named(seq):
    return [{"name": k["name"], "time": k["time"]} for k in seq["keyframes"] if k["name"] not in DEFAULT_KF]


# ================================================================ rbx_anim_inspect
@_tool
def rbx_anim_inspect(target: Any, tolerance: float = 1e-3, angle_tolerance: float = 0.1) -> dict:
    "Roblox Studio: a KeyframeSequence summarised from its own keys (domain_anim_data.read_sequence: KeyframeSequence:GetKeyframes, every Keyframe.Time, Pose CFrame, Weight and easing, KeyframeMarker.Value): length (the last Keyframe.Time), Loop, Priority, keyframe count and times, every joint (pose name) with how many keyframes key it (Weight above 0), how many only hold the nesting (Weight 0), its first and last keyed time and its easing styles, the KeyframeMarkers with their keyframe, time and value, the keyframes named something other than Keyframe (a Keyframe's name fires AnimationTrack.KeyframeReached), and the loop seam: each joint keyed in both the first and last keyframes, its position gap in studs and rotation gap in degrees, open past tolerance (default 0.001 studs) or angle_tolerance (default 0.1 degrees). A looped clip whose seam is open, or whose first keyframe is not at time 0, gets a warning. Read only; target must be a KeyframeSequence, and one with no Keyframe fails."
    if not (_num(tolerance) and tolerance > 0) or not (_num(angle_tolerance) and angle_tolerance > 0):
        return _no("tolerance and angle_tolerance are above 0")
    parts, seq = _seq(target)
    kfs = seq["keyframes"]
    joints = {}
    for k in kfs:
        for n, c, p in _flat(k["poses"]):
            j = joints.setdefault(n, {"joint": n, "parent": c[-2] if len(c) > 1 else None, "keyed": 0, "holders": 0,
                                      "first": None, "last": None, "easing": set()})
            if _keyed(p):
                j["keyed"] += 1
                j["first"] = k["time"] if j["first"] is None else j["first"]
                j["last"] = k["time"]
                j["easing"].add("%s %s" % (p.get("easing_style"), p.get("easing_direction")))
            else:
                j["holders"] += 1
    rows = [dict(j, easing=sorted(j["easing"])) for j in sorted(joints.values(), key=lambda x: (-x["keyed"], x["joint"]))]
    seam = seam_of(seq, tolerance, angle_tolerance)
    warnings = []
    if seq["loop"] and not seam["closed"]:
        warnings.append("Loop is on and the seam is open at %s (%.4g studs, %.4g degrees)%s" % (
            ", ".join(seam["open"]) or "-", seam["maxPosition"], seam["maxDegrees"],
            "; keyed at one end only: %s" % ", ".join(seam["onlyAtStart"] + seam["onlyAtEnd"])
            if seam["onlyAtStart"] or seam["onlyAtEnd"] else ""))
    if kfs[0]["time"] > 1e-6:
        warnings.append("the first keyframe is at %.4g s, not 0: the clip holds its rest pose until then" % kfs[0]["time"])
    return {"ok": True, "path": V.join_path(parts), "name": seq["name"], "loop": seq["loop"], "priority": seq["priority"],
            "length": kfs[-1]["time"], "keyframes": len(kfs), "times": [k["time"] for k in kfs],
            "joints": rows, "jointCount": len([r for r in rows if r["keyed"]]),
            "holdersOnly": [r["joint"] for r in rows if r["keyed"] == 0],
            "markers": _markers(seq), "namedKeyframes": _named(seq), "seam": seam, "warnings": warnings}


# ================================================================ rbx_anim_markers
def _kf_for(seq, m, i):
    kname, t = m.get("keyframe"), m.get("time")
    if (kname is None) == (t is None):
        raise DU._Refused(_no("marker %d names its keyframe or its time, one of them" % i))
    for k in seq["keyframes"]:
        if (kname is not None and k["name"] == kname) or (t is not None and _num(t) and abs(k["time"] - t) <= 1e-4):
            return k
    raise DU._Refused(_no("marker %d: no keyframe %s in the sequence (times %s): a marker goes on a keyframe that is "
                          "there" % (i, repr(kname) if kname is not None else "at %s s" % t,
                                     [k["time"] for k in seq["keyframes"]]), refusedRule="not-found"))


@_tool
def rbx_anim_markers(target: Any, add: list = None, remove: list = None) -> dict:
    "Roblox Studio: read, add and remove a KeyframeSequence's KeyframeMarkers (what AnimationTrack:GetMarkerReachedSignal fires, with the marker's Value). add is [{name, value?, keyframe | time}]: each marker goes under the Keyframe of that name or at that time (within 1e-4 s; a time with no keyframe is refused, since an empty keyframe would change the clip), its name without dots and not already on that keyframe; remove is [{name, keyframe?}]: every marker of that name (on that keyframe only, when named). The writes are one undo step (rbx_batch, 100 at most) and read back: target is read again and every marker added is there with its value and every one removed is gone. With neither it reads. Answers every marker (keyframe, time, name, value), the keyframes named something other than Keyframe (AnimationTrack.KeyframeReached), and a Luau line per marker name that connects to it."
    parts, seq = _seq(target)
    for v, nm in ((add, "add"), (remove, "remove")):
        if v is not None and (not isinstance(v, list) or not all(isinstance(x, dict) for x in v)):
            return _no("%s is a list of objects" % nm)
    ops, want, gone = [], [], []
    for i, m in enumerate(add or []):
        n = m.get("name")
        if not isinstance(n, str) or not n or "." in n or set(m) - {"name", "value", "keyframe", "time"}:
            return _no("add %d is {name (no dots), value?, keyframe | time}" % i)
        val = m.get("value", "")
        if not isinstance(val, str):
            return _no("add %d: value is a string (KeyframeMarker.Value)" % i)
        k = _kf_for(seq, m, i)
        if n in k["markers"] or any(w[0] == k["name"] and w[1] == n for w in want):
            return _no("add %d: keyframe %s already has a marker %s" % (i, k["name"], n), refusedRule="exists")
        ops.append({"tool": "rbx_create", "args": {"class_name": "KeyframeMarker", "parent": parts + [k["name"]],
                                                   "name": n, "props": {"Value": val}}})
        want.append((k["name"], n, val))
    for i, m in enumerate(remove or []):
        n = m.get("name")
        if not isinstance(n, str) or not n or set(m) - {"name", "keyframe"}:
            return _no("remove %d is {name, keyframe?}" % i)
        hits = [k for k in seq["keyframes"] if n in k["markers"] and m.get("keyframe") in (None, k["name"])]
        if not hits:
            return _no("remove %d: no marker %s%s" % (i, n, " on %s" % m["keyframe"] if m.get("keyframe") else ""),
                       refusedRule="not-found")
        for k in hits:
            ops.append({"tool": "rbx_destroy", "args": {"target": parts + [k["name"], n]}})
            gone.append((k["name"], n))
    if len(ops) > 100:
        return _no("%d writes: rbx_batch takes 100 at most in one undo step" % len(ops), refusedRule="too-many")
    out = {"ok": True, "path": V.join_path(parts)}
    if ops:
        b = T.rbx_batch(ops)
        if not b.get("ok"):
            return dict(b, ok=False, path=out["path"], error="the markers were not written: %s" % b.get("error"))
        _p, seq = _seq(parts)
        problems = []
        by = {k["name"]: k for k in seq["keyframes"]}
        for kn, n, val in want:
            if by.get(kn, {}).get("markers", {}).get(n) != val:
                problems.append("%s.%s reads %r" % (kn, n, by.get(kn, {}).get("markers", {}).get(n)))
        for kn, n in gone:
            if n in by.get(kn, {}).get("markers", {}):
                problems.append("%s.%s is still there" % (kn, n))
        out.update(ok=not problems, verified=not problems, undoSteps=1, added=len(want), removed=len(gone))
        if problems:
            out["error"] = "; ".join(problems)
    marks = _markers(seq)
    out.update(markers=marks, count=len(marks), namedKeyframes=_named(seq),
               connect=['track:GetMarkerReachedSignal("%s"):Connect(function(value) end)' % n
                        for n in sorted({m["name"] for m in marks})])
    return out


# ================================================================ rbx_anim_seam
def _quat(m):
    """A row-major rotation -> a unit quaternion [w, x, y, z]."""
    tr = m[0] + m[4] + m[8]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s]
    elif m[0] > m[4] and m[0] > m[8]:
        s = math.sqrt(1.0 + m[0] - m[4] - m[8]) * 2
        q = [(m[7] - m[5]) / s, 0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s]
    elif m[4] > m[8]:
        s = math.sqrt(1.0 + m[4] - m[0] - m[8]) * 2
        q = [(m[2] - m[6]) / s, (m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s]
    else:
        s = math.sqrt(1.0 + m[8] - m[0] - m[4]) * 2
        q = [(m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s]
    return _unit(q)


def _mat(q):
    w, x, y, z = q
    return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]


def _slerp(ra, rb, t):
    """Rotation t of the way from ra to rb (row-major), by quaternion slerp."""
    qa, qb = _quat(ra), _quat(rb)
    d = _dot(qa, qb)
    if d < 0:
        qb, d = [-x for x in qb], -d
    if d > 0.9995:
        q = _unit([a + (b - a) * t for a, b in zip(qa, qb)])
    else:
        th = math.acos(d)
        s = math.sin(th)
        q = [(math.sin((1 - t) * th) * a + math.sin(t * th) * b) / s for a, b in zip(qa, qb)]
    return _mat(q)


def _avg_cf(a, b):
    """The midway CFrame of two 12-number CFrames: positions averaged, rotations halfway."""
    return _mul(_add(a[:3], b[:3]), 0.5) + _slerp(a[3:], b[3:], 0.5)


@_tool
def rbx_anim_seam(target: Any, fix: bool = False, mode: str = "first", tolerance: float = 1e-3,
                  angle_tolerance: float = 0.1) -> dict:
    "Roblox Studio: find and close a KeyframeSequence's loop seam - the jump a looped clip makes from its last keyframe back to its first. Measured per joint keyed (Weight above 0) in both: position gap in studs and rotation gap in degrees, open past tolerance (default 0.001) or angle_tolerance (default 0.1). fix sets the open joints' Pose.CFrame so the ends meet: mode first (default) copies the first keyframe's pose onto the last, last copies the last onto the first, average sets both to the midway pose (positions averaged, rotations halfway by quaternion slerp). One undo step (rbx_batch, or one undo group past 100 poses), every pose read back, then the seam of target measured again: before and after are both answered, and verified means every joint closed. Joints keyed at one end only are listed and left alone (adding a pose would change the clip's motion). Without fix it only measures. Needs two or more keyframes."
    if mode not in ("first", "last", "average"):
        return _no("mode is first, last or average")
    if not (_num(tolerance) and tolerance > 0) or not (_num(angle_tolerance) and angle_tolerance > 0):
        return _no("tolerance and angle_tolerance are above 0")
    parts, seq = _seq(target)
    if len(seq["keyframes"]) < 2:
        return _no("%s has one keyframe: it has no seam" % V.join_path(parts), refusedRule="one-keyframe")
    before = seam_of(seq, tolerance, angle_tolerance)
    out = {"path": V.join_path(parts), "loop": seq["loop"], "before": before}
    if not fix or not before["open"]:
        return dict(out, ok=True, fixed=0, closed=before["closed"],
                    note=None if before["open"] else "nothing to close: every joint keyed at both ends meets")
    first, last = seq["keyframes"][0], seq["keyframes"][-1]
    f = {n: (c, p) for n, c, p in _flat(first["poses"])}
    la = {n: (c, p) for n, c, p in _flat(last["poses"])}
    ops = []
    for n in before["open"]:
        a, b = f[n][1]["cframe"], la[n][1]["cframe"]
        if mode == "first":
            sets = [(last, la[n][0], a)]
        elif mode == "last":
            sets = [(first, f[n][0], b)]
        else:
            m = _avg_cf(a, b)
            sets = [(first, f[n][0], m), (last, la[n][0], m)]
        for k, chain, cf in sets:
            ops.append({"tool": "rbx_set_props", "args": {"target": parts + [k["name"]] + chain, "props": {"CFrame": cf}}})
    built = AD._build(ops, "seam " + V.join_path(parts))
    if not built.get("ok"):
        return dict(built, ok=False, path=out["path"], before=before, error="the poses were not written: %s" % built.get("error"))
    _p, seq2 = _seq(parts)
    after = seam_of(seq2, tolerance, angle_tolerance)
    return dict(out, ok=not after["open"], verified=not after["open"], fixed=len(before["open"]), poses=len(ops),
                undoSteps=built.get("undoSteps"), mode=mode, after=after, closed=after["closed"],
                error="still open after the fix: %s" % ", ".join(after["open"]) if after["open"] else None)


# ================================================================ rbx_anim_mirror
MIRROR = [-1, 1, 1]


def mirror_cf(cf):
    """A joint transform mirrored across the rig's YZ plane, M T M with M = diag(-1, 1, 1): x negated, and the
    rotation's entries that mix X with Y or Z negated. Exact for a joint whose twin's frame is the mirror of its own
    (R15 and R6 rigs: every joint frame axis-aligned)."""
    p, r = cf[:3], cf[3:]
    return [-p[0], p[1], p[2]] + [r[3 * i + k] * MIRROR[i] * MIRROR[k] for i in range(3) for k in range(3)]


def _swap(name, pairs):
    for a, b in pairs:
        if a in name:
            return name.replace(a, b)
        if b in name:
            return name.replace(b, a)
    return name


def _mirror_tree(poses, pairs):
    out = {}
    for n, p in poses.items():
        out[_swap(n, pairs)] = {"cframe": mirror_cf(p["cframe"]), "easing_style": p.get("easing_style") or "Linear",
                                "easing_direction": p.get("easing_direction") or "In",
                                "weight": p["weight"] if _num(p.get("weight")) else 1,
                                "children": _mirror_tree(p.get("children") or {}, pairs)}
    return out


@_tool
def rbx_anim_mirror(target: Any, name: str = None, parent: Any = None, swap: list = None, rig: Any = None,
                    replace: bool = False) -> dict:
    "Roblox Studio: a left-right mirror of a KeyframeSequence (target), made as a new one beside it (or under parent) named name (default the source's name + _Mirror; replace removes one already there). Every pose's CFrame is mirrored across the rig's YZ plane (M T M, M = diag(-1, 1, 1): x negated, and the rotation's X-Y and X-Z entries negated) and every pose name has its swap words exchanged (default [[\"Left\", \"Right\"]]), so LeftUpperArm's keys drive RightUpperArm mirrored; times, weights, easing, keyframe names, KeyframeMarkers, Loop and Priority are kept. Built with rbx_keyframes_set (one undo step, read back key for key). With rig (a character model), every mirrored pose name is checked to be one of its joints first, and each swapped pair's joint frames (a Motor6D's C0, an AnimationConstraint's Attachment0 CFrame) are checked to mirror each other (the mirror is exact only then): asymmetric joints are answered as warnings."
    pairs = swap if swap is not None else [["Left", "Right"]]
    if not isinstance(pairs, list) or not pairs or not all(
            isinstance(p, list) and len(p) == 2 and all(isinstance(w, str) and w for w in p) and p[0] != p[1] for p in pairs):
        return _no("swap is a list of [word, word] pairs, two different words each")
    parts, seq = _seq(target)
    par = V.split_path(parent) if parent is not None else parts[:-1]
    if not par:
        return _no("parent is a path")
    nm = name or (seq["name"] or parts[-1]) + "_Mirror"
    if not isinstance(nm, str) or "." in nm:
        return _no("name is a string without dots")
    keyframes = [{"time": k["time"], "name": k["name"], "poses": _mirror_tree(k["poses"], pairs),
                  "markers": dict(k["markers"])} for k in seq["keyframes"]]
    warnings, rig_check = [], None
    if rig is not None:
        joints, root, err = AD.rig_joints(rig)
        if err:
            return err
        if not joints:
            return _no("%s has no joints" % _path(rig), refusedRule="not-a-rig")
        known = set(joints) | {root}
        unknown = sorted({n for k in keyframes for n, _c, _p in _flat(k["poses"])} - known)
        if unknown:
            return _no("mirrored poses %s are not joints of %s" % (", ".join(unknown), _path(rig)),
                       refusedRule="not-a-joint", joints=sorted(x for x in known if x))
        twins = sorted({tuple(sorted((n, _swap(n, pairs)))) for n in joints
                        if _swap(n, pairs) != n and _swap(n, pairs) in joints})
        c0 = {}
        for n in {x for t in twins for x in t}:
            # a Motor6D's frame on its Part0 is C0; an AnimationConstraint's (the rigs 0.748 makes, RB500) is its
            # Attachment0's CFrame
            if joints[n]["kind"] == "Motor6D":
                v, err = AD._props(joints[n]["path"], ["C0"])
                if not err:
                    c0[n] = AD._cf_list(v.get("C0"))
            else:
                v, err = AD._props(joints[n]["path"], ["Attachment0"])
                if not err and v.get("Attachment0"):
                    w, err = AD._props(v["Attachment0"], ["CFrame"])
                    if not err:
                        c0[n] = AD._cf_list(w.get("CFrame"))
        for a, b in twins:
            if c0.get(a) and c0.get(b):
                d = AD._cf_diff(mirror_cf(c0[a]), c0[b])
                if d and (d[0] > 1e-3 or d[1] > 1e-3):
                    warnings.append("%s and %s: their C0 frames are not mirror images (%.4g studs, %.4g): the mirror is "
                                    "approximate there" % (a, b, d[0], d[1]))
        rig_check = {"rig": _path(rig), "pairs": [list(t) for t in twins], "checkedC0": len(c0)}
    r = AD.rbx_keyframes_set(keyframes=keyframes, name=nm, parent=par, loop=bool(seq["loop"]),
                             priority=seq["priority"] or "Action", replace=replace)
    flips = sorted({(n, _swap(n, pairs)) for k in seq["keyframes"] for n, _c, _p in _flat(k["poses"]) if _swap(n, pairs) != n})
    return {"ok": bool(r.get("ok")), "verified": bool(r.get("verified")), "source": V.join_path(parts),
            "path": r.get("path"), "keyframes": r.get("keyframes"), "undoSteps": r.get("undoSteps"),
            "swapped": [list(x) for x in flips], "rigCheck": rig_check, "warnings": warnings, "error": r.get("error"),
            "refusedRule": r.get("refusedRule")}


# ================================================================ rbx_tween_preview
TWEEN_TYPES = ("float", "double", "int", "int64", "Vector3", "Vector2", "Color3", "UDim2", "UDim", "CFrame")


def tween_alpha(t, time_s, delay, repeat_count, reverses):
    """Where a TweenInfo is at t seconds after Play: the tween's linear progress 0-1 (before easing), as TweenService
    runs it - delay first, then each of repeat_count + 1 cycles (time out, and time back when reverses)."""
    u = t - delay
    if u <= 0:
        return 0.0
    cycle = time_s * (2 if reverses else 1)
    total = cycle * (repeat_count + 1)
    if u >= total:
        return 0.0 if reverses else 1.0
    w = u - math.floor(u / cycle) * cycle
    return w / time_s if w <= time_s else 1.0 - (w - time_s) / time_s


def tween_value(typ, a, b, e):
    """Wire value e of the way from a to b (e is the eased alpha and may leave 0-1 for Back or Elastic)."""
    if typ in ("float", "double", "int", "int64"):
        v = a + (b - a) * e
        return int(round(v)) if typ in ("int", "int64") else v
    if typ == "CFrame":
        pa, pb = a["v"], b["v"]
        return {"$t": "CFrame", "v": [pa[i] + (pb[i] - pa[i]) * e for i in range(3)] + _slerp(pa[3:], pb[3:], e)}
    return {"$t": a["$t"], "v": [x + (y - x) * e for x, y in zip(a["v"], b["v"])]}


def _wire_gap(typ, a, b):
    if typ in ("float", "double", "int", "int64"):
        return abs(a - b)
    if typ == "CFrame":
        return max(_len(_sub(a["v"][:3], b["v"][:3])), max(abs(x - y) for x, y in zip(a["v"][3:], b["v"][3:])))
    return max(abs(x - y) for x, y in zip(a["v"], b["v"]))


@_tool
def rbx_tween_preview(target: Any, props: dict, time: float = 1, easing_style: str = "Quad",
                      easing_direction: str = "Out", repeat_count: int = 0, reverses: bool = False, delay: float = 0,
                      samples: int = 5, screenshots: bool = False, play: bool = False) -> dict:
    "Roblox Studio: preview a TweenService tween of target's props ({name: goal}: number, Vector3, Vector2, Color3, UDim, UDim2 or CFrame properties - a door's CFrame, a lift's Position, a platform's Transparency) with TweenInfo time (seconds), easing_style, easing_direction, repeat_count (0-10), reverses and delay, in edit mode, leaving the place as it was. samples (2-64, default 5) times run evenly over the whole tween; at each the eased alpha is Studio's own (TweenService:GetValue) and the value start + (goal - start) x alpha (a CFrame's rotation by slerp). Stills: inside an undo group that is cancelled after, each sample's values are written (rbx_set_props, read back) and, with screenshots, the viewport captured; then every property is read again equal to its start. play also runs the real tween (TweenService:Create, Tween:Play) inside a cancelled group, reads the properties every 0.05 s until Tween.PlaybackState is Completed (or the tween's length plus 3 s), and answers the reads, the goal reached and the measured duration; then the start values are written back and read again. A tween's own writes are not undo steps (measured, RB3133), which is why the start values are put back by hand."
    parts = V.split_path(target) if isinstance(target, (str, list)) else None
    if not parts:
        return _no("target is an instance path")
    if not isinstance(props, dict) or not props or not all(isinstance(k, str) for k in props):
        return _no("props maps a property name to its goal")
    if not (_num(time) and 0 < time <= 60) or not (_num(delay) and 0 <= delay <= 30):
        return _no("time is above 0 and at most 60 seconds, delay 0-30")
    if not (isinstance(repeat_count, int) and 0 <= repeat_count <= 10):
        return _no("repeat_count is 0-10 (a tween that repeats for ever has no end to preview)")
    if not (isinstance(samples, int) and 2 <= samples <= MAX_SAMPLES):
        return _no("samples is 2-%d" % MAX_SAMPLES)
    cat = _cat()
    styles = [n for n in (cat.enums.get("EasingStyle") or {})] if isinstance(cat.enums, dict) else []
    if styles and easing_style not in styles:
        return _no("easing_style is an EasingStyle: %s" % ", ".join(sorted(styles)))
    if easing_direction not in ("In", "Out", "InOut"):
        return _no("easing_direction is In, Out or InOut")
    cls, err = T._resolve(parts)
    if err:
        return err
    types, goals = {}, {}
    for n, g in props.items():
        bad = cat.write_refusal(cls, n)
        if bad:
            return bad
        typ = cat.property_type(cls, n)
        if typ not in TWEEN_TYPES:
            return _no("%s.%s is a %s: TweenService tweens numbers, Vector3, Vector2, Color3, UDim, UDim2 and CFrame" % (
                cls, n, typ), refusedRule="type")
        w, why = V.encode(typ, g, cat.enums)
        if why:
            return _no("%s goal: %s" % (n, why), refusedRule="type")
        types[n], goals[n] = typ, w
    _gate([parts], "rbx_tween_preview")
    names = list(props)
    start_row = _many([{"target": parts}], props=names)[0]
    if start_row.get("error"):
        return _no("the start values could not be read: %s" % start_row["error"])
    start = {n: start_row["values"][n] for n in names}
    total = delay + time * (2 if reverses else 1) * (repeat_count + 1)
    ts = [total * i / (samples - 1) for i in range(samples)]
    lin = [tween_alpha(t, time, delay, repeat_count, reverses) for t in ts]
    eased_rows = _many([{"target": ["TweenService"], "calls": [
        {"method": "GetValue", "args": [a, {"$t": "EnumItem", "enum": "EasingStyle", "v": easing_style},
                                        {"$t": "EnumItem", "enum": "EasingDirection", "v": easing_direction}]}
        for a in lin]}])[0]
    if eased_rows.get("error"):
        return _no("TweenService:GetValue failed: %s" % eased_rows["error"])
    eased = [((r or [None])[0]) for r in eased_rows.get("returns") or []]
    if len(eased) != len(lin) or not all(_num(e) for e in eased):
        return _no("TweenService:GetValue answered %r" % (eased,))
    out = {"target": V.join_path(parts), "className": cls, "start": {n: V.decode(w) for n, w in start.items()},
           "goal": {n: V.decode(w) for n, w in goals.items()}, "length": _r(total), "tweenInfo": {
               "time": time, "easingStyle": easing_style, "easingDirection": easing_direction,
               "repeatCount": repeat_count, "reverses": bool(reverses), "delayTime": delay}}
    rows, problems = [], []
    with DU._Group("MifBridge tween preview") as grp:
        if not grp.open:
            return dict(out, **grp.refused())
        for t, a, e in zip(ts, lin, eased):
            vals = {n: tween_value(types[n], start[n], goals[n], e) for n in names}
            st = T.rbx_set_props(parts, vals)
            row = {"t": _r(t), "alpha": _r(a, 6), "eased": _r(e, 6), "values": {n: V.decode(w) for n, w in vals.items()},
                   "readBack": st.get("verified") is True}
            if not st.get("ok"):
                problems.append("t %.3g: %s" % (t, st.get("error")))
            if screenshots:
                shot = T.rbx_screenshot(name="tween_%s_%02d" % (parts[-1], len(rows)))
                row["screenshot"] = shot.get("file") if shot.get("ok") else None
                row["blank"] = (shot.get("frame") or {}).get("blank")
            rows.append(row)
        cancelled = grp.cancel()
    out.update(samples=rows, stillsCancelled=cancelled)
    if play:
        out["played"] = _play_tween(parts, names, types, start, goals, time, easing_style, easing_direction,
                                    repeat_count, reverses, delay, total)
        if not out["played"].get("ok"):
            problems.append("play: %s" % out["played"].get("error"))
    back = _many([{"target": parts}], props=names)[0]
    left = [n for n in names if back.get("error") or _wire_gap(types[n], (back.get("values") or {}).get(n, start[n]), start[n]) > 1e-4]
    out["restored"] = not left
    if left:
        problems.append("%s did not read back at its start value" % ", ".join(left))
    out.update(ok=not problems, verified=not problems, error="; ".join(problems) if problems else None)
    return out


def _play_tween(parts, names, types, start, goals, time_s, style, direction, repeat_count, reverses, delay, total):
    info = {"time": time_s, "easingStyle": style, "easingDirection": direction, "repeatCount": repeat_count,
            "reverses": bool(reverses), "delayTime": delay}
    polls, state, done_at = [], None, None
    with DU._Group("MifBridge tween play") as grp:
        if not grp.open:
            return grp.refused()
        mk = DU._call("TweenService", "Create", [parts, info, dict(goals)])
        h = (mk.get("value") or {}).get("handle") if mk.get("ok") else None
        if not h:
            return dict(mk, ok=False, cancelled=grp.cancel(), error="TweenService:Create: %s" % mk.get("error"))
        pl = DU._call({"handle": h}, "Play")
        if not pl.get("ok"):
            T._rbx("release_handle", handle=h)
            return dict(pl, ok=False, cancelled=grp.cancel(), error="Tween:Play: %s" % pl.get("error"))
        t0 = time.monotonic()
        while time.monotonic() - t0 < total + 3:
            row = _many([{"target": parts, "props": names}, {"target": {"handle": h}, "props": ["PlaybackState"]}])
            el = time.monotonic() - t0
            state = V.decode((row[1].get("values") or {}).get("PlaybackState"))
            state = state.get("v") if isinstance(state, dict) else state
            polls.append({"t": _r(el, 3), "values": {n: V.decode((row[0].get("values") or {}).get(n)) for n in names}})
            if isinstance(state, str) and state.endswith("Completed"):
                done_at = el
                break
            time.sleep(0.05)
        final = _many([{"target": parts}], props=names)[0].get("values") or {}
        T._rbx("release_handle", handle=h)
        reached = all(_wire_gap(types[n], final.get(n, start[n]), start[n] if reverses else goals[n]) <= 1e-3
                      for n in names)
        put = T.rbx_set_props(parts, dict(start))
        cancelled = grp.cancel()
    ok = done_at is not None and reached and bool(put.get("ok"))
    return {"ok": ok, "polls": polls, "reads": len(polls), "completed": done_at is not None,
            "measuredSeconds": _r(done_at, 3) if done_at is not None else None, "expectedSeconds": _r(total),
            "reachedGoal": reached, "putBack": bool(put.get("verified")), "cancelled": cancelled,
            "error": None if ok else ("the tween did not complete within its length plus 3 s" if done_at is None else
                                      "the tween ended away from its goal" if not reached else
                                      "the start values were not written back: %s" % put.get("error"))}


# ================================================================ rbx_tool_grip
AXIS_NAMES = {"x": 0, "y": 1, "z": 2}


def _axis(spec, size):
    """A handle-local unit axis from '+y', '-z'... or, by default, the handle's longest side, plus its length."""
    if spec is None:
        i = max(range(3), key=lambda k: size[k])
        sign = 1
    else:
        s = str(spec).lower()
        sign = -1 if s.startswith("-") else 1
        s = s.lstrip("+-")
        if s not in AXIS_NAMES:
            raise DU._Refused(_no("axis is x, y or z with an optional sign (+y, -z...)"))
        i = AXIS_NAMES[s]
    v = [0.0, 0.0, 0.0]
    v[i] = float(sign)
    return v, i, size[i]


def grip_from(size, blade, i, fraction, point, grip_point=None):
    """Tool.Grip (the hand attachment's frame in the handle's space) for a handle of size whose blade runs along the
    handle-local unit axis blade (index i): held at fraction of its length from the end opposite the blade (or at
    grip_point, handle-local). point forward lays the blade along the attachment's -Z (out of the fist when the arm is
    raised to hold a tool); up lays it along the attachment's +Y. The attachment's other axis is the handle's
    middle-length side, so a flat blade stands edge up."""
    pos = list(grip_point) if grip_point is not None else _mul(blade, -size[i] / 2.0 + fraction * size[i])
    rest = sorted((k for k in range(3) if k != i), key=lambda k: -size[k])
    other = [0.0, 0.0, 0.0]
    other[rest[0]] = 1.0
    if point == "forward":
        z = _mul(blade, -1)
        y = other
    else:
        y = list(blade)
        z = other
    x = _cross(y, z)
    return {"position": pos, "rotation": _rot_cols(x, y, z)}


@_tool
def rbx_tool_grip(tool: Any, axis: str = None, fraction: float = 0.2, grip_point: list = None, point: str = "forward",
                  apply: bool = True, rig: Any = None, screenshot: bool = False) -> dict:
    "Roblox Studio: Tool.Grip computed from the Tool's Handle geometry and set. The blade runs along axis (x, y or z with a sign, in the Handle's own frame; default the Handle's longest side, +) and the hand closes fraction (0-1, default 0.2) of its length from the end opposite the blade, or at grip_point ([x, y, z] in the Handle's frame). point forward (default) lays the blade along the hand attachment's -Z, out of the fist when the arm is raised to hold a tool; up lays it along the attachment's +Y; the other axis is the Handle's middle-length side, so a flat blade stands edge up. Grip is the hand attachment's frame in the Handle's space: the equipped Handle sits at RightGripAttachment.WorldCFrame x Grip:Inverse() (the RightGrip weld: C0 the attachment's CFrame, C1 the Grip). apply sets Tool.Grip (one undo step, read back); false only answers it. With rig (an R15 character with RightHand.RightGripAttachment), the tool is shown held: inside an undo group that is cancelled after, a copy of the Tool goes under the rig with its Handle anchored at that CFrame (screenshot captures the viewport framed on the hand), and the copy's Handle, the grip point's world distance from the attachment and the blade's world direction are read back."
    parts = V.split_path(tool) if isinstance(tool, (str, list)) else None
    if not parts:
        return _no("tool is a Tool path")
    if not (_num(fraction) and 0 <= fraction <= 1):
        return _no("fraction is 0-1")
    if grip_point is not None and not _vec(grip_point):
        return _no("grip_point is [x, y, z] in the Handle's frame")
    if point not in ("forward", "up"):
        return _no("point is forward or up")
    cls, err = T._resolve(parts)
    if err:
        return err
    if cls != "Tool":
        return _no("%s is a %s, not a Tool" % (V.join_path(parts), cls), refusedRule="wrong-class")
    hrow = _many([{"target": parts + ["Handle"]}], props=["Size", "CFrame"])[0]
    if hrow.get("error"):
        return _no("%s has no Handle part to hold: %s" % (V.join_path(parts), hrow["error"]), refusedRule="no-handle")
    size = G._v3(hrow["values"].get("Size"))
    blade, i, length = _axis(axis, size)
    grip = grip_from(size, blade, i, fraction, point, grip_point)
    out = {"tool": V.join_path(parts), "handleSize": _r(size), "blade": blade, "length": _r(length),
           "grip": {"position": _r(grip["position"], 6), "rotation": _r(grip["rotation"], 6)}}
    before = _many([{"target": parts}], props=["Grip"])[0]
    out["before"] = G._cf((before.get("values") or {}).get("Grip"))
    if apply:
        st = T.rbx_set_props(parts, {"Grip": G._wcf(grip)})
        back = G._cf((_many([{"target": parts}], props=["Grip"])[0].get("values") or {}).get("Grip"))
        good = bool(st.get("ok")) and back is not None and G.cf_err(back, grip) <= 1e-4
        out.update(applied=bool(st.get("ok")), readBack=back, undoSteps=1 if st.get("ok") else 0, verified=good)
        if not good:
            return dict(out, ok=False, error="Tool.Grip did not read back: %s" % (st.get("error") or back))
    if rig is not None:
        out["held"] = _held(parts, rig, grip, blade, point, screenshot)
        if not out["held"].get("ok"):
            return dict(out, ok=False, error="held: %s" % out["held"].get("error"))
    out["ok"] = True
    return out


def _held(parts, rig, grip, blade, point, screenshot):
    rp = V.split_path(rig)
    if not rp:
        return _no("rig is a character model path")
    att = rp + ["RightHand", "RightGripAttachment"]
    arow = _many([{"target": att}], props=["WorldCFrame"])[0]
    if arow.get("error"):
        return _no("%s has no RightHand.RightGripAttachment (an R15 rig): %s" % (V.join_path(rp), arow["error"]),
                   refusedRule="not-r15")
    aw = G._cf(arow["values"]["WorldCFrame"])
    want = G.cf_mul(aw, G.cf_inv(grip))
    _gate([rp], "rbx_tool_grip held")
    name = DU._free_name(rp, parts[-1] + "_Held")
    with DU._Group("MifBridge tool held") as grp:
        if not grp.open:
            return grp.refused()
        cl = T._rbx("clone", target=parts, parent=rp, name=name)
        if not cl.get("ok"):
            return dict(cl, ok=False, cancelled=grp.cancel())
        hp = rp + [name, "Handle"]
        st = T.rbx_set_props(hp, {"Anchored": True, "CFrame": G._wcf(want)})
        got = G._cf((_many([{"target": hp}], props=["CFrame"])[0].get("values") or {}).get("CFrame"))
        shot = None
        if screenshot and got:
            eye = _add(aw["position"], [4, 2, -6])
            shot = T.rbx_screenshot(camera={"position": eye, "look_at": aw["position"], "fov": 40},
                                    name="grip_%s" % parts[-1])
        cancelled = grp.cancel()
    gone = not T._rbx("resolve", target=rp + [name]).get("ok")
    if not st.get("ok") or got is None:
        return _no("the held copy could not be placed: %s" % st.get("error"), cancelled=cancelled)
    gp = G.cf_mul(got, {"position": grip["position"], "rotation": list(G.IDENT)})["position"]
    bw = [sum(got["rotation"][3 * r + k] * blade[k] for k in range(3)) for r in range(3)]
    expect = _mul(_col(aw["rotation"], 2), -1) if point == "forward" else _col(aw["rotation"], 1)
    dist, ang = _len(_sub(gp, aw["position"])), math.degrees(math.acos(max(-1.0, min(1.0, _dot(bw, expect)))))
    ok = dist <= 1e-3 and ang <= 0.05 and cancelled and gone
    return {"ok": ok, "attachment": aw, "handle": got, "gripPointGap": _r(dist, 6), "bladeDegrees": _r(ang, 4),
            "bladeWorld": _r(bw, 6), "screenshot": (shot or {}).get("file"), "blank": ((shot or {}).get("frame") or {}).get("blank"),
            "screenshotError": (shot or {}).get("error"),
            "cancelled": cancelled, "copyGone": gone,
            "error": None if ok else "the held handle is %.4g studs and %.4g degrees off, cancelled %s, copy gone %s" % (
                dist, ang, cancelled, gone)}


T._join_late(__all__, globals())
