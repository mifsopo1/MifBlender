# Copyright 2026 Mifsopo. All Rights Reserved.
"""Level-design writers over the generic plugin ops: align, mirror, drop to the
ground, grid snap, group and ungroup, bulk rename, property math and attachments.

Every write is one undo step and is read back from Studio after it lands. Two routes, both existing ones:
- moves of whole parts and models go through domain_geo's mover (plan_moves / run_moves: one `WorldRoot:BulkMoveTo`
  for the parts, PivotTo for the rest) inside one undo group - rbx_pivot itself where a move is all there is;
- writes of properties, creates, reparents and removals go through the plugin's batch op, which is one recording, all
  or nothing (Studio cancels it on the first failure), with no 100-op cap of rbx_batch's MCP-side checks: the ops are
  built and encoded here against the catalog, as rbx_batch builds them.

Instances whose names repeat under one parent are reached by Name[n] (GetChildren order, the plugin's resolve rule) or
by the handles rbx_query hands out, never by a bare path that names two.

NEVER RAISE: every failure is {"ok": False, ...}.
"""
import ast
import fnmatch
import functools
import math
import operator
import re
from typing import Any

from mif_roblox import domain_geo as G  # noqa: E402 - tools.py imports this module after domain_geo
from mif_roblox import tools as T  # noqa: E402
from mif_roblox import values as V  # noqa: E402

__all__ = []

MAX_TARGETS = 2000                 # as rbx_pivot (domain_geo.MAX_TARGETS; read here as a literal: this module may load mid-import of domain_geo)
MAX_TREE = 5000                    # instances under one mirrored target, renamed or audited
LIFT = 0.05                        # studs: a drop's cast starts this far above the box, so a box resting on a face sees it
REST_TOL = 0.02                    # studs: a dropped box rests when a short cast from LIFT above hits within this of LIFT
ALIGN_TOL = 1e-3                   # studs: an aligned box edge read back
AXES = {"x": 0, "y": 1, "z": 2}
SWAP_FACES = {0: ("Right", "Left"), 1: ("Top", "Bottom"), 2: ("Back", "Front")}
# Studio's CornerWedgePart (and Part.Shape CornerWedge) rises to one top corner: measured live 2026-11-29 on 0.748 by
# rays down a 4-stud one, the top at local (+X, -Z) and the other three corners at the floor (RB3101). Its one mirror
# symmetry is the vertical plane through that edge and the opposite one, x = -z, which swaps Size.X and Size.Z.
CORNER_F = [0, 0, -1, 0, 1, 0, -1, 0, 0]
TWO_ATTACHMENTS = ("HingeConstraint", "BallSocketConstraint", "RopeConstraint", "RodConstraint", "SpringConstraint",
                   "PrismaticConstraint", "CylindricalConstraint", "UniversalConstraint", "TorsionSpringConstraint",
                   "RigidConstraint", "PlaneConstraint")


def _tool(fn):
    """Export fn, never raise, and post its verdict to the panel's journal as tools._reports does."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        T._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return G._no(error, **kw)


def _r(x, n=4):
    return G._r(x, n)


# ---------------------------------------------------------------- shared helpers
def _cat():
    return T._catalog()


def _write_gate(paths, what):
    """None when the panel's mode lets a write touch paths, else the refusal (domain_geo's scratch rule)."""
    ping = G._ping()
    if not ping.get("ok"):
        return ping
    return G._scratch_refusal(ping, paths, what)


def _query_all(rparts, limit, class_name=None):
    """Every instance under rparts (not rparts itself) by the plugin's query, paged: ([match], total, None) or
    (None, None, failure). Each match keeps path (list), indexedPath when its path names more than one, handle and
    className."""
    out, page, total = [], 0, None
    while len(out) < limit:
        q = T._rbx("query", root=rparts, className=class_name, page=page, pageSize=500)
        if not q.get("ok"):
            return None, None, q
        total = q.get("total")
        for m in q.get("matches") or []:
            if isinstance(m, dict) and isinstance(m.get("path"), list) and len(out) < limit:
                out.append(m)
        if not q.get("more"):
            break
        page += 1
    return out, total, None


def _reach(m):
    """The path that reaches one query match: its indexedPath when the plain path names more than one."""
    return list(m.get("indexedPath") or m["path"]) if m.get("ambiguous") else list(m["path"])


def _pv_targets(cat, targets, root, limit=MAX_TARGETS, what="targets", parts_only=False):
    """(paths, classes, None) or (None, None, failure): targets as given (each a PVInstance), or every BasePart and Model
    directly or deeper under root whose parent is not itself one of them (a model's own parts move with it)."""
    if (targets is None) == (root is None):
        return None, None, _no("give %s or root, one of them" % what)
    if targets is not None:
        paths, err = G._paths(targets, what)
        if err:
            return None, None, err
        classes, err = G._classes(paths)
        if err:
            return None, None, err
    else:
        rparts = V.split_path(root)
        if not rparts:
            return None, None, _no("root is a path", refusedRule="type")
        ms, _total, err = _query_all(rparts, MAX_TREE)
        if err:
            return None, None, err
        paths, classes, taken = [], {}, []
        for m in ms:
            c = m.get("className")
            if not c or c == "Terrain":
                continue
            is_part = cat.is_a(c, "BasePart")
            if not (is_part or (not parts_only and cat.is_a(c, "Model"))):
                continue
            if any(list(m["path"][:len(t)]) == t for t in taken):
                continue                       # inside a model already taken: it moves with that model
            p = _reach(m)
            if len(paths) >= limit:
                return None, None, _no("more than %d parts and models under %s" % (limit, V.join_path(rparts)),
                                       refusedRule="too-many")
            paths.append(p)
            classes[tuple(p)] = c
            if not is_part:
                taken.append(list(m["path"]))
        if not paths:
            return None, None, _no("no part%s under %s" % ("" if parts_only else " or model", V.join_path(rparts)))
    for p in paths:
        c = classes[tuple(p)]
        if parts_only and not cat.is_a(c, "BasePart"):
            return None, None, _no("%s is a %s: this takes parts" % (V.join_path(p), c), refusedRule="type")
        if not cat.is_a(c, "PVInstance") or (not cat.is_a(c, "BasePart") and not cat.is_a(c, "Model")):
            return None, None, _no("%s is a %s: this takes parts and models" % (V.join_path(p), c), refusedRule="type")
    return paths, classes, None


def _boxes(cat, paths, classes):
    """Each target's pivot and world box: a part's `BasePart.ExtentsCFrame` and ExtentsSize, a model's
    `Model:GetBoundingBox`. ([{pivot, cframe, size, box, partCFrame?, partSize?}], None) or (None, failure)."""
    items = []
    for p in paths:
        if cat.is_a(classes[tuple(p)], "BasePart"):
            items.append({"target": p, "props": G.EXTENTS + ["CFrame", "Size"],
                          "calls": [{"method": "GetPivot", "args": []}]})
        else:
            items.append({"target": p, "calls": [{"method": "GetPivot", "args": []},
                                                 {"method": "GetBoundingBox", "args": []}]})
    rows, route = G._many(items)
    if rows is None:
        return None, route
    out = []
    for p, it, row in zip(paths, items, rows):
        if row.get("error") is not None:
            return None, _no("%s did not read: %s" % (V.join_path(p), row.get("error")),
                             refusedRule=row.get("refusedRule") or "failed")
        rets = row.get("returns") or []
        piv = G._cf((rets[0] or [None])[0]) if rets and rets[0] else None
        vals = row.get("values") or {}
        if "props" in it:
            cf, size = G._cf(vals.get("ExtentsCFrame")), G._v3(vals.get("ExtentsSize"))
            extra = {"partCFrame": G._cf(vals.get("CFrame")), "partSize": G._v3(vals.get("Size"))}
        else:
            bb = rets[1] if len(rets) > 1 and isinstance(rets[1], list) else []
            cf, size = (G._cf(bb[0]) if bb else None), (G._v3(bb[1]) if len(bb) > 1 else None)
            extra = {}
        if piv is None or cf is None or size is None:
            return None, _no("%s gave no pivot or box" % V.join_path(p), refusedRule="failed")
        out.append(dict({"pivot": piv, "cframe": cf, "size": size, "box": G.aabb(cf, size)}, **extra))
    return out, None


def _batch(plan, timeout=180):
    """The plugin's batch op: one recording, all or nothing. -> the plugin's answer (results per op)."""
    if not plan:
        return {"ok": True, "results": []}
    return T._rbx("batch", ops=plan, timeout=timeout)


def _batch_failed(r, what):
    return dict(r, ok=False, verified=False, undoSteps=0,
                error="%s: Studio cancelled the batch at op %s (%s), so nothing was changed" % (
                    what, r.get("failedAt"), r.get("error")) if r.get("cancelled") else "%s: %s" % (what, r.get("error")))


def _moved(cf, delta):
    return {"position": [cf["position"][i] + delta[i] for i in range(3)], "rotation": list(cf["rotation"])}


def _pivot_check(paths, want):
    """Read every pivot again and compare: (rows of mismatch, maxError, pivots) - rbx_pivot's tolerance rule."""
    after, _route, err = G._pivots(paths)
    if err:
        return None, None, err
    bad, worst = [], 0.0
    for p, w, a in zip(paths, want, after):
        e = G.cf_err(a, w) if a else float("inf")
        worst = max(worst, e)
        if e > G.pivot_tol(w, a):
            bad.append({"target": V.join_path(p), "wanted": w, "readBack": a, "error": e})
    return bad, worst, after


# ---------------------------------------------------------------- rbx_align
@_tool
def rbx_align(targets: list, axis: str, mode: str, to: float = None, gap: float = None) -> dict:
    "Roblox Studio: align or distribute targets (parts and models, by path) along one world axis (x, y or z) by their world boxes - a part's `BasePart.ExtentsCFrame` and `BasePart.ExtentsSize`, a model's `Model:GetBoundingBox`. mode min, center or max puts every box's low edge, centre or high edge at to (default: the low edge, centre or high edge of all the boxes together); distribute spaces three or more boxes with equal gaps between them, the first and last (by low edge) staying put; gap lines two or more up from the first with gap studs between each. Only the position on that axis changes, through rbx_pivot (one undo step, every pivot read back); then each box is read again and its edge, centre or gap checked to 1e-3 studs. Nothing to move answers moved 0 and writes nothing."
    if axis not in AXES:
        return _no("axis is x, y or z")
    if mode not in ("min", "center", "max", "distribute", "gap"):
        return _no("mode is min, center, max, distribute or gap")
    if to is not None and (mode in ("distribute", "gap") or not G._num(to)):
        return _no("to is a number of studs, for min, center or max")
    if mode == "gap" and not (G._num(gap) and gap >= 0):
        return _no("gap mode needs gap, 0 or more studs")
    if mode != "gap" and gap is not None:
        return _no("gap is for mode gap")
    if isinstance(targets, list) and len(targets) < {"distribute": 3, "gap": 2}.get(mode, 1):
        return _no("%s needs %s or more targets" % (mode, {"distribute": "three", "gap": "two"}.get(mode, "one")))
    cat, err = _cat()
    if err:
        return err
    paths, classes, err = _pv_targets(cat, targets, None)
    if err:
        return err
    k = AXES[axis]
    boxes, err = _boxes(cat, paths, classes)
    if err:
        return err
    lo = [b["box"][0][k] for b in boxes]
    hi = [b["box"][1][k] for b in boxes]
    shift = [0.0] * len(paths)
    order = sorted(range(len(paths)), key=lambda i: (lo[i], hi[i]))
    if mode in ("min", "center", "max"):
        ref = to
        if ref is None:
            ref = min(lo) if mode == "min" else max(hi) if mode == "max" else (min(lo) + max(hi)) / 2
        for i in range(len(paths)):
            edge = lo[i] if mode == "min" else hi[i] if mode == "max" else (lo[i] + hi[i]) / 2
            shift[i] = ref - edge
    elif mode == "distribute":
        span = hi[order[-1]] - lo[order[0]]
        sizes = sum(hi[i] - lo[i] for i in order)
        step = (span - sizes) / (len(order) - 1)
        at = lo[order[0]]
        for i in order:
            shift[i] = at - lo[i]
            at += (hi[i] - lo[i]) + step
        gap = step
    else:
        at = lo[order[0]]
        for i in order:
            shift[i] = at - lo[i]
            at += (hi[i] - lo[i]) + gap
    moving = [i for i in range(len(paths)) if abs(shift[i]) > 1e-6]
    out = {"axis": axis, "mode": mode, "count": len(paths), "gap": _r(gap) if gap is not None else None}
    if not moving:
        return dict(out, ok=True, verified=True, moved=0, undoSteps=0, note="every box is already where it goes")
    want = []
    for i in moving:
        d = [0.0, 0.0, 0.0]
        d[k] = shift[i]
        want.append(_moved(boxes[i]["pivot"], d))
    mv = G.rbx_pivot([paths[i] for i in moving], pivots=want)
    if not mv.get("ok"):
        return dict(mv, ok=False, step="move", error="the move failed: %s" % mv.get("error"))
    after, err = _boxes(cat, paths, classes)
    if err:
        return dict(err, ok=False, moved=len(moving), error="moved, but the boxes did not read again: %s" % err.get("error"))
    nlo = [b["box"][0][k] for b in after]
    nhi = [b["box"][1][k] for b in after]
    bad = []
    for i in range(len(paths)):
        want_lo = lo[i] + shift[i]
        if abs(nlo[i] - want_lo) > ALIGN_TOL + G.pivot_tol(after[i]["pivot"]):
            bad.append({"target": V.join_path(paths[i]), "wantedLow": _r(want_lo), "readLow": _r(nlo[i])})
    gaps = [_r(nlo[order[j + 1]] - nhi[order[j]]) for j in range(len(order) - 1)]
    out.update(ok=not bad, verified=not bad, moved=len(moving), undoSteps=1, moveRoute=mv.get("moveRoute"),
               maxPivotError=mv.get("maxError"), gaps=gaps[:50],
               boxes=[{"target": V.join_path(p), "low": _r(a), "high": _r(b)} for p, a, b in list(zip(paths, nlo, nhi))[:50]])
    if bad:
        out.update(mismatch=bad[:20], error="%d box(es) read back off their aligned place" % len(bad))
    return out


# ---------------------------------------------------------------- rbx_drop_to_ground
@_tool
def rbx_drop_to_ground(targets: list, max_drop: float = 100.0, align_to_normal: bool = False, offset: float = 0.0,
                       ignore: list = None) -> dict:
    "Roblox Studio: settle targets (parts and models, by path) onto the surface below. Each target's world box (a part's `BasePart.ExtentsCFrame` and `BasePart.ExtentsSize`, a model's `Model:GetBoundingBox`) is swept straight down at most max_drop studs by `WorldRoot:Blockcast` from 0.05 studs above where it is, through every target and anything in ignore (paths); the box comes down by the distance to the first hit, plus offset studs (up). align_to_normal also turns it about the contact point so its up follows the hit's normal. A box already sunk into something (`WorldRoot:GetPartBoundsInBox` of the box less 0.05 studs a side finds a part) is left where it is and listed embedded, since a cast never sees what it starts inside; nothing within max_drop is listed noGround. Every move is one undo step through rbx_pivot, every pivot read back; then each settled box is cast again from 0.05 studs up, and resting means it hit within 0.02 of that."
    if not (G._num(max_drop) and 0 < max_drop <= 10000):
        return _no("max_drop is 0-10,000 studs")
    if not G._num(offset):
        return _no("offset is studs, up")
    if not isinstance(align_to_normal, bool):
        return _no("align_to_normal is true or false")
    skip, err = G._paths(ignore, "ignore", 0, MAX_TARGETS) if ignore is not None else ([], None)
    if err:
        return err
    cat, err = _cat()
    if err:
        return err
    paths, classes, err = _pv_targets(cat, targets, None)
    if err:
        return err
    boxes, err = _boxes(cat, paths, classes)
    if err:
        return err
    filt = [V.join_path(p) for p in paths + skip]
    rp, why = V.encode("RaycastParams", {"filterType": "Exclude", "filter": filt}, cat.enums)
    op_, why2 = V.encode("OverlapParams", {"filterType": "Exclude", "filter": filt}, cat.enums)
    if why or why2:
        return _no(why or why2)
    items = []
    for b in boxes:
        lifted = _moved(b["cframe"], [0, LIFT, 0])
        inner = [max(s - 2 * LIFT, 0.01) for s in b["size"]]
        items.append({"target": ["Workspace"], "calls": [
            {"method": "Blockcast", "args": [G._wcf(lifted), G._wv3(b["size"]), G._wv3([0, -(max_drop + LIFT), 0]), rp]},
            {"method": "GetPartBoundsInBox", "args": [G._wcf(b["cframe"]), G._wv3(inner), op_]}]})
    rows, route = G._many(items)
    if rows is None:
        return route
    want, moving, embedded, no_ground, hits = [], [], [], [], []
    for i, (b, row) in enumerate(zip(boxes, rows)):
        if row.get("error") is not None:
            return _no("the cast for %s failed: %s" % (V.join_path(paths[i]), row.get("error")),
                       refusedRule=row.get("refusedRule") or "failed")
        rets = row.get("returns") or []
        inside = [V.decode(x) for x in G._items((rets[1] or [None])[0])] if len(rets) > 1 and rets[1] else []
        if inside:
            embedded.append({"target": V.join_path(paths[i]), "inside": inside[:5]})
            continue
        hit = (rets[0] or [None])[0] if rets and rets[0] else None
        if not isinstance(hit, dict) or hit.get("$t") == "nil":
            no_ground.append(V.join_path(paths[i]))
            continue
        dist = hit.get("distance")
        pos, nrm = G._v3(hit.get("position")), G._v3(hit.get("normal")) or [0, 1, 0]
        if not G._num(dist) or pos is None:
            no_ground.append(V.join_path(paths[i]))
            continue
        drop = dist - LIFT
        piv = b["pivot"]
        new = _moved(piv, [0, -drop + offset, 0])
        if align_to_normal:
            u = G._up_to(nrm)
            rel = [new["position"][j] - pos[j] for j in range(3)]
            turned = G._mv(u, rel)
            new = {"position": [pos[j] + turned[j] for j in range(3)], "rotation": G._mm(u, piv["rotation"])}
        moving.append(i)
        want.append(new)
        hits.append({"target": V.join_path(paths[i]), "drop": _r(drop - offset), "on": V.decode(hit.get("instance")),
                     "normal": _r(nrm)})
    out = {"count": len(paths), "embedded": embedded, "noGround": no_ground, "castRoute": route}
    if not moving:
        return dict(out, ok=False, ran=True, moved=0, undoSteps=0,
                    error="nothing to settle: %d embedded, %d with no ground within %g studs" % (
                        len(embedded), len(no_ground), max_drop))
    mv = G.rbx_pivot([paths[i] for i in moving], pivots=want)
    if not mv.get("ok"):
        return dict(mv, ok=False, step="move", error="the move failed: %s" % mv.get("error"), **out)
    mpaths = [paths[i] for i in moving]
    after, err = _boxes(cat, mpaths, classes)
    if err:
        return dict(err, ok=False, moved=len(moving), error="moved, but the boxes did not read again: %s" % err.get("error"))
    items = [{"target": ["Workspace"], "calls": [{"method": "Blockcast", "args": [
        G._wcf(_moved(b["cframe"], [0, LIFT, 0])), G._wv3(b["size"]), G._wv3([0, -(LIFT + 4 * REST_TOL + offset), 0]),
        rp]}]} for b in after]
    rows, _route = G._many(items)
    rest = []
    for h, row in zip(hits, rows or []):
        rets = row.get("returns") or []
        hit = (rets[0] or [None])[0] if rets and rets[0] else None
        d = hit.get("distance") if isinstance(hit, dict) else None
        h["resting"] = bool(G._num(d) and abs(d - LIFT - offset) <= REST_TOL)
        rest.append(h["resting"])
    unsettled = [h["target"] for h in hits if not h.get("resting")]
    ok = bool(rows) and not unsettled
    out.update(ok=ok, verified=ok, moved=len(moving), undoSteps=1, moveRoute=mv.get("moveRoute"),
               maxPivotError=mv.get("maxError"), settled=hits[:50])
    if not ok:
        out["error"] = "moved, but %d box(es) do not rest on what they were cast onto: %s" % (
            len(unsettled), ", ".join(unsettled[:10]))
        if align_to_normal:
            out["note"] = "a box turned to a slope's normal may not touch it along its whole face; offset lifts it"
    return out


# ---------------------------------------------------------------- rbx_grid_snap
def _snap(x, step, origin=0.0):
    return origin + round((x - origin) / step) * step


def _euler_of(r):
    """XYZ Euler angles (degrees) of a rotation R = Rx * Ry * Rz, as CFrame.fromEulerAnglesXYZ builds it."""
    ry = math.asin(max(-1.0, min(1.0, r[2])))
    if abs(r[2]) < 1 - 1e-9:
        rx, rz = math.atan2(-r[5], r[8]), math.atan2(-r[1], r[0])
    else:
        rx, rz = math.atan2(r[7], r[4]), 0.0
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def _vec_or_num(x, what):
    if G._num(x) and x > 0:
        return [float(x)] * 3, None
    if G._vec(x) and all(v > 0 for v in x):
        return [float(v) for v in x], None
    return None, _no("%s is a number of studs above 0 or [x, y, z]" % what)


@_tool
def rbx_grid_snap(targets: list = None, root: Any = None, grid: Any = 1.0, anchor: str = "pivot", sizes: bool = False,
                  size_grid: Any = None, rotation: float = None, origin: list = None, dry_run: bool = False) -> dict:
    "Roblox Studio: snap parts and models to a grid - targets, or every part and model under root (a model's own parts move with it). grid is studs (a number, or [x, y, z]) from origin (default [0, 0, 0]); anchor pivot snaps each pivot (`PVInstance:GetPivot`), anchor min snaps the low corner of its world box. sizes true also rounds each part's Size to size_grid (default grid), never below one step; rotation (degrees, e.g. 90 or 15) also rounds each pivot's XYZ Euler angles to that step. dry_run lists what would move. Otherwise sizes are set, then everything moves (domain_geo's mover: one `WorldRoot:BulkMoveTo` for the parts, PivotTo for models), all in one undo step; read back: every pivot to rbx_pivot's tolerance and every Size sent. moved lists each target's pivot and size before and after; unchanged counts the rest."
    if anchor not in ("pivot", "min"):
        return _no("anchor is pivot or min")
    step, err = _vec_or_num(grid, "grid")
    if err:
        return err
    sstep, err = _vec_or_num(size_grid if size_grid is not None else grid, "size_grid")
    if err:
        return err
    o = list(origin) if origin is not None else [0.0, 0.0, 0.0]
    if not G._vec(o):
        return _no("origin is [x, y, z]")
    if rotation is not None and not (G._num(rotation) and 0 < rotation <= 180):
        return _no("rotation is a step of degrees, above 0 and at most 180")
    for flag, nm in ((sizes, "sizes"), (dry_run, "dry_run")):
        if not isinstance(flag, bool):
            return _no("%s is true or false" % nm)
    cat, err = _cat()
    if err:
        return err
    paths, classes, err = _pv_targets(cat, targets, root)
    if err:
        return err
    boxes, err = _boxes(cat, paths, classes)
    if err:
        return err
    plans = []
    for p, b in zip(paths, boxes):
        is_part = cat.is_a(classes[tuple(p)], "BasePart")
        piv = b["pivot"]
        size0 = b.get("partSize") if is_part else None
        size1 = size0
        if sizes and is_part:
            size1 = [max(round(s / sstep[i]) * sstep[i], sstep[i]) for i, s in enumerate(size0)]
        rot = list(piv["rotation"])
        if rotation is not None:
            rot = G.euler_xyz([round(a / rotation) * rotation for a in _euler_of(rot)])
        new = {"position": list(piv["position"]), "rotation": rot}
        if anchor == "pivot":
            new["position"] = [_snap(piv["position"][i], step[i], o[i]) for i in range(3)]
        else:
            # the box this target will have once turned and resized, then its low corner on the grid
            if is_part:
                pcf = G.cf_mul(new, G.cf_mul(G.cf_inv(piv), b["partCFrame"]))
                lo = G.aabb(pcf, size1)[0]
            else:
                bcf = G.cf_mul(new, G.cf_mul(G.cf_inv(piv), b["cframe"]))
                lo = G.aabb(bcf, b["size"])[0]
            new["position"] = [new["position"][i] + _snap(lo[i], step[i], o[i]) - lo[i] for i in range(3)]
        moves = G.cf_err(new, piv) > 1e-6
        resized = size0 is not None and max(abs(a - c) for a, c in zip(size0, size1)) > 1e-6
        plans.append({"path": p, "from": piv, "to": new, "sizeFrom": size0, "sizeTo": size1, "moves": moves,
                      "resized": resized, "part": is_part})
    changed = [x for x in plans if x["moves"] or x["resized"]]
    rows = [{"target": V.join_path(x["path"]), "from": _r(x["from"]["position"]), "to": _r(x["to"]["position"]),
             "turned": G.cf_err({"position": [0, 0, 0], "rotation": x["from"]["rotation"]},
                                {"position": [0, 0, 0], "rotation": x["to"]["rotation"]}) > 1e-6,
             "sizeFrom": _r(x["sizeFrom"]) if x["resized"] else None, "sizeTo": _r(x["sizeTo"]) if x["resized"] else None}
            for x in changed]
    out = {"count": len(paths), "unchanged": len(paths) - len(changed), "grid": step, "anchor": anchor,
           "moved": rows[:200], "movedCount": len(changed), "dryRun": dry_run}
    if dry_run or not changed:
        return dict(out, ok=True, verified=not dry_run, undoSteps=0, written=False)
    bad = _write_gate([x["path"] for x in changed], "rbx_grid_snap")
    if bad:
        return bad
    mpaths = [x["path"] for x in changed if x["moves"]]
    mwant = [x["to"] for x in changed if x["moves"]]
    plan, err = G.plan_moves(cat, mpaths, classes) if mpaths else ({}, None)
    if err:
        return err
    sized = [x for x in changed if x["resized"]]
    with G._Group("MifBridge grid snap") as g:
        if not g.open:
            return dict(g.began, ok=False, error="no undo group could be opened: %s" % g.began.get("error"))
        for x in sized:
            r = T._rbx("set_props", target=x["path"], props={"Size": G._wv3(x["sizeTo"])})
            if not r.get("ok"):
                g.end(False)
                return dict(r, ok=False, step="Size", target=V.join_path(x["path"]), cancelled=True, undoSteps=0)
        route = None
        if mpaths:
            route, fail = G.run_moves(mpaths, classes, mwant, plan)
            if fail:
                g.end(False)
                return dict(fail, undoSteps=0)
        g.end(True)
    problems = []
    if mpaths:
        mism, worst, _after = _pivot_check(mpaths, mwant)
        if worst is None:
            return dict(mism, ok=False, written=True, error="snapped, but the pivots did not read back: %s" % mism.get("error"))
        problems += mism
        out["maxPivotError"] = worst
    if sized:
        rs, _rt = G._many([{"target": x["path"]} for x in sized], props=["Size"])
        for x, row in zip(sized, rs or []):
            got = G._v3((row.get("values") or {}).get("Size"))
            if got is None or max(abs(a - c) for a, c in zip(got, x["sizeTo"])) > 1e-4 * max(1.0, max(x["sizeTo"])):
                problems.append({"target": V.join_path(x["path"]), "sizeWanted": x["sizeTo"], "sizeRead": got})
    out.update(ok=not problems, verified=not problems, written=True, undoSteps=1, moveRoute=route, resized=len(sized))
    if problems:
        out.update(mismatch=problems[:20], error="%d target(s) read back off the grid" % len(problems))
    return out


# ---------------------------------------------------------------- rbx_group
def _child_list(parts):
    """[(name, className)] of every child of parts in GetChildren order, or (None, failure)."""
    head = T._rbx("tree", root=parts, depth=0, limit=1)
    count = (head.get("root") or {}).get("childCount") if head.get("ok") else None
    if not isinstance(count, int) or isinstance(count, bool):
        return None, dict(head, ok=False, error="could not read the children of %s: %s" % (
            V.path_text(parts), head.get("error") or "no child count"))
    t = T._rbx("tree", root=parts, depth=1, limit=count + 2)
    node = (t.get("root") or {}) if t.get("ok") else {}
    kids = node.get("children")
    if not isinstance(kids, list) or node.get("truncated") or len(kids) < (node.get("childCount") or 0):
        return None, dict(t, ok=False, error="could not see all %d children of %s" % (count, V.path_text(parts)))
    return [(c.get("name"), c.get("className")) for c in kids if isinstance(c, dict)], None


def _indexed(parent, names_in_order, name, nth):
    """The path to the nth (1-based) child called name, given the names of parent's children in order."""
    return list(parent) + [name if names_in_order.count(name) <= 1 else "%s[%d]" % (name, nth)]


def _seg(seg):
    m = re.match(r"^(.+)\[(\d+)\]$", str(seg))
    return (m.group(1), int(m.group(2))) if m else (str(seg), None)


@_tool
def rbx_group(action: str, targets: list = None, target: Any = None, class_name: str = "Model", name: str = None,
              parent: Any = None, primary_part: Any = None) -> dict:
    "Roblox Studio: group instances into a new Model or Folder, or ungroup one, keeping every world position. action group: targets (paths; Name[n] for one of several same-named siblings) go into a new class_name (Model or Folder) called name (default Model or Folder, made unique) under parent (default the first target's parent); primary_part, one of the targets, becomes `Model.PrimaryPart`. action ungroup: target, a Model or Folder, has every child moved to its parent (or to parent) in order and is then taken out of the place (Parent = nil, so the undo puts it back). One undo step either way (the plugin's batch: all or nothing). Read back: the container (made or gone), every moved instance under its new parent, and each PVInstance's `PVInstance:GetPivot` equal to before, to rbx_pivot's tolerance; sameNames lists names that now repeat under the new parent."
    if action not in ("group", "ungroup"):
        return _no("action is group or ungroup")
    cat, err = _cat()
    if err:
        return err
    if action == "group":
        if target is not None:
            return _no("group takes targets (a list); target is ungroup's")
        if class_name not in ("Model", "Folder"):
            return _no("class_name is Model or Folder")
        if primary_part is not None and class_name != "Model":
            return _no("primary_part is a Model's")
        paths, err = G._paths(targets, "targets")
        if err:
            return err
        classes, err = G._classes(paths)
        if err:
            return err
        pparts = paths[0][:-1]
        if parent is not None:
            pparts, err = G._parts(parent, "parent")
            if err:
                return err
        for p in paths:
            if list(pparts[:len(p)]) == list(p):
                return _no("the new %s's parent %s is inside %s" % (class_name, V.join_path(pparts), V.join_path(p)))
        bad = _write_gate(paths + [pparts], "rbx_group")
        if bad:
            return bad
        names, err = G._free_names(pparts, name or class_name, 1)
        if err:
            return err
        box = list(pparts) + [names[0]]
        pv = [i for i, p in enumerate(paths) if cat.is_a(classes[tuple(p)], "PVInstance")]
        before, _rt, err = G._pivots([paths[i] for i in pv]) if pv else ([], None, None)
        if err:
            return err
        plan = [{"op": "create", "args": {"className": class_name, "parent": list(pparts), "name": names[0], "props": {},
                                          "tags": []}}]
        gone = {}                          # (parent, name) -> indexes already moved out, for Name[n] shifting
        moved_names = []
        for p in paths:
            base, nth = _seg(p[-1])
            key = (tuple(p[:-1]), base)
            reach = list(p)
            if nth is not None:
                shift = sum(1 for n in gone.get(key, []) if n < nth)
                reach = list(p[:-1]) + ["%s[%d]" % (base, nth - shift)]
            gone.setdefault(key, []).append(nth if nth is not None else 0)
            plan.append({"op": "reparent", "args": {"target": reach, "parent": box}})
            moved_names.append(base)
        new_paths = []
        for j, nm in enumerate(moved_names):
            new_paths.append(_indexed(box, moved_names, nm, moved_names[:j + 1].count(nm)))
        if primary_part is not None:
            pp, err = G._parts(primary_part, "primary_part")
            if err:
                return err
            if pp not in paths or not cat.is_a(classes[tuple(pp)], "BasePart"):
                return _no("primary_part is one of the targets, a part")
            plan.append({"op": "set_props", "args": {"target": box, "props": {
                "PrimaryPart": {"$t": "Instance", "path": new_paths[paths.index(pp)]}}}})
        r = _batch(plan)
        if not r.get("ok"):
            return _batch_failed(r, "grouping")
        problems = []
        made = T._rbx("resolve", target=box)
        if not made.get("ok") or made.get("className") != class_name:
            problems.append("%s is not there as a %s" % (V.join_path(box), class_name))
        res = r.get("results") or []
        for j, x in enumerate(res[1:1 + len(paths)]):
            if T._obj(x).get("parentPath") != box:
                problems.append("%s is not under %s" % (V.join_path(paths[j]), V.join_path(box)))
        after, _rt, err = G._pivots([new_paths[i] for i in pv]) if pv else ([], None, None)
        if err:
            return dict(err, ok=False, written=True, undoSteps=1, error="grouped, but the pivots did not read: %s" % err.get("error"))
        worst = 0.0
        for i, b, a in zip(pv, before, after):
            e = G.cf_err(a, b) if a and b else float("inf")
            worst = max(worst, e)
            if e > G.pivot_tol(a, b):
                problems.append("%s moved by %g grouping" % (V.join_path(new_paths[i]), e))
        out = {"ok": not problems, "verified": not problems, "action": action, "container": V.join_path(box),
               "className": class_name, "moved": len(paths), "paths": [V.join_path(p) for p in new_paths[:50]],
               "maxPivotError": worst, "undoSteps": 1,
               "sameNames": sorted({n for n in moved_names if moved_names.count(n) > 1})}
        if primary_part is not None:
            got = T._rbx("get_props", target=box, props=["PrimaryPart"])
            pp_back = (T._obj(got.get("values")).get("PrimaryPart") or {}).get("path")
            out["primaryPart"] = V.join_path(pp_back) if pp_back else None
            if not pp_back:
                problems.append("PrimaryPart read back empty")
        if box and made.get("ok") and class_name == "Model":
            piv, _rt, _e = G._pivots([box])
            out["pivot"] = (piv or [None])[0]
        if problems:
            out.update(ok=False, verified=False, problems=problems[:20], error="; ".join(problems[:5]))
        return out
    # ungroup
    if targets is not None:
        return _no("ungroup takes target (one Model or Folder); targets is group's")
    cparts, err = G._parts(target, "target")
    if err:
        return err
    cls, err = T._resolve(cparts)
    if err:
        return err
    if cls not in ("Model", "Folder"):
        return _no("%s is a %s: ungroup takes a Model or a Folder" % (V.join_path(cparts), cls), refusedRule="type")
    dest = cparts[:-1]
    if parent is not None:
        dest, err = G._parts(parent, "parent")
        if err:
            return err
    bad = _write_gate([cparts, dest], "rbx_group")
    if bad:
        return bad
    kids, err = _child_list(cparts)
    if err:
        return err
    if not kids:
        return _no("%s has no children: there is nothing to ungroup" % V.join_path(cparts))
    have, err = _child_list(dest)
    if err:
        return err
    knames = [k[0] for k in kids]
    old_paths = [_indexed(cparts, knames, n, knames[:j + 1].count(n)) for j, n in enumerate(knames)]
    pv = [j for j, k in enumerate(kids) if cat.is_a(k[1], "PVInstance")]
    before, _rt, err = G._pivots([old_paths[j] for j in pv]) if pv else ([], None, None)
    if err:
        return err
    plan = []
    for n in knames:
        reach = list(cparts) + [n if knames.count(n) <= 1 else "%s[1]" % n]   # the first one left of that name
        plan.append({"op": "reparent", "args": {"target": reach, "parent": list(dest)}})
    plan.append({"op": "destroy", "args": {"target": list(cparts)}})
    hnames = [h[0] for h in have]
    # once the container is taken out, the parent holds its other children, then the moved ones in order
    final_after = hnames + knames
    cname, cnth = _seg(cparts[-1])
    idx = [i for i, n in enumerate(hnames) if n == cname] if list(dest) == list(cparts[:-1]) else []
    if idx:
        final_after.pop(idx[(cnth or 1) - 1])
    new_paths = []
    for j, n in enumerate(knames):
        nth = sum(1 for h in final_after[:len(final_after) - len(knames)] if h == n) + knames[:j + 1].count(n)
        new_paths.append(_indexed(dest, final_after, n, nth))
    r = _batch(plan)
    if not r.get("ok"):
        return _batch_failed(r, "ungrouping")
    problems = []
    if T._rbx("resolve", target=cparts).get("ok") and not [n for n in final_after if n == cname]:
        problems.append("%s is still there" % V.join_path(cparts))
    after, _rt, err = G._pivots([new_paths[j] for j in pv]) if pv else ([], None, None)
    if err:
        return dict(err, ok=False, written=True, undoSteps=1, error="ungrouped, but the pivots did not read: %s" % err.get("error"))
    worst = 0.0
    for j, b, a in zip(pv, before, after):
        e = G.cf_err(a, b) if a and b else float("inf")
        worst = max(worst, e)
        if e > G.pivot_tol(a, b):
            problems.append("%s moved by %g ungrouping" % (V.join_path(new_paths[j]), e))
    out = {"ok": not problems, "verified": not problems, "action": action, "removed": V.join_path(cparts),
           "moved": len(kids), "parent": V.join_path(dest), "paths": [V.join_path(p) for p in new_paths[:50]],
           "maxPivotError": worst, "undoSteps": 1, "sameNames": sorted({n for n in knames if final_after.count(n) > 1})}
    if problems:
        out.update(problems=problems[:20], error="; ".join(problems[:5]))
    return out


# ---------------------------------------------------------------- rbx_rename
NAME_MAX = 100                         # Instance.Name: Roblox keeps at most 100 characters


def _word(name):
    return re.compile(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(name))


def _script_mentions(old_names, max_hits=200):
    """Where the editor source of every script names one of old_names as a whole word (a string, a .Name or a
    FindFirstChild): ({hits, scanned, truncated}, None) or (None, failure)."""
    s = T._rbx("script_scan", root=[])
    if not s.get("ok"):
        return None, s
    pats = {n: _word(n) for n in old_names}
    hits, more = [], False
    for src in s.get("sources") or []:
        for ln, text in enumerate((src.get("source") or "").split("\n"), 1):
            for n, pat in pats.items():
                if pat.search(text):
                    if len(hits) >= max_hits:
                        more = True
                        break
                    hits.append({"script": V.join_path(src.get("path")), "line": ln, "name": n, "text": text.strip()[:160]})
    return {"hits": hits, "scanned": s.get("scanned"), "truncated": bool(s.get("truncated")) or more}, None


@_tool
def rbx_rename(root: Any, mode: str = "pattern", match: str = "*", class_name: str = None, find: str = None,
               replace: str = "", base: str = None, start: int = 1, step: int = 1, width: int = 0, sep: str = "_",
               children_only: bool = False, dry_run: bool = True, scan_scripts: bool = True,
               max_renames: int = MAX_TARGETS) -> dict:
    "Roblox Studio: bulk rename under root (its descendants, or its children with children_only), those whose Name matches the glob match (default *) and, with class_name, that are one (IsA). mode pattern: find is a regular expression and every match in a name is replaced by replace (\\1 for a group); mode sequence: base, sep, then a number from start counting by step, zero-padded to width (Door_01, Door_02...) in the order rbx_query lists them (by full name). Names are checked first: an empty name or one over 100 characters is refused, and a collision - two instances that would share a name under one parent, or one that would take an untouched sibling's - is listed and nothing is written. scan_scripts lists every script line that names an old name as a whole word (a string, a .Name or a FindFirstChild), so a rename that breaks a lookup is seen before it is made. dry_run (the default) only answers the plan. Otherwise every rename is one undo step (the plugin's batch, by each instance's query handle), each Name read back. At most max_renames renames."
    rparts = V.split_path(root)
    if not rparts:
        return _no("root is a path", refusedRule="type")
    if mode not in ("pattern", "sequence"):
        return _no("mode is pattern or sequence")
    if not isinstance(match, str) or not match:
        return _no("match is a glob on Name ('*', 'Part*')")
    if not (isinstance(max_renames, int) and 1 <= max_renames <= MAX_TARGETS):
        return _no("max_renames is 1-%d" % MAX_TARGETS)
    for flag, nm in ((children_only, "children_only"), (dry_run, "dry_run"), (scan_scripts, "scan_scripts")):
        if not isinstance(flag, bool):
            return _no("%s is true or false" % nm)
    rx = None
    if mode == "pattern":
        if not isinstance(find, str) or not find:
            return _no("pattern mode needs find, a regular expression")
        if not isinstance(replace, str):
            return _no("replace is a string")
        try:
            rx = re.compile(find)
        except re.error as exc:
            return _no("find is not a regular expression: %s" % exc, refusedRule="type")
    else:
        if not isinstance(base, str) or not base:
            return _no("sequence mode needs base, the name before the number")
        for v, nm in ((start, "start"), (step, "step"), (width, "width")):
            if not isinstance(v, int) or isinstance(v, bool):
                return _no("%s is a whole number" % nm)
        if step == 0 or not 0 <= width <= 10:
            return _no("step is not 0 and width is 0-10")
        if not isinstance(sep, str):
            return _no("sep is a string")
    cat, err = _cat()
    if err:
        return err
    if class_name is not None and class_name not in cat.classes:
        return cat.unknown_class(class_name)
    ms, _total, err = _query_all(rparts, MAX_TREE + 1)
    if err:
        return err
    if len(ms) > MAX_TREE:
        return _no("more than %d instances under %s: give a narrower root" % (MAX_TREE, V.join_path(rparts)),
                   refusedRule="too-many")
    picked = []
    for m in ms:
        if children_only and len(m["path"]) != len(rparts) + 1:
            continue
        nm = m["path"][-1]
        if not fnmatch.fnmatchcase(nm, match):
            continue
        if class_name is not None and not cat.is_a(m.get("className") or "", class_name):
            continue
        picked.append(m)
    plan, n = [], start
    for m in picked:
        old = m["path"][-1]
        if mode == "pattern":
            try:
                new = rx.sub(replace, old)
            except (re.error, IndexError) as exc:
                return _no("replace does not fit find: %s" % exc, refusedRule="type")
        else:
            new = "%s%s%s" % (base, sep, str(n).zfill(width) if width else n)
            n += step
        if new != old:
            plan.append({"match": m, "old": old, "new": new})
    if len(plan) > max_renames:
        return _no("%d renames is more than max_renames %d" % (len(plan), max_renames), refusedRule="too-many")
    badname = [p for p in plan if not p["new"] or len(p["new"]) > NAME_MAX]
    if badname:
        return _no("%d new name(s) are empty or over %d characters, e.g. %r" % (len(badname), NAME_MAX, badname[0]["new"]),
                   refusedRule="type")
    # collisions, per parent: every child's name after the renames
    by_parent = {}
    for p in plan:
        m = p["match"]
        par = tuple(_reach(m)[:-1])
        by_parent.setdefault(par, []).append(p)
    collisions = []
    for par, ps in by_parent.items():
        kids, err = _child_list(list(par))
        if err:
            return err
        final = [k[0] for k in kids]
        for p in ps:
            if p["old"] in final:
                final.remove(p["old"])
        final += [p["new"] for p in ps]
        for nm in sorted({p["new"] for p in ps}):
            if final.count(nm) > 1:
                collisions.append({"parent": V.join_path(list(par)), "name": nm, "count": final.count(nm)})
    rows = [{"path": V.join_path(p["match"]["path"]), "old": p["old"], "new": p["new"],
             "className": p["match"].get("className")} for p in plan]
    out = {"root": V.join_path(rparts), "mode": mode, "matched": len(picked), "renames": len(plan), "plan": rows[:200],
           "collisions": collisions[:50], "dryRun": dry_run}
    if scan_scripts and plan:
        mentions, err = _script_mentions(sorted({p["old"] for p in plan}))
        if err:
            return dict(err, ok=False, error="the scripts could not be read for old names: %s" % err.get("error"))
        out["scripts"] = mentions
    if collisions:
        return dict(out, ok=False, ran=True, written=False, refusedRule="name-collision",
                    error="%d name(s) would repeat under one parent: nothing was renamed" % len(collisions))
    if dry_run or not plan:
        return dict(out, ok=True, written=False, undoSteps=0)
    if any(not isinstance(p["match"].get("handle"), str) for p in plan):
        return dict(out, ok=False, ran=False, refusedRule="plugin-too-old",
                    error="this plugin's query gives no handles, so renamed instances cannot be reached once their "
                          "siblings change name: plugin 0.17.15 or later")
    bad = _write_gate([_reach(p["match"]) for p in plan], "rbx_rename")
    if bad:
        return bad
    ops = [{"op": "set_props", "args": {"target": {"handle": p["match"]["handle"]}, "props": {"Name": p["new"]}}}
           for p in plan]
    r = _batch(ops)
    if not r.get("ok"):
        return dict(_batch_failed(r, "renaming"), **out)
    back, _rt = G._many([{"target": {"handle": p["match"]["handle"]}} for p in plan], props=["Name"])
    wrong = []
    for p, row in zip(plan, back or []):
        got = (row.get("values") or {}).get("Name")
        if got != p["new"]:
            wrong.append({"path": V.join_path(p["match"]["path"]), "wanted": p["new"], "readBack": got})
    if back is None:
        wrong.append({"error": "the names did not read back: %s" % (_rt or {}).get("error")})
    out.update(ok=not wrong, verified=not wrong, written=True, undoSteps=1)
    if wrong:
        out.update(mismatch=wrong[:20], error="%d name(s) read back otherwise" % len(wrong))
    return out


# ---------------------------------------------------------------- rbx_props_math
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq,
        ast.NotEq: operator.ne}
FUNCS = {"abs": abs, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil, "sqrt": math.sqrt,
         "sin": math.sin, "cos": math.cos, "tan": math.tan, "atan2": math.atan2, "exp": math.exp, "log": math.log,
         "round": lambda x, n=0: round(x, int(n)), "clamp": lambda x, lo, hi: max(lo, min(hi, x)),
         "rad": math.radians, "deg": math.degrees}
CONSTS = {"pi": math.pi}
EXPR_MAX = 500


class ExprError(ValueError):
    pass


def compile_expr(text, names):
    """Parse an arithmetic expression into a tree that only safe_eval walks: numbers, the given names, pi, + - * / // %
    **, comparisons, and/or/not, x if c else y, and calls of FUNCS. Anything else (attributes, subscripts, strings,
    lambdas, comprehensions, other calls) is refused here, before any value is read. -> the tree."""
    if not isinstance(text, str) or not text.strip() or len(text) > EXPR_MAX:
        raise ExprError("an expression is 1-%d characters" % EXPR_MAX)
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExprError("not an expression: %s" % exc.msg) from None
    allowed = set(names) | set(CONSTS)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Load, ast.operator, ast.unaryop, ast.cmpop, ast.boolop)):
            continue
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            continue
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            continue
        if isinstance(node, (ast.Compare, ast.BoolOp, ast.IfExp)):
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            continue
        if isinstance(node, ast.Name):
            if node.id in allowed or node.id in FUNCS:
                continue
            raise ExprError("unknown name %r: the names are %s" % (node.id, ", ".join(sorted(allowed))))
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FUNCS and not node.keywords:
                continue
            raise ExprError("only %s may be called" % ", ".join(sorted(FUNCS)))
        raise ExprError("%s is not allowed in an expression" % type(node).__name__)
    return tree


def safe_eval(tree, env):
    """Walk a compile_expr tree over env (name -> number). A finite number, or ExprError."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id]
            if n.id in CONSTS:
                return CONSTS[n.id]
            raise ExprError("%s is a function, not a value" % n.id)
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else (+v if isinstance(n.op, ast.UAdd) else (not v))
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 64 or abs(a) > 1e6):
                raise ExprError("a power is held to |base| 1e6 and |exponent| 64")
            try:
                return _BIN[type(n.op)](a, b)
            except ZeroDivisionError:
                raise ExprError("division by zero") from None
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, right in zip(n.ops, n.comparators):
                r = ev(right)
                if not _CMP[type(op)](left, r):
                    return False
                left = r
            return True
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n, ast.Call):
            args = [ev(a) for a in n.args]
            try:
                return FUNCS[n.func.id](*args)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ExprError("%s: %s" % (n.func.id, exc)) from None
        raise ExprError("%s is not allowed" % type(n).__name__)
    try:
        v = ev(tree)
    except (OverflowError, RecursionError) as exc:
        raise ExprError(str(exc) or "overflow") from None
    if isinstance(v, bool):
        v = 1.0 if v else 0.0
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ExprError("the value is not a finite number: %r" % (v,))
    return v


VEC_NAMES = {"Vector3": ("X", "Y", "Z"), "Vector2": ("X", "Y"), "Color3": ("R", "G", "B")}
NUM_TYPES = ("float", "double", "int", "int64")


@_tool
def rbx_props_math(property: str, expression: Any, targets: list = None, root: Any = None, class_name: str = None,  # noqa: A002
                   uses: list = None, dry_run: bool = True, limit: int = MAX_TARGETS) -> dict:
    "Roblox Studio: set one property on many instances from an expression of their own values - targets, or every instance under root that has it (with class_name, every one that IsA it). A number property (float, double, int): x is its value now, i the instance's place in the list (0 first), n the count, e.g. x * 1.5 or 0.1 * i. A Vector3, Vector2 or Color3: the expression runs once per component, x that component and k its index, with X, Y, Z (R, G, B for a colour) the whole value; or a list of one expression per component. uses names other number properties to read as names too (Transparency, Reflectance). The expression is parsed and walked by a small evaluator, never eval: numbers, those names, pi, + - * / // % **, comparisons, and/or/not, a if c else b, and abs, min, max, floor, ceil, round, sqrt, sin, cos, tan, atan2, exp, log, clamp, rad, deg; anything else is refused before a value is read. An int property's result is rounded. dry_run (the default) answers each instance's value before and after. Otherwise every value is one undo step (the plugin's batch, each property encoded by the catalog), read back with rbx_set_props's tolerance. At most limit instances."
    if not isinstance(property, str) or not property:
        return _no("property is a property name")
    if not isinstance(dry_run, bool):
        return _no("dry_run is true or false")
    if not (isinstance(limit, int) and 1 <= limit <= MAX_TARGETS):
        return _no("limit is 1-%d" % MAX_TARGETS)
    uses = list(uses or [])
    if not all(isinstance(u, str) and re.match(r"^[A-Za-z_]\w*$", u) and u != property for u in uses) or len(uses) > 10:
        return _no("uses is up to 10 other property names")
    if (targets is None) == (root is None):
        return _no("give targets or root, one of them")
    cat, err = _cat()
    if err:
        return err
    if class_name is not None and class_name not in cat.classes:
        return cat.unknown_class(class_name)
    if targets is not None:
        paths, err = G._paths(targets, "targets", hi=limit)
        if err:
            return err
        classes, err = G._classes(paths)
        if err:
            return err
        reach = [list(p) for p in paths]
        shown = [V.join_path(p) for p in paths]
    else:
        rparts = V.split_path(root)
        if not rparts:
            return _no("root is a path", refusedRule="type")
        ms, _total, err = _query_all(rparts, MAX_TREE)
        if err:
            return err
        reach, shown, classes = [], [], {}
        for m in ms:
            c = m.get("className") or ""
            if class_name is not None and not cat.is_a(c, class_name):
                continue
            if cat.property_type(c, property) is None:
                continue
            if len(reach) >= limit:
                return _no("more than limit %d instances under %s have %s" % (limit, V.join_path(rparts), property),
                           refusedRule="too-many")
            t = {"handle": m["handle"]} if isinstance(m.get("handle"), str) else _reach(m)
            reach.append(t)
            shown.append(V.join_path(m["path"]))
            classes[len(reach) - 1] = c
        if not reach:
            return _no("nothing under %s has %s" % (V.join_path(rparts), property))
    cls_of = [classes[tuple(t)] if isinstance(t, list) and tuple(t) in classes else classes[i] for i, t in enumerate(reach)]
    typ = None
    for c in sorted(set(cls_of)):
        bad = cat.write_refusal(c, property)
        if bad:
            return bad
        t = cat.property_type(c, property)
        if typ is not None and t != typ:
            return _no("%s is a %s on one class and a %s on another" % (property, typ, t), refusedRule="type")
        typ = t
        for u in uses:
            if cat.property_type(c, u) not in NUM_TYPES:
                return _no("uses names number properties: %s.%s is a %s" % (c, u, cat.property_type(c, u)),
                           refusedRule="type")
    comps = VEC_NAMES.get(typ)
    if typ not in NUM_TYPES and comps is None:
        return _no("%s is a %s: props_math sets number, Vector3, Vector2 and Color3 properties" % (property, typ),
                   refusedRule="type")
    names = ["x", "i", "n"] + uses + (["k"] + list(comps) if comps else [])
    try:
        if comps and isinstance(expression, list):
            if len(expression) != len(comps):
                return _no("a list expression has one per component (%d)" % len(comps))
            trees = [compile_expr(e, names) for e in expression]
        elif isinstance(expression, str):
            tree = compile_expr(expression, names)
            trees = [tree] * (len(comps) if comps else 1)
        else:
            return _no("expression is a string%s" % (" or a list of one per component" if comps else ""))
    except ExprError as exc:
        return _no("expression refused: %s" % exc, refusedRule="expression")
    rows, route = G._many([{"target": t} for t in reach], props=[property] + uses)
    if rows is None:
        return route
    plan, failed = [], []
    for i, (t, row) in enumerate(zip(reach, rows)):
        if row.get("error") is not None:
            return _no("%s did not read: %s" % (shown[i], row.get("error")), refusedRule=row.get("refusedRule") or "failed")
        vals = row.get("values") or {}
        env = {"i": i, "n": len(reach)}
        for u in uses:
            if not G._num(vals.get(u)):
                return _no("%s.%s read %r, not a number" % (shown[i], u, vals.get(u)))
            env[u] = vals[u]
        cur = vals.get(property)
        try:
            if comps:
                w = cur.get("v") if isinstance(cur, dict) else None
                if not (isinstance(w, list) and len(w) == len(comps) and all(G._num(x) for x in w)):
                    return _no("%s.%s read %r" % (shown[i], property, cur))
                env.update(dict(zip(comps, w)))
                new = [safe_eval(trees[c], dict(env, x=w[c], k=c)) for c in range(len(comps))]
                before = list(w)
            else:
                if not G._num(cur):
                    return _no("%s.%s read %r, not a number" % (shown[i], property, cur))
                new = safe_eval(trees[0], dict(env, x=cur))
                if typ in ("int", "int64"):
                    new = int(round(new))
                before = cur
        except ExprError as exc:
            failed.append({"target": shown[i], "error": str(exc)})
            continue
        wire, why = V.encode(typ, new, cat.enums)
        if why:
            failed.append({"target": shown[i], "error": why})
            continue
        plan.append({"i": i, "target": t, "before": before, "after": new, "wire": wire})
    out = {"property": property, "type": typ, "count": len(reach), "readRoute": route, "dryRun": dry_run,
           "values": [{"target": shown[p["i"]], "before": _r(p["before"], 6), "after": _r(p["after"], 6)}
                      for p in plan[:200]], "failed": failed[:50]}
    if failed:
        return dict(out, ok=False, ran=True, written=False,
                    error="the expression failed or gave a value %s cannot hold for %d instance(s): nothing was written"
                          % (property, len(failed)))
    change = [p for p in plan if not V.same(p["wire"], rows[p["i"]]["values"].get(property))]
    out["changes"] = len(change)
    if dry_run or not change:
        return dict(out, ok=True, written=False, undoSteps=0)
    bad = _write_gate([t for t in (p["target"] for p in change) if isinstance(t, list)], "rbx_props_math")
    if bad:
        return bad
    r = _batch([{"op": "set_props", "args": {"target": p["target"], "props": {property: p["wire"]}}} for p in change])
    if not r.get("ok"):
        return dict(_batch_failed(r, "setting %s" % property), **out)
    back, _rt = G._many([{"target": p["target"]} for p in change], props=[property])
    wrong = []
    for p, row in zip(change, back or []):
        got = (row.get("values") or {}).get(property)
        if not V.same(p["wire"], got, typ):
            wrong.append({"target": shown[p["i"]], "sent": V.decode(p["wire"]), "readBack": V.decode(got)})
    if back is None:
        wrong.append({"error": "the values did not read back: %s" % (_rt or {}).get("error")})
    out.update(ok=not wrong, verified=not wrong, written=True, undoSteps=1)
    if wrong:
        out.update(mismatch=wrong[:20], error="%d value(s) read back otherwise" % len(wrong))
    return out


# ---------------------------------------------------------------- mirror maths (rbx_mirror, rbx_attachment_set)
def _cols(r):
    return [[r[0], r[3], r[6]], [r[1], r[4], r[7]], [r[2], r[5], r[8]]]


def _from_cols(c):
    return [c[0][0], c[1][0], c[2][0], c[0][1], c[1][1], c[2][1], c[0][2], c[1][2], c[2][2]]


def reflect_matrix(n):
    """M = I - 2 n n^T for a unit normal n: the world reflection across a plane with that normal."""
    ln = math.sqrt(sum(x * x for x in n))
    n = [x / ln for x in n]
    return [(1 if i == j else 0) - 2 * n[i] * n[j] for i in range(3) for j in range(3)]


def flip(k):
    """The local reflection of axis k (0 x, 1 y, 2 z)."""
    return [(-1 if (i == j == k) else (1 if i == j else 0)) for i in range(3) for j in range(3)]


def mirror_cf(cf, m, origin, f_local):
    """A world CFrame mirrored by M across the plane through origin, then made a rotation again by the local
    reflection f_local: position origin + M (p - origin), rotation M R F."""
    p = [cf["position"][i] - origin[i] for i in range(3)]
    mp = G._mv(m, p)
    return {"position": [origin[i] + mp[i] for i in range(3)],
            "rotation": G._mm(G._mm(m, cf["rotation"]), f_local)}


def local_conj(cf, fa, fb):
    """fa * cf * fb for two local reflections (a joint's C0, an attachment's CFrame in its mirrored part)."""
    return {"position": G._mv(fa, cf["position"]), "rotation": G._mm(G._mm(fa, cf["rotation"]), fb)}


def part_symmetry(cat, cls, shape, rot, m):
    """(F, sizeSwap, assumed) - the local reflection a part's shape is symmetric under, so the mirrored part is the
    mirror image: a block, ball, cylinder or capsule any axis (the one nearest the plane's normal, so an axis-aligned
    part keeps its rotation); a wedge its X (its slope is in Y and Z); a corner wedge CORNER_F, which swaps Size.X and Z;
    anything else - a MeshPart, a union - is assumed symmetric in X and listed."""
    if cat.is_a(cls, "WedgePart") or (cls == "Part" and shape == "Wedge"):
        return flip(0), False, False
    if cat.is_a(cls, "CornerWedgePart") or (cls == "Part" and shape == "CornerWedge"):
        return list(CORNER_F), True, False
    if cls in ("Part", "SpawnLocation", "Seat", "VehicleSeat", "SkateboardPlatform", "TrussPart", "Platform") or \
            (cat.is_a(cls, "Part") and shape in (None, "Block", "Ball", "Cylinder", "Capsule")):
        # the local axis whose mirror image is closest to its negation: the one most along the plane's normal
        cols = _cols(rot)
        best, k = -1.0, 0
        for j, c in enumerate(cols):
            mc = G._mv(m, c)
            d = -sum(a * b for a, b in zip(mc, c))
            if d > best:
                best, k = d, j
        return flip(k), False, False
    return flip(0), False, True


def _axis_of(f):
    """The axis a single-axis flip negates, or None for CORNER_F."""
    for k in range(3):
        if f == flip(k):
            return k
    return None


@_tool
def rbx_mirror(target: Any, normal: Any = "x", origin: list = None, copy: bool = True, name: str = None,
               parent: Any = None) -> dict:
    "Roblox Studio: mirror a model (or one part) across a plane - normal x, y or z (a world axis) or a vector, through origin (default the target's pivot). copy (the default) makes the mirror image as a copy (`Instance:Clone`, named name, default <name>_Mirror, under parent, default the target's parent) and leaves the target as it is; copy false mirrors the target itself. Every part's CFrame becomes the mirror of its own: position reflected, rotation reflected and then turned by the one flip of the part's own axes its shape is the same under, so the part is the mirror image - a block, ball or cylinder on the axis nearest the plane's normal (an axis-aligned part keeps its rotation), a wedge on its X, a corner wedge across its diagonal with `BasePart.Size` X and Z swapped; a MeshPart or union is assumed symmetric in its X (assumedSymmetric lists them: Roblox has no negative scale). Attachments (and Bones), each part's `BasePart.PivotOffset`, every model's `Model.WorldPivot` and each joint's `JointInstance.C0` and `JointInstance.C1` are mirrored to match, and a Decal, Texture, light or SurfaceGui on a flipped face moves to the opposite Face. All in one undo step (the plugin's batch: the clone and every property). Read back: every part's CFrame and Size, attachment and pivot, to rbx_pivot's tolerance."
    tparts, err = G._parts(target, "target")
    if err:
        return err
    if isinstance(normal, str):
        if normal not in AXES:
            return _no("normal is x, y, z or [x, y, z]")
        nvec = [1.0 if i == AXES[normal] else 0.0 for i in range(3)]
    elif G._vec(normal) and sum(x * x for x in normal) > 1e-12:
        nvec = [float(x) for x in normal]
    else:
        return _no("normal is x, y, z or a non-zero [x, y, z]")
    if not isinstance(copy, bool):
        return _no("copy is true or false")
    if not copy and (name is not None or parent is not None):
        return _no("name and parent are for a copy")
    cat, err = _cat()
    if err:
        return err
    tcls, err = T._resolve(tparts)
    if err:
        return err
    if not (cat.is_a(tcls, "Model") or cat.is_a(tcls, "BasePart")):
        return _no("%s is a %s: mirror takes a Model or a part" % (V.join_path(tparts), tcls), refusedRule="type")
    ms, _total, err = _query_all(tparts, MAX_TREE + 1)
    if err:
        return err
    if len(ms) > MAX_TREE:
        return _no("more than %d instances under %s" % (MAX_TREE, V.join_path(tparts)), refusedRule="too-many")
    # every instance by its path relative to the target, with Name[n] where names repeat (the clone keeps the order)
    rel = [{"rel": _reach(m)[len(tparts):], "className": m.get("className") or "", "path": list(m["path"])} for m in ms]
    rel.insert(0, {"rel": [], "className": tcls, "path": list(tparts)})
    m_ = reflect_matrix(nvec)
    piv, _rt, err = G._pivots([tparts])
    if err:
        return err
    o = list(origin) if origin is not None else list(piv[0]["position"])
    if not G._vec(o):
        return _no("origin is [x, y, z]")
    parts_i = [i for i, x in enumerate(rel) if cat.is_a(x["className"], "BasePart")]
    att_i = [i for i, x in enumerate(rel) if cat.is_a(x["className"], "Attachment")]
    model_i = [i for i, x in enumerate(rel) if cat.is_a(x["className"], "Model")]
    joint_i = [i for i, x in enumerate(rel) if cat.is_a(x["className"], "JointInstance")]
    face_i = [i for i, x in enumerate(rel) if cat.property_type(x["className"], "Face") == "Enum.NormalId"]
    src = lambda i: list(tparts) + rel[i]["rel"]  # noqa: E731
    items = []
    for i in parts_i:
        props = ["CFrame", "Size", "PivotOffset"] + (["Shape"] if cat.property_type(rel[i]["className"], "Shape") else [])
        items.append({"target": src(i), "props": props})
    for i in att_i:
        items.append({"target": src(i), "props": ["CFrame"]})
    for i in model_i:
        items.append({"target": src(i), "props": ["WorldPivot"]})
    for i in joint_i:
        items.append({"target": src(i), "props": ["C0", "C1", "Part0", "Part1"]})
    for i in face_i:
        items.append({"target": src(i), "props": ["Face"]})
    rows, route = G._many(items)
    if rows is None:
        return route
    vals = {}
    for it, row in zip(items, rows):
        if row.get("error") is not None:
            return _no("%s did not read: %s" % (V.join_path(it["target"]), row.get("error")),
                       refusedRule=row.get("refusedRule") or "failed")
        vals.setdefault(tuple(it["target"]), {}).update(row.get("values") or {})
    # each part's symmetry, then every write
    sym, assumed, writes, want = {}, [], [], []
    by_path = {}
    for i in parts_i:
        v = vals[tuple(src(i))]
        cf, size = G._cf(v.get("CFrame")), G._v3(v.get("Size"))
        shape = (v.get("Shape") or {}).get("v") if isinstance(v.get("Shape"), dict) else None
        f, swap, guess = part_symmetry(cat, rel[i]["className"], shape, cf["rotation"], m_)
        sym[i] = f
        by_path[V.join_path(rel[i]["path"])] = i
        if guess:
            assumed.append(V.join_path(rel[i]["path"]))
        ncf = mirror_cf(cf, m_, o, f)
        props = {"CFrame": G._wcf(ncf)}
        nsize = [size[2], size[1], size[0]] if swap else list(size)
        if swap:
            props["Size"] = G._wv3(nsize)
        po = G._cf(v.get("PivotOffset"))
        if po and G.cf_err(po, {"position": [0, 0, 0], "rotation": G.IDENT}) > 1e-9:
            props["PivotOffset"] = G._wcf(local_conj(po, f, flip(0)))
        writes.append((i, props))
        want.append((i, "part", ncf, nsize))
    for i in att_i:
        v = vals[tuple(src(i))]
        owner = [j for j in parts_i if rel[j]["rel"] == rel[i]["rel"][:-1]]
        if not owner:
            continue                                   # an attachment under no part (a Bone chain's child: below)
        a = local_conj(G._cf(v.get("CFrame")), sym[owner[0]], flip(0))
        writes.append((i, {"CFrame": G._wcf(a)}))
        want.append((i, "attachment", a, None))
    for i in model_i:
        w = G._cf(vals[tuple(src(i))].get("WorldPivot"))
        nw = mirror_cf(w, m_, o, flip(0))
        writes.append((i, {"WorldPivot": G._wcf(nw)}))
        want.append((i, "model", nw, None))
    skipped = []
    for i in joint_i:
        v = vals[tuple(src(i))]
        p0, p1 = V.decode(v.get("Part0")), V.decode(v.get("Part1"))
        j0, j1 = by_path.get(p0), by_path.get(p1)
        if j0 is None or j1 is None:
            skipped.append({"joint": V.join_path(rel[i]["path"]), "why": "a part it joins is outside the target"})
            continue
        c0 = local_conj(G._cf(v.get("C0")), sym[j0], flip(0))
        c1 = local_conj(G._cf(v.get("C1")), sym[j1], flip(0))
        writes.append((i, {"C0": G._wcf(c0), "C1": G._wcf(c1)}))
    for i in face_i:
        owner = [j for j in parts_i if rel[j]["rel"] == rel[i]["rel"][:-1]]
        face = (vals[tuple(src(i))].get("Face") or {}).get("v")
        k = _axis_of(sym[owner[0]]) if owner else None
        if k is None or face not in SWAP_FACES[k]:
            continue
        a, b = SWAP_FACES[k]
        writes.append((i, {"Face": {"$t": "EnumItem", "enum": "NormalId", "v": b if face == a else a}}))
    dest = list(tparts)
    plan = []
    if copy:
        pparts = tparts[:-1]
        if parent is not None:
            pparts, err = G._parts(parent, "parent")
            if err:
                return err
        bad = _write_gate([pparts], "rbx_mirror")
        if bad:
            return bad
        names, err = G._free_names(pparts, name or "%s_Mirror" % _seg(tparts[-1])[0], 1)
        if err:
            return err
        dest = list(pparts) + [names[0]]
        plan.append({"op": "clone", "args": {"target": list(tparts), "parent": list(pparts), "name": names[0]}})
    else:
        bad = _write_gate([tparts], "rbx_mirror")
        if bad:
            return bad
    at = lambda i: dest + rel[i]["rel"]  # noqa: E731
    for i, props in writes:
        plan.append({"op": "set_props", "args": {"target": at(i), "props": props}})
    r = _batch(plan)
    if not r.get("ok"):
        return _batch_failed(r, "mirroring")
    # read back from Studio, not from the batch's own answers: a later write could have moved an earlier part
    back, _rt = G._many([{"target": at(i), "props": ["CFrame", "Size"] if kind == "part" else
                          (["CFrame"] if kind == "attachment" else ["WorldPivot"])} for i, kind, _c, _s in want])
    bad = []
    worst = 0.0
    for (i, kind, cf, size), row in zip(want, back or []):
        vv = row.get("values") or {}
        got = G._cf(vv.get("CFrame" if kind != "model" else "WorldPivot"))
        e = G.cf_err(got, cf) if got else float("inf")
        worst = max(worst, e)
        size_bad = kind == "part" and (G._v3(vv.get("Size")) is None or
                                       max(abs(a - b) for a, b in zip(G._v3(vv.get("Size")), size)) > 1e-4 * max(1, max(size)))
        if e > G.pivot_tol(cf, got) or size_bad:
            bad.append({"target": V.join_path(at(i)), "kind": kind, "wanted": cf, "readBack": got, "error": e})
    if back is None:
        bad.append({"error": "the mirror did not read back: %s" % (_rt or {}).get("error")})
    out = {"ok": not bad, "verified": not bad, "target": V.join_path(tparts), "result": V.join_path(dest),
           "copy": copy, "normal": _r(nvec), "origin": _r(o), "parts": len(parts_i), "attachments": len(att_i),
           "models": len(model_i), "joints": len(joint_i) - len(skipped), "faces": sum(1 for i, p in writes if "Face" in p),
           "assumedSymmetric": assumed[:50], "skipped": skipped[:20], "maxError": worst, "undoSteps": 1, "readRoute": route}
    if bad:
        out.update(mismatch=bad[:20], error="%d mirrored value(s) read back otherwise" % len(bad))
    return out


# ---------------------------------------------------------------- rbx_attachment_set
def _swap_name(name, pairs):
    for a, b in pairs:
        if a in name:
            return name.replace(a, b)
    return None


@_tool
def rbx_attachment_set(action: str, part: Any = None, attachments: list = None, space: str = "local",
                       root: Any = None, axis: str = "x", swap: list = None, overwrite: bool = False,
                       tolerance: float = 0.01) -> dict:
    "Roblox Studio: create, mirror and audit Attachments on parts. action create: attachments on part, each {name, position [x, y, z], orientation [rx, ry, rz] degrees (CFrame.fromEulerAnglesXYZ) or cframe, props}, in the part's own frame (space local) or the world's (space world, turned into the part's frame); a name already on the part is refused unless overwrite, which sets that one's CFrame. action mirror: every attachment on part whose name holds the first word of a swap pair (default [[\"Left\", \"Right\"]]) gets its twin across the part's own plane normal to axis (x, y or z) - position reflected and rotation turned the same way (F A F) - named with the second word: made as a copy of it (`Instance:Clone`, so its children and properties come too) or, when the twin exists, set only with overwrite. Both writes are one undo step (the plugin's batch) and read back by `Attachment.WorldCFrame` to tolerance studs. action audit (read only), under root (default Workspace): orphan (an attachment whose parent is not a BasePart, Bone or Terrain: it does nothing there), duplicate-name (two attachments with one name on a part), unattached (a Beam or Trail, or a two-attachment constraint - hinge, rope, rod, spring, ball socket, prismatic, cylindrical, universal, torsion spring, rigid, plane - with `Constraint.Attachment0` or `Constraint.Attachment1` empty), unpaired (a swap word's attachment with no twin on its part), asymmetric (a twin further than tolerance from the mirror of its pair) and unused (an attachment nothing names and with no child; info only). ok is false only for orphan, duplicate-name and unattached."
    if action not in ("create", "mirror", "audit"):
        return _no("action is create, mirror or audit")
    if axis not in AXES:
        return _no("axis is x, y or z")
    pairs = swap if swap is not None else [["Left", "Right"]]
    if not (isinstance(pairs, list) and pairs and all(isinstance(p, list) and len(p) == 2 and all(
            isinstance(w, str) and w for w in p) and p[0] != p[1] for p in pairs)):
        return _no("swap is a list of [word, twin word] pairs")
    if not (G._num(tolerance) and tolerance > 0):
        return _no("tolerance is studs above 0")
    cat, err = _cat()
    if err:
        return err
    if action == "audit":
        return _attach_audit(cat, root, pairs, AXES[axis], tolerance)
    pparts, err = G._parts(part, "part")
    if err:
        return err
    pcls, err = T._resolve(pparts)
    if err:
        return err
    if not cat.is_a(pcls, "BasePart"):
        return _no("%s is a %s: attachments go on a part" % (V.join_path(pparts), pcls), refusedRule="type")
    kids, err = _child_list(pparts)
    if err:
        return err
    knames = [k[0] for k in kids]
    g = T._rbx("get_props", target=pparts, props=["CFrame"])
    pcf = G._cf(T._obj(g.get("values")).get("CFrame"))
    if pcf is None:
        return _no("%s's CFrame did not read: %s" % (V.join_path(pparts), g.get("error")))
    plan, expect = [], []                     # expect: (path, world CFrame wanted)
    if action == "create":
        if space not in ("local", "world"):
            return _no("space is local or world")
        if not (isinstance(attachments, list) and 1 <= len(attachments) <= 500):
            return _no("attachments is a list of 1-500 {name, position, orientation | cframe, props}")
        seen = set()
        for a in attachments:
            if not isinstance(a, dict) or not isinstance(a.get("name"), str) or not a["name"]:
                return _no("each attachment is {name, position, ...} with a name")
            nm = a["name"]
            if nm in seen:
                return _no("%s is named twice" % nm)
            seen.add(nm)
            if a.get("cframe") is not None:
                w, why = V.encode("CFrame", a["cframe"])
                if why:
                    return _no("%s: %s" % (nm, why), refusedRule="type")
                cf = G._cf(w)
            else:
                pos, ori = a.get("position", [0, 0, 0]), a.get("orientation", [0, 0, 0])
                if not (G._vec(pos) and G._vec(ori)):
                    return _no("%s: position and orientation are [x, y, z]" % nm)
                cf = {"position": list(pos), "rotation": G.euler_xyz(ori)}
            local = G.cf_mul(G.cf_inv(pcf), cf) if space == "world" else cf
            extra = {}
            if a.get("props"):
                extra, err = T._encode_props(cat, "Attachment", a["props"])
                if err:
                    return err
            props = dict(extra, CFrame=G._wcf(local))
            if nm in knames:
                if not overwrite:
                    return _no("%s already has a child named %s: overwrite true sets its CFrame" % (
                        V.join_path(pparts), nm), refusedRule="exists")
                if knames.count(nm) > 1:
                    return _no("%s has %d children named %s" % (V.join_path(pparts), knames.count(nm), nm))
                plan.append({"op": "set_props", "args": {"target": list(pparts) + [nm], "props": props}})
            else:
                plan.append({"op": "create", "args": {"className": "Attachment", "parent": list(pparts), "name": nm,
                                                      "props": props, "tags": []}})
            expect.append((list(pparts) + [nm], G.cf_mul(pcf, local)))
    else:
        k = AXES[axis]
        f = flip(k)
        atts = [(n, c) for n, c in kids if cat.is_a(c, "Attachment")]
        rows, route = G._many([{"target": list(pparts) + [n]} for n, _c in atts], props=["CFrame"]) if atts else ([], None)
        if rows is None:
            return route
        made, existing, skipped = [], [], []
        for (n, _c), row in zip(atts, rows):
            twin = _swap_name(n, [(a, b) for a, b in pairs])
            if twin is None:
                continue
            if knames.count(n) > 1:
                skipped.append({"name": n, "why": "the part has more than one child of that name"})
                continue
            cf = G._cf((row.get("values") or {}).get("CFrame"))
            mirrored = local_conj(cf, f, f)
            if twin in knames:
                if not overwrite:
                    existing.append(twin)
                    continue
                plan.append({"op": "set_props", "args": {"target": list(pparts) + [twin],
                                                         "props": {"CFrame": G._wcf(mirrored)}}})
            else:
                plan.append({"op": "clone", "args": {"target": list(pparts) + [n], "parent": list(pparts), "name": twin}})
                plan.append({"op": "set_props", "args": {"target": list(pparts) + [twin],
                                                         "props": {"CFrame": G._wcf(mirrored)}}})
                made.append(twin)
            expect.append((list(pparts) + [twin], G.cf_mul(pcf, mirrored)))
        if not plan:
            return {"ok": False, "ran": True, "written": False, "existing": existing, "skipped": skipped,
                    "error": "no attachment on %s to mirror%s" % (V.join_path(pparts), (
                        ": %d twin(s) exist; overwrite true sets them" % len(existing)) if existing else "")}
    bad = _write_gate([pparts], "rbx_attachment_set")
    if bad:
        return bad
    r = _batch(plan)
    if not r.get("ok"):
        return _batch_failed(r, "the attachments")
    back, _rt = G._many([{"target": p} for p, _w in expect], props=["WorldCFrame"])
    wrong, worst = [], 0.0
    for (p, w), row in zip(expect, back or []):
        got = G._cf((row.get("values") or {}).get("WorldCFrame"))
        e = G.cf_err(got, w) if got else float("inf")
        worst = max(worst, e)
        if e > max(tolerance, G.pivot_tol(w)):
            wrong.append({"attachment": V.join_path(p), "wanted": w, "readBack": got, "error": e})
    if back is None:
        wrong.append({"error": "the attachments did not read back: %s" % (_rt or {}).get("error")})
    out = {"ok": not wrong, "verified": not wrong, "action": action, "part": V.join_path(pparts), "undoSteps": 1,
           "written": len(expect), "attachments": [V.join_path(p) for p, _w in expect][:100], "maxError": worst}
    if action == "mirror":
        out.update(made=made, existing=existing, skipped=skipped, axis=axis)
    if wrong:
        out.update(mismatch=wrong[:20], error="%d attachment(s) read back off where they were put" % len(wrong))
    return out


def _attach_audit(cat, root, pairs, k, tol):
    rparts = V.split_path(root if root is not None else "Workspace")
    if not rparts:
        return _no("root is a path", refusedRule="type")
    ms, total, err = _query_all(rparts, MAX_TREE + 1)
    if err:
        return err
    if len(ms) > MAX_TREE:
        return _no("more than %d instances under %s: give a narrower root" % (MAX_TREE, V.join_path(rparts)),
                   refusedRule="too-many")
    cls_at = {V.join_path(m["path"]): m.get("className") or "" for m in ms}
    rcls, err = T._resolve(rparts)
    if err:
        return err
    cls_at[V.join_path(rparts)] = rcls
    atts = [m for m in ms if cat.is_a(m.get("className") or "", "Attachment")]
    users = [m for m in ms if cat.property_type(m.get("className") or "", "Attachment0") == "Class.Attachment"]
    if not atts and not users:
        return {"ok": True, "scanned": len(ms), "attachments": 0, "findings": [],
                "note": "no attachment and nothing that takes one under %s" % V.join_path(rparts)}
    rows, route = G._many([{"target": _reach(m)} for m in users], props=["Attachment0", "Attachment1"]) if users else ([], None)
    if rows is None:
        return route
    named, findings = set(), []
    for m, row in zip(users, rows):
        v = row.get("values") or {}
        a0, a1 = V.decode(v.get("Attachment0")), V.decode(v.get("Attachment1"))
        named.update(x for x in (a0, a1) if x)
        c = m.get("className")
        needs_two = c in ("Beam", "Trail") or c in TWO_ATTACHMENTS
        empty = [nm for nm, x in (("Attachment0", a0), ("Attachment1", a1)) if not x and (needs_two or nm == "Attachment0")]
        if empty:
            findings.append({"kind": "unattached", "severity": "hard", "path": V.join_path(m["path"]), "className": c,
                             "empty": empty})
    parents_with_kids = {V.join_path(m["path"][:-1]) for m in ms}
    by_part = {}
    for m in atts:
        path = V.join_path(m["path"])
        par = V.join_path(m["path"][:-1])
        pc = cls_at.get(par, "")
        if not (cat.is_a(pc, "BasePart") or cat.is_a(pc, "Bone") or pc == "Terrain"):
            findings.append({"kind": "orphan", "severity": "hard", "path": path, "parentClass": pc})
        by_part.setdefault(par, []).append(m)
        if path not in named and path not in parents_with_kids:
            findings.append({"kind": "unused", "severity": "info", "path": path})
    cf_items = []
    for par, lst in by_part.items():
        names = [x["path"][-1] for x in lst]
        for nm in sorted({n for n in names if names.count(n) > 1}):
            findings.append({"kind": "duplicate-name", "severity": "hard", "path": par, "name": nm,
                             "count": names.count(nm)})
        for x in lst:
            twin = _swap_name(x["path"][-1], pairs)
            if twin is None or names.count(x["path"][-1]) > 1:
                continue
            if twin not in names:
                findings.append({"kind": "unpaired", "severity": "info", "path": V.join_path(x["path"]), "twin": twin})
            elif names.count(twin) == 1:
                cf_items.append((x, [y for y in lst if y["path"][-1] == twin][0]))
    if cf_items:
        flat = [a for pr in cf_items for a in pr]
        rows, _rt = G._many([{"target": _reach(a)} for a in flat], props=["CFrame"])
        if rows is None:
            return _rt
        f = flip(k)
        for j, (a, b) in enumerate(cf_items):
            ca, cb = G._cf((rows[2 * j].get("values") or {}).get("CFrame")), G._cf((rows[2 * j + 1].get("values") or {}).get("CFrame"))
            if ca is None or cb is None:
                continue
            e = G.cf_err(local_conj(ca, f, f), cb)
            if e > tol:
                findings.append({"kind": "asymmetric", "severity": "warn", "path": V.join_path(a["path"]),
                                 "twin": V.join_path(b["path"]), "error": _r(e)})
    hard = [x for x in findings if x["severity"] == "hard"]
    counts = {}
    for x in findings:
        counts[x["kind"]] = counts.get(x["kind"], 0) + 1
    out = {"ok": not hard, "action": "audit", "root": V.join_path(rparts), "scanned": len(ms), "attachments": len(atts),
           "users": len(users), "counts": counts, "findings": findings[:500], "readRoute": route}
    if hard:
        out["error"] = "%d attachment fault(s): %s" % (len(hard), ", ".join(sorted({x["kind"] for x in hard})))
    return out


T._join_late(__all__, globals())
