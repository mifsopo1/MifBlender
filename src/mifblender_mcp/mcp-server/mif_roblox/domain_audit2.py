# Copyright 2026 Mifsopo. All Rights Reserved.
"""Structural place audits: collisions, lights, unions, tools, prompts, attributes, instance counts, spawns and debug
leftovers (lane rbxgrow-n).

Each audit reads the place from a saved file (file: .rbxlx or binary .rbxl, place_manifest's reader) OR from the
connected Studio (domain_audit._tree_from_studio for the instances, then read_many for the properties each audit needs)
and answers the same rows from both: one reader (_place) turns either route into the same plain values, so the checks
below never know which route they read. Both routes read the place under domain_audit.PLACE_SERVICES (Studio's own
services are not the place, RB3088) or under one root.

Values: a file stores an enum as its number and Studio answers its name, so the enums these audits read are named
here (ENUMS); a number not listed is answered as '#N' and said in notChecked. A property a hand-written file leaves out
is read as Roblox's default for a new instance (DEFAULTS) and counted in defaulted.

Findings are {path, kind, severity, why, fix, ...}; severity warn or info rows alone leave ok true (with a note), any
other row fails, and an audit that finds nothing of its kind to check fails: nothing read is not clean.
Read only. NEVER RAISE.
"""
import functools
import math
import os
import re
from typing import Any

from mif_roblox import values as V

__all__ = []

TREE_CAP = 50000            # instances read from a place
ATTR_CAP = 5000             # instances whose tags and attributes are read from Studio
FINDING_CAP = 1000          # rows answered (count and byKind count every one)

# Enum numbers a place file stores, by property: Roblox's EnumItem.Value of each name. A Studio read answers the name,
# so both routes answer names. The live suite proves each number used in its fixture against Studio's name (RB3211).
_LETTERS = {97 + i: chr(65 + i) for i in range(26)}
_DIGITS = {48 + i: n for i, n in enumerate(("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
                                            "Nine"))}
KEYCODES = dict(_LETTERS)
KEYCODES.update(_DIGITS)
KEYCODES.update({0: "Unknown", 8: "Backspace", 9: "Tab", 13: "Return", 27: "Escape", 32: "Space", 47: "Slash",
                 96: "Backquote", 273: "Up", 274: "Down", 275: "Right", 276: "Left", 303: "RightShift",
                 304: "LeftShift", 305: "RightControl", 306: "LeftControl", 307: "RightAlt", 308: "LeftAlt"})
KEYCODES.update({282 + i: "F%d" % (i + 1) for i in range(12)})
KEYCODES.update({1000: "ButtonX", 1001: "ButtonY", 1002: "ButtonA", 1003: "ButtonB", 1004: "ButtonR1", 1005: "ButtonL1",
                 1006: "ButtonR2", 1007: "ButtonL2", 1008: "ButtonR3", 1009: "ButtonL3", 1010: "ButtonStart",
                 1011: "ButtonSelect", 1012: "DPadLeft", 1013: "DPadRight", 1014: "DPadUp", 1015: "DPadDown"})
ENUMS = {"CollisionFidelity": {0: "Default", 1: "Hull", 2: "Box", 3: "PreciseConvexDecomposition"},
         "RenderFidelity": {0: "Automatic", 1: "Precise", 2: "Performance"},
         "KeyboardKeyCode": KEYCODES, "GamepadKeyCode": KEYCODES, "KeyCode": KEYCODES}   # KeyCode: InputBinding's
BRICK_PROPS = ("TeamColor", "BrickColor")
_IDENT = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

# Roblox's default for a new instance, used when a (hand-written) file leaves a property out; a Studio save stores
# every one. (class or base, property) -> value; the first base in the instance's chain that has one wins.
DEFAULTS = {
    ("BasePart", "CanCollide"): True, ("BasePart", "CanQuery"): True, ("BasePart", "CanTouch"): True,
    ("BasePart", "Transparency"): 0.0, ("BasePart", "Anchored"): False, ("BasePart", "CastShadow"): True,
    ("BasePart", "CollisionGroup"): "Default", ("BasePart", "CFrame"): _IDENT, ("BasePart", "Size"): [4.0, 1.0, 2.0],
    ("SpawnLocation", "Size"): [12.0, 1.0, 12.0], ("Attachment", "CFrame"): _IDENT,
    ("Light", "Brightness"): 1.0, ("Light", "Shadows"): False, ("Light", "Enabled"): True,
    ("PointLight", "Range"): 8.0, ("SpotLight", "Range"): 16.0, ("SurfaceLight", "Range"): 16.0,
    ("ProximityPrompt", "HoldDuration"): 0.0, ("ProximityPrompt", "MaxActivationDistance"): 10.0,
    ("ProximityPrompt", "KeyboardKeyCode"): "E", ("ProximityPrompt", "GamepadKeyCode"): "ButtonX",
    ("ProximityPrompt", "RequiresLineOfSight"): True, ("ProximityPrompt", "Enabled"): True,
    ("ProximityPrompt", "ActionText"): "Interact", ("ProximityPrompt", "ObjectText"): "",
    ("Tool", "RequiresHandle"): True, ("Tool", "CanBeDropped"): True, ("Tool", "Grip"): _IDENT,
    ("Tool", "Enabled"): True,
    ("SpawnLocation", "Neutral"): True, ("SpawnLocation", "TeamColor"): 194, ("SpawnLocation", "Enabled"): True,
    ("SpawnLocation", "AllowTeamChangeOnTouch"): False, ("SpawnLocation", "Duration"): 10.0,
    ("Team", "TeamColor"): 1, ("Team", "AutoAssignable"): True,
    ("PartOperation", "CollisionFidelity"): "Default", ("PartOperation", "RenderFidelity"): "Automatic",
    ("LayerCollector", "Enabled"): True, ("GuiObject", "Visible"): True,
    ("JointInstance", "Part0"): None, ("JointInstance", "Part1"): None,
    ("WeldConstraint", "Part0"): None, ("WeldConstraint", "Part1"): None,
}


def _T():
    from mif_roblox import tools as T
    return T


def _DA():
    from mif_roblox import domain_audit as DA
    return DA


def _tool(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        _T()._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _j(path):
    return V.join_path([str(x) for x in path])


# ---------------------------------------------------------------- values: both routes to one plain value
def _plain(canon, prop):
    """A canonical value (analysis.canon_file / canon_studio) as plain data: bool, float, str, enum name, [floats],
    brick number, path list, None. (value, unread why or None)."""
    if canon is None:
        return None, "type not read"
    k = canon[0]
    v = canon[1] if len(canon) > 1 else None
    if k == "nil":
        return None, None
    if k == "enumNumber":
        name = ENUMS.get(prop, {}).get(int(v))
        return (name, None) if name is not None else ("#%d" % int(v), "%s number %d is not in this module's enum "
                                                                       "table" % (prop, int(v)))
    if k == "enumName":
        return str(v).rsplit(".", 1)[-1], None
    if k == "num":
        if prop in BRICK_PROPS and _num(v):
            return int(round(v)), None
        return (float(v) if _num(v) else v), None
    if k == "brick":
        return (int(v) if v is not None else None), None
    if k in ("vec", "color"):
        return [float(x) for x in v], None
    if k == "path":
        return (list(v) if isinstance(v, list) else None), None
    if k == "sha":
        return {"sha256": v}, None
    return v, None


def _file_cframe(t, v):
    """A binary file's CFrame whose rotation is a rotation id (not expanded by analysis.canon_file): its position with
    no rotation, or None."""
    if t in ("CFrame", "CoordinateFrame") and isinstance(v, dict) and isinstance(v.get("position"), list):
        return [float(x) for x in v["position"]] + _IDENT[3:]
    return None


def _default(cat, cls, prop):
    for k in cat.chain(cls):
        if (k, prop) in DEFAULTS:
            return True, DEFAULTS[(k, prop)]
    return False, None


# ---------------------------------------------------------------- reading the place
class Place:
    """The instances of a place, from a file or the connected Studio, in one shape: rows [{path (list), className,
    props {name: plain}, attributes, tags, attrsUnread?}], by path; plus groups (collision groups) when asked."""

    def __init__(self, origin, rows, not_checked, where, groups=None, defaulted=0):
        self.origin, self.rows, self.not_checked, self.where = origin, rows, not_checked, where
        self.groups, self.defaulted = groups, defaulted
        self.by = {}
        for r in rows:
            self.by.setdefault(tuple(r["path"]), r)
        self.kids = {}
        for r in rows:
            self.kids.setdefault(tuple(r["path"][:-1]), []).append(r)

    def parent(self, r):
        return self.by.get(tuple(r["path"][:-1]))

    def children(self, r):
        return self.kids.get(tuple(r["path"]), [])

    def descendants(self, r):
        n = len(r["path"])
        p = list(r["path"])
        return [x for x in self.rows if len(x["path"]) > n and x["path"][:n] == p]


def _wanted(cat, cls, want):
    """The property names want ({base class: [props]}) asks of a class."""
    out = []
    for base, props in want.items():
        if cat.is_a(cls, base):
            out += [p for p in props if p not in out]
    return out


UNION_CLASSES = ("UnionOperation", "NegateOperation", "IntersectOperation")
# The properties a saved union keeps its shape in (Roblox's serialized PartOperation members: the source parts, the
# mesh, the collision hulls, or an uploaded asset). Measured 2026-11-29 on 0.748: a UnionOperation a file stores with
# none of them opens with TriangleCount 0 and CollisionFidelity Box whatever the file says (RB3212).
GEOMETRY_PROPS = ("AssetId", "ChildData", "ChildData2", "MeshData", "MeshData2", "PhysicsData", "PhysicalConfigData")


def _file_geometry(stored):
    """Whether a union's row in a file stores any of GEOMETRY_PROPS with something in it."""
    for name in GEOMETRY_PROPS:
        pv = stored.get(name)
        if pv is None:
            continue
        v = pv.get("v")
        if isinstance(v, dict) and (v.get("bytes") or v.get("uri")):
            return True
        if isinstance(v, str) and v.strip():
            return True
        if isinstance(v, list) and v and not (v[0][0] == "null" or (v[0][0] == "url" and not str(v[0][1]).strip())):
            return True
    return False


def _read_file(file, parts, want, cat, groups):
    from mif_roblox import analysis as AN
    from mif_roblox import place_manifest as PM
    DA = _DA()
    with open(file, "rb") as fh:
        blob = fh.read()
    if not blob:
        raise PM.ManifestError("the file is empty (0 bytes)")
    binary = blob.startswith(b"<roblox!")
    instances, _und = PM.read_rbxl(blob) if binary else PM.read_rbxlx(blob)
    if not instances:
        raise PM.ManifestError("the file holds no instance")
    rows_ = PM.rows(instances)
    rows, unread, defaulted = [], {}, 0
    for r in rows_:
        p = r["path"]
        if not p or p[0] not in DA.PLACE_SERVICES or any(m in p for m in AN.MARKERS):
            continue
        if parts and p[:len(parts)] != parts:
            continue
        cls = r["className"]
        stored = {}
        for fname, pv in (r.get("properties") or {}).items():
            stored[AN.SERIALIZED.get(fname, fname)] = pv
        props = {}
        for name in _wanted(cat, cls, want) if cat.classes.get(cls) else []:
            pv = stored.get(name)
            if pv is None:
                has, dv = _default(cat, cls, name)
                if has:
                    props[name] = dv
                    defaulted += 1
                continue
            c = AN.canon_file(pv.get("t"), pv.get("v"))
            if c is None and _file_cframe(pv.get("t"), pv.get("v")) is not None:
                props[name] = _file_cframe(pv.get("t"), pv.get("v"))
                unread["%s rotation (a binary rotation id, read as none)" % name] = unread.get(
                    "%s rotation (a binary rotation id, read as none)" % name, 0) + 1
                continue
            val, why = _plain(c, name)
            if why:
                unread["%s (%s)" % (name, why)] = unread.get("%s (%s)" % (name, why), 0) + 1
            props[name] = val
        if cls in UNION_CLASSES:
            props["Geometry"] = _file_geometry(stored)
        row = {"path": list(p), "className": cls, "props": props, "tags": list(r.get("tags") or []),
               "attributes": r.get("attributes") if isinstance(r.get("attributes"), dict) else {}}
        if r.get("attributesAs"):
            row["attrsUnread"] = True
            row["attributes"] = {}
        rows.append(row)
    gr = None
    if groups:
        gr = _file_groups(instances)
    nc = ["%s: %d instance(s)" % (k, n) for k, n in sorted(unread.items())]
    return rows, nc, gr, defaulted


def _file_groups(instances):
    """{name: {id, mask}} from Workspace's CollisionGroups string ('Name^id^mask' joined by backslashes: measured
    2026-11-29 on Studio 0.748, a file holding 'Default^0^-1\\Ghosts^1^-3' read back as those groups and masks,
    Ghosts not colliding with itself, RB3210); None when the file stores none (every place has Default)."""
    for r in instances:
        if r["cls"] != "Workspace":
            continue
        got = r["props"].get("CollisionGroups")
        if not got:
            return {"Default": {"id": 0, "mask": -1}}
        text = got[2] if isinstance(got[2], str) else got[2].decode("utf-8", "replace")
        out = {}
        for part in text.split("\\"):
            bits = part.split("^")
            if len(bits) == 3:
                try:
                    out[bits[0]] = {"id": int(bits[1]), "mask": int(bits[2])}
                except ValueError:
                    continue
        return out or {"Default": {"id": 0, "mask": -1}}
    return None


def _read_studio(parts, want, cat, attrs, groups):
    from mif_roblox import analysis as AN
    from mif_roblox import domain_geo as DG
    tree, refusal = _studio_tree(parts or [])
    if tree is None:
        return None, None, None, refusal
    nc = []
    if len(tree) >= TREE_CAP:
        nc.append("instances past the first %d" % TREE_CAP)
    rows = [{"path": [str(x) for x in r["path"]], "reach": r["reach"], "className": r["className"], "props": {},
             "tags": [], "attributes": {}} for r in tree if not any(m in r["path"] for m in AN.MARKERS)]
    items, idx = [], []
    for i, r in enumerate(rows):
        cls = r["className"]
        if not cat.classes.get(cls):
            continue
        ps = [p for p in _wanted(cat, cls, want) if cat.find_member(cls, p)[1] is not None]
        if ps:
            items.append({"target": list(r["reach"]), "props": ps})
            idx.append(i)
    unread = {}
    if items:
        got, route = DG._many(items)
        if got is None:
            return None, None, None, route
        for i, it, g in zip(idx, items, got):
            if g.get("error") is not None:
                k = "properties of %s (read_many: %s)" % (rows[i]["className"], g.get("error"))
                unread[k] = unread.get(k, 0) + 1
                continue
            vals = g.get("values") or {}
            for name in it["props"]:
                val, why = _plain(AN.canon_studio(vals.get(name)), name)
                if why:
                    k = "%s (%s)" % (name, why)
                    unread[k] = unread.get(k, 0) + 1
                rows[i]["props"][name] = val
    if attrs:
        some = [r for r in rows if attrs is True or attrs(r)][:ATTR_CAP]
        got, route = DG._many([{"target": list(r["reach"])} for r in some],
                              calls=[{"method": "GetTags", "args": []}, {"method": "GetAttributes", "args": []}]) \
            if some else ([], None)
        if got is None:
            return None, None, None, route
        for r, g in zip(some, got):
            rets = g.get("returns") if isinstance(g, dict) else None
            if g.get("error") is not None or not isinstance(rets, list) or len(rets) < 2:
                r["attrsUnread"] = True
                continue
            tags = V.decode(rets[0][0]) if isinstance(rets[0], list) and rets[0] else None
            at = V.decode(rets[1][0]) if isinstance(rets[1], list) and rets[1] else None
            r["tags"] = [str(x) for x in tags] if isinstance(tags, list) else []
            at = at if isinstance(at, dict) else {}
            # a file's reader decodes strings, booleans and numbers only; an instance holding another type is unread on
            # both routes, so the two answer the same rows
            if any(not isinstance(v, (str, bool, int, float)) for v in at.values()):
                r["attrsUnread"] = True
                at = {}
            r["attributes"] = {k: (float(v) if isinstance(v, int) and not isinstance(v, bool) else v)
                               for k, v in at.items()}
        if len([r for r in rows if attrs is True or attrs(r)]) > ATTR_CAP:
            nc.append("tags and attributes past the first %d instances" % ATTR_CAP)
    gr = _studio_groups() if groups else None
    nc += ["%s: %d instance(s)" % (k, n) for k, n in sorted(unread.items())]
    return rows, nc, gr, None


def _studio_tree(parts):
    """([{path, reach, className}], None) of every instance under parts in the connected Studio, the root itself
    included - for the whole place, each of PLACE_SERVICES - or (None, refusal). reach is the path that reaches the one
    instance (the plugin's indexedPath, Name[n], where siblings share a name): domain_audit._tree_from_studio's read,
    keeping it."""
    T, DA, out = _T(), _DA(), []
    roots = [list(parts)] if parts else [[s] for s in DA.PLACE_SERVICES]
    for rp in roots:
        g = T._rbx("get_props", target=rp, props=["ClassName"])
        if not g.get("ok"):
            if parts:
                return None, g
            continue            # a service this Studio does not have holds nothing
        out.append({"path": list(rp), "reach": list(rp),
                    "className": g.get("className") or (g.get("values") or {}).get("ClassName")})
        page = 0
        while len(out) < TREE_CAP:
            q = T._rbx("query", root=rp, page=page, pageSize=500, timeout=120)
            if not q.get("ok"):
                if not parts and q.get("refusedRule") in ("not-found", "missing"):
                    break
                return None, q
            for m in q.get("matches") or []:
                if isinstance(m, dict) and isinstance(m.get("path"), list):
                    reach = m.get("indexedPath") if m.get("ambiguous") and m.get("indexedPath") else m["path"]
                    out.append({"path": [str(x) for x in m["path"]], "reach": [str(x) for x in reach],
                                "className": m.get("className")})
            if not q.get("more"):
                break
            page += 1
    return out[:TREE_CAP], None


def _studio_groups():
    """{name: {id, mask}} from PhysicsService:GetRegisteredCollisionGroups (names and masks, in id order: ids are given
    by position, which a file's ids match while no group was unregistered in between) and every pair's
    CollisionGroupsAreCollidable, so the matrix is Studio's own answer whatever the ids."""
    T = _T()
    from mif_roblox import domain_geo as DG
    r = T.rbx_call("PhysicsService", "GetRegisteredCollisionGroups", [])
    lst = r.get("value") if r.get("ok") else None
    lst = lst.get("items") if isinstance(lst, dict) else lst
    if not isinstance(lst, list):
        return None
    names = [g.get("name") for g in lst if isinstance(g, dict) and isinstance(g.get("name"), str)]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i:]]
    got, _route = DG._many([{"target": ["PhysicsService"],
                             "calls": [{"method": "CollisionGroupsAreCollidable", "args": [a, b]} for a, b in pairs]}])
    out = {n: {"id": i, "mask": 0} for i, n in enumerate(names)}
    rets = got[0].get("returns") if got and isinstance(got[0], dict) else None
    if not isinstance(rets, list) or len(rets) != len(pairs):
        for n, g in zip(names, lst):
            out[n]["mask"] = int(g.get("mask") or 0)
        return out
    for (a, b), ret in zip(pairs, rets):
        v = V.decode(ret[0]) if isinstance(ret, list) and ret else None
        if v is True:
            out[a]["mask"] |= 1 << out[b]["id"]
            out[b]["mask"] |= 1 << out[a]["id"]
    for n in out:                       # as a signed 32-bit mask, the file's form
        m = out[n]["mask"] & 0xFFFFFFFF
        out[n]["mask"] = m - (1 << 32) if m >= 1 << 31 else m
    return out


def _place(root, file, want, attrs=False, groups=False):
    """(Place, None) or (None, refusal)."""
    T = _T()
    cat, err = T._catalog()
    if err:
        return None, err
    parts = [] if root in ("game", None) else V.split_path(root)
    if parts is None:
        return None, _no("root is 'game' or a path from game ('Workspace.Map')", refusedRule="type")
    if file is not None:
        if not isinstance(file, str) or not os.path.isfile(file):
            return None, _no("file is an existing place file (.rbxlx or .rbxl): %r" % (file,))
        if os.path.splitext(file)[1].lower() not in (".rbxlx", ".rbxl"):
            return None, _no("file is a .rbxlx or .rbxl place")
        try:
            rows, nc, gr, defaulted = _read_file(file, parts, want, cat, groups)
        except Exception as exc:  # noqa: BLE001 - an unreadable place is named with its reason
            return None, _no("%s could not be read as a place: %s: %s" % (os.path.basename(file), type(exc).__name__,
                                                                         exc), ran=True)
        where = {"file": file}
        if parts:
            where["root"] = _j(parts)
        return Place("file", rows, nc, where, gr, defaulted), None
    rows, nc, gr, refusal = _read_studio(parts, want, cat, attrs, groups)
    if rows is None:
        return None, refusal
    return Place("studio", rows, nc, {"root": _j(parts) or "game"}, gr), None


def _scripts(root, file, max_scripts=5000):
    """[{path, className, source}] of the place's scripts (domain_logic._audit_sources), or (None, refusal)."""
    from mif_roblox import domain_logic as DL
    got, refusal = DL._audit_sources(root, file, None, max_scripts)
    if got is None:
        return None, refusal
    return got, None


# ---------------------------------------------------------------- geometry
def _box(r):
    cf, size = r["props"].get("CFrame"), r["props"].get("Size")
    if not (isinstance(cf, list) and len(cf) == 12 and isinstance(size, list) and len(size) == 3):
        return None
    return cf, size


def _local(cf, p):
    d = [p[0] - cf[0], p[1] - cf[1], p[2] - cf[2]]
    R = cf[3:]
    return [R[0] * d[0] + R[3] * d[1] + R[6] * d[2], R[1] * d[0] + R[4] * d[1] + R[7] * d[2],
            R[2] * d[0] + R[5] * d[1] + R[8] * d[2]]


def _inside(box, p, pad=0.0):
    cf, size = box
    q = _local(cf, p)
    return all(abs(q[i]) < size[i] / 2.0 - pad for i in range(3))


def _apply(cf, v):
    R = cf[3:]
    return [cf[0] + R[0] * v[0] + R[1] * v[1] + R[2] * v[2], cf[1] + R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
            cf[2] + R[6] * v[0] + R[7] * v[1] + R[8] * v[2]]


def _host(place, cat, r):
    """(world position, host row) of what a light or prompt sits on: a BasePart's CFrame, an Attachment's position in
    its part, a Model's PrimaryPart is not read (None)."""
    par = place.parent(r)
    if par is None:
        return None, None
    if cat.is_a(par["className"], "BasePart"):
        b = _box(par)
        return (b[0][:3] if b else None), par
    if par["className"] == "Attachment":
        part = place.parent(par)
        acf = par["props"].get("CFrame")
        if part and cat.is_a(part["className"], "BasePart") and _box(part) and isinstance(acf, list):
            return _apply(_box(part)[0], acf[:3]), par
        return None, par
    return None, par


def _dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def _r(x, n=3):
    return [round(v, n) for v in x] if isinstance(x, list) else (round(x, n) if _num(x) else x)


# ---------------------------------------------------------------- answers
def _f(findings, kind, severity, path, why, fix, **extra):
    findings.append(dict({"path": _j(path) if isinstance(path, list) else path, "kind": kind, "severity": severity,
                          "why": why, "fix": fix}, **extra))


def _answer(name, place, findings, checked, what, extra=None):
    """The common answer: findings sorted by path then kind; ok false on a row with no softer severity, on nothing of
    the audit's kind read, and on a truncated read."""
    out = {"ran": True, "origin": place.origin}
    out.update(place.where)
    out["instances"] = len(place.rows)
    out.update(extra or {})
    if place.defaulted:
        out["defaulted"] = place.defaulted
    if place.not_checked:
        out["notChecked"] = list(place.not_checked)
    if not checked:
        out.update(ok=False, findings=[], count=0,
                   error="%s: no %s was found under %s, so nothing was checked, which is not clean" % (
                       name, what, place.where.get("root") or place.where.get("file") or "game"))
        return out
    findings.sort(key=lambda f: (f["path"], f["kind"], f.get("other") or ""))
    by = {}
    for f in findings:
        by[f["kind"]] = by.get(f["kind"], 0) + 1
    hard = [f for f in findings if f["severity"] not in ("warn", "info")]
    out.update(checked=checked, findings=findings[:FINDING_CAP], count=len(findings), byKind=by, ok=not hard)
    if len(findings) > FINDING_CAP:
        out["findingsCut"] = len(findings) - FINDING_CAP
    if hard:
        out["error"] = "%d finding(s) that fail: %s" % (len(hard), "; ".join(
            "%s (%s)" % (f["path"], f["kind"]) for f in hard[:8]))
    elif findings:
        out["note"] = "warn and info rows only (%d): read them, nothing here is certain to break" % len(findings)
    return out


def _check_root_file(root, file):
    if file is not None and not isinstance(file, str):
        return _no("file is a path to a .rbxlx or .rbxl place")
    if root not in ("game", None) and not isinstance(root, (str, list)):
        return _no("root is 'game' or a path from game ('Workspace.Map')")
    return None


# ================================================================ rbx_collision_audit
HITBOX_NAMES = re.compile(r"(?i)(barrier|wall|collider|hitbox|hit_box|bound|blocker|invisible|clip|kill|zone|trigger|"
                          r"region|humanoidrootpart)")
DECOR_NAMES = re.compile(r"(?i)(decor|decoration|detail|foliage|leaf|leaves|grass|flower|plant|bush|vfx|effect|"
                         r"particle|trim|ornament|prop[s]?$)")
SMALL_PART = 0.5            # studs: a colliding part whose largest side is under this is a snag, not a floor


def _resolve_expr(expr, spath, binds):
    """The path an expression names in the place, or None: script.Parent(.Parent...)(.X), workspace.X.Y /
    game.Workspace.X / game:GetService("Workspace").X, or a local in binds ({name: path}) and the names after it.
    domain_structure's audits read scripts through this too."""
    expr = expr.strip()
    m = re.match(r"^script((?:\.Parent)*)((?:\.\w+)*)$", expr)
    if m:
        up = m.group(1).count(".Parent")
        base = spath[:len(spath) - up] if up else spath
        rest = [x for x in m.group(2).split(".") if x]
        return base + rest if up else None
    m = re.match(r"^(?:workspace|game\.Workspace|game:GetService\(\"Workspace\"\))((?:\.\w+)+)$", expr)
    if m:
        return ["Workspace"] + [x for x in m.group(1).split(".") if x]
    head, _, tail = expr.partition(".")
    if head in binds:
        return binds[head] + ([x for x in tail.split(".") if x] if tail else [])
    return None


def _local_binds(text, spath):
    """[(line, code, {local name: path})]: each line (comment cut off) with the locals bound by then to a path
    _resolve_expr names."""
    binds, out = {}, []
    for ln, line in enumerate(text.split("\n"), 1):
        code = line.split("--", 1)[0]
        for m in re.finditer(r"local\s+(\w+)\s*=\s*([\w.:\"()]+)", code):
            p = _resolve_expr(m.group(2), spath, binds)
            if p:
                binds[m.group(1)] = p
        out.append((ln, code, dict(binds)))
    return out


def _touched_targets(src, place):
    """[(path, line)] of the instances a script connects .Touched on: script.Parent(.Parent...), workspace.X.Y /
    game.Workspace.X, and a local bound to either. A chain through anything else is not followed (cannotSee)."""
    spath = [str(x) for x in src["path"]]
    out = []
    for ln, code, binds in _local_binds(src.get("source") or "", spath):
        for m in re.finditer(r"([\w.:\"()]+?)\.Touched\s*:\s*(?:Connect|Once|Wait)", code):
            p = _resolve_expr(m.group(1), spath, binds)
            if p:
                out.append((p, ln))
    return out


@_tool
def rbx_collision_audit(root: Any = "game", file: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: the CanCollide, CanQuery and CanTouch settings and collision groups that surprise a player, from a saved place or the connected Studio. Findings by path, each with kind, severity, why and fix: invisible-collider (Transparency 1 and CanCollide true, warn; a name with Barrier, Wall, Collider, Hitbox, Bound, Blocker, Invisible, Clip, Kill, Zone, Trigger or Region is taken as meant and counted in meantInvisible), decorative-blocks (CanCollide true on a part named, or inside a model or folder named, like decor, detail, foliage, leaf, grass, flower, plant, bush, vfx, effect, particle, trim or props, warn), small-collider (CanCollide true and every side under 0.5 studs: a snag, info), touched-cantouch-false (a script connects Touched on a part whose CanTouch is false: the handler never runs; script.Parent chains, workspace paths and locals bound to them are followed), group-unregistered (a part's CollisionGroup is not a registered group: the part collides as Default), group-collides-nothing (a group that collides with no group, itself included: its parts fall through everything, warn), group-collides-everything (a non-Default group that collides with every group: it does what Default does, info), group-unused (a registered group no part is in, info) and group-not-in-scripts (parts in a non-Default group whose name no script string holds: set by hand and nothing in code knows it, info). groups lists each group with its parts count and what it collides with. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl, the groups from Workspace's stored CollisionGroups) or from the connected Studio (the instances, then read_many of each part's CanCollide, CanQuery, CanTouch, Transparency, CollisionGroup and Size; the groups from PhysicsService GetRegisteredCollisionGroups and CollisionGroupsAreCollidable); the scripts the same way (script_scan, or the file's), at most max_scripts (1-20000, default 5000). ok false on a row that is not warn or info, and when no BasePart is read. Static (cannotSee): a CollisionGroup or CanTouch set by a script at run time is not read, and a Touched connection through a function's argument is not followed. Read only."
    bad = _check_root_file(root, file)
    if bad:
        return bad
    if not isinstance(max_scripts, int) or isinstance(max_scripts, bool) or not 1 <= max_scripts <= 20000:
        return _no("max_scripts is 1-20000")
    T = _T()
    cat, err = T._catalog()
    if err:
        return err
    place, refusal = _place(root, file, {"BasePart": ["CanCollide", "CanQuery", "CanTouch", "Transparency",
                                                       "CollisionGroup", "Size"]}, groups=True)
    if place is None:
        return refusal
    got, refusal = _scripts(root, file, max_scripts)
    if got is None:
        return refusal
    sources = got[0]
    parts = [r for r in place.rows if cat.is_a(r["className"], "BasePart") and r["className"] != "Terrain"]
    findings, meant = [], 0
    for r in parts:
        p = r["props"]
        name = r["path"][-1]
        if p.get("CanCollide") is True and _num(p.get("Transparency")) and p["Transparency"] >= 0.999:
            if HITBOX_NAMES.search(name):
                meant += 1
            else:
                _f(findings, "invisible-collider", "warn", r["path"], "Transparency 1 with CanCollide true: a player "
                   "walks into something they cannot see", "set CanCollide false, or name it as a barrier "
                   "(InvisibleWall, Barrier) if it is meant")
        if p.get("CanCollide") is True and any(DECOR_NAMES.search(x) for x in r["path"][1:]):
            _f(findings, "decorative-blocks", "warn", r["path"], "a decoration with CanCollide true: players snag on "
               "it and it costs collision work", "set CanCollide false (and CanQuery, CanTouch false if nothing reads "
               "it)")
        size = p.get("Size")
        if p.get("CanCollide") is True and isinstance(size, list) and size and max(size) < SMALL_PART:
            _f(findings, "small-collider", "info", r["path"], "every side under %s studs with CanCollide true: a snag "
               "a character catches on" % SMALL_PART, "set CanCollide false")
    seen_t = set()
    for src in sources:
        for path, line in _touched_targets(src, place):
            tr = place.by.get(tuple(path))
            if tr and cat.is_a(tr["className"], "BasePart") and tr["props"].get("CanTouch") is False \
                    and (tuple(path), _j(src["path"])) not in seen_t:
                seen_t.add((tuple(path), _j(src["path"])))
                _f(findings, "touched-cantouch-false", None, path, "%s line %d connects Touched on this part, whose "
                   "CanTouch is false: the handler never runs" % (_j(src["path"]), line), "set CanTouch true on the "
                   "part", script=_j(src["path"]), line=line)
    groups = place.groups or {}
    rows_g = {}
    in_group = {}
    for r in parts:
        g = r["props"].get("CollisionGroup")
        if isinstance(g, str):
            in_group.setdefault(g, []).append(r)
    for g, rs in sorted(in_group.items()):
        if groups and g not in groups:
            for r in rs:
                _f(findings, "group-unregistered", None, r["path"], "CollisionGroup %r is not a registered group: the "
                   "part collides as Default" % g, "register the group (rbx_collision_groups) or set the part's group "
                   "to one that is", group=g)
    strings = set()
    for src in sources:
        strings.update(re.findall(r"[\"']([^\"'\n]{1,100})[\"']", src.get("source") or ""))
    for g, info in sorted(groups.items(), key=lambda kv: kv[1]["id"]):
        others = [h for h, i2 in groups.items() if (info["mask"] >> i2["id"]) & 1]
        rows_g[g] = {"id": info["id"], "parts": len(in_group.get(g, [])), "collidesWith": sorted(others)}
        if not others:
            _f(findings, "group-collides-nothing", "warn", "group %s" % g, "collides with no group, itself included: "
               "its %d part(s) pass through everything" % len(in_group.get(g, [])),
               "set it collidable with the groups its parts must stand on (rbx_collision_groups collide)", group=g)
        elif g != "Default" and len(others) == len(groups) and len(groups) > 1:
            _f(findings, "group-collides-everything", "info", "group %s" % g, "collides with every group: it does what "
               "Default does", "use Default, or set the pairs it is meant to pass through", group=g)
        if g != "Default" and not in_group.get(g):
            _f(findings, "group-unused", "info", "group %s" % g, "registered, and no part read is in it",
               "unregister it, or check that a script assigns it at run time", group=g)
        elif g != "Default" and g not in strings and sources:
            _f(findings, "group-not-in-scripts", "info", "group %s" % g, "%d part(s) are in it and no script string "
               "names it: set by hand, and no code knows it" % len(in_group.get(g, [])),
               "name the group in the script that relies on it, or leave it: Studio keeps it", group=g)
    out = _answer("rbx_collision_audit", place, findings, len(parts), "BasePart",
                  {"groups": rows_g, "meantInvisible": meant, "scripts": len(sources)})
    if place.groups is None:
        out.setdefault("notChecked", []).append("collision groups: none could be read")
    return out


# ================================================================ rbx_light_audit
LIGHT_CLASSES = ("PointLight", "SpotLight", "SurfaceLight")


@_tool
def rbx_light_audit(root: Any = "game", file: str = None, shadow_budget: int = 8, area: float = 64.0,
                    overlap: float = 0.25) -> dict:
    "Roblox: a structural audit of a place's PointLights, SpotLights and SurfaceLights - where they are and what they cost, not a capture (rbx_lighting_audit captures). Findings by path, each with kind, severity, why and fix: shadow-budget (more than shadow_budget lights casting shadows - Shadows true, Enabled, Brightness and Range above 0 - in one area x area studs square of the ground plan, default 8 in 64 studs, warn: each shadow-casting light is drawn again for its shadows), lights-overlap (two lit lights whose centres are closer than overlap times the smaller Range, default 0.25, warn: one light of the summed brightness does the same), light-inside-part (a light inside an opaque part other than the one it is on - Transparency under 1, CastShadow true -, warn: with Shadows the part blocks it), light-no-host (a light whose parent is not a BasePart or Attachment: it gives no light), light-disabled (Enabled false, info), light-zero-brightness (Brightness 0, info) and light-zero-range (Range 0, info): lights left in that cost an instance and light nothing. A light's position is its part's CFrame, or its Attachment's offset in that part. counts gives the lights by class, lit and shadow-casting, cells the busiest cells. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many of Brightness, Range, Shadows, Enabled and each part's CFrame, Size, Transparency and CastShadow). ok false on light-no-host and when no light is read. Static (cannotSee): a light a script makes or moves at run time, and Lighting's own Technology, are not read. Read only."
    bad = _check_root_file(root, file)
    if bad:
        return bad
    if not isinstance(shadow_budget, int) or isinstance(shadow_budget, bool) or not 1 <= shadow_budget <= 1000:
        return _no("shadow_budget is 1-1000")
    if not _num(area) or not 4 <= area <= 4096:
        return _no("area is 4-4096 studs")
    if not _num(overlap) or not 0 < overlap <= 1:
        return _no("overlap is above 0 and at most 1")
    cat, err = _T()._catalog()
    if err:
        return err
    place, refusal = _place(root, file, {"Light": ["Brightness", "Range", "Shadows", "Enabled"],
                                          "BasePart": ["CFrame", "Size", "Transparency", "CastShadow"],
                                          "Attachment": ["CFrame"]})
    if place is None:
        return refusal
    lights = [r for r in place.rows if r["className"] in LIGHT_CLASSES]
    parts = [r for r in place.rows if cat.is_a(r["className"], "BasePart") and r["className"] != "Terrain"]
    findings, lit, cells = [], [], {}
    counts = {"byClass": {}, "lit": 0, "shadows": 0}
    for r in lights:
        p = r["props"]
        counts["byClass"][r["className"]] = counts["byClass"].get(r["className"], 0) + 1
        pos, host = _host(place, cat, r)
        if host is None or not (cat.is_a(host["className"], "BasePart") or host["className"] == "Attachment"):
            _f(findings, "light-no-host", None, r["path"], "its parent is not a BasePart or Attachment: it gives no "
               "light", "move it under a part or an Attachment")
            continue
        if p.get("Enabled") is False:
            _f(findings, "light-disabled", "info", r["path"], "Enabled false: an instance that lights nothing",
               "delete it, or say why a script turns it on")
        if _num(p.get("Brightness")) and p["Brightness"] <= 0:
            _f(findings, "light-zero-brightness", "info", r["path"], "Brightness 0: it lights nothing",
               "delete it or give it a brightness")
        if _num(p.get("Range")) and p["Range"] <= 0:
            _f(findings, "light-zero-range", "info", r["path"], "Range 0: it lights nothing",
               "delete it or give it a range")
        on = p.get("Enabled") is not False and _num(p.get("Brightness")) and p["Brightness"] > 0 \
            and _num(p.get("Range")) and p["Range"] > 0
        if not on or pos is None:
            continue
        counts["lit"] += 1
        lit.append((r, pos))
        if p.get("Shadows") is True:
            counts["shadows"] += 1
            key = (int(math.floor(pos[0] / area)), int(math.floor(pos[2] / area)))
            cells.setdefault(key, []).append(r)
        own = host if cat.is_a(host["className"], "BasePart") else place.parent(host)
        for q in parts:
            if q is own or not (_num(q["props"].get("Transparency")) and q["props"]["Transparency"] < 1) \
                    or q["props"].get("CastShadow") is False:
                continue
            b = _box(q)
            if b and _inside(b, pos):
                _f(findings, "light-inside-part", "warn", r["path"], "it sits inside %s, an opaque part: %s" % (
                    _j(q["path"]), "its shadows are cut there" if p.get("Shadows") else "the part hides it"),
                   "move the light out of the part, or make the part transparent or CastShadow false",
                   other=_j(q["path"]))
                break
    for i, (a, pa) in enumerate(lit):
        for b, pb in lit[i + 1:]:
            ra, rb = a["props"]["Range"], b["props"]["Range"]
            d = _dist(pa, pb)
            if d < overlap * min(ra, rb):
                _f(findings, "lights-overlap", "warn", a["path"], "%s is %.2f studs away (ranges %s and %s): the two "
                   "light the same space" % (_j(b["path"]), d, _r(ra), _r(rb)), "keep one light with the summed "
                   "brightness", other=_j(b["path"]), distance=round(d, 3))
    busy = []
    for key, rs in sorted(cells.items()):
        busy.append({"cell": [key[0] * area, key[1] * area], "shadowLights": len(rs)})
        if len(rs) > shadow_budget:
            _f(findings, "shadow-budget", "warn", "cell %g,%g" % (key[0] * area, key[1] * area),
               "%d shadow-casting lights in one %s-stud square (budget %d): %s" % (
                   len(rs), _r(area), shadow_budget, ", ".join(_j(x["path"]) for x in rs[:6])),
               "turn Shadows off on the lights a player does not see cast one", lights=[_j(x["path"]) for x in rs])
    busy.sort(key=lambda c: -c["shadowLights"])
    return _answer("rbx_light_audit", place, findings, len(lights), "PointLight, SpotLight or SurfaceLight",
                   {"counts": counts, "cells": busy[:10], "shadowBudget": shadow_budget, "area": area})


# ================================================================ rbx_union_audit
@_tool
def rbx_union_audit(root: Any = "game", file: str = None, repeat: int = 5, triangles: int = 5000) -> dict:
    "Roblox: an audit of a place's UnionOperations, NegateOperations and IntersectOperations (solid-modelling results). Findings by path, each with kind, severity, why and fix: union-no-geometry (a union with no shape: in a file, none of AssetId, ChildData, ChildData2, MeshData, MeshData2, PhysicsData or PhysicalConfigData is stored; in Studio, TriangleCount 0 - such a union opens invisible, and Studio reads its CollisionFidelity as Box whatever the file says), union-repeated (repeat or more unions with the same name and size, default 5, warn: one MeshPart made from the union, copied, is one mesh drawn many times where each union is its own geometry), union-part-children (BaseParts parented under a union, warn: they are not part of its shape, often leftovers of a separate), union-precise-collision (CollisionFidelity PreciseConvexDecomposition, warn: the costliest collision a part can have), union-collision-unused (CanCollide, CanQuery and CanTouch all false while CollisionFidelity is not Box, info: collision geometry built for nothing), union-render-precise (RenderFidelity Precise, info: every triangle drawn at every distance) and union-triangle-heavy (TriangleCount above triangles, default 5000, warn). The fidelity rows are read only for a union that has a shape. TriangleCount is not stored in a place file: union-triangle-heavy comes from the connected Studio only (studioOnly true on the row; a file run says so in notChecked, and a Studio run answers triangleCounts). sets lists each repeated name and size with its count. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many of CollisionFidelity, RenderFidelity, CanCollide, CanQuery, CanTouch, Size and TriangleCount). ok false on union-no-geometry and when no union is read. Static (cannotSee): what a union looks like, and whether two same-sized unions share a shape, are not compared. Read only."
    bad = _check_root_file(root, file)
    if bad:
        return bad
    for v, nm, lo, hi in ((repeat, "repeat", 2, 10000), (triangles, "triangles", 1, 10000000)):
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            return _no("%s is %d-%d" % (nm, lo, hi))
    cat, err = _T()._catalog()
    if err:
        return err
    want = {"PartOperation": ["CollisionFidelity", "RenderFidelity", "CanCollide", "CanQuery", "CanTouch", "Size"]}
    if file is None:
        want["PartOperation"].append("TriangleCount")
    place, refusal = _place(root, file, want)
    if place is None:
        return refusal
    unions = [r for r in place.rows if r["className"] in UNION_CLASSES]
    findings, sets = [], {}
    for r in unions:
        p = r["props"]
        size = p.get("Size")
        key = (r["path"][-1], tuple(_r(size, 2)) if isinstance(size, list) else None)
        sets.setdefault(key, []).append(r)
        kids = [c for c in place.children(r) if cat.is_a(c["className"], "BasePart")]
        if kids:
            _f(findings, "union-part-children", "warn", r["path"], "%d part(s) under it (%s) are not part of its shape"
               % (len(kids), ", ".join(c["path"][-1] for c in kids[:5])), "move them out, or union them in, or "
               "delete leftovers", children=[_j(c["path"]) for c in kids])
        tc = p.get("TriangleCount")
        shaped = p.get("Geometry") if place.origin == "file" else (_num(tc) and tc > 0)
        if not shaped:
            _f(findings, "union-no-geometry", None, r["path"], "it has no shape (%s): it opens invisible" % (
                "the file stores none of %s" % ", ".join(GEOMETRY_PROPS) if place.origin == "file" else
                "TriangleCount %s" % tc), "rebuild it from its parts (rbx_csg), or delete it")
            continue
        if p.get("CollisionFidelity") == "PreciseConvexDecomposition":
            _f(findings, "union-precise-collision", "warn", r["path"], "CollisionFidelity PreciseConvexDecomposition: "
               "the costliest collision shape", "use Hull or Box unless a player must stand in its hollows")
        if p.get("CanCollide") is False and p.get("CanQuery") is False and p.get("CanTouch") is False \
                and p.get("CollisionFidelity") not in ("Box", None):
            _f(findings, "union-collision-unused", "info", r["path"], "CanCollide, CanQuery and CanTouch are false "
               "and CollisionFidelity is %s: collision geometry built for nothing" % p.get("CollisionFidelity"),
               "set CollisionFidelity Box")
        if p.get("RenderFidelity") == "Precise":
            _f(findings, "union-render-precise", "info", r["path"], "RenderFidelity Precise: every triangle at every "
               "distance", "use Automatic")
        if _num(tc) and tc > triangles:
            _f(findings, "union-triangle-heavy", "warn", r["path"], "%d triangles (over %d)" % (tc, triangles),
               "simplify it, or bake it to a MeshPart with fewer triangles", studioOnly=True, triangleCount=int(tc))
    rep = []
    for (name, size), rs in sorted(sets.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if len(rs) >= repeat:
            rep.append({"name": name, "size": list(size) if size else None, "count": len(rs)})
            for r in rs:
                _f(findings, "union-repeated", "warn", r["path"], "%d unions named %s of size %s: each is its own "
                   "geometry" % (len(rs), name, list(size) if size else "?"), "make one MeshPart of it and copy that",
                   count=len(rs))
    for r in unions:
        r["props"].pop("Geometry", None)
    extra = {"sets": rep, "repeat": repeat, "triangles": triangles}
    if file is None:
        extra["triangleCounts"] = {_j(r["path"]): int(r["props"]["TriangleCount"]) for r in unions
                                   if _num(r["props"].get("TriangleCount"))}
    out = _answer("rbx_union_audit", place, findings, len(unions), "UnionOperation", extra)
    if file is not None and unions:
        out.setdefault("notChecked", []).append("TriangleCount (union-triangle-heavy): a place file does not store "
                                                "it; run on the connected Studio")
    return out


# ================================================================ rbx_tool_audit
@_tool
def rbx_tool_audit(root: Any = "game", file: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: an audit of a place's Tools - what a player picks up, equips and drops. Findings by path, each with kind, severity, why and fix: tool-no-handle (RequiresHandle true and no BasePart child named Handle: the tool cannot be equipped), tool-handle-unused (RequiresHandle false and a Handle part, info), tool-handle-anchored (the Handle is Anchored: the holder is pinned in place), tool-handle-collides (the Handle has CanCollide true, warn: it shoves the holder and others), tool-part-unwelded (a BasePart in the tool, not the Handle, that no Weld, Motor6D or WeldConstraint in the tool joins to anything, warn: it falls off when equipped), tool-grip-far (Grip's position further from the hand than the Handle's longest side, warn: held in the air), tool-droppable (CanBeDropped true, info: Backspace drops it, which a game that saves inventory must handle), tool-in-workspace (a Tool lying in Workspace, info: a player picks it up by touching it), tool-in-replicated-storage (info: every client can read and copy it; ServerStorage hides it) and tool-localscript-only (the tool's scripts are LocalScripts only and none names FireServer or InvokeServer, warn: what it does happens on one screen, and damage or rewards must be on the server). where counts the tools by service (StarterPack: every player gets one; ServerStorage: a script gives it). The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many of RequiresHandle, CanBeDropped, Grip, each part's Anchored, CanCollide and Size and each joint's Part0 and Part1); the scripts the same way (script_scan, or the file's), at most max_scripts (1-20000, default 5000). ok false on tool-no-handle or tool-handle-anchored, and when no Tool is read. Static (cannotSee): a handle or weld a script makes on equip is not seen. Read only."
    bad = _check_root_file(root, file)
    if bad:
        return bad
    if not isinstance(max_scripts, int) or isinstance(max_scripts, bool) or not 1 <= max_scripts <= 20000:
        return _no("max_scripts is 1-20000")
    cat, err = _T()._catalog()
    if err:
        return err
    place, refusal = _place(root, file, {"Tool": ["RequiresHandle", "CanBeDropped", "Grip"],
                                          "BasePart": ["Anchored", "CanCollide", "Size"],
                                          "JointInstance": ["Part0", "Part1"], "WeldConstraint": ["Part0", "Part1"]})
    if place is None:
        return refusal
    got, refusal = _scripts(root, file, max_scripts)
    if got is None:
        return refusal
    sources = got[0]
    tools = [r for r in place.rows if r["className"] == "Tool"]
    findings, where = [], {}
    for r in tools:
        p = r["props"]
        svc = r["path"][0]
        where[svc] = where.get(svc, 0) + 1
        kids = place.children(r)
        handle = next((c for c in kids if c["path"][-1] == "Handle" and cat.is_a(c["className"], "BasePart")), None)
        if p.get("RequiresHandle") is not False and handle is None:
            _f(findings, "tool-no-handle", None, r["path"], "RequiresHandle is true and it has no BasePart child named "
               "Handle: it cannot be equipped", "add a part named Handle, or set RequiresHandle false for a tool "
               "with no model")
        if p.get("RequiresHandle") is False and handle is not None:
            _f(findings, "tool-handle-unused", "info", r["path"], "RequiresHandle is false, so its Handle is not held "
               "in the hand", "set RequiresHandle true, or remove the Handle")
        if handle is not None:
            if handle["props"].get("Anchored") is True:
                _f(findings, "tool-handle-anchored", None, handle["path"], "the Handle is Anchored: equipping pins the "
                   "player in place", "set Anchored false")
            if handle["props"].get("CanCollide") is True:
                _f(findings, "tool-handle-collides", "warn", handle["path"], "the Handle has CanCollide true: it "
                   "shoves the holder and other players", "set CanCollide false")
            g, b = p.get("Grip"), handle["props"].get("Size")
            if isinstance(g, list) and isinstance(b, list) and b:
                gd = math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
                if gd > max(b):
                    _f(findings, "tool-grip-far", "warn", r["path"], "Grip's position is %.2f studs from the hand, more "
                       "than the Handle's longest side (%s): it is held in the air" % (gd, _r(max(b))),
                       "set Grip from the handle (rbx_tool_grip)", grip=_r(g[:3]))
        desc = place.descendants(r)
        joined = set()
        for d in desc:
            if cat.is_a(d["className"], "JointInstance") or d["className"] == "WeldConstraint":
                for k in ("Part0", "Part1"):
                    if isinstance(d["props"].get(k), list):
                        joined.add(tuple(d["props"][k]))
        if handle is not None:
            for d in desc:
                if cat.is_a(d["className"], "BasePart") and d is not handle and tuple(d["path"]) not in joined \
                        and d["props"].get("Anchored") is not True:
                    _f(findings, "tool-part-unwelded", "warn", d["path"], "a part of the tool no joint in it holds: it "
                       "falls off when the tool is equipped", "weld it to the Handle (rbx_weld)")
        if p.get("CanBeDropped") is True:
            _f(findings, "tool-droppable", "info", r["path"], "CanBeDropped true: Backspace drops it in the world",
               "set CanBeDropped false unless dropping is part of the game")
        if svc == "Workspace":
            _f(findings, "tool-in-workspace", "info", r["path"], "a Tool lying in Workspace: the first player to touch "
               "its Handle picks it up", "keep it in ServerStorage and give it with a script, or leave it as a pickup")
        elif svc == "ReplicatedStorage":
            _f(findings, "tool-in-replicated-storage", "info", r["path"], "every client can read and copy it",
               "keep it in ServerStorage")
        n = len(r["path"])
        mine = [s for s in sources if [str(x) for x in s["path"]][:n] == r["path"]]
        if mine and all(s.get("className") == "LocalScript" for s in mine) \
                and not any(re.search(r"\b(FireServer|InvokeServer)\b", s.get("source") or "") for s in mine):
            _f(findings, "tool-localscript-only", "warn", r["path"], "its %d script(s) are LocalScripts only and none "
               "calls the server: what it does happens on one screen" % len(mine), "do damage, rewards and changes "
               "others see in a Script, or through a RemoteEvent the server checks",
               scripts=[_j(s["path"]) for s in mine])
    return _answer("rbx_tool_audit", place, findings, len(tools), "Tool", {"where": where, "scripts": len(sources)})


# ================================================================ rbx_prompt_audit
DESTRUCTIVE = re.compile(r"(?i)\b(delete|destroy|sell|remove|drop|reset|demolish|scrap|discard|trash|kill|wipe|"
                         r"clear|dismantle|recycle|break)\b")
RESERVED_KEYS = {"W": "walk forward", "A": "walk left", "S": "walk back", "D": "walk right", "Space": "jump",
                 "Escape": "the menu", "Tab": "the player list", "Slash": "chat", "I": "zoom in", "O": "zoom out",
                 "LeftShift": "shift lock", "Backquote": "the developer console", "Backspace": "drop tool",
                 "ButtonA": "jump", "ButtonStart": "the menu", "ButtonSelect": "the selection mode",
                 "ButtonB": "back out of a menu"}
CHAR_HALF = 1.5             # studs: a character's half width, how close its centre gets to a part's side
FAR_PROMPT = 30.0           # studs: a prompt activated from further than this is reached across a room


@_tool
def rbx_prompt_audit(root: Any = "game", file: str = None) -> dict:
    "Roblox: an audit of a place's ProximityPrompts. Findings by path, each with kind, severity, why and fix: prompt-overlap (two enabled prompts less than 2 studs apart, warn: one hides the other), prompt-key-clash (two enabled prompts within each other's MaxActivationDistance on the same KeyboardKeyCode or GamepadKeyCode, warn: one key, two actions), prompt-key-reserved (a key Roblox's own controls use - W, A, S, D, Space, Escape, Tab, Slash, I, O, LeftShift, Backquote, Backspace; ButtonA, ButtonB, ButtonStart, ButtonSelect - warn), prompt-instant-destructive (HoldDuration 0 on an ActionText like delete, destroy, sell, remove, drop, reset, scrap, discard, trash, kill, wipe, clear or break, warn: one tap and it is gone), prompt-unreachable (MaxActivationDistance shorter than the distance from its part's centre to its side plus a character's half width, 1.5 studs: a player standing at the part cannot trigger it), prompt-far (MaxActivationDistance over 30 studs, info), prompt-no-line-of-sight (RequiresLineOfSight false, info: it works through walls), prompt-disabled (Enabled false, info) and prompt-will-not-show (its parent is not a BasePart, an Attachment or a Model: it is never shown). A prompt's position is its part's CFrame, or its Attachment's offset in that part. keys counts the prompts per key. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many of HoldDuration, MaxActivationDistance, KeyboardKeyCode, GamepadKeyCode, RequiresLineOfSight, Enabled, ActionText and ObjectText, and each part's CFrame and Size). ok false on prompt-unreachable and prompt-will-not-show, and when no prompt is read. Static (cannotSee): a prompt a script makes or edits at run time, and a custom prompt UI's own keys, are not read. Read only."
    bad = _check_root_file(root, file)
    if bad:
        return bad
    cat, err = _T()._catalog()
    if err:
        return err
    place, refusal = _place(root, file, {"ProximityPrompt": ["HoldDuration", "MaxActivationDistance", "KeyboardKeyCode",
                                                              "GamepadKeyCode", "RequiresLineOfSight", "Enabled",
                                                              "ActionText", "ObjectText"],
                                          "BasePart": ["CFrame", "Size"], "Attachment": ["CFrame"]})
    if place is None:
        return refusal
    prompts = [r for r in place.rows if r["className"] == "ProximityPrompt"]
    findings, on, keys = [], [], {}
    for r in prompts:
        p = r["props"]
        pos, host = _host(place, cat, r)
        if host is None or not (cat.is_a(host["className"], "BasePart") or host["className"] in ("Attachment", "Model")):
            _f(findings, "prompt-will-not-show", None, r["path"], "its parent is not a BasePart, Attachment or Model: "
               "the prompt is never shown", "move it under the part a player walks up to")
            continue
        for k in ("KeyboardKeyCode", "GamepadKeyCode"):
            key = p.get(k)
            if isinstance(key, str):
                keys[key] = keys.get(key, 0) + 1
                if key in RESERVED_KEYS:
                    _f(findings, "prompt-key-reserved", "warn", r["path"], "%s %s is Roblox's own key for %s" % (
                        k, key, RESERVED_KEYS[key]), "use E, F, R or ButtonX, ButtonY", key=key)
        if p.get("Enabled") is False:
            _f(findings, "prompt-disabled", "info", r["path"], "Enabled false", "delete it, or say what turns it on")
        hd, mad = p.get("HoldDuration"), p.get("MaxActivationDistance")
        if _num(hd) and hd <= 0 and isinstance(p.get("ActionText"), str) and DESTRUCTIVE.search(p["ActionText"]):
            _f(findings, "prompt-instant-destructive", "warn", r["path"], "ActionText %r with HoldDuration 0: one tap "
               "and it is done" % p["ActionText"], "set HoldDuration 0.5-1 or ask to confirm",
               actionText=p["ActionText"])
        if p.get("RequiresLineOfSight") is False:
            _f(findings, "prompt-no-line-of-sight", "info", r["path"], "RequiresLineOfSight false: it is shown and "
               "triggered through walls", "set it true unless the prompt is meant to work through walls")
        if _num(mad) and mad > FAR_PROMPT:
            _f(findings, "prompt-far", "info", r["path"], "MaxActivationDistance %s: reached from across a room" %
               _r(mad), "keep it near 10 studs")
        if host and cat.is_a(host["className"], "BasePart") and _num(mad):
            size = host["props"].get("Size")
            if isinstance(size, list) and len(size) == 3:
                need = min(size[0], size[2]) / 2.0 + CHAR_HALF
                if mad < need:
                    _f(findings, "prompt-unreachable", None, r["path"], "MaxActivationDistance %s is shorter than the "
                       "%.2f studs from %s's centre to a character standing at its side" % (_r(mad), need,
                                                                                         host["path"][-1]),
                       "raise MaxActivationDistance past %.1f, or put the prompt on an Attachment at the side" % need,
                       needs=round(need, 3))
        if p.get("Enabled") is not False and pos is not None:
            on.append((r, pos))
    for i, (a, pa) in enumerate(on):
        for b, pb in on[i + 1:]:
            d = _dist(pa, pb)
            if d < 2.0:
                _f(findings, "prompt-overlap", "warn", a["path"], "%s is %.2f studs away: their prompts are shown "
                   "over each other" % (_j(b["path"]), d), "move one, or join them", other=_j(b["path"]))
            ra, rb = a["props"].get("MaxActivationDistance"), b["props"].get("MaxActivationDistance")
            if _num(ra) and _num(rb) and d < max(ra, rb):
                for k in ("KeyboardKeyCode", "GamepadKeyCode"):
                    if a["props"].get(k) is not None and a["props"].get(k) == b["props"].get(k):
                        _f(findings, "prompt-key-clash", "warn", a["path"], "%s %s is also %s's, %.2f studs away: one "
                           "key, two actions" % (k, a["props"][k], _j(b["path"]), d), "give one of them another "
                           "key", other=_j(b["path"]), key=a["props"][k])
    return _answer("rbx_prompt_audit", place, findings, len(prompts), "ProximityPrompt", {"keys": keys})


# ================================================================ rbx_attribute_schema
def _atype(v):
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    return type(v).__name__


def _fold(name):
    return re.sub(r"[_\s-]", "", name).lower()


@_tool
def rbx_attribute_schema(root: Any = "game", file: str = None, min_members: int = 2) -> dict:
    "Roblox: the attribute schema of instances that belong together - every tag's instances, and every class's instances that carry attributes - and where they disagree. A group is checked when at least min_members of its instances (2-1000, default 2) carry an attribute. Findings by group (tag X or class X) and attribute, each with kind, severity, why, fix and the paths: attribute-type-varies (one name holding two types across the group: a number on some and a string on others - '10' where a script does math), attribute-missing (a name most of the group carries, at least half and two, that some members lack, warn: GetAttribute answers nil there) and attribute-name-variants (names that differ only in case, underscores, spaces or dashes - Value and value, MaxHP and Max_HP -, warn: a script reads one and misses the other). schema lists each group's members and each attribute's types and count. Types are string, number and boolean: an instance holding another type (a Vector3, Color3...) is unread on both routes, since a place file's reader decodes only those three, and counted in attributesUnread. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many GetTags and GetAttributes of the first 5,000 instances). ok false on attribute-type-varies, and when no group of min_members is found. Static (cannotSee): attributes a script sets at run time are not read. Read only."
    bad = _check_root_file(root, file)
    if bad:
        return bad
    if not isinstance(min_members, int) or isinstance(min_members, bool) or not 2 <= min_members <= 1000:
        return _no("min_members is 2-1000")
    place, refusal = _place(root, file, {}, attrs=True)
    if place is None:
        return refusal
    groups = {}
    for r in place.rows:
        for t in r.get("tags") or []:
            groups.setdefault("tag %s" % t, []).append(r)
        if r.get("attributes"):
            groups.setdefault("class %s" % r["className"], []).append(r)
    findings, schema = [], {}
    unread = sum(1 for r in place.rows if r.get("attrsUnread"))
    for g, members in sorted(groups.items()):
        members = [m for m in members if not m.get("attrsUnread")]
        carrying = [m for m in members if m.get("attributes")]
        if len(carrying) < min_members:
            continue
        names = {}
        for m in members:
            for k, v in m["attributes"].items():
                names.setdefault(k, {}).setdefault(_atype(v), []).append(_j(m["path"]))
        schema[g] = {"members": len(members), "attributes": {k: {t: len(ps) for t, ps in sorted(v.items())}
                                                             for k, v in sorted(names.items())}}
        for k, types in sorted(names.items()):
            if len(types) > 1:
                _f(findings, "attribute-type-varies", None, g, "%s is %s across the group" % (k, " and ".join(
                    "%s on %d" % (t, len(ps)) for t, ps in sorted(types.items()))), "store one type: convert the odd "
                   "ones (a number as a number, not '10')", attribute=k,
                   paths={t: sorted(ps) for t, ps in sorted(types.items())})
            have = {p for ps in types.values() for p in ps}
            missing = sorted(_j(m["path"]) for m in members if _j(m["path"]) not in have)
            if missing and len(have) >= 2 and len(have) * 2 >= len(members):
                _f(findings, "attribute-missing", "warn", g, "%s is on %d of %d members; %d lack it" % (
                    k, len(have), len(members), len(missing)), "set it on the rest, or make the scripts default it",
                   attribute=k, paths=missing[:50])
        folded = {}
        for k in names:
            folded.setdefault(_fold(k), []).append(k)
        for _key, ks in sorted(folded.items()):
            if len(ks) > 1:
                _f(findings, "attribute-name-variants", "warn", g, "%s name one thing in %d spellings" % (
                    " and ".join(sorted(ks)), len(ks)), "rename to one spelling (rbx_attributes)",
                   attribute=sorted(ks)[0], variants=sorted(ks))
    for f in findings:
        f["other"] = f.get("attribute")
    out = _answer("rbx_attribute_schema", place, findings, len(schema), "group of %d instances carrying attributes "
                  "(by tag or class)" % min_members, {"schema": schema, "attributesUnread": unread})
    return out


# ================================================================ rbx_instance_budget
CATEGORIES = (("parts", "BasePart"), ("meshes", "MeshPart"), ("unions", "PartOperation"), ("lights", "Light"),
              ("sounds", "Sound"), ("scripts", "LuaSourceContainer"), ("gui", "GuiObject"),
              ("particles", "ParticleEmitter"), ("constraints", "Constraint"), ("textures", "Decal"))
# MifBridge's own mobile figures (not Roblox's: Roblox publishes none per class): a place past these on a low-end phone
# is where the counts start to matter. Every one can be given in budgets.
MOBILE = {"instances": 60000, "parts": 20000, "meshes": 5000, "unions": 1000, "lights": 200, "sounds": 300,
          "scripts": 500, "gui": 3000, "particles": 300, "constraints": 2000, "textures": 3000}


@_tool
def rbx_instance_budget(root: Any = "game", file: str = None, budgets: dict = None, depth: int = 3,
                        heaviest: int = 10) -> dict:
    "Roblox: how big a place is, counted - every instance by class and by service, and these categories, each an IsA count: parts (BasePart, Terrain left out), meshes (MeshPart), unions (PartOperation), lights (Light), sounds (Sound), scripts (LuaSourceContainer: Script, LocalScript, ModuleScript), gui (GuiObject), particles (ParticleEmitter), constraints (Constraint) and textures (Decal, Texture). Each category and the instance total is compared with a mobile budget - MifBridge's own figures, since Roblox publishes none per class: instances 60,000, parts 20,000, meshes 5,000, unions 1,000, lights 200, sounds 300, scripts 500, gui 3,000, particles 300, constraints 2,000, textures 3,000 - or budgets, a dict of category names to numbers that replace those; over-budget is a finding (kind over-budget, path the category, warn; over twice the budget it fails). heaviestSubtrees lists the heaviest instances at most depth levels below the services (1-6, default 3) by descendant count, the first heaviest (1-100, default 10), with each one's top classes - where to look first. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (every instance's path and class: query, paged). ok false over twice a budget, and when no instance is read. Counts only (cannotSee): an instance's own cost - triangles, texture memory - is rbx_mesh_inventory's and rbx_texture_budget's, and memory at run time rbx_stats'. Read only."
    bad = _check_root_file(root, file)
    if bad:
        return bad
    if budgets is not None and (not isinstance(budgets, dict) or not all(
            k in MOBILE and _num(v) and v > 0 for k, v in budgets.items())):
        return _no("budgets is a dict of %s to numbers above 0" % ", ".join(sorted(MOBILE)))
    for v, nm, lo, hi in ((depth, "depth", 1, 6), (heaviest, "heaviest", 1, 100)):
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            return _no("%s is %d-%d" % (nm, lo, hi))
    cat, err = _T()._catalog()
    if err:
        return err
    place, refusal = _place(root, file, {})
    if place is None:
        return refusal
    limits = dict(MOBILE, **(budgets or {}))
    by_class, by_service, cats = {}, {}, {k: 0 for k, _b in CATEGORIES}
    known = {}
    for r in place.rows:
        cls = r["className"]
        by_class[cls] = by_class.get(cls, 0) + 1
        by_service[r["path"][0]] = by_service.get(r["path"][0], 0) + 1
        if cls not in known:
            known[cls] = [k for k, base in CATEGORIES if cat.classes.get(cls) and cat.is_a(cls, base)
                          and not (k == "parts" and cls == "Terrain")]
            if cls == "Texture":
                known[cls] = [k for k in known[cls] if k != "textures"] + ["textures"]
        for k in known[cls]:
            cats[k] += 1
    counts = dict(cats, instances=len(place.rows))
    findings = []
    for k in ["instances"] + [c for c, _b in CATEGORIES]:
        lim = limits.get(k)
        if lim and counts[k] > lim:
            _f(findings, "over-budget", "warn" if counts[k] <= 2 * lim else None, k, "%d %s, budget %s for a "
               "low-end phone" % (counts[k], k, _r(lim)), "cut or stream the heaviest subtrees below, or set "
               "budgets for this game", count=counts[k], budget=lim)
    sizes = {}
    base = len(V.split_path(root) or []) if root not in ("game", None) else 0
    for r in place.rows:
        p = r["path"]
        for n in range(base + 2, min(len(p), base + 1 + depth) + 1):
            sizes[tuple(p[:n])] = sizes.get(tuple(p[:n]), 0) + 1
    heavy = []
    for key, n in sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0]))[:heaviest]:
        top = {}
        for r in place.rows:
            if tuple(r["path"][:len(key)]) == key and len(r["path"]) > len(key):
                top[r["className"]] = top.get(r["className"], 0) + 1
        if n > 1:
            heavy.append({"path": _j(list(key)), "instances": n - 1, "topClasses": dict(sorted(
                top.items(), key=lambda kv: -kv[1])[:5])})
    return _answer("rbx_instance_budget", place, findings, len(place.rows), "instance",
                   {"counts": counts, "budgets": limits, "byService": dict(sorted(by_service.items())),
                    "byClass": dict(sorted(by_class.items(), key=lambda kv: (-kv[1], kv[0]))[:60]),
                    "classes": len(by_class), "heaviestSubtrees": heavy})


# ================================================================ rbx_spawn_audit
FLOOR_DROP = 50.0           # studs below a spawn searched for something to land on
LONG_FIELD = 15.0           # seconds: a spawn's ForceField longer than this outlasts a fight


@_tool
def rbx_spawn_audit(root: Any = "game", file: str = None) -> dict:
    "Roblox: an audit of a place's SpawnLocations against its Teams. Findings by path, each with kind, severity, why and fix: spawn-team-missing (Neutral false and no Team has its TeamColor: no player ever spawns there), team-without-spawn (a Team whose TeamColor no non-neutral spawn has while no neutral spawn exists: its players spawn at the world's origin), spawn-neutral-with-teams (Neutral true while Teams exist, info: a player of any team spawns there), spawn-team-change (AllowTeamChangeOnTouch true, info: touching it moves a player to its team), spawn-blocked (a CanCollide part fills the space a character stands in, 1 to 5 studs above the spawn's top centre: the player spawns stuck), spawn-no-floor (the spawn has CanCollide false and no CanCollide part lies under its centre within 50 studs: the player falls), spawn-disabled (Enabled false, info), spawn-long-forcefield (Duration over 15 seconds, info) and no-spawn (Teams with no SpawnLocation at all, warn). teams lists each Team with its spawns. The place is read under root (default game: the place's own services) from file (a .rbxlx or binary .rbxl) or the connected Studio (read_many of Neutral, TeamColor, AllowTeamChangeOnTouch, Duration, Enabled, each Team's TeamColor and each part's CFrame, Size and CanCollide). ok false on spawn-team-missing, team-without-spawn, spawn-blocked and spawn-no-floor, and when neither a SpawnLocation nor a Team is read. Static (cannotSee): a spawn a script moves, Players.CharacterAutoLoads and a script that sets RespawnLocation are not read; terrain under a spawn is not read, so a spawn on terrain with CanCollide false is listed. Read only."
    bad = _check_root_file(root, file)
    if bad:
        return bad
    cat, err = _T()._catalog()
    if err:
        return err
    place, refusal = _place(root, file, {"SpawnLocation": ["Neutral", "TeamColor", "AllowTeamChangeOnTouch", "Duration",
                                                            "Enabled"],
                                          "Team": ["TeamColor", "AutoAssignable"],
                                          "BasePart": ["CFrame", "Size", "CanCollide"]})
    if place is None:
        return refusal
    spawns = [r for r in place.rows if r["className"] == "SpawnLocation"]
    teams = [r for r in place.rows if r["className"] == "Team"]
    solids = [r for r in place.rows if cat.is_a(r["className"], "BasePart") and r["className"] != "Terrain"
              and r["props"].get("CanCollide") is True]
    findings = []
    colors = {t["props"].get("TeamColor"): t for t in teams}
    neutral = [s for s in spawns if s["props"].get("Neutral") is not False]
    team_rows = {_j(t["path"]): {"teamColor": t["props"].get("TeamColor"), "spawns": []} for t in teams}
    for s in spawns:
        p = s["props"]
        if p.get("Neutral") is False:
            t = colors.get(p.get("TeamColor"))
            if t is None:
                _f(findings, "spawn-team-missing", None, s["path"], "Neutral false with TeamColor %s, which no Team has: "
                   "no player spawns here" % p.get("TeamColor"), "set its TeamColor to a Team's, or Neutral true",
                   teamColor=p.get("TeamColor"))
            else:
                team_rows[_j(t["path"])]["spawns"].append(_j(s["path"]))
        elif teams:
            _f(findings, "spawn-neutral-with-teams", "info", s["path"], "Neutral true while the place has Teams: any "
               "team spawns here", "set Neutral false and its TeamColor if it is one team's")
        if p.get("AllowTeamChangeOnTouch") is True:
            _f(findings, "spawn-team-change", "info", s["path"], "AllowTeamChangeOnTouch true: touching it moves a "
               "player to its team", "set it false unless that is the way to pick a team")
        if p.get("Enabled") is False:
            _f(findings, "spawn-disabled", "info", s["path"], "Enabled false: nobody spawns here",
               "delete it, or say what turns it on")
        if _num(p.get("Duration")) and p["Duration"] > LONG_FIELD:
            _f(findings, "spawn-long-forcefield", "info", s["path"], "Duration %s s: the spawn ForceField outlasts a "
               "fight" % _r(p["Duration"]), "keep it under %d s" % LONG_FIELD)
        b = _box(s)
        if b is None:
            continue
        cf, size = b
        top = _apply(cf, [0.0, size[1] / 2.0, 0.0])
        for h in (1.0, 3.0, 5.0):
            pt = [top[0], top[1] + h, top[2]]
            hit = next((q for q in solids if q is not s and _box(q) and _inside(_box(q), pt)), None)
            if hit is not None:
                _f(findings, "spawn-blocked", None, s["path"], "%s fills the space %s studs above its top: the player "
                   "spawns stuck" % (_j(hit["path"]), _r(h)), "move the spawn or the part", other=_j(hit["path"]))
                break
        if p.get("CanCollide") is False:
            floor = None
            for k in range(1, int(FLOOR_DROP) + 1):
                pt = [cf[0], cf[1] - size[1] / 2.0 - k, cf[2]]
                floor = next((q for q in solids if q is not s and _box(q) and _inside(_box(q), pt)), None)
                if floor is not None:
                    break
            if floor is None:
                _f(findings, "spawn-no-floor", None, s["path"], "CanCollide false with no colliding part under it "
                   "within %d studs: the player falls" % FLOOR_DROP, "set CanCollide true or put a floor under it")
    if teams and spawns and not neutral:
        for t in teams:
            if not team_rows[_j(t["path"])]["spawns"]:
                _f(findings, "team-without-spawn", None, t["path"], "no spawn has its TeamColor %s and there is no "
                   "neutral spawn: its players spawn at the world's origin" % t["props"].get("TeamColor"),
                   "add a SpawnLocation with Neutral false and this TeamColor", teamColor=t["props"].get("TeamColor"))
    if teams and not spawns:
        _f(findings, "no-spawn", "warn", "Teams", "the place has Teams and no SpawnLocation", "add a spawn per team")
    return _answer("rbx_spawn_audit", place, findings, len(spawns) + len(teams), "SpawnLocation or Team",
                   {"spawns": len(spawns), "teams": team_rows})


# ================================================================ rbx_debug_leftovers
HOT_SIGNALS = ("Heartbeat", "Stepped", "RenderStepped", "PreRender", "PreAnimation", "PreSimulation", "PostSimulation",
               "Touched", "TouchEnded", "Changed", "InputChanged", "MouseMoved", "Move")
MARKS = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b")
FLAG = re.compile(r"^\s*(?:local\s+)?([A-Za-z_][\w.]*)\s*=\s*true\b")
FLAG_NAME = re.compile(r"(?i)(^|[._])(debug|test|testing|dev|cheat|cheats|god_?mode|skip|bypass|verbose|sandbox|"
                       r"unlock_?all|free|infinite|admin_?all)([_]?(mode|enabled|on|flag|build))?$")
CODE_LIKE = re.compile(r"(^\s*(local\s+\w|function\b|end\b|if\b.*\bthen\b|for\b.*\bdo\b|while\b.*\bdo\b|return\b)|"
                       r"[\w\]\)]\s*[:.]\s*\w+\s*\(|^\s*[\w.]+\s*\(.*\)\s*$|^\s*[\w.\[\]\"]+\s*=\s*\S)")
DEBUG_GUI = re.compile(r"(?i)(debug|dev|test|admin|cheat|console|fps|profil)")
COMMENT_RUN = 3             # consecutive code-like comment lines that are a commented-out block


def _comments(src):
    """[(line, text)] of every -- comment line in src (block comments split by line), read from the gaps between the
    tokens save_audit's tokenizer keeps - so a -- inside a string is never a comment."""
    from mif_roblox import save_audit as SA
    toks = SA.tokenize(src)
    out, prev = [], 0
    spans = [(t.pos, t.end) for t in toks if t.pos is not None] + [(len(src), len(src))]
    for a, b in spans:
        gap = src[prev:a]
        i = gap.find("--")
        while i >= 0:
            start = prev + i
            line = src.count("\n", 0, start) + 1
            if gap.startswith("--[", i) and SA._long_level(gap, i + 2) is not None:
                lv = SA._long_level(gap, i + 2)
                close = gap.find("]" + "=" * lv + "]", i)
                body = gap[i + 4 + lv: close if close >= 0 else len(gap)]
                for k, ln in enumerate(body.split("\n")):
                    out.append((line + k, ln, True))
                nxt = close + 2 + lv if close >= 0 else len(gap)
            else:
                e = gap.find("\n", i)
                e = len(gap) if e < 0 else e
                out.append((line, gap[i + 2:e], False))
                nxt = e
            i = gap.find("--", nxt)
        prev = b
    return out


def _hot_ranges(sc):
    """Token ranges of functions connected to a per-frame or per-touch signal, and frame loops (script_audits)."""
    from mif_roblox import script_audits as SX
    out = list(SX._frame_regions(sc))
    for chain, _k, fns in SX._connections(sc):
        last = chain.replace(":", ".").rsplit(".", 1)[-1]
        if last in HOT_SIGNALS and last not in SX.FRAME_SIGNALS:
            out += [(f.start, f.end, "%s handler" % last) for f in fns]
    return out


@_tool
def rbx_debug_leftovers(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: what development leaves behind in a game, found before a publish. Findings in scripts, each with script, line, kind, severity, why and fix: print-in-hot-path (print or warn inside a function connected to Heartbeat, Stepped, RenderStepped, PreRender, PreAnimation, PreSimulation, PostSimulation, Touched, TouchEnded, Changed, InputChanged, MouseMoved or Move, or in a loop that waits one frame, warn: the output floods and each call costs), test-flag-true (a name like DEBUG, TEST, DEV, CHEATS, GODMODE, SKIP, BYPASS, VERBOSE, SANDBOX, UNLOCK_ALL, FREE, INFINITE - alone or with _MODE, _ENABLED, _ON, _FLAG - set to true, warn), todo-comment (TODO, FIXME, HACK or XXX in a comment, info) and commented-out-code (3 or more comment lines in a row that read as code, info, one row at the first line with lines). With file or the connected Studio, the place too: debug-gui-enabled (a ScreenGui with Enabled true, or a Frame with Visible true, under StarterGui whose name says debug, dev, test, admin, cheat, console, fps or profiler, warn: every player sees it). summary counts prints per script. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class; no place, so no GUI is checked) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000). ok true with warn and info rows only; a run that reads no scripts fails. Static (cannotSee): a flag read from an attribute or a remote config is not seen. Read only."
    from mif_roblox import domain_logic as DL
    from mif_roblox import script_audits as SX
    bad = _check_root_file(root, file)
    if bad:
        return bad
    got, refusal = DL._audit_sources(root, file, folder, max_scripts)
    if got is None:
        return refusal
    sources, origin, truncated, where = got
    if not sources:
        return dict({"ok": False, "ran": True, "origin": origin, "scanned": 0, "error": "no scripts were read: "
                     "nothing was checked, which is not clean"}, **where)
    scripts, unreadable = SX._scripts(sources)
    findings, prints = [], {}
    for src, sc in scripts:
        spath = _j(src["path"])
        hot = _hot_ranges(sc)
        n = 0
        for k, t in enumerate(sc.toks):
            if t.kind == "name" and t.text in ("print", "warn") and sc.is_(k + 1, "(", "op") \
                    and not sc.is_(k - 1, ".", "op") and not sc.is_(k - 1, ":", "op"):
                n += 1
                what = SX._in(hot, k)
                if what:
                    findings.append({"script": spath, "line": t.line, "kind": "print-in-hot-path", "severity": "warn",
                                     "why": "%s in %s: it runs every time and floods the output" % (t.text, what),
                                     "fix": "remove it, or gate it behind a debug flag that is false",
                                     "text": sc.line_text(t.line)})
        if n:
            prints[spath] = n
        for ln, line in enumerate(sc.lines, 1):
            m = FLAG.match(line.split("--", 1)[0])
            if m and FLAG_NAME.search(m.group(1)):
                findings.append({"script": spath, "line": ln, "kind": "test-flag-true", "severity": "warn",
                                 "why": "%s is set to true: a development switch left on" % m.group(1),
                                 "fix": "set it false before publishing, or read it from RunService:IsStudio()",
                                 "text": line.strip()[:200]})
        run = []
        cmts = _comments(src.get("source") or "")
        for i, (ln, text, _block) in enumerate(cmts):
            mk = MARKS.search(text)
            if mk:
                findings.append({"script": spath, "line": ln, "kind": "todo-comment", "severity": "info",
                                 "why": "a %s comment: %s" % (mk.group(1), text.strip()[:120]),
                                 "fix": "do it or delete the note", "text": text.strip()[:200]})
            code = bool(CODE_LIKE.search(text)) and not mk
            if code and (not run or run[-1][0] == ln - 1):
                run.append((ln, text))
            else:
                if len(run) >= COMMENT_RUN:
                    findings.append({"script": spath, "line": run[0][0], "kind": "commented-out-code",
                                     "severity": "info", "lines": len(run),
                                     "why": "%d comment lines in a row read as code" % len(run),
                                     "fix": "delete it: version history keeps old code", "text": run[0][1].strip()[:200]})
                run = [(ln, text)] if code else []
        if len(run) >= COMMENT_RUN:
            findings.append({"script": spath, "line": run[0][0], "kind": "commented-out-code", "severity": "info",
                             "lines": len(run), "why": "%d comment lines in a row read as code" % len(run),
                             "fix": "delete it: version history keeps old code", "text": run[0][1].strip()[:200]})
    gui_checked = None
    if folder is None:
        place, refusal = _place(root, file, {"LayerCollector": ["Enabled"], "GuiObject": ["Visible"]})
        if place is None:
            return refusal
        gui_checked = 0
        for r in place.rows:
            if r["path"][0] != "StarterGui" or len(r["path"]) < 2:
                continue
            if r["className"] == "ScreenGui" or r["className"] == "Frame":
                gui_checked += 1
                on = r["props"].get("Enabled") if r["className"] == "ScreenGui" else r["props"].get("Visible")
                if on is True and DEBUG_GUI.search(r["path"][-1]):
                    findings.append({"script": None, "path": _j(r["path"]), "line": None, "kind": "debug-gui-enabled",
                                     "severity": "warn", "why": "%s %s is shown: every player sees it" % (
                                         r["className"], r["path"][-1]),
                                     "fix": "set %s false, or delete it" % ("Enabled" if r["className"] == "ScreenGui"
                                                                            else "Visible")})
    findings.sort(key=lambda f: (f.get("script") or "", f.get("path") or "", f.get("line") or 0, f["kind"]))
    by = {}
    for f in findings:
        by[f["kind"]] = by.get(f["kind"], 0) + 1
    out = {"ran": True, "origin": origin, "truncated": bool(truncated), "scanned": len(sources),
           "findings": findings[:FINDING_CAP], "count": len(findings), "byKind": by, "summary": {"prints": prints}}
    out.update(where)
    if gui_checked is not None:
        out["guiChecked"] = gui_checked
    if unreadable:
        out["unreadable"] = unreadable
    hard = [f for f in findings if f["severity"] not in ("warn", "info")]
    out["ok"] = not hard and not truncated
    if truncated:
        out["error"] = "the script read was cut short (truncated): scripts past it were not checked"
    elif findings:
        out["note"] = "warn and info rows only (%d): read them, nothing here is certain to break" % len(findings)
    return out
