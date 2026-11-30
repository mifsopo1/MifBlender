# Copyright 2026 Mifsopo. All Rights Reserved.
"""UI tools over the generic plugin ops:
rbx_ui_export, rbx_ui_component, rbx_ui_contrast, rbx_ui_perf, rbx_chat_setup, rbx_sprite_sheet, rbx_icon_atlas and
rbx_ui_animate.

Every one is a composite over ops the plugin already has (tree, query, read_many, get_props, create, set_props,
destroy, call, undo_begin/undo_end, screenshot, module_require); none needs a plugin change. They build on lane 4's UI
module (domain_ui_physics): rbx_ui_build's spec is the one description of a GUI tree here - rbx_ui_export writes it,
rbx_ui_component and rbx_sprite_sheet plan theirs with the same planner (_plan_tree: every class and property checked
against the catalog before anything is sent) - and its _Group is the one undo recording a composite's writes go in.

Every write is one undo step and is read back. NEVER RAISE: every failure is {"ok": False, ...}.
"""
import functools
import hashlib
import json
import math
import os
import re
import time
import uuid
from typing import Any

from mif_roblox import domain_geo as G  # noqa: E402 - tools.py imports this module after domain_geo
from mif_roblox import domain_ui_physics as U  # noqa: E402
from mif_roblox import png as P  # noqa: E402
from mif_roblox import tools as T  # noqa: E402
from mif_roblox import values as V  # noqa: E402

__all__ = []


def _tool(fn):
    """Export fn, never raise, and post its verdict to the panel's journal as tools._reports does."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except U._Refused as exc:
            out = dict(exc.answer)
        except Exception as exc:  # noqa: BLE001 - never raise: a bug answers as a failure with its text
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        T._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


def _cat():
    return T._catalog()


def _show(parts):
    return U._show(parts)


def _r(x, n=4):
    return round(x, n) if isinstance(x, (int, float)) and not isinstance(x, bool) else x


def _int(x, lo, hi):
    return isinstance(x, int) and not isinstance(x, bool) and lo <= x <= hi


def _tree(parts, depth=20, limit=10000, strict=True):
    """The plugin's tree under parts as [(path list, className, depth)], parents before children, or raises _Refused.
    A cut read is refused (strict): a tree read in part is not the tree. Not strict, a read that stops at depth is
    taken as it is (a build's read-back looks for its own elements only)."""
    t = T._rbx("tree", root=list(parts), depth=depth, limit=limit)
    if not t.get("ok"):
        raise U._Refused(_no("could not read the tree under %s: %s" % (_show(parts), t.get("error")),
                             refusedRule=t.get("refusedRule"), read=t))
    root = t.get("root") if isinstance(t.get("root"), dict) else {}
    out, cut = [], [bool(t.get("truncated"))]

    def walk(node, at, d):
        kids = node.get("children") if isinstance(node.get("children"), list) else []
        if node.get("truncated") or (isinstance(node.get("childCount"), int) and node["childCount"] > len(kids)):
            cut[0] = True
        for c in kids:
            if isinstance(c, dict) and isinstance(c.get("name"), str):
                p = at + [c["name"]]
                out.append((p, c.get("className"), d + 1))
                walk(c, p, d + 1)
    walk(root, list(parts), 0)
    if cut[0] and strict:
        raise U._Refused(_no("the tree under %s is deeper or larger than one read (depth %d, %d instances): nothing was "
                             "judged on part of it" % (_show(parts), depth, limit), refusedRule="too-many"))
    return root.get("className"), out


def _indexed(nodes):
    """Each node's reachable path: a segment whose name a sibling shares becomes Name[n] (GetChildren order, the
    plugin's resolve rule). -> {tuple(path): reach list}, and the paths whose names repeat."""
    seen, reach, dup = {}, {}, []
    for p, _c, _d in nodes:
        seen.setdefault(tuple(p[:-1]), []).append(p[-1])
    count = {}
    for p, _c, _d in nodes:
        par = tuple(p[:-1])
        n = seen[par].count(p[-1])
        base = reach.get(par, list(par))
        if n > 1:
            k = count.get((par, p[-1]), 0) + 1
            count[(par, p[-1])] = k
            reach[tuple(p) + (k,)] = base + ["%s[%d]" % (p[-1], k)]
            dup.append(_show(p))
        else:
            reach[tuple(p)] = base + [p[-1]]
    return reach, sorted(set(dup))


def _rows(items, props=None, calls=None):
    """read_many rows (domain_geo._many) with a property the row could not read dropped and the row read again, so one
    member Studio refuses on one class never loses the whole element. -> (rows, unreadable {i: [names]}, failure)."""
    rows, _route = G._many(items, props=props, calls=calls)
    if rows is None:
        return None, None, _route
    unreadable = {}
    for i, row in enumerate(rows):
        tries = 0
        while row.get("error") and tries < 8:
            m = re.match(r"^([A-Za-z0-9_]+): ", str(row.get("error")))
            item_props = list(props or []) + list(items[i].get("props") or [])
            if not m or m.group(1) not in item_props:
                break
            unreadable.setdefault(i, []).append(m.group(1))
            keep = [p for p in item_props if p not in unreadable[i]]
            again, _r2 = G._many([{"target": items[i]["target"], "props": keep,
                                   "calls": items[i].get("calls")}], props=None, calls=calls)
            if again is None:
                break
            row = again[0]
            tries += 1
        rows[i] = row
    return rows, unreadable, None


def _styled_calls(names):
    return [{"method": "GetStyled", "args": [n]} for n in names]


def _ret(row, k):
    """The decoded first return of the k-th call of a read_many row, or None."""
    rets = row.get("returns") or []
    if k < len(rets):
        r = rets[k]
        if isinstance(r, list):
            return V.decode(r[0]) if r else None
        return V.decode(r)
    return None


def _scratch():
    made, err = U._ensure_scratch()
    if err:
        raise U._Refused(dict(err, ok=False, error="Workspace.MifScratch could not be made: %s" % err.get("error")))
    return made


# ================================================================ rbx_ui_export
UI_BASES = U.UI_BASES
EXPORT_SKIP_TAGS = {"Hidden", "Deprecated", "NotScriptable", "ReadOnly"}
EXPORT_SKIP = {"Parent", "Name"}
_PROPS = {}
_DEFAULTS = {}            # (studio version, class) -> {property: wire} measured on a fresh instance


def _export_props(cat, cls):
    """The properties of cls a spec can carry: every scriptable property a plugin may write, not Hidden or Deprecated."""
    if cls not in _PROPS:
        out = []
        for n, (_owner, row) in sorted(cat.members_of(cls).items()):
            if row[0] != "P" or n in EXPORT_SKIP or set(row[4]) & EXPORT_SKIP_TAGS:
                continue
            if cat.write_refusal(cls, n):
                continue
            out.append(n)
        _PROPS[cls] = out
    return _PROPS[cls]


def _measure_defaults(cat, classes):
    """{class: {property: wire}} read from one fresh instance of each class, made under Workspace.MifScratch inside an
    undo recording that is then cancelled, so nothing is left and the history is unchanged. (defaults, how, failure)."""
    ping = T._rbx("ping", nonce="ui_export")
    ver = ping.get("studioVersion")
    want = [c for c in classes if (ver, c) not in _DEFAULTS]
    if want:
        with U._Group("MifBridge ui_export defaults") as g:
            if not g.open:
                return None, None, g.refused()
            _scratch()
            probe = ["Workspace", "MifScratch", "MifExportDefaults_" + uuid.uuid4().hex[:6]]
            mk = T._rbx("create", parent=probe[:-1], className="Folder", name=probe[-1], props={}, tags=[])
            if not mk.get("ok"):
                return None, None, dict(mk, ok=False, cancelled=g.cancel(), error="the defaults probe could not be made: %s"
                                        % mk.get("error"))
            items = []
            for c in want:
                r = T._rbx("create", parent=probe, className=c, name=c, props={}, tags=[])
                if not r.get("ok"):
                    return None, None, dict(r, ok=False, cancelled=g.cancel(),
                                            error="a fresh %s could not be made to read its defaults: %s" % (c, r.get("error")))
                items.append({"target": probe + [c], "props": _export_props(cat, c)})
            rows, unreadable, err = _rows(items)
            if err:
                return None, None, dict(err, ok=False, cancelled=g.cancel())
            for c, row in zip(want, rows):
                _DEFAULTS[(ver, c)] = dict(row.get("values") or {}) if not row.get("error") else {}
            cancelled = g.cancel()
        left = T._rbx("resolve", target=probe).get("ok")
        if left:
            T.rbx_destroy(_show(probe))
            if T._rbx("resolve", target=probe).get("ok"):
                return None, None, _no("the defaults probe %s was left in the place after its recording was cancelled"
                                       % _show(probe), cancelled=cancelled)
    return {c: _DEFAULTS.get((ver, c), {}) for c in classes}, "measured", None


def _flat(spec, at=()):
    """A spec as {relative path tuple: node}: the one shape a diff compares."""
    out = {}
    for n in spec if isinstance(spec, list) else [spec]:
        if not isinstance(n, dict):
            continue
        p = tuple(at) + (n.get("name", n.get("class")),)
        out[p] = n
        out.update(_flat(n.get("children") or [], p))
    return out


def _norm(v):
    """A colour written as [r, g, b] or read back as {r, g, b} compares as one thing."""
    if isinstance(v, dict) and set(v) == {"r", "g", "b"}:
        return [v["r"], v["g"], v["b"]]
    return v


def _spec_diff(old, new):
    """What changed from old to new, two specs: elements added and removed, a class changed, every property and tag
    that differs (numbers to 1e-4, colors to 1/255)."""
    a, b = _flat(old), _flat(new)
    changed = []
    for p in sorted(set(a) & set(b)):
        x, y = a[p], b[p]
        path = ".".join(p)
        if x.get("class") != y.get("class"):
            changed.append({"path": path, "what": "class", "before": x.get("class"), "after": y.get("class")})
            continue
        xp = {k: _norm(v) for k, v in (x.get("props") or {}).items()}
        yp = {k: _norm(v) for k, v in (y.get("props") or {}).items()}
        for k in sorted(set(xp) | set(yp)):
            if k not in yp or k not in xp or not (U._same_decoded(xp[k], yp[k]) and U._same_decoded(yp[k], xp[k])):
                changed.append({"path": path, "what": "property", "property": k, "before": xp.get(k), "after": yp.get(k)})
        if sorted(x.get("tags") or []) != sorted(y.get("tags") or []):
            changed.append({"path": path, "what": "tags", "before": x.get("tags") or [], "after": y.get("tags") or []})
    return {"added": [".".join(p) for p in sorted(set(b) - set(a))],
            "removed": [".".join(p) for p in sorted(set(a) - set(b))], "changed": changed,
            "same": not (set(a) ^ set(b)) and not changed}


def _load_spec(x, what):
    if isinstance(x, str) and x.lower().endswith(".json"):
        try:
            with open(x, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError) as exc:
            return None, _no("%s %s could not be read as JSON: %s" % (what, x, exc))
        return (d.get("spec") if isinstance(d, dict) and "spec" in d and "class" not in d else d), None
    if isinstance(x, (dict, list)):
        return x, None
    return None, _no("%s is a spec (an element {class, name, props, children} or a list) or a .json file holding one" % what)


@_tool
def rbx_ui_export(root: Any, defaults: str = "measure", max_elements: int = 500, out_file: str = None,
                  against: Any = None) -> dict:
    "Roblox Studio: a GUI tree read back as rbx_ui_build's spec ({class, name, props, tags, children}), so a screen can be read, diffed, edited and rebuilt. root is a GUI element (a ScreenGui, a Frame...) or a container (StarterGui, a Folder) whose GUI children are exported as a list. Every scriptable property a plugin may write (not Hidden, Deprecated or ReadOnly) is read with read_many, and each element's CollectionService tags. defaults measure (the default) leaves out every property equal to a fresh instance's, read from one fresh instance per class made under Workspace.MifScratch inside an undo recording that is then cancelled (nothing is left, the history is unchanged; it needs a write mode, and the measure is kept for the session); keep writes every property, read only. A reference to an element inside the tree (NextSelectionDown, a StyleLink's StyleSheet) is left out of props and answered in links with paths relative to root - rbx_ui_build makes parents before children, so set them after with rbx_set_props; a reference outside the tree stays as its absolute path. Not carried, and listed: non-GUI children (a LocalScript in a ScreenGui), attributes, and a value whose type has no write encoding. rebuildable is false when siblings share a name (a spec path must name one) or the tree has more than 100 elements (rbx_ui_build's most). max_elements 1-2000. out_file writes {root, spec, links, notCarried} as JSON and reads it back. against (a spec, or a .json file rbx_ui_export wrote) answers diff: elements added and removed, class changes and every property and tag that differs. Read only (but for the cancelled defaults probe)."
    if defaults not in ("measure", "keep"):
        return _no("defaults is measure or keep")
    if not _int(max_elements, 1, 2000):
        return _no("max_elements is 1-2000")
    old = None
    if against is not None:
        old, err = _load_spec(against, "against")
        if err:
            return err
    cat, err = _cat()
    if err:
        return err
    parts, err = U._parts(root, "root")
    if err:
        return err
    rcls, err = U._class_of(parts)
    if err:
        return err
    _c, nodes = _tree(parts, depth=20, limit=max(max_elements * 4, 1000))
    is_ui = lambda c: bool(c) and any(cat.is_a(c, b) for b in UI_BASES)  # noqa: E731
    root_is_ui = is_ui(rcls)
    base_depth = len(parts)
    keep, skipped = [], []
    skip_under = []
    if root_is_ui:
        keep.append((list(parts), rcls))
    for p, c, _d in nodes:
        if any(p[:len(s)] == s for s in skip_under):
            continue
        if not is_ui(c):
            if root_is_ui or len(p) > base_depth + 1:
                skipped.append({"path": _show(p), "className": c, "why": "not a GUI class: rbx_ui_build makes GUI classes only"})
            skip_under.append(p)
            continue
        keep.append((p, c))
    if not keep:
        return {"ok": False, "root": _show(parts), "elements": 0,
                "error": "no GUI element at or under %s: nothing was exported" % _show(parts)}
    if len(keep) > max_elements:
        return _no("%d GUI elements under %s, more than max_elements %d: nothing was exported" % (
            len(keep), _show(parts), max_elements), refusedRule="too-many", count=len(keep))
    reach, dups = _indexed([(p, c, 0) for p, c in keep])
    order, k_of = [], {}
    for p, c in keep:
        key = tuple(p)
        r = reach.get(key)
        if r is None:                                  # a repeated name: the next index not yet taken
            n = 1
            while tuple(p) + (n,) in k_of:
                n += 1
            key = tuple(p) + (n,)
            r = reach.get(key, list(p))
        k_of[key] = True
        order.append((p, c, r))
    if root_is_ui:
        order[0] = (list(parts), rcls, list(parts))
    items = [{"target": r, "props": _export_props(cat, c)} for p, c, r in order]
    rows, unreadable, err = _rows(items, calls=[{"method": "GetTags", "args": []},
                                                {"method": "GetAttributes", "args": []}])
    if err:
        return err
    failed = [{"path": _show(r), "error": row.get("error")} for (p, c, r), row in zip(order, rows) if row.get("error")]
    if failed:
        return {"ok": False, "root": _show(parts), "failed": failed[:20],
                "error": "%d element(s) could not be read: %s" % (len(failed), "; ".join(
                    "%s: %s" % (f["path"], f["error"]) for f in failed[:5]))}
    dflt, how = {}, "keep"
    if defaults == "measure":
        dflt, how, err = _measure_defaults(cat, sorted({c for _p, c, _r in order}))
        if err:
            return dict(err, ok=False, error="defaults could not be measured (%s); defaults keep exports every property, "
                                             "read only" % err.get("error"))
    inside = {tuple(r) for _p, _c, r in order} | {tuple(p) for p, _c, _r in order}
    rel0 = len(parts) - (1 if root_is_ui else 0)
    links, not_carried, by_path, roots = [], [], {}, []
    dropped = 0
    for (p, c, r), row in zip(order, rows):
        vals = row.get("values") or {}
        props = {}
        for k in _export_props(cat, c):
            if k not in vals:
                continue
            w = vals[k]
            d = dflt.get(c, {}).get(k) if how == "measured" else None
            if d is not None and V.same(d, w):
                dropped += 1
                continue
            typ = cat.property_type(c, k)
            dec = V.decode(w)
            if isinstance(typ, str) and typ.startswith("Class."):
                if dec is None:
                    continue
                tp = V.split_path(dec)
                if tp and tuple(tp) in inside:
                    links.append({"path": ".".join(r[rel0:]), "property": k, "to": ".".join(tp[rel0:])})
                    continue
            _w2, why = V.encode(typ, dec, cat.enums)
            if why:
                not_carried.append({"path": ".".join(r[rel0:]), "property": k, "type": typ, "why": why})
                continue
            props[k] = dec
        node = {"class": c, "name": p[-1]}
        if props:
            node["props"] = props
        tags = _ret(row, 0)
        if isinstance(tags, list) and tags:
            node["tags"] = sorted(t for t in tags if isinstance(t, str))
        attrs = _ret(row, 1)
        if isinstance(attrs, dict) and attrs:
            not_carried.append({"path": ".".join(r[rel0:]), "attributes": sorted(attrs),
                                "why": "rbx_ui_build's spec has no attributes: set them after with rbx_attributes"})
        if unreadable.get(len(by_path)):
            not_carried.append({"path": ".".join(r[rel0:]), "unreadable": unreadable[len(by_path)]})
        by_path[tuple(r)] = node
        parent = by_path.get(tuple(r[:-1]))
        if parent is not None:
            parent.setdefault("children", []).append(node)
        else:
            roots.append(node)
    for s in skipped:
        not_carried.append(s)
    spec = roots[0] if root_is_ui and len(roots) == 1 else roots
    count = len(order)
    out = {"ok": True, "root": _show(parts), "spec": spec, "elements": count, "defaults": how,
           "propertiesLeftAsDefault": dropped if how == "measured" else None, "links": links, "notCarried": not_carried,
           "rebuildable": not dups and count <= U.MAX_TREE, "duplicateNames": dups}
    if dups:
        out["rebuildNote"] = "siblings share a name (%s): a spec path must name one element" % ", ".join(dups[:10])
    elif count > U.MAX_TREE:
        out["rebuildNote"] = "%d elements: rbx_ui_build takes at most %d in one recording" % (count, U.MAX_TREE)
    if old is not None:
        out["diff"] = _spec_diff(old, spec)
    if out_file is not None:
        if not isinstance(out_file, str) or not out_file.lower().endswith(".json"):
            return dict(out, ok=False, error="out_file is a .json path")
        doc = {"root": out["root"], "spec": spec, "links": links, "notCarried": not_carried, "defaults": how}
        try:
            os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
            with open(out_file, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(doc, fh, indent=1, ensure_ascii=False)
            with open(out_file, encoding="utf-8") as fh:
                back = json.load(fh)
        except (OSError, ValueError) as exc:
            return dict(out, ok=False, error="out_file could not be written: %s" % exc)
        out["file"] = os.path.abspath(out_file)
        out["fileVerified"] = back == json.loads(json.dumps(doc, ensure_ascii=False))
        if not out["fileVerified"]:
            out.update(ok=False, error="out_file reads back different from what was written")
    return out


# ================================================================ building: one recording, read back
def _make(roots, parent, allowed, group_name, replace=False, after=None, before=None):
    """Plan roots with rbx_ui_build's planner (every class and property checked before anything is sent), then make
    them in ONE undo recording (_Group): before() first (what the tree refers to, such as a style sheet), clashing roots
    destroyed when replace, each element made by the create op, then after(paths) for the writes that need the elements
    to exist (selection links).
    Read back: the tree again, every element found by path and class. -> answer."""
    cat, err = _cat()
    if err:
        return err
    pparts, err = U._parts(parent, "parent")
    if err:
        return err
    ops, paths, err = U._plan_tree(cat, roots, pparts, allowed, "element")
    if err:
        return err
    if not U._exists(pparts):
        return _no("the parent %s does not exist" % _show(pparts), refusedRule="not-found")
    taken = set(U._children(pparts))
    clash = [p for p, _c, _w in paths if len(p) == len(pparts) + 1 and p[-1] in taken]
    if clash and not replace:
        return _no("already there: %s. Pass replace true to destroy and rebuild them in the same recording" % ", ".join(
            _show(c) for c in clash), refusedRule="exists", existing=[_show(c) for c in clash])
    out = {"paths": [_show(p) for p, _c, _w in paths], "elements": len(paths)}
    with U._Group(group_name) as g:
        if not g.open:
            return g.refused()
        if before is not None:
            pre = before()
            if pre is not None and not pre.get("ok"):
                return dict(out, ok=False, step=pre.get("step", "before"), cancelled=g.cancel(), error=pre.get("error"),
                            detail=pre)
            out["before"] = pre
        for c in clash:
            d = T._rbx("destroy", target=c)
            if not d.get("ok"):
                return dict(out, ok=False, step="replace", cancelled=g.cancel(),
                            error="%s could not be removed for the rebuild: %s" % (_show(c), d.get("error")))
        for (p, cls, wire), op in zip(paths, ops):
            a = op["args"]
            r = T._rbx("create", parent=list(a["parent"]), className=cls, name=a["name"], props=wire,
                       tags=a.get("tags") or [])
            if not r.get("ok"):
                return dict(out, ok=False, step="create", at=_show(p), cancelled=g.cancel(),
                            error="%s could not be made: %s" % (_show(p), r.get("error")))
        if after is not None:
            extra = after([p for p, _c, _w in paths])
            if extra is not None and not extra.get("ok"):
                return dict(out, ok=False, step=extra.get("step", "after"), cancelled=g.cancel(), error=extra.get("error"),
                            detail=extra)
            out["after"] = extra
        end = g.end(True)
        if not (end or {}).get("ok"):
            return dict(out, ok=False, error="the recording could not be committed: %s" % (end or {}).get("error"))
    if clash:
        out["replaced"] = [_show(c) for c in clash]
    depth = max(len(p) for p, _c, _w in paths) - len(pparts)
    _rc, nodes = _tree(pparts, depth=min(depth, 20), limit=10000, strict=False)
    found = {tuple(p): c for p, c, _d in nodes}
    missing = [_show(p) for p, c, _w in paths if found.get(tuple(p)) != c]
    out.update(ok=not missing, verified=not missing, foundByPath=len(paths) - len(missing), undoSteps=1)
    if missing:
        out["missing"] = missing
        out["error"] = "%d element(s) not found by path and class after the build: %s" % (len(missing), ", ".join(missing[:10]))
    # each element's properties, read again and judged as a write is
    rows, _u, err = _rows([{"target": p, "props": sorted(w)} for p, _c, w in paths if w])
    if err:
        return dict(out, ok=False, verified=False, error="the properties could not be read back: %s" % err.get("error"))
    bad = []
    for (p, _c, w), row in zip([x for x in paths if x[2]], rows):
        ok_, mism = T._judge(w, row.get("values") or {})
        if not ok_:
            bad.append({"path": _show(p), "mismatch": mism})
    if bad:
        out.update(ok=False, verified=False, propertyMismatch=bad[:20],
                   error="%d element(s) hold other values than were sent" % len(bad))
    return out


# ================================================================ rbx_ui_component
KIT_SHEET = "ReplicatedStorage.MifUiKit"
# The kit's look, one style rule per tag (rbx_ui_styles' StyleRule:SetProperties), so a game re-themes every component
# from one sheet. Text colours are chosen against their own backgrounds (rbx_ui_contrast's formula): MifText on
# MifButton 4.99:1, on MifPanel 15.4:1; MifMuted on MifPanel 8.96:1; MifPrice on MifPanel 11.4:1.
KIT_RULES = [
    ("MifPanel", {"BackgroundColor3": [0.11, 0.12, 0.15], "BackgroundTransparency": 0.04}),
    ("MifButton", {"BackgroundColor3": [0.0, 0.42, 0.78], "AutoButtonColor": True}),
    ("MifText", {"TextColor3": [0.96, 0.97, 0.98]}),
    ("MifMuted", {"TextColor3": [0.72, 0.75, 0.8]}),
    ("MifPrice", {"TextColor3": [1.0, 0.82, 0.3]}),
    ("MifSlot", {"BackgroundColor3": [0.19, 0.2, 0.25]}),
    ("MifBarBack", {"BackgroundColor3": [0.22, 0.07, 0.08]}),
    ("MifBarFill", {"BackgroundColor3": [0.2, 0.78, 0.36]}),
    ("MifRing", {"Color": {"$t": "Color3", "v": [0.25, 0.75, 1.0]}}),
]
KINDS = ("button", "modal", "tab_bar", "toast", "inventory_grid", "shop_card", "health_bar", "cooldown_ring")
OPTIONS = {
    "button": {"text", "size", "position"},
    "modal": {"title", "body", "buttons", "size"},
    "tab_bar": {"tabs", "tab_width", "position"},
    "toast": {"text", "position"},
    "inventory_grid": {"count", "columns", "cell", "position"},
    "shop_card": {"title", "price", "image", "position"},
    "health_bar": {"value", "max", "label", "size", "position"},
    "cooldown_ring": {"size", "progress", "text", "position"},
}
SIDES = ("NextSelectionUp", "NextSelectionDown", "NextSelectionLeft", "NextSelectionRight")


def _corner(r=8, scale=0):
    return {"class": "UICorner", "props": {"CornerRadius": [scale, r]}}


def _text(name, text, tags, size, pos=None, extra=None):
    props = {"Text": text, "Size": size, "BackgroundTransparency": 1, "TextSize": 18, "TextWrapped": True}
    if pos is not None:
        props["Position"] = pos
    props.update(extra or {})
    return {"class": "TextLabel", "name": name, "props": props, "tags": tags}


def _button(name, text, size, extra=None):
    props = {"Text": text, "Size": size, "TextSize": 18, "Selectable": True, "BorderSizePixel": 0}
    props.update(extra or {})
    return {"class": "TextButton", "name": name, "props": props, "tags": ["MifButton", "MifText"],
            "children": [_corner(8)]}


def _ring_gradient(rotation):
    return {"class": "UIGradient", "props": {"Rotation": rotation, "Transparency": [[0, 0, 0], [0.5, 0, 0], [0.501, 1, 0],
                                                                                  [1, 1, 0]]}}


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def component_spec(kind, name, o):
    """(spec, links {element: {side: element}} by names relative to the root, selectable [names], None) or a refusal:
    the component as rbx_ui_build's spec. Pure, so the offline suite checks every kind without a Studio."""
    o = dict(o or {})
    extra = sorted(set(o) - OPTIONS[kind])
    if extra:
        return None, None, None, _no("%s takes options %s; unknown: %s" % (kind, sorted(OPTIONS[kind]), extra))
    pos = o.get("position")
    links, sel = {}, []

    def chain(names, a, b):
        for x, y in zip(names, names[1:]):
            links.setdefault(x, {})[b] = y
            links.setdefault(y, {})[a] = x
    if kind == "button":
        root = _button(name, str(o.get("text", "Button")), o.get("size", [0, 200, 0, 50]))
        sel = [""]                      # the root itself
    elif kind == "modal":
        buttons = o.get("buttons", ["OK", "Cancel"])
        if not isinstance(buttons, list) or not 1 <= len(buttons) <= 4 or not all(isinstance(b, str) and b for b in buttons):
            return None, None, None, _no("modal buttons is a list of 1-4 labels")
        names = ["Button%d" % (i + 1) for i in range(len(buttons))]
        row = {"class": "Frame", "name": "Buttons", "props": {"Size": [1, -32, 0, 44], "Position": [0, 16, 1, -60],
                                                              "BackgroundTransparency": 1},
               "children": [{"class": "UIListLayout", "props": {"FillDirection": "Horizontal", "HorizontalAlignment": "Right",
                                                                "Padding": [0, 10], "SortOrder": "LayoutOrder"}}]
               + [_button(n, b, [0, 120, 0, 44], {"LayoutOrder": i}) for i, (n, b) in enumerate(zip(names, buttons))]}
        root = {"class": "Frame", "name": name, "tags": ["MifPanel"],
                "props": {"Size": o.get("size", [0, 420, 0, 240]), "AnchorPoint": [0.5, 0.5], "Position": [0.5, 0, 0.5, 0],
                          "BorderSizePixel": 0, "SelectionGroup": True},
                "children": [_corner(12),
                             _text("Title", str(o.get("title", "Title")), ["MifText"], [1, -32, 0, 36], [0, 16, 0, 12],
                                   {"TextSize": 24, "TextXAlignment": "Left"}),
                             _text("Body", str(o.get("body", "")), ["MifMuted"], [1, -32, 1, -124], [0, 16, 0, 52],
                                   {"TextXAlignment": "Left", "TextYAlignment": "Top"}),
                             row]}
        full = ["Buttons." + n for n in names]
        chain(full, "NextSelectionLeft", "NextSelectionRight")
        sel = full
    elif kind == "tab_bar":
        tabs = o.get("tabs", ["Items", "Shop", "Settings"])
        if not isinstance(tabs, list) or not 2 <= len(tabs) <= 8 or not all(isinstance(t, str) and t for t in tabs):
            return None, None, None, _no("tab_bar tabs is a list of 2-8 labels")
        w = o.get("tab_width", 120)
        if not _int(w, 40, 400):
            return None, None, None, _no("tab_width is 40-400 pixels")
        names = ["Tab%d" % (i + 1) for i in range(len(tabs))]
        root = {"class": "Frame", "name": name,
                "props": {"Size": [0, len(tabs) * (w + 6) - 6, 0, 44], "BackgroundTransparency": 1, "SelectionGroup": True},
                "children": [{"class": "UIListLayout", "props": {"FillDirection": "Horizontal", "Padding": [0, 6],
                                                                 "SortOrder": "LayoutOrder"}}]
                + [_button(n, t, [0, w, 1, 0], {"LayoutOrder": i}) for i, (n, t) in enumerate(zip(names, tabs))]}
        chain(names, "NextSelectionLeft", "NextSelectionRight")
        sel = names
    elif kind == "toast":
        root = {"class": "Frame", "name": name, "tags": ["MifPanel"],
                "props": {"Size": [0, 360, 0, 56], "AnchorPoint": [0.5, 0], "Position": pos or [0.5, 0, 0, 24],
                          "BorderSizePixel": 0},
                "children": [_corner(10), _text("Message", str(o.get("text", "Saved")), ["MifText"], [1, -24, 1, 0],
                                                [0, 12, 0, 0])]}
        pos = None
    elif kind == "inventory_grid":
        n, cols, cell = o.get("count", 12), o.get("columns", 4), o.get("cell", 72)
        if not _int(n, 1, 60) or not _int(cols, 1, 12) or not _int(cell, 24, 256):
            return None, None, None, _no("inventory_grid: count 1-60, columns 1-12, cell 24-256 pixels")
        rows_ = -(-n // cols)
        names = ["Slot%02d" % (i + 1) for i in range(n)]
        root = {"class": "Frame", "name": name, "tags": ["MifPanel"],
                "props": {"Size": [0, cols * (cell + 6) - 6 + 16, 0, rows_ * (cell + 6) - 6 + 16], "BorderSizePixel": 0,
                          "SelectionGroup": True},
                "children": [_corner(10),
                             {"class": "UIPadding", "props": {k: [0, 8] for k in ("PaddingTop", "PaddingBottom", "PaddingLeft",
                                                                                   "PaddingRight")}},
                             {"class": "UIGridLayout", "props": {"CellSize": [0, cell, 0, cell], "CellPadding": [0, 6, 0, 6],
                                                                 "SortOrder": "LayoutOrder",
                                                                 "FillDirectionMaxCells": cols}}]
                + [{"class": "ImageButton", "name": s, "tags": ["MifSlot"],
                    "props": {"LayoutOrder": i, "Selectable": True, "BorderSizePixel": 0, "Size": [0, cell, 0, cell]},
                    "children": [_corner(8)]} for i, s in enumerate(names)]}
        for i, s in enumerate(names):
            r_, c_ = divmod(i, cols)
            nb = {}
            if c_ > 0:
                nb["NextSelectionLeft"] = names[i - 1]
            if c_ < cols - 1 and i + 1 < n:
                nb["NextSelectionRight"] = names[i + 1]
            if r_ > 0:
                nb["NextSelectionUp"] = names[i - cols]
            if i + cols < n:
                nb["NextSelectionDown"] = names[i + cols]
            if nb:
                links[s] = nb
        sel = names
    elif kind == "shop_card":
        img = o.get("image")
        icon = {"class": "ImageLabel", "name": "Icon", "props": {"Size": [0, 120, 0, 120], "Position": [0.5, -60, 0, 14],
                                                                 "BackgroundTransparency": 1}}
        if img is not None:
            if not isinstance(img, str) or not img:
                return None, None, None, _no("shop_card image is an image id (rbxassetid://...)")
            icon["props"]["Image"] = img
        root = {"class": "Frame", "name": name, "tags": ["MifPanel"],
                "props": {"Size": [0, 200, 0, 270], "BorderSizePixel": 0, "SelectionGroup": True},
                "children": [_corner(12), icon,
                             _text("Title", str(o.get("title", "Item")), ["MifText"], [1, -20, 0, 28], [0, 10, 0, 140],
                                   {"TextSize": 20}),
                             _text("Price", str(o.get("price", "100")), ["MifPrice"], [1, -20, 0, 24], [0, 10, 0, 170],
                                   {"TextSize": 18}),
                             _button("Buy", "Buy", [1, -20, 0, 44], {"Position": [0, 10, 1, -56]})]}
        sel = ["Buy"]
    elif kind == "health_bar":
        mx = o.get("max", 100)
        val = o.get("value", mx)
        if not (V._num(mx) and mx > 0 and V._num(val)):
            return None, None, None, _no("health_bar value and max are numbers, max above 0")
        f = _clamp(val / mx, 0, 1)
        root = {"class": "Frame", "name": name, "tags": ["MifBarBack"],
                "props": {"Size": o.get("size", [0, 260, 0, 26]), "BorderSizePixel": 0},
                "children": [_corner(0, 0.5),
                             {"class": "Frame", "name": "Fill", "tags": ["MifBarFill"],
                              "props": {"Size": [_r(f, 6), 0, 1, 0], "BorderSizePixel": 0}, "children": [_corner(0, 0.5)]},
                             _text("Label", "%s%g / %g" % ((str(o["label"]) + " ") if o.get("label") else "", val, mx),
                                   ["MifText"], [1, 0, 1, 0], None, {"TextSize": 16, "ZIndex": 2,
                                                                     "TextStrokeTransparency": 0.4})]}
    elif kind == "cooldown_ring":
        s = o.get("size", 64)
        prog = o.get("progress", 1.0)
        if not _int(s, 24, 512) or not V._num(prog) or not 0 <= prog <= 1:
            return None, None, None, _no("cooldown_ring: size 24-512 pixels, progress 0-1")
        # Two clipped halves, each holding the whole circle (a UIStroke on a round Frame) with a hard-edged UIGradient
        # on its stroke; turning each gradient reveals that half: the right half fills over the first 180 degrees of
        # progress, the left over the rest (the usual Roblox radial-fill build; no image asset needed).
        # A UIGradient's Rotation r turns its axis r degrees clockwise from left-to-right; the stroke is opaque before
        # the axis' midpoint and clear after, so the opaque half-plane ends on the line through the centre at r: the
        # right half shows 12 o'clock to r degrees clockwise, the left half 6 o'clock to r - 180 (checked on a capture).
        deg = prog * 360.0
        right_rot = _r(_clamp(deg, 0, 180), 4)
        left_rot = _r(180 + _clamp(deg - 180, 0, 180), 4)

        def half(nm, xpos, inner_x, rot):
            return {"class": "Frame", "name": nm, "props": {"Size": [0.5, 0, 1, 0], "Position": [xpos, 0, 0, 0],
                                                            "BackgroundTransparency": 1, "ClipsDescendants": True},
                    "children": [{"class": "Frame", "name": "Circle",
                                  "props": {"Size": [2, -8, 1, -8], "Position": [inner_x, 4, 0, 4],
                                            "BackgroundTransparency": 1},
                                  "children": [_corner(0, 0.5),
                                               {"class": "UIStroke", "name": "Stroke", "tags": ["MifRing"],
                                                "props": {"Thickness": max(3, s // 10)},
                                                "children": [_ring_gradient(rot)]}]}]}
        # a round MifPanel disc behind the ring, so the label never stands on the 3D world (a capture read 2.98:1 for
        # white text over the baseplate without one)
        root = {"class": "Frame", "name": name, "tags": ["MifPanel"], "props": {"Size": [0, s, 0, s], "BorderSizePixel": 0},
                "children": [_corner(0, 0.5), half("Left", 0, 0, left_rot), half("Right", 0.5, -1, right_rot),
                             _text("Label", str(o.get("text", "")), ["MifText"], [1, 0, 1, 0], None,
                                   {"TextSize": max(12, s // 3)})]}
    if pos is not None:
        root.setdefault("props", {})["Position"] = pos
    return root, links, sel, None


def _rel(root_path, name):
    return list(root_path) + ([] if name == "" else name.split("."))


def _kit_rules(cat, sheet_parts, have):
    """Make the kit's sheet and its rules (the open recording takes them): (rules made, failure)."""
    made = []
    if not have:
        r = T._rbx("create", parent=sheet_parts[:-1], className="StyleSheet", name=sheet_parts[-1], props={}, tags=[])
        if not r.get("ok"):
            return None, dict(r, ok=False, step="sheet", error="the kit's StyleSheet could not be made: %s" % r.get("error"))
    for tag, props in KIT_RULES:
        wire, err = U._style_props(cat, props)
        if err:
            return None, err
        rn = "Rule_" + tag
        r = T._rbx("create", parent=list(sheet_parts), className="StyleRule", name=rn,
                   props={"Selector": "." + tag}, tags=[])
        if not r.get("ok"):
            return None, dict(r, ok=False, step="rule", error="the %s rule could not be made: %s" % (tag, r.get("error")))
        s = T._rbx("call", target=list(sheet_parts) + [rn], method="SetProperties", args=[{"$t": "Dictionary", "v": wire}],
                   argc=1, readOnly=False, yields=False, callTimeout=30, timeout=45)
        if not s.get("ok"):
            return None, dict(s, ok=False, step="rule", error="SetProperties on %s: %s" % (rn, s.get("error")))
        made.append({"rule": _show(list(sheet_parts) + [rn]), "selector": "." + tag, "wire": wire})
    return made, None


@_tool
def rbx_ui_component(kind: str, parent: Any, name: str = None, options: dict = None, sheet: Any = None,
                     replace: bool = False) -> dict:
    "Roblox Studio: a ready UI component from MifBridge's kit, built as an rbx_ui_build spec in ONE undo recording under parent (a ScreenGui or any GUI element). kind button (options text, size, position), modal (title, body, buttons: 1-4 labels, size), tab_bar (tabs: 2-8 labels, tab_width, position), toast (text, position), inventory_grid (count 1-60, columns 1-12, cell px, position), shop_card (title, price, image, position), health_bar (value, max, label, size, position) or cooldown_ring (size px, progress 0-1, text, position: two clipped halves each turning a hard-edged UIGradient on a round UIStroke). name defaults to the kind's own (Button, Modal...). Its look comes from style rules, never from colours on the elements: every element carries a kit tag (MifPanel, MifButton, MifText, MifMuted, MifPrice, MifSlot, MifBarBack, MifBarFill, MifRing) and the component holds a StyleLink to sheet (default ReplicatedStorage.MifUiKit). A sheet that does not exist yet is made in the same recording with one StyleRule per tag (StyleRule:SetProperties, as rbx_ui_styles' rule action) holding the kit's colours, each text colour at 4.5:1 or more on its own background; an existing sheet is linked as it is, so a game re-themes every component from its own sheet. Controller-ready: every button and slot is Selectable, the container a SelectionGroup, and NextSelectionUp/Down/Left/Right link buttons in a row and grid slots in four directions, set in the same recording once the elements exist. Read back: every element by path and class, each property sent, each link by path, each rule's GetProperties and, per tag, Instance:GetStyled on one element showing the rule's value. A root already there is refused unless replace is true. rbx_controller_audit then walks the links as a gamepad would."
    if kind not in KINDS:
        return _no("kind is one of %s" % ", ".join(KINDS))
    if options is not None and not isinstance(options, dict):
        return _no("options is an object")
    if not isinstance(replace, bool):
        return _no("replace is true or false")
    name = name or "".join(w.capitalize() for w in kind.split("_"))
    if not isinstance(name, str) or not name or "." in name:
        return _no("name is a non-empty name without a dot")
    cat, err = _cat()
    if err:
        return err
    spec, links, sel, err = component_spec(kind, name, options)
    if err:
        return err
    pparts, err = U._parts(parent, "parent")
    if err:
        return err
    pcls, err = U._class_of(pparts)
    if err:
        return err
    if not cat.is_a(pcls, "GuiBase2d"):
        return _no("parent %s is a %s: a component goes under a ScreenGui or another GUI element" % (_show(pparts), pcls),
                   refusedRule="wrong-class")
    sparts, err = U._parts(sheet if sheet is not None else KIT_SHEET, "sheet")
    if err:
        return err
    scls, _e = U._class_of(sparts)
    if scls is not None and not cat.is_a(scls, "StyleSheet"):
        return _no("sheet %s is a %s, not a StyleSheet" % (_show(sparts), scls), refusedRule="wrong-class")
    if scls is None and not U._exists(sparts[:-1]):
        return _no("the sheet's parent %s does not exist" % _show(sparts[:-1]), refusedRule="not-found")
    spec.setdefault("children", []).append({"class": "StyleLink", "name": "KitStyle", "props": {"StyleSheet": _show(sparts)}})
    root_path = list(pparts) + [name]
    state = {}

    def before():
        rules, e = _kit_rules(cat, sparts, False)
        if e:
            return e
        state["rules"] = rules
        return {"ok": True, "rulesMade": len(rules)}

    def after(paths):
        n = 0
        for el, sides in sorted(links.items()):
            props = {k: _show(_rel(root_path, v)) for k, v in sides.items()}
            w, e = T._encode_props(cat, "GuiObject", props)
            if e:
                return dict(e, ok=False, step="links")
            s = T._rbx("set_props", target=_rel(root_path, el), props=w)
            if not s.get("ok"):
                return dict(s, ok=False, step="links", error="links on %s: %s" % (el, s.get("error")))
            n += len(sides)
        return {"ok": True, "links": n}
    # The StyleLink names the sheet by path, so a sheet made in the same recording is made first, then the tree, then
    # the links.
    out = _make([spec], pparts, UI_BASES, "MifBridge ui component", replace, after, before if scls is None else None)
    if not out.get("ok"):
        return out
    bad = []
    for r in state.get("rules") or []:
        back = T._rbx("call", target=V.split_path(r["rule"]), method="GetProperties", args=[], argc=0, readOnly=True)
        got = (back.get("returns") or [{}])[0] if back.get("ok") else {}
        got_v = got.get("v") if isinstance(got, dict) and isinstance(got.get("v"), dict) else {}
        for k, w in r["wire"].items():
            if not V.same(w, got_v.get(k, {"$t": "missing"})):
                bad.append({"rule": r["rule"], "property": k, "readBack": V.decode(got_v.get(k))})
    out["rulesMade"] = [r["rule"] for r in state.get("rules") or []]
    if bad:
        return dict(out, ok=False, verified=False, ruleMismatch=bad, error="a kit rule holds other properties than were set")
    out.update(kind=kind, root=_show(root_path), sheet=_show(sparts), sheetMade=scls is None)
    # links read back by path
    want = {tuple(_rel(root_path, el)): {k: _rel(root_path, v) for k, v in sides.items()} for el, sides in links.items()}
    rows, _u, err = _rows([{"target": list(p), "props": list(SIDES) + ["Selectable"]} for p in want] +
                          [{"target": _rel(root_path, s), "props": ["Selectable"]} for s in sel if tuple(_rel(root_path, s)) not in want])
    if err:
        return dict(out, ok=False, verified=False, error="the links could not be read back: %s" % err.get("error"))
    bad, not_sel = [], []
    for (p, sides), row in zip(want.items(), rows):
        vals = row.get("values") or {}
        for k, to in sides.items():
            got = V.split_path(V.decode(vals.get(k)) or "")
            if got != to:
                bad.append({"path": _show(list(p)), "side": k, "want": _show(to), "readBack": V.decode(vals.get(k))})
    for row, s in zip(rows, [_show(list(p)) for p in want] + [s for s in sel if tuple(_rel(root_path, s)) not in want]):
        if (row.get("values") or {}).get("Selectable") is not True:
            not_sel.append(s)
    out["links"] = [{"path": _show(list(p)), **{k: _show(v) for k, v in sides.items()}} for p, sides in want.items()]
    out["selectable"] = [_show(_rel(root_path, s)) for s in sel]
    if bad or not_sel:
        out.update(ok=False, verified=False, linkMismatch=bad, notSelectable=not_sel,
                   error="links or Selectable read back otherwise: %d link(s), %d element(s)" % (len(bad), len(not_sel)))
        return out
    # the look: each rule's properties (when made here), and per tag GetStyled on one element that carries it
    styled, wrong = [], []
    rules = {r["selector"][1:]: r for r in state.get("rules") or []}
    tagged = {}
    for n in _flat(spec).items():
        rel, node = n
        for t in node.get("tags") or []:
            tagged.setdefault(t, list(pparts) + list(rel))
    for tag, props in KIT_RULES:
        if tag not in tagged:
            continue
        el = tagged[tag]
        for k in props:
            if k == "AutoButtonColor":
                continue
            g = T._rbx("call", target=el, method="GetStyled", args=[k], argc=1, readOnly=True)
            got = (g.get("returns") or [None])[0] if g.get("ok") else None
            row = {"tag": tag, "element": _show(el), "property": k, "styled": V.decode(got)}
            if tag in rules:
                row["matchesRule"] = V.same(rules[tag]["wire"][k], got) if got is not None else False
                if not row["matchesRule"]:
                    wrong.append(row)
            styled.append(row)
    out["styled"] = styled
    if wrong:
        out.update(ok=False, verified=False, error="GetStyled does not show the kit's rule on %s" % ", ".join(
            "%s.%s" % (w["element"], w["property"]) for w in wrong[:6]))
    return out


# ================================================================ rbx_ui_contrast
LAYER_COLLECTORS = ("ScreenGui", "SurfaceGui", "BillboardGui")
TEXT_PROPS = ["Text", "TextColor3", "TextTransparency", "TextSize", "TextScaled", "TextBounds", "FontFace", "Visible",
              "AbsolutePosition", "AbsoluteSize", "BackgroundColor3", "BackgroundTransparency"]
STYLED = ["TextColor3", "TextTransparency", "BackgroundColor3", "BackgroundTransparency"]
BOLD = ("Bold", "ExtraBold", "Heavy")


def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(rgb):
    """WCAG 2 relative luminance of an sRGB colour with channels 0-1."""
    r, g, b = (_lin(max(0.0, min(1.0, x))) for x in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ratio(a, b):
    """WCAG 2 contrast ratio of two colours (channels 0-1): (L1 + 0.05) / (L2 + 0.05), lighter over darker, 1 to 21."""
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _blend(top, alpha, below):
    return [alpha * t + (1 - alpha) * b for t, b in zip(top, below)]


def _rgb(v):
    if isinstance(v, dict) and all(k in v for k in "rgb"):
        return [v["r"], v["g"], v["b"]]
    if isinstance(v, list) and len(v) == 3 and all(V._num(x) for x in v):
        return list(v)
    return None


def model_contrast(text_rgb, text_t, layers):
    """The contrast a text element has against the layers under it, by colours and transparencies alone. layers are
    the backgrounds from the bottom (just over the 3D world) up to the element's own: [{rgb, transparency, image}].
    What shows under the lowest opaque layer is unknown (the world), so a stack with no opaque layer is judged over
    black and over white and the worse answer kept. -> {ratio, text, background, overWorld, uncertain?}."""
    out = {}
    for base_name, base in (("black", [0.0, 0.0, 0.0]), ("white", [1.0, 1.0, 1.0])):
        bg = base
        for L in layers:
            a = 1.0 - max(0.0, min(1.0, L["transparency"]))
            bg = _blend(L["rgb"], a, bg)
        tc = _blend(text_rgb, 1.0 - max(0.0, min(1.0, text_t)), bg)
        out[base_name] = (ratio(tc, bg), tc, bg)
    worst = min(out.values(), key=lambda x: x[0])
    over_world = abs(out["black"][0] - out["white"][0]) > 1e-6
    res = {"ratio": round(worst[0], 2), "text": [round(x, 4) for x in worst[1]],
           "background": [round(x, 4) for x in worst[2]], "overWorld": over_world}
    if over_world:
        res["overBlack"], res["overWhite"] = round(out["black"][0], 2), round(out["white"][0], 2)
    img = [L["image"] for L in layers if L.get("image")]
    if img:
        res["uncertain"] = "an image is drawn under the text (%s): its colours are not in the model" % ", ".join(img[:3])
    return res


def capture_contrast(rgba, w, h, rect):
    """The contrast a capture shows inside rect [x, y, w, h] (capture pixels): the background is the most common colour
    there (quantized to 4 bits a channel, then averaged), the text the 90th percentile by contrast of the distinct
    colours that differ from it by more than 1.15:1 (the glyphs' cores, not their antialiased edges). -> dict, or None
    when fewer than 6 such pixels are there (no text drawn)."""
    x0, y0 = int(math.floor(rect[0])) + 2, int(math.floor(rect[1])) + 2
    x1, y1 = int(math.ceil(rect[0] + rect[2])) - 2, int(math.ceil(rect[1] + rect[3])) - 2
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    buckets, counts = {}, {}
    for y in range(y0, y1):
        row = y * w
        for x in range(x0, x1):
            i = (row + x) * 4
            c = (rgba[i], rgba[i + 1], rgba[i + 2])
            counts[c] = counts.get(c, 0) + 1
    total = sum(counts.values())
    for c, n in counts.items():
        k = (c[0] >> 4, c[1] >> 4, c[2] >> 4)
        b = buckets.setdefault(k, [0, 0, 0, 0])
        b[0] += n
        b[1] += c[0] * n
        b[2] += c[1] * n
        b[3] += c[2] * n
    top = max(buckets.values(), key=lambda b: b[0])
    bg = [top[1] / top[0] / 255.0, top[2] / top[0] / 255.0, top[3] / top[0] / 255.0]
    scored, ink = [], 0
    for c, n in counts.items():
        rgb = [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0]
        r = ratio(rgb, bg)
        if r > 1.15:
            scored.append((r, rgb))
            ink += n
    if ink < 6:
        return None
    scored.sort()
    r, rgb = scored[min(len(scored) - 1, int(len(scored) * 0.9))]
    return {"ratio": round(r, 2), "text": [round(x, 4) for x in rgb], "background": [round(x, 4) for x in bg],
            "inkPixels": ink, "pixels": total, "backgroundShare": round(top[0] / total, 3)}


def _chain(cat, parts, texts, cls_of):
    """Each text element's ancestors up to its LayerCollector, those above root too. -> ({path: [ancestor]}, failure)."""
    chain = {}
    for p in texts:
        up, q = [], list(p)
        while len(q) > 1:
            q = q[:-1]
            c = cls_of.get(tuple(q))
            if c is None:
                c, e = U._class_of(q)
                if e:
                    return None, e
                cls_of[tuple(q)] = c
            up.append(q)
            if cat.is_a(c, "LayerCollector"):
                break
        chain[tuple(p)] = up
    return chain, None


@_tool
def rbx_ui_contrast(root: Any, route: str = "auto", min_ratio: float = 4.5, large_ratio: float = 3.0,
                    max_elements: int = 500) -> dict:
    "Roblox Studio: WCAG 2 contrast of every text element (TextLabel, TextButton, TextBox) under root against what is really behind it. Two routes, and each row says which it used. model: the text colour over the backgrounds up the tree to its ScreenGui - each GuiObject's BackgroundColor3 and BackgroundTransparency as styled (Instance:GetStyled, so a StyleSheet's rule counts, not the raw property; a CanvasGroup's GroupTransparency multiplied in), the element's own background included, TextTransparency blended in; what is under the lowest opaque layer is the 3D world, unknown, so it is judged over black and over white and the worse kept (overWorld), and an image under the text is named as uncertain. capture: the viewport captured once (StarterGui.ShowDevelopmentGui held on for it and put back; the Studio window rbx_launch started is restored if minimized), each element's rectangle read from the pixels - the background its most common colour, the text the 90th percentile by contrast of the colours that differ (glyph cores, not antialiased edges) - so whatever is drawn over or under it (a sibling panel, an image, the world) counts. Only a ScreenGui directly under StarterGui draws in an edit-mode capture, and one covered by another on top reads what covers it. route auto uses capture where it found text pixels and model elsewhere; capture forces it (an element with no text pixels fails); model never captures. Each row: path, text (first 40 characters), textSize, large (TextSize 24 or more, or 18.66 or more in a Bold, ExtraBold or Heavy FontFace; TextScaled uses the TextBounds height), required (large_ratio for large text, else min_ratio: WCAG AA 3 and 4.5), ratio, route, pass, and both readings. Elements not visible (Visible false up the tree, a disabled ScreenGui), with empty text or TextTransparency 1 are listed in skipped, not judged. ok is false when a text element fails, or when none was judged. max_elements 1-2000. Read only (ShowDevelopmentGui is put back)."
    if route not in ("auto", "capture", "model"):
        return _no("route is auto, capture or model")
    if not (V._num(min_ratio) and 1 <= min_ratio <= 21 and V._num(large_ratio) and 1 <= large_ratio <= 21):
        return _no("min_ratio and large_ratio are 1-21")
    if not _int(max_elements, 1, 2000):
        return _no("max_elements is 1-2000")
    cat, err = _cat()
    if err:
        return err
    parts, err = U._parts(root, "root")
    if err:
        return err
    rcls, err = U._class_of(parts)
    if err:
        return err
    _c, nodes = _tree(parts, depth=30, limit=max(4 * max_elements, 1000))
    cls_of = {tuple(parts): rcls}
    cls_of.update({tuple(p): c for p, c, _d in nodes})
    texts = [list(p) for p, c in cls_of.items() if c and cat.is_a(c, "GuiObject") and cat.find_member(c, "TextColor3")[1]
             and cat.find_member(c, "Text")[1]]
    if not texts:
        return {"ok": False, "root": _show(parts), "judged": 0,
                "error": "no text element at or under %s: nothing was judged" % _show(parts)}
    if len(texts) > max_elements:
        return _no("%d text elements under %s, more than max_elements %d" % (len(texts), _show(parts), max_elements),
                   refusedRule="too-many")
    _r_, dups = _indexed([(list(k), v, 0) for k, v in cls_of.items() if len(k) > len(parts)])
    if dups:
        return _no("siblings share a name under %s (%s): every element must be reachable by one path" % (
            _show(parts), ", ".join(dups[:8])), refusedRule="ambiguous")
    chain, err = _chain(cat, parts, texts, cls_of)
    if err:
        return err
    reads = {}
    for p in texts:
        c = cls_of[tuple(p)]
        reads[tuple(p)] = {"target": p, "props": list(TEXT_PROPS), "calls": _styled_calls(STYLED)}
    for up in chain.values():
        for q in up:
            if tuple(q) in reads:
                continue
            c = cls_of[tuple(q)]
            props, calls = [], []
            if cat.is_a(c, "GuiObject"):
                props = ["Visible", "BackgroundColor3", "BackgroundTransparency"]
                calls = _styled_calls(["BackgroundColor3", "BackgroundTransparency"])
                props += [x for x in ("Image", "ImageTransparency", "GroupTransparency") if cat.find_member(c, x)[1]]
            else:
                props = [x for x in ("Enabled", "IgnoreGuiInset") if cat.find_member(c, x)[1]]
            reads[tuple(q)] = {"target": q, "props": props, "calls": calls}
    keys = list(reads)
    rows, _u, err = _rows([reads[k] for k in keys])
    if err:
        return err
    got = {}
    for k, row in zip(keys, rows):
        if row.get("error"):
            return _no("%s could not be read: %s" % (_show(list(k)), row.get("error")))
        vals = {n: V.decode(w) for n, w in (row.get("values") or {}).items()}
        for i, c in enumerate(reads[k]["calls"]):
            sv = _ret(row, i)
            if sv is not None:
                vals[c["args"][0]] = sv
        got[k] = vals
    rows_out, skipped = [], []
    for p in texts:
        v = got[tuple(p)]
        up = chain[tuple(p)]
        why = None
        if not isinstance(v.get("Text"), str) or not v["Text"].strip():
            why = "empty text"
        elif V._num(v.get("TextTransparency")) and v["TextTransparency"] >= 0.99:
            why = "TextTransparency 1"
        elif v.get("Visible") is False or any(got[tuple(q)].get("Visible") is False for q in up):
            why = "Visible false up the tree"
        elif any(got[tuple(q)].get("Enabled") is False for q in up):
            why = "its ScreenGui is disabled"
        if why:
            skipped.append({"path": _show(p), "why": why})
            continue
        layers = []
        for q in reversed(up):
            a = got[tuple(q)]
            rgb = _rgb(a.get("BackgroundColor3"))
            if rgb is None:
                continue
            gt = a.get("GroupTransparency") if V._num(a.get("GroupTransparency")) else 0
            bt = a.get("BackgroundTransparency") if V._num(a.get("BackgroundTransparency")) else 0
            layers.append({"rgb": rgb, "transparency": 1 - (1 - bt) * (1 - gt),
                           "image": _show(q) if a.get("Image") and (a.get("ImageTransparency") or 0) < 0.99 else None})
        layers.append({"rgb": _rgb(v.get("BackgroundColor3")) or [1, 1, 1],
                       "transparency": v.get("BackgroundTransparency") if V._num(v.get("BackgroundTransparency")) else 1,
                       "image": None})
        model = model_contrast(_rgb(v.get("TextColor3")) or [0, 0, 0], v.get("TextTransparency") or 0, layers)
        font = v.get("FontFace") if isinstance(v.get("FontFace"), dict) else {}
        size = v.get("TextSize")
        tb = U._xy(v.get("TextBounds"))
        if v.get("TextScaled") and tb:
            size = tb[1]
        bold = str(font.get("weight")) in BOLD
        large = bool(V._num(size) and (size >= 24 or (bold and size >= 18.66)))
        top = up[-1] if up else None
        top_v = got.get(tuple(top), {}) if top else {}
        rows_out.append({"path": _show(p), "className": cls_of[tuple(p)], "text": v["Text"][:40], "textSize": size,
                         "bold": bold, "large": large, "required": large_ratio if large else min_ratio, "model": model,
                         "rect": U._rect(v), "screenGui": _show(top) if top else None,
                         "_inset": top_v.get("IgnoreGuiInset") is False,
                         "_capturable": bool(top) and len(top) == 2 and top[0] == "StarterGui"
                         and cls_of.get(tuple(top)) == "ScreenGui"})
    shot = None
    if route != "model" and any(r["_capturable"] for r in rows_out):
        shot = _contrast_capture([r for r in rows_out if r["_capturable"]])
    for r in rows_out:
        cap = r.pop("_capture", None)
        r.pop("_inset", None)
        capturable = r.pop("_capturable")
        if cap is not None:
            r["capture"] = cap
        if route == "capture" and cap is None:
            r.update(route="capture", ratio=None, why="no text pixels in the capture" if capturable else
                     "not drawn in an edit-mode capture (only a ScreenGui directly under StarterGui is)")
        elif cap is not None and route != "model":
            r.update(route="capture", ratio=cap["ratio"])
        else:
            r.update(route="model", ratio=r["model"]["ratio"])
        r["pass"] = r["ratio"] is not None and r["ratio"] + 1e-9 >= r["required"]
    failing = [{"path": r["path"], "ratio": r["ratio"], "required": r["required"], "route": r["route"]}
               for r in rows_out if not r["pass"]]
    out = {"ok": bool(rows_out) and not failing, "root": _show(parts), "judged": len(rows_out), "failing": failing,
           "elements": rows_out, "skipped": skipped, "route": route,
           "routes": {"capture": sum(1 for r in rows_out if r["route"] == "capture"),
                      "model": sum(1 for r in rows_out if r["route"] == "model")},
           "rule": "WCAG 2 AA: %g:1 for text, %g:1 for large text (24 px, or 18.66 px bold)" % (min_ratio, large_ratio)}
    if shot is not None:
        out["capture"] = shot
    if not rows_out:
        out["error"] = "no visible text element with text under %s: nothing was judged" % _show(parts)
    elif failing:
        out["error"] = "%d of %d text element(s) under the required contrast: %s" % (len(failing), len(rows_out), ", ".join(
            "%s %s:1 (needs %g)" % (f["path"], f["ratio"], f["required"]) for f in failing[:5]))
    return out


def _contrast_capture(rows):
    """One edit-mode capture read for each row's rectangle; sets row["_capture"]. -> the capture's summary."""
    from mif_roblox import domain_showcase as SH
    was, err = SH._dev_gui(True)
    if err:
        return {"ok": False, "error": "StarterGui.ShowDevelopmentGui: %s" % err.get("error")}
    try:
        vp = T.rbx_get_props("Workspace.Camera", ["ViewportSize"])
        vps = U._xy((vp.get("values") or {}).get("ViewportSize")) if vp.get("ok") else None
        inset = T._rbx("call", target=["GuiService"], method="GetGuiInset", args=[], argc=0, readOnly=True)
        tl = U._xy(V.decode((inset.get("returns") or [None])[0])) if inset.get("ok") else None
        tl = tl or [0, 0]
        with SH._Window() as win:
            shot = T.rbx_screenshot(max_width=4096, name="ui_contrast")
        if not shot.get("ok"):
            return {"ok": False, "error": shot.get("error"), "window": win.info()}
        try:
            with open(shot["file"], "rb") as fh:
                w, h, rgba = P.decode_rgba(fh.read())
        except (OSError, ValueError) as exc:
            return {"ok": False, "error": "the capture could not be read: %s" % exc}
    finally:
        if was is not True:
            SH._dev_gui(was)
    k = w / vps[0] if vps and vps[0] else 1.0
    for r in rows:
        rect = r.get("rect")
        if not rect or rect[2] <= 0 or rect[3] <= 0:
            continue
        dx, dy = (tl[0], tl[1]) if r.get("_inset") else (0, 0)
        r["_capture"] = capture_contrast(rgba, w, h, [(rect[0] + dx) * k, (rect[1] + dy) * k, rect[2] * k, rect[3] * k])
    return {"ok": True, "file": shot["file"], "width": w, "height": h, "viewport": vps, "scale": round(k, 4),
            "guiInset": tl, "route": shot.get("route")}


# ================================================================ rbx_ui_perf
LAYOUTS = ("UIListLayout", "UIGridLayout", "UITableLayout", "UIPageLayout", "UIFlexItem")
IMAGES = ("ImageLabel", "ImageButton")


def perf_findings(elements, huge_px=1024, hidden_min=20, max_depth=12):
    """The findings over rows [{path (list), className, depth, props}] in tree order (parents first). Pure, so the
    offline suite checks it without a Studio. -> dict."""
    by = {tuple(e["path"]): e for e in elements}
    kids = {}
    for e in elements:
        kids.setdefault(tuple(e["path"][:-1]), []).append(e)

    def desc(p):
        out = []
        for k in kids.get(p, []):
            out.append(k)
            out += desc(tuple(k["path"]))
        return out

    def ancestors(e):
        p = tuple(e["path"])
        while len(p) > 1:
            p = p[:-1]
            if p in by:
                yield by[p]
    counts = {}
    for e in elements:
        counts[e["className"]] = counts.get(e["className"], 0) + 1
    nested, huge, stacks, hidden, deep = [], [], [], [], []
    for e in elements:
        pr = e.get("props") or {}
        if pr.get("ClipsDescendants") is True:
            for a in ancestors(e):
                if (a.get("props") or {}).get("ClipsDescendants") is True:
                    nested.append({"path": ".".join(e["path"]), "clippedBy": ".".join(a["path"])})
                    break
                if a["className"] in ("ScreenGui", "SurfaceGui", "BillboardGui"):
                    break
        if e["className"] in IMAGES:
            sz = U._xy(pr.get("AbsoluteSize"))
            if sz and (sz[0] > huge_px or sz[1] > huge_px) and pr.get("Image"):
                huge.append({"path": ".".join(e["path"]), "absoluteSize": [_r(sz[0], 1), _r(sz[1], 1)],
                             "image": pr.get("Image")})
        mine = kids.get(tuple(e["path"]), [])
        st = [k for k in mine if k["className"] == "UIStroke"]
        gr = [k for k in mine if k["className"] == "UIGradient"]
        if len(st) > 1 or len(gr) > 1 or (st and gr and len(st) + len(gr) > 2):
            stacks.append({"path": ".".join(e["path"]), "uiStrokes": len(st), "uiGradients": len(gr)})
        if e.get("depth", 0) == max_depth + 1:
            below = desc(tuple(e["path"]))
            deep.append({"path": ".".join(e["path"]), "depth": e["depth"], "elementsPastLimit": 1 + len(below),
                         "deepest": max([e["depth"]] + [x.get("depth", 0) for x in below])})
        if pr.get("Visible") is False and not any((a.get("props") or {}).get("Visible") is False for a in ancestors(e)):
            d = desc(tuple(e["path"]))
            if len(d) >= hidden_min:
                hidden.append({"path": ".".join(e["path"]), "descendants": len(d),
                               "layouts": sum(1 for x in d if x["className"] in LAYOUTS),
                               "automaticSize": sum(1 for x in d if (x.get("props") or {}).get("AutomaticSize") not in
                                                    (None, "None")),
                               "textScaled": sum(1 for x in d if (x.get("props") or {}).get("TextScaled") is True)})
    return {"counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])), "nestedClips": nested, "hugeImages": huge,
            "strokeGradientStacks": stacks, "hiddenSubtrees": hidden, "deep": deep[:50],
            "maxDepth": max((e.get("depth", 0) for e in elements), default=0)}


@_tool
def rbx_ui_perf(root: Any, max_elements: int = 5000, huge_px: int = 1024, hidden_min: int = 20,
                max_depth: int = 12) -> dict:
    "Roblox Studio: what in a GUI tree costs frame time, from one read of it. root is a ScreenGui, any GUI element, or a container (StarterGui, PlayerGui-like folders). Answers counts (instances by class, GuiObjects, text elements, images, UIStroke and UIGradient totals, maxDepth) and the findings: nestedClips (a ClipsDescendants element inside another clipping one in the same ScreenGui: each clip is its own pass), hugeImages (an ImageLabel or ImageButton with an Image drawn wider or taller than huge_px on screen, by AbsoluteSize; the texture's own pixel size is not read), strokeGradientStacks (an element holding more than one UIStroke or UIGradient, or a stroke and a gradient past two together), hiddenSubtrees (a GuiObject with Visible false, its ancestors visible, holding hidden_min or more descendants, with the layouts, AutomaticSize and TextScaled elements inside it: a hidden screen stays in the layout tree - measured on 0.748, AbsoluteSize under a Visible false frame and under a disabled ScreenGui still follows a parent's resize when read - so a closed screen is better parented out or built on open) and deep (elements nested past max_depth). clean is true when there is no finding; ok is true when the tree was read (an empty tree fails). max_elements 1-20000, huge_px 64-8192, hidden_min 1-10000, max_depth 2-100. Read only."
    if not _int(max_elements, 1, 20000) or not _int(huge_px, 64, 8192) or not _int(hidden_min, 1, 10000) \
            or not _int(max_depth, 2, 100):
        return _no("max_elements 1-20000, huge_px 64-8192, hidden_min 1-10000, max_depth 2-100")
    cat, err = _cat()
    if err:
        return err
    parts, err = U._parts(root, "root")
    if err:
        return err
    rcls, err = U._class_of(parts)
    if err:
        return err
    _c, nodes = _tree(parts, depth=100, limit=max_elements)
    allnodes = ([(list(parts), rcls, 0)] if any(cat.is_a(rcls, b) for b in UI_BASES) else []) + \
        [(p, c, d) for p, c, d in nodes if c and any(cat.is_a(c, b) for b in UI_BASES)]
    if not allnodes:
        return {"ok": False, "root": _show(parts), "elements": 0, "error": "no GUI element at or under %s: nothing was read"
                % _show(parts)}
    reach, dups = _indexed(allnodes)
    items, order, used = [], [], set()
    for p, c, d in allnodes:
        key = tuple(p)
        r = reach.get(key)
        if r is None:
            n = 1
            while key + (n,) in used:
                n += 1
            key = key + (n,)
            r = reach.get(key, list(p))
        used.add(key)
        want = []
        if cat.is_a(c, "GuiObject"):
            want = ["Visible", "ClipsDescendants", "AutomaticSize"]
            want += [x for x in ("TextScaled",) if cat.find_member(c, x)[1]]
            if c in IMAGES:
                want += ["AbsoluteSize", "Image"]
        elif cat.find_member(c, "Enabled")[1] and cat.is_a(c, "LayerCollector"):
            want = ["Enabled"]
        items.append({"target": r, "props": want})
        order.append((r, c, d))
    rows, unreadable, err = _rows([it for it in items])
    if err:
        return err
    elements, failed = [], []
    for (r, c, d), row in zip(order, rows):
        if row.get("error"):
            failed.append({"path": _show(r), "error": row.get("error")})
            continue
        elements.append({"path": [str(x) for x in r], "className": c, "depth": d,
                         "props": {k: V.decode(w) for k, w in (row.get("values") or {}).items()}})
    f = perf_findings(elements, huge_px, hidden_min, max_depth)
    n_find = sum(len(f[k]) for k in ("nestedClips", "hugeImages", "strokeGradientStacks", "hiddenSubtrees", "deep"))
    gui = sum(1 for e in elements if cat.is_a(e["className"], "GuiObject"))
    out = {"ok": not failed, "root": _show(parts), "elements": len(elements), "guiObjects": gui,
           "textElements": sum(1 for e in elements if cat.find_member(e["className"], "TextColor3")[1]
                               and cat.is_a(e["className"], "GuiObject")),
           "images": sum(1 for e in elements if e["className"] in IMAGES),
           "uiStrokes": f["counts"].get("UIStroke", 0), "uiGradients": f["counts"].get("UIGradient", 0),
           "duplicateNames": dups, "clean": n_find == 0, "findings": n_find}
    out.update(f)
    if failed:
        out.update(failed=failed[:20], error="%d element(s) could not be read" % len(failed))
    return out


# ================================================================ rbx_chat_setup
CHAT_CONFIGS = {"window": "ChatWindowConfiguration", "input_bar": "ChatInputBarConfiguration",
                "bubble": "BubbleChatConfiguration", "tabs": "ChannelTabsConfiguration"}
CHAT_SKIP = {"Archivable", "Capabilities", "Sandboxed", "Name", "Parent"}
TOUCH_SCRIPT = "MifTouchChat"
TOUCH_PARENT = ["StarterPlayer", "StarterPlayerScripts"]
TOUCH_MARK = "-- MifBridge touch chat (rbx_chat_setup):"
TOUCH_DEFAULT = {"WidthScale": 0.45, "HeightScale": 0.5, "HorizontalAlignment": "Center", "VerticalAlignment": "Bottom"}
# The touch-chat rule: on a touch screen the chat window goes where the HUD is not - bottom centre, about
# 0.45 x 0.5 of the screen - and hides while a full-screen game UI shows; desktop is left alone. ChatWindowConfiguration
# has one placement for every device, so the touch placement is a LocalScript's.
TOUCH_SOURCE = TOUCH_MARK + r''' generated, replaced whole when it runs again. On a touch screen with no keyboard the
-- chat window moves where the HUD is not and hides while a ScreenGui marked full screen (attribute MifFullScreen true)
-- is enabled; desktop keeps the place's own ChatWindowConfiguration.
local UserInputService = game:GetService("UserInputService")
local TextChatService = game:GetService("TextChatService")
local Players = game:GetService("Players")
if not UserInputService.TouchEnabled or UserInputService.KeyboardEnabled then
	return
end
local window = TextChatService:FindFirstChildOfClass("ChatWindowConfiguration")
if window == nil then
	return
end
window.WidthScale = %(width)s
window.HeightScale = %(height)s
window.HorizontalAlignment = Enum.HorizontalAlignment.%(halign)s
window.VerticalAlignment = Enum.VerticalAlignment.%(valign)s
local playerGui = Players.LocalPlayer:WaitForChild("PlayerGui")
local function refresh()
	local covered = false
	for _, gui in ipairs(playerGui:GetChildren()) do
		if gui:IsA("ScreenGui") and gui.Enabled and gui:GetAttribute("MifFullScreen") == true then
			covered = true
		end
	end
	window.Enabled = not covered
end
local function watch(gui)
	if gui:IsA("ScreenGui") then
		gui:GetPropertyChangedSignal("Enabled"):Connect(refresh)
		gui:GetAttributeChangedSignal("MifFullScreen"):Connect(refresh)
	end
end
for _, gui in ipairs(playerGui:GetChildren()) do
	watch(gui)
end
playerGui.ChildAdded:Connect(function(gui)
	watch(gui)
	refresh()
end)
playerGui.ChildRemoved:Connect(refresh)
refresh()
'''


def touch_source(o):
    """The touch-chat LocalScript's source for options o, or (None, why)."""
    o = dict(TOUCH_DEFAULT, **(o or {}))
    extra = sorted(set(o) - set(TOUCH_DEFAULT))
    if extra:
        return None, "touch_window takes %s; unknown: %s" % (sorted(TOUCH_DEFAULT), extra)
    if not all(V._num(o[k]) and 0.05 <= o[k] <= 1 for k in ("WidthScale", "HeightScale")):
        return None, "touch_window WidthScale and HeightScale are 0.05-1"
    if o["HorizontalAlignment"] not in ("Left", "Center", "Right") or o["VerticalAlignment"] not in ("Top", "Center", "Bottom"):
        return None, "touch_window HorizontalAlignment is Left, Center or Right; VerticalAlignment Top, Center or Bottom"
    return TOUCH_SOURCE % {"width": _r(o["WidthScale"], 4), "height": _r(o["HeightScale"], 4),
                           "halign": o["HorizontalAlignment"], "valign": o["VerticalAlignment"]}, None


def _chat_props(cat, cls):
    return [n for n in _export_props(cat, cls) if n not in CHAT_SKIP]


def _chat_read(cat):
    """TextChatService's state: its own properties, each configuration's, every TextChannel and TextChatCommand under
    it with theirs, and the touch script. -> (state, failure)."""
    _c, nodes = _tree(["TextChatService"], depth=6, limit=2000)
    configs = {k: None for k in CHAT_CONFIGS}
    channels, commands = [], []
    for p, c, _d in nodes:
        for k, cls in CHAT_CONFIGS.items():
            if c == cls and len(p) == 2 and configs[k] is None:
                configs[k] = p
        if c == "TextChannel":
            channels.append(p)
        elif c == "TextChatCommand":
            commands.append(p)
    items = [{"target": ["TextChatService"], "props": _chat_props(cat, "TextChatService")}]
    items += [{"target": p, "props": _chat_props(cat, CHAT_CONFIGS[k])} for k, p in configs.items() if p]
    items += [{"target": p, "props": _chat_props(cat, "TextChannel")} for p in channels]
    items += [{"target": p, "props": _chat_props(cat, "TextChatCommand")} for p in commands]
    rows, _u, err = _rows(items)
    if err:
        return None, err
    vals = [{k: V.decode(w) for k, w in (r.get("values") or {}).items()} if not r.get("error") else {"error": r["error"]}
            for r in rows]
    i = 0
    state = {"service": vals[0]}
    i = 1
    state["configs"] = {}
    for k, p in configs.items():
        if p:
            state["configs"][k] = {"path": _show(p), "className": CHAT_CONFIGS[k], "props": vals[i]}
            i += 1
        else:
            state["configs"][k] = None
    state["channels"] = [{"path": _show(p), "props": vals[i + j]} for j, p in enumerate(channels)]
    i += len(channels)
    state["commands"] = [{"path": _show(p), "props": vals[i + j]} for j, p in enumerate(commands)]
    tp = TOUCH_PARENT + [TOUCH_SCRIPT]
    if U._exists(tp):
        sr = T.rbx_script_read(tp)
        src = sr.get("source") if sr.get("ok") else None
        state["touchScript"] = {"path": _show(tp), "ours": isinstance(src, str) and src.startswith(TOUCH_MARK),
                                "sha256": sr.get("sha256")}
    else:
        state["touchScript"] = None
    return state, None


@_tool
def rbx_chat_setup(action: str = "set", service: dict = None, channels: list = None, commands: list = None,
                   window: dict = None, input_bar: dict = None, bubble: dict = None, tabs: dict = None,
                   touch_window: Any = None) -> dict:
    "Roblox Studio: TextChatService set up and read back. action read answers TextChatService's properties, each configuration's (ChatWindowConfiguration, ChatInputBarConfiguration, BubbleChatConfiguration, ChannelTabsConfiguration), every TextChannel and TextChatCommand under it with theirs, and the touch script. action set (the default), in ONE undo recording: service TextChatService properties (CreateDefaultTextChannels, CreateDefaultCommands...; ChatVersion's write is RobloxScriptSecurity and is refused); channels [{name, parent?, props?}] TextChannels (parent default TextChatService; one already there is updated, not duplicated); commands [{name, PrimaryAlias, SecondaryAlias?, AutocompleteVisible?, Enabled?, parent?}] TextChatCommands (a new one needs PrimaryAlias; a game connects its Triggered in a script); window, input_bar, bubble and tabs {property: value} on the configuration objects Studio keeps under TextChatService (they cannot be made: NotCreatable). touch_window applies the touch-chat rule: true or {WidthScale, HeightScale, HorizontalAlignment, VerticalAlignment} (default 0.45, 0.5, Center, Bottom) writes the LocalScript StarterPlayer.StarterPlayerScripts.MifTouchChat from a fixed template - on a touch screen with no keyboard it moves the chat window there and hides it while a ScreenGui with attribute MifFullScreen true is enabled; desktop keeps the place's own placement, since ChatWindowConfiguration has one placement for every device. A script of that name this tool did not write is refused; false removes ours. Every property is checked against the catalog before anything is sent. Read back: every property of every object written, each channel and command by path and class, the touch script's source by sha256."
    if action not in ("set", "read"):
        return _no("action is set or read")
    cat, err = _cat()
    if err:
        return err
    if action == "read":
        state, err = _chat_read(cat)
        if err:
            return err
        return dict(state, ok=True)
    if all(x is None for x in (service, channels, commands, window, input_bar, bubble, tabs, touch_window)):
        return _no("nothing to set: give service, channels, commands, window, input_bar, bubble, tabs or touch_window")
    _c, nodes = _tree(["TextChatService"], depth=6, limit=2000)
    have = {tuple(p): c for p, c, _d in nodes}
    plan, problems = [], []                 # (kind, path, className, wire, create?)

    def enc(cls, props, where):
        if not props:
            return {}
        if not isinstance(props, dict):
            problems.append("%s: props is an object" % where)
            return None
        w, e = T._encode_props(cat, cls, props)
        if e:
            problems.append("%s: %s" % (where, e.get("error")))
            return None
        return w
    if service is not None:
        w = enc("TextChatService", service, "service")
        if w:
            plan.append(("service", ["TextChatService"], "TextChatService", w, False))
    for key, props in (("window", window), ("input_bar", input_bar), ("bubble", bubble), ("tabs", tabs)):
        if props is None:
            continue
        cls = CHAT_CONFIGS[key]
        at = next((list(p) for p, c in have.items() if c == cls and len(p) == 2), None)
        if at is None:
            problems.append("%s: TextChatService holds no %s (NotCreatable: Studio makes it)" % (key, cls))
            continue
        w = enc(cls, props, key)
        if w:
            plan.append((key, at, cls, w, False))
    for kind, cls, lst in (("channel", "TextChannel", channels), ("command", "TextChatCommand", commands)):
        if lst is None:
            continue
        if not isinstance(lst, list):
            problems.append("%ss is a list" % kind)
            continue
        names = set()
        for i, it in enumerate(lst):
            where = "%ss[%d]" % (kind, i)
            if not isinstance(it, dict) or not isinstance(it.get("name"), str) or not it["name"] or "." in it["name"]:
                problems.append("%s: {name, ...} with a name without a dot" % where)
                continue
            par, e = U._parts(it.get("parent", "TextChatService"), where + ".parent")
            if e:
                problems.append(e["error"])
                continue
            props = dict(it.get("props") or {}) if kind == "channel" else {k: v for k, v in it.items()
                                                                          if k not in ("name", "parent")}
            if kind == "channel" and set(it) - {"name", "parent", "props"}:
                problems.append("%s: a channel is {name, parent?, props?}" % where)
                continue
            path = par + [it["name"]]
            if tuple(path) in names:
                problems.append("%s: %s is named twice" % (where, _show(path)))
                continue
            names.add(tuple(path))
            exists = U._exists(path)
            if exists:
                ec, _e = U._class_of(path)
                if ec != cls:
                    problems.append("%s: %s is a %s, not a %s" % (where, _show(path), ec, cls))
                    continue
            elif kind == "command" and not props.get("PrimaryAlias"):
                problems.append("%s: a new command needs PrimaryAlias (\"/name\")" % where)
                continue
            elif not U._exists(par):
                problems.append("%s: the parent %s does not exist" % (where, _show(par)))
                continue
            w = enc(cls, props, where)
            if w is None:
                continue
            plan.append((kind, path, cls, w, not exists))
    script = None
    tp = TOUCH_PARENT + [TOUCH_SCRIPT]
    if touch_window is not None:
        there = U._exists(tp)
        ours = None
        if there:
            sr = T.rbx_script_read(tp)
            ours = sr.get("ok") and isinstance(sr.get("source"), str) and sr["source"].startswith(TOUCH_MARK)
            if not ours:
                problems.append("touch_window: %s is there and MifBridge did not write it: remove it with rbx_destroy "
                                "first" % _show(tp))
        if touch_window is False:
            script = ("remove", there) if there and ours else None
        else:
            src, why = touch_source(touch_window if isinstance(touch_window, dict) else None)
            if why or not (touch_window is True or isinstance(touch_window, dict)):
                problems.append(why or "touch_window is true, false or {WidthScale, HeightScale, HorizontalAlignment, "
                                       "VerticalAlignment}")
            else:
                from mif_roblox import luau_syntax as LS
                bad = LS.refusal(_show(tp), src)
                if bad:
                    problems.append("touch_window: the template does not compile: %s" % bad.get("error"))
                script = ("write", there, src)
    if problems:
        return _no("%d problem(s), nothing was sent: %s" % (len(problems), "; ".join(problems[:8])), problems=problems)
    if not plan and script is None:
        return _no("nothing to change", refusedRule="no-op")
    with U._Group("MifBridge chat setup") as g:
        if not g.open:
            return g.refused()
        for kind, path, cls, w, create in plan:
            if create:
                r = T._rbx("create", parent=path[:-1], className=cls, name=path[-1], props=w, tags=[])
            else:
                r = T._rbx("set_props", target=path, props=w) if w else {"ok": True}
            if not r.get("ok"):
                return _no("%s %s: %s" % (kind, _show(path), r.get("error")), cancelled=g.cancel(), step=kind)
        if script is not None:
            if script[1]:
                d = T._rbx("destroy", target=tp)
                if not d.get("ok"):
                    return _no("the old touch script could not be removed: %s" % d.get("error"), cancelled=g.cancel())
            if script[0] == "write":
                r = T._rbx("create", parent=TOUCH_PARENT, className="LocalScript", name=TOUCH_SCRIPT,
                           props={"Source": script[2]}, tags=[])
                if not r.get("ok"):
                    return _no("the touch script could not be made: %s" % r.get("error"), cancelled=g.cancel())
        end = g.end(True)
        if not (end or {}).get("ok"):
            return _no("the recording could not be committed: %s" % (end or {}).get("error"))
    # read back
    rows, _u, err = _rows([{"target": path, "props": sorted(w)} for _k, path, _c, w, _cr in plan if w] or [])
    if err:
        return dict(err, ok=False, error="the read-back failed: %s" % err.get("error"))
    wrote, bad = [], []
    for (kind, path, cls, w, create), row in zip([x for x in plan if x[3]], rows):
        okv, mism = T._judge(w, row.get("values") or {})
        c2 = row.get("className")
        wrote.append({"kind": kind, "path": _show(path), "className": cls, "made": create,
                      "props": {k: V.decode(x) for k, x in w.items()}, "verified": okv and (c2 in (None, cls))})
        if not okv:
            bad.append({"path": _show(path), "mismatch": mism})
    for kind, path, cls, w, create in plan:
        if not w:
            c2, _e = U._class_of(path)
            wrote.append({"kind": kind, "path": _show(path), "className": cls, "made": create, "verified": c2 == cls})
            if c2 != cls:
                bad.append({"path": _show(path), "error": "not found as a %s" % cls})
    out = {"ok": not bad, "verified": not bad, "wrote": wrote, "undoSteps": 1}
    if script is not None:
        if script[0] == "write":
            sr = T.rbx_script_read(tp)
            sha = hashlib.sha256(script[2].encode("utf-8")).hexdigest()
            out["touchScript"] = {"path": _show(tp), "sha256": sr.get("sha256"), "verified": sr.get("sha256") == sha,
                                  "replaced": bool(script[1])}
            if sr.get("sha256") != sha:
                bad.append({"path": _show(tp), "error": "the touch script's source reads back otherwise"})
        else:
            gone = not U._exists(tp)
            out["touchScript"] = {"path": _show(tp), "removed": gone}
            if not gone:
                bad.append({"path": _show(tp), "error": "the touch script is still there"})
    if bad:
        out.update(ok=False, verified=False, mismatch=bad, error="%d object(s) read back otherwise: %s" % (
            len(bad), ", ".join(b["path"] for b in bad[:5])))
    return out


# ================================================================ rbx_icon_atlas (offline) and rbx_sprite_sheet
def _p2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def shelf_pack(sizes, width):
    """Shelf-pack boxes [(w, h)] (already padded) into a strip of width, tallest first. -> ({i: (x, y)}, height) or
    (None, None) when one box is wider than the strip."""
    if any(w > width for w, _h in sizes):
        return None, None
    order = sorted(range(len(sizes)), key=lambda i: (-sizes[i][1], -sizes[i][0], i))
    x = y = shelf = 0
    at = {}
    for i in order:
        w, h = sizes[i]
        if x + w > width:
            x, y, shelf = 0, y + shelf, 0
        at[i] = (x, y)
        x += w
        shelf = max(shelf, h)
    return at, y + shelf


def pack(sizes, max_size=2048, power_of_two=False):
    """The smallest sheet (by area, then the squarer) the boxes shelf-pack into, width and height at most max_size
    (each a power of two with power_of_two). -> (width, height, {i: (x, y)}) or None."""
    if not sizes:
        return None
    widest = max(w for w, _h in sizes)
    cands = sorted({_p2(widest) * (2 ** k) for k in range(12) if _p2(widest) * (2 ** k) <= max_size}) if power_of_two \
        else sorted(set(range(widest, max_size + 1, 4)) | {widest})
    best = None
    for W in cands:
        at, H = shelf_pack(sizes, W)
        if at is None:
            continue
        H = _p2(H) if power_of_two else H
        if H > max_size:
            continue
        key = (W * H, abs(W - H))
        if best is None or key < best[0]:
            best = (key, W, H, at)
    return None if best is None else (best[1], best[2], best[3])


def compose(images, W, H, at, pad, extrude=True):
    """RGBA bytes of a W x H sheet with each image (w, h, rgba) at at[i] + pad; with extrude the padding ring copies
    the image's edge pixels outward, so filtering at a rect's edge never reads a neighbour."""
    out = bytearray(W * H * 4)
    for i, (w, h, rgba) in enumerate(images):
        ox, oy = at[i][0] + pad, at[i][1] + pad
        for y in range(h):
            out[((oy + y) * W + ox) * 4:((oy + y) * W + ox + w) * 4] = rgba[y * w * 4:(y + 1) * w * 4]
        if extrude and pad:
            for y in range(-pad, h + pad):
                sy = min(max(y, 0), h - 1)
                for x in range(-pad, w + pad):
                    if 0 <= x < w and 0 <= y < h:
                        continue
                    sx = min(max(x, 0), w - 1)
                    d = ((oy + y) * W + ox + x) * 4
                    s_ = (sy * w + sx) * 4
                    out[d:d + 4] = rgba[s_:s_ + 4]
    return bytes(out)


@_tool
def rbx_icon_atlas(out_dir: str, files: list = None, folder: str = None, name: str = "icons", padding: int = 2,
                   extrude: bool = True, max_size: int = 2048, power_of_two: bool = False) -> dict:
    "Roblox: pack icon PNGs into one sheet offline, with a manifest of where each landed - for one upload instead of one per icon, and for rbx_sprite_sheet to slice back. files is a list of PNG paths, or folder takes every .png in it (not its subfolders); each icon is named by its file name without .png (two with one name are refused). 8-bit RGB or RGBA, not interlaced (MifBridge's PNG reader; another is refused by name). The icons are shelf-packed tallest first into the smallest sheet by area (then the squarer) no wider or taller than max_size (64-4096; power_of_two true keeps both sides powers of two), each with padding pixels (0-16) round it; extrude true fills that ring with the icon's own edge pixels so a filtered edge never picks up a neighbour. Writes <out_dir>/<name>.png and <name>.json: {image, size, padding, extrude, icons {name: {x, y, w, h, file, sha256}}, assets [{file, displayName, assetType Decal}]} - the assets list is the manifest rbx_asset_upload_batch reads (it keeps the other keys when it writes the asset ids back), and rbx_sprite_sheet takes the manifest as it is. Read back: the PNG decoded again and every icon's pixels compared with its source, and the JSON read back. Nothing reaches Studio or Roblox."
    if (files is None) == (folder is None):
        return _no("give files (a list of PNG paths) or folder, one of them")
    if not isinstance(name, str) or not re.match(r"^[A-Za-z0-9_\-]{1,50}$", name):
        return _no("name is 1-50 letters, digits, _ or -")
    if not _int(padding, 0, 16) or not _int(max_size, 64, 4096):
        return _no("padding is 0-16 and max_size 64-4096")
    if not isinstance(extrude, bool) or not isinstance(power_of_two, bool):
        return _no("extrude and power_of_two are true or false")
    if not isinstance(out_dir, str) or not out_dir:
        return _no("out_dir is a folder path")
    if folder is not None:
        if not isinstance(folder, str) or not os.path.isdir(folder):
            return _no("folder is an existing folder: %r" % (folder,))
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".png"))
        if not files:
            return _no("no .png in %s: nothing was packed" % folder)
    if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
        return _no("files is a non-empty list of PNG paths")
    if len(files) > 1024:
        return _no("at most 1024 icons a sheet, got %d" % len(files))
    names, images, bad = [], [], []
    for f in files:
        n = os.path.splitext(os.path.basename(f))[0]
        if n in names:
            bad.append("%s: an icon named %s is already in the list" % (f, n))
            continue
        try:
            with open(f, "rb") as fh:
                blob = fh.read()
            w, h, rgba = P.decode_rgba(blob)
        except (OSError, ValueError) as exc:
            bad.append("%s: %s" % (f, exc))
            continue
        if w == 0 or h == 0:
            bad.append("%s: an empty image" % f)
            continue
        names.append(n)
        images.append((w, h, rgba, os.path.abspath(f), hashlib.sha256(blob).hexdigest()))
    if bad:
        return _no("%d file(s) refused, nothing was written: %s" % (len(bad), "; ".join(bad[:6])), refused=bad)
    sizes = [(w + 2 * padding, h + 2 * padding) for w, h, _r, _f, _s in images]
    packed = pack(sizes, max_size, power_of_two)
    if packed is None:
        return _no("the %d icons do not fit a %d x %d sheet: raise max_size or split them" % (len(images), max_size, max_size),
                   refusedRule="too-big")
    W, H, at = packed
    sheet = compose([(w, h, rgba) for w, h, rgba, _f, _s in images], W, H, at, padding, extrude)
    icons = {}
    for i, (n, (w, h, _rgba, f, sha)) in enumerate(zip(names, images)):
        icons[n] = {"x": at[i][0] + padding, "y": at[i][1] + padding, "w": w, "h": h, "file": f, "sha256": sha}
    try:
        os.makedirs(out_dir, exist_ok=True)
        png_path = os.path.join(out_dir, name + ".png")
        json_path = os.path.join(out_dir, name + ".json")
        blob = P.encode_rgba(W, H, sheet)
        with open(png_path, "wb") as fh:
            fh.write(blob)
        doc = {"image": name + ".png", "size": [W, H], "padding": padding, "extrude": extrude, "icons": icons,
               "assets": [{"file": name + ".png", "displayName": name, "assetType": "Decal"}]}
        with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=1)
        with open(png_path, "rb") as fh:
            bw, bh, back = P.decode_rgba(fh.read())
        with open(json_path, encoding="utf-8") as fh:
            jback = json.load(fh)
    except (OSError, ValueError) as exc:
        return _no("the sheet could not be written: %s" % exc)
    wrong = []
    for n, (w, h, rgba, _f, _s) in zip(names, images):
        r = icons[n]
        for y in range(h):
            if back[((r["y"] + y) * bw + r["x"]) * 4:((r["y"] + y) * bw + r["x"] + w) * 4] != rgba[y * w * 4:(y + 1) * w * 4]:
                wrong.append(n)
                break
    used = sum(w * h for w, h, _r, _f, _s in images)
    out = {"ok": not wrong and (bw, bh) == (W, H) and jback == doc, "image": os.path.abspath(png_path),
           "manifest": os.path.abspath(json_path), "size": [W, H], "icons": len(icons), "fill": round(used / float(W * H), 3),
           "padding": padding, "extrude": extrude, "rects": {n: [r["x"], r["y"], r["w"], r["h"]] for n, r in icons.items()},
           "verified": not wrong, "bytes": len(blob)}
    if wrong:
        out["error"] = "the written sheet holds other pixels for %s" % ", ".join(wrong[:10])
    elif not out["ok"]:
        out["error"] = "the sheet or manifest reads back otherwise"
    return out


ANIMATOR = "SpriteAnimator"
ANIMATOR_SOURCE = r'''-- MifBridge sprite animator (rbx_sprite_sheet): generated. Steps the parent ImageLabel through its sheet's frames.
local label = script.Parent
local FRAMES = { %(frames)s }
local FPS = %(fps)s
local LOOP = %(loop)s
local i = 1
while true do
	local f = FRAMES[i]
	label.ImageRectOffset = Vector2.new(f[1], f[2])
	label.ImageRectSize = Vector2.new(f[3], f[4])
	task.wait(1 / FPS)
	i += 1
	if i > #FRAMES then
		if not LOOP then
			break
		end
		i = 1
	end
end
'''


def sprite_frames(sheet_size=None, grid=None, frame_size=None, count=None, spacing=0, margin=0, manifest=None):
    """The frames of a sheet as [{name, offset [x, y], size [w, h]}], or (None, why). From a rbx_icon_atlas manifest
    (its icons, by name), or from a grid over sheet_size [W, H]: grid [columns, rows] or frame_size [w, h], spacing
    between frames and margin round the sheet, read left to right then down, the first count of them."""
    if manifest is not None:
        icons = manifest.get("icons") if isinstance(manifest, dict) else None
        size = manifest.get("size") if isinstance(manifest, dict) else None
        if not isinstance(icons, dict) or not icons or not (isinstance(size, list) and len(size) == 2):
            return None, None, "the manifest is rbx_icon_atlas's {size, icons {name: {x, y, w, h}}}"
        out = []
        for n in sorted(icons):
            r = icons[n]
            if not all(_int(r.get(k), 0, 65536) for k in ("x", "y", "w", "h")):
                return None, None, "the manifest's icon %s has no whole x, y, w, h" % n
            out.append({"name": n, "offset": [r["x"], r["y"]], "size": [r["w"], r["h"]]})
        frames, W, H = out, size[0], size[1]
    else:
        if not (isinstance(sheet_size, list) and len(sheet_size) == 2 and all(_int(x, 1, 65536) for x in sheet_size)):
            return None, None, "sheet_size is [width, height] in pixels (the sheet image's own size)"
        if not _int(spacing, 0, 4096) or not _int(margin, 0, 4096):
            return None, None, "spacing and margin are whole pixels, 0 or more"
        W, H = sheet_size
        if (grid is None) == (frame_size is None):
            return None, None, "give grid [columns, rows] or frame_size [w, h], one of them"
        if grid is not None:
            if not (isinstance(grid, list) and len(grid) == 2 and all(_int(x, 1, 1024) for x in grid)):
                return None, None, "grid is [columns, rows]"
            cols, rows = grid
            fw = (W - 2 * margin - (cols - 1) * spacing) / float(cols)
            fh = (H - 2 * margin - (rows - 1) * spacing) / float(rows)
            if fw != int(fw) or fh != int(fh) or fw < 1 or fh < 1:
                return None, None, ("a %d x %d grid over %d x %d (margin %d, spacing %d) gives %.3g x %.3g pixel frames: "
                                    "not whole pixels; check sheet_size or give frame_size" % (cols, rows, W, H, margin,
                                                                                               spacing, fw, fh))
            fw, fh = int(fw), int(fh)
        else:
            if not (isinstance(frame_size, list) and len(frame_size) == 2 and all(_int(x, 1, 65536) for x in frame_size)):
                return None, None, "frame_size is [w, h] in pixels"
            fw, fh = frame_size
            cols = (W - 2 * margin + spacing) // (fw + spacing)
            rows = (H - 2 * margin + spacing) // (fh + spacing)
            if cols < 1 or rows < 1:
                return None, None, "a %d x %d frame does not fit the %d x %d sheet" % (fw, fh, W, H)
        frames = []
        for r in range(rows):
            for c in range(cols):
                frames.append({"name": "Frame%03d" % (len(frames) + 1),
                               "offset": [margin + c * (fw + spacing), margin + r * (fh + spacing)], "size": [fw, fh]})
        if count is not None:
            if not _int(count, 1, len(frames)):
                return None, None, "count is 1-%d (the frames the grid holds)" % len(frames)
            frames = frames[:count]
    outside = [f["name"] for f in frames if f["offset"][0] + f["size"][0] > W or f["offset"][1] + f["size"][1] > H]
    if outside:
        return None, None, "frames past the sheet's %d x %d edge: %s" % (W, H, ", ".join(outside[:8]))
    return frames, [W, H], None


@_tool
def rbx_sprite_sheet(parent: Any, image: str = None, sheet_size: list = None, grid: list = None, frame_size: list = None,
                     count: int = None, spacing: int = 0, margin: int = 0, manifest: Any = None, mode: str = "grid",
                     name: str = "Sprites", cell: list = None, fps: float = 12, loop: bool = True,
                     replace: bool = False) -> dict:
    "Roblox Studio: slice a sprite sheet into frames by ImageRectOffset and ImageRectSize and build them as UI, in ONE undo recording under parent (a ScreenGui or other GUI element). The frames come from a grid over sheet_size [W, H] (the image's own pixel size): grid [columns, rows] (frames must come out whole pixels) or frame_size [w, h], with spacing between frames and margin round the sheet, read left to right then down, the first count of them; or from manifest (rbx_icon_atlas's .json, or the object it holds), one frame per icon by name, with its sheet size. image is the sheet's content id (rbxassetid://...); with a manifest whose assets entry rbx_asset_upload_batch filled, its imageId is used when image is not given (a Decal's own id draws nothing). A frame past the sheet's edge is refused before anything is made. mode grid: a Frame name holding a UIGridLayout and one ImageLabel per frame (named Frame001... or by icon), at most 98; mode animated: one ImageLabel name showing the first frame, with a LocalScript SpriteAnimator inside it stepping through the frames at fps (1-60), looping unless loop is false (it runs where LocalScripts run: in a player's PlayerGui). cell [w, h] is each label's size in pixels (default the frame's). Read back: every element by path and class and each one's Image, ImageRectOffset and ImageRectSize. A root already there is refused unless replace is true."
    if mode not in ("grid", "animated"):
        return _no("mode is grid or animated")
    if not isinstance(name, str) or not name or "." in name:
        return _no("name is a non-empty name without a dot")
    if not isinstance(replace, bool) or not isinstance(loop, bool):
        return _no("replace and loop are true or false")
    if not (V._num(fps) and 1 <= fps <= 60):
        return _no("fps is 1-60")
    man = None
    if manifest is not None:
        man, err = _load_spec(manifest, "manifest") if isinstance(manifest, str) else (manifest, None)
        if err:
            return err
        if not isinstance(man, dict):
            return _no("manifest is rbx_icon_atlas's .json or the object it holds")
    frames, size, why = sprite_frames(sheet_size, grid, frame_size, count, spacing, margin, man)
    if why:
        return _no(why)
    if image is None and man is not None:
        a = (man.get("assets") or [{}])[0] if isinstance(man.get("assets"), list) else {}
        if a.get("imageId"):
            image = "rbxassetid://%s" % a["imageId"]
        elif a.get("assetId"):
            return _no("the manifest holds the Decal's id %s but no imageId: an ImageLabel draws the image inside a Decal, "
                       "not the Decal; pass image (rbx_asset_upload answers imageId)" % a["assetId"])
    if not isinstance(image, str) or not image:
        return _no("image is the sheet's content id (rbxassetid://...); a local PNG is shown with rbx_image_preview")
    if cell is not None and not (isinstance(cell, list) and len(cell) == 2 and all(_int(x, 1, 4096) for x in cell)):
        return _no("cell is [w, h] in pixels")
    fw, fh = (cell or frames[0]["size"])
    if mode == "grid":
        if len(frames) > U.MAX_TREE - 2:
            return _no("%d frames: one recording makes at most %d labels in grid mode" % (len(frames), U.MAX_TREE - 2),
                       refusedRule="too-many")
        names = [f["name"] for f in frames]
        if len(set(names)) != len(names) or any("." in n for n in names):
            return _no("frame names repeat or hold a dot")
        cols = max(1, min(len(frames), int(math.ceil(math.sqrt(len(frames))))))
        rows_ = -(-len(frames) // cols)
        spec = {"class": "Frame", "name": name,
                "props": {"Size": [0, cols * (fw + 4) - 4, 0, rows_ * (fh + 4) - 4], "BackgroundTransparency": 1},
                "children": [{"class": "UIGridLayout", "props": {"CellSize": [0, fw, 0, fh], "CellPadding": [0, 4, 0, 4],
                                                                 "SortOrder": "LayoutOrder"}}]
                + [{"class": "ImageLabel", "name": f["name"],
                    "props": {"Image": image, "ImageRectOffset": f["offset"], "ImageRectSize": f["size"],
                              "BackgroundTransparency": 1, "LayoutOrder": i, "Size": [0, fw, 0, fh]}}
                   for i, f in enumerate(frames)]}
        allowed = UI_BASES
    else:
        if len(frames) > 2000:
            return _no("at most 2000 frames in one animator")
        src = ANIMATOR_SOURCE % {"frames": ", ".join("{ %d, %d, %d, %d }" % (f["offset"][0], f["offset"][1], f["size"][0],
                                                                            f["size"][1]) for f in frames),
                                 "fps": _r(float(fps), 4), "loop": "true" if loop else "false"}
        from mif_roblox import luau_syntax as LS
        bad = LS.refusal(ANIMATOR, src)
        if bad:
            return dict(bad, error="the animator template does not compile: %s" % bad.get("error"))
        spec = {"class": "ImageLabel", "name": name,
                "props": {"Image": image, "ImageRectOffset": frames[0]["offset"], "ImageRectSize": frames[0]["size"],
                          "BackgroundTransparency": 1, "Size": [0, fw, 0, fh]},
                "children": [{"class": "LocalScript", "name": ANIMATOR, "props": {"Source": src}}]}
        allowed = UI_BASES + ("LuaSourceContainer",)
    out = _make([spec], parent, allowed, "MifBridge sprite sheet", replace)
    if not out.get("ok"):
        return out
    out.update(mode=mode, frames=len(frames), sheetSize=size, image=image,
               rects=[{"name": f["name"], "offset": f["offset"], "size": f["size"]} for f in frames[:200]])
    if mode == "animated":
        pparts, _e = U._parts(parent, "parent")
        sp = list(pparts) + [name, ANIMATOR]
        sr = T.rbx_script_read(sp)
        sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        out["animator"] = {"path": _show(sp), "sha256": sr.get("sha256"), "verified": sr.get("sha256") == sha, "fps": fps,
                           "loop": loop}
        if sr.get("sha256") != sha:
            out.update(ok=False, verified=False, error="the animator's source reads back otherwise")
    return out


# ================================================================ rbx_ui_animate
ANIM_MARK = "-- MifBridge UI animations (rbx_ui_animate):"
# Studio steps tweens at its edit-mode frame rate, a few times in a 0.18 s close (a watch counted 2 changes, live
# 2026-11-29), so a preview plays each sequence this many times slower and counts its changes over that.
PREVIEW_SLOW = 4
ANIM_SCALE = "MifAnimScale"
SEQ_DEFAULTS = {
    "open": {"duration": 0.25, "fromScale": 0.85, "style": "Back"},
    "close": {"duration": 0.18, "toScale": 0.85, "style": "Quad"},
    "pop": {"duration": 0.2, "scale": 1.12, "style": "Quad"},
    "shake": {"duration": 0.4, "amplitude": 8, "shakes": 6},
}
SEQ_LIMITS = {"duration": (0.02, 5.0), "fromScale": (0.0, 1.0), "toScale": (0.0, 1.0), "scale": (1.0, 3.0),
              "amplitude": (1, 200), "shakes": (1, 20)}
ANIM_HEAD = ANIM_MARK + r''' generated, replaced whole when it runs again.
-- Each function starts its tweens and returns at once (nothing yields): a caller does not wait on it. Scale tweens a
-- UIScale named MifAnimScale under the element (made when missing); shake tweens Position and puts it back.
local TweenService = game:GetService("TweenService")
local M = {}
M.SEQUENCES = %(table)s
local SCALE = "MifAnimScale"
local function scaleOf(gui)
	local s = gui:FindFirstChild(SCALE)
	if s == nil or not s:IsA("UIScale") then
		s = Instance.new("UIScale")
		s.Name = SCALE
		s.Parent = gui
	end
	return s
end
local function info(d, style, dir)
	return TweenInfo.new(d, Enum.EasingStyle[style], Enum.EasingDirection[dir])
end
local function chain(tweens)
	for i = 1, #tweens - 1 do
		tweens[i].Completed:Connect(function(state)
			if state == Enum.PlaybackState.Completed then
				tweens[i + 1]:Play()
			end
		end)
	end
	tweens[1]:Play()
	return tweens[1], tweens[#tweens]
end
'''
ANIM_FN = {
    "open": r'''function M.open(gui, p)
	p = p or M.SEQUENCES.open
	local s = scaleOf(gui)
	s.Scale = p.fromScale
	gui.Visible = true
	local tw = TweenService:Create(s, info(p.duration, p.style, "Out"), { Scale = 1 })
	tw:Play()
	return tw
end
''',
    "close": r'''function M.close(gui, p)
	p = p or M.SEQUENCES.close
	local s = scaleOf(gui)
	local tw = TweenService:Create(s, info(p.duration, p.style, "In"), { Scale = p.toScale })
	tw.Completed:Connect(function(state)
		if state == Enum.PlaybackState.Completed then
			gui.Visible = false
			s.Scale = 1
		end
	end)
	tw:Play()
	return tw
end
''',
    "pop": r'''function M.pop(gui, p)
	p = p or M.SEQUENCES.pop
	local s = scaleOf(gui)
	local half = p.duration / 2
	return chain({
		TweenService:Create(s, info(half, p.style, "Out"), { Scale = p.scale }),
		TweenService:Create(s, info(half, p.style, "In"), { Scale = 1 }),
	})
end
''',
    "shake": r'''local resting = setmetatable({}, { __mode = "k" })
function M.shake(gui, p)
	p = p or M.SEQUENCES.shake
	local home = resting[gui] or gui.Position
	resting[gui] = home
	local steps = {}
	local each = p.duration / (p.shakes + 1)
	for i = 1, p.shakes do
		local a = p.amplitude * (1 - (i - 1) / p.shakes) * (if i %% 2 == 1 then 1 else -1)
		table.insert(steps, TweenService:Create(gui, info(each, "Sine", "InOut"), { Position = home + UDim2.fromOffset(a, 0) }))
	end
	table.insert(steps, TweenService:Create(gui, info(each, "Sine", "Out"), { Position = home }))
	steps[#steps].Completed:Connect(function()
		resting[gui] = nil
	end)
	return chain(steps)
end
''',
}
ANIM_TAIL = r'''local function resolve(target)
	if typeof(target) == "Instance" then
		return target
	end
	local o = game
	for name in string.gmatch(tostring(target), "[^%.]+") do
		o = o and o:FindFirstChild(name)
	end
	return o
end
-- play(gui or "Path.From.Game", name, slow?): runs one sequence (slow times its duration) and answers its name.
function M.play(target, name, slow)
	local gui = resolve(target)
	assert(gui ~= nil and gui:IsA("GuiObject"), "play: no GuiObject at " .. tostring(target))
	assert(M.SEQUENCES[name] ~= nil and type(M[name]) == "function", "play: no sequence " .. tostring(name))
	local p = table.clone(M.SEQUENCES[name])
	p.duration *= (slow or 1)
	M[name](gui, p)
	return name
end
return M
'''


def _lua(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"%s"' % v
    return repr(_r(float(v), 6)) if not isinstance(v, int) else str(v)


def anim_source(seqs, enums=None):
    """The module's source for {sequence: params} (each over SEQ_DEFAULTS), or (None, why). Pure: the offline suite
    checks it compiles."""
    if not isinstance(seqs, dict) or not seqs:
        return None, None, "sequences is a list of names (open, close, pop, shake) or {name: {param: value}}"
    out, styles = {}, set((enums or {}).get("EasingStyle") or [])
    for n, o in seqs.items():
        if n not in SEQ_DEFAULTS:
            return None, None, "no sequence %r: open, close, pop or shake" % n
        o = dict(SEQ_DEFAULTS[n], **(o or {}))
        extra = sorted(set(o) - set(SEQ_DEFAULTS[n]))
        if extra:
            return None, None, "%s takes %s; unknown: %s" % (n, sorted(SEQ_DEFAULTS[n]), extra)
        for k, v in o.items():
            if k == "style":
                if not isinstance(v, str) or (styles and v not in styles):
                    return None, None, "%s.style is an Enum.EasingStyle name (%s)" % (n, ", ".join(sorted(styles)) or "Quad...")
                continue
            lo, hi = SEQ_LIMITS[k]
            if k == "shakes":
                if not _int(v, lo, hi):
                    return None, None, "%s.%s is a whole number %s-%s" % (n, k, lo, hi)
            elif not (V._num(v) and lo <= v <= hi):
                return None, None, "%s.%s is %s-%s" % (n, k, lo, hi)
        out[n] = o
    table = "{\n" + "".join("\t%s = { %s },\n" % (n, ", ".join("%s = %s" % (k, _lua(v)) for k, v in sorted(o.items())))
                            for n, o in out.items()) + "}"
    src = ANIM_HEAD % {"table": table} + "".join(ANIM_FN[n] % () if n == "shake" else ANIM_FN[n] for n in out) + ANIM_TAIL
    return src, out, None


def _anim_state(tparts):
    sp = list(tparts) + [ANIM_SCALE]
    g = T._rbx("get_props", target=list(tparts), props=["Position", "Visible"])
    s = T._rbx("get_props", target=sp, props=["Scale"])
    vals = {k: V.decode(w) for k, w in (g.get("values") or {}).items()} if g.get("ok") else {}
    if s.get("ok"):
        vals["Scale"] = V.decode((s.get("values") or {}).get("Scale"))
    return vals


def _preview(mparts, tparts, seq, params):
    """Run one sequence on the element in edit mode (module_require calls play) inside an undo recording, sample the
    element while it runs, then cancel the recording so the element is as it was. -> row."""
    from mif_roblox import domain_logic as DL
    before = _anim_state(tparts)
    dur = params["duration"] * PREVIEW_SLOW
    samples = []
    key = "Position" if seq == "shake" else "Scale"
    watch_on = list(tparts) if key == "Position" else list(tparts) + [ANIM_SCALE]
    with U._Group("MifBridge ui_animate preview") as g:
        if not g.open:
            return dict(g.refused(), sequence=seq)
        # every change of the animated property is counted by a watch started before the call (a poll from here
        # takes ~0.2 s a sample and saw one value of a 0.25 s tween, live 2026-11-29)
        w = T.rbx_watch("start", target=_show(watch_on), property=key, seconds=min(30, dur + 3), max_events=1000)
        t0 = time.monotonic()
        _p, r = DL._module_require(_show(mparts), call={"fn": "play", "args": [_show(tparts), seq, PREVIEW_SLOW], "n": 1},
                                   timeout=15)
        call = r.get("call") if isinstance(r.get("call"), dict) else r
        if not r.get("ok") or call.get("errors"):
            if w.get("ok"):
                T.rbx_watch("stop", watch_id=w["watchId"])
            return {"sequence": seq, "ok": False, "cancelled": g.cancel(),
                    "error": "play(%s) did not run: %s" % (seq, r.get("error") or call.get("firstError"))}
        while time.monotonic() - t0 < dur + 0.35:
            st = _anim_state(tparts)
            st["t"] = round(time.monotonic() - t0, 3)
            samples.append(st)
            time.sleep(0.03)
        end = _anim_state(tparts)
        events = T.rbx_watch("stop", watch_id=w["watchId"]) if w.get("ok") else w
        cancelled = g.cancel()
    after = _anim_state(tparts)
    restored = all(U._same_decoded(before.get(k), after.get(k)) for k in ("Position", "Visible", "Scale") if k in before)
    if not restored:
        fix = {k: before[k] for k in ("Position", "Visible") if k in before and not U._same_decoded(before[k], after.get(k))}
        if fix:
            T.rbx_set_props(_show(tparts), fix)
        if "Scale" in before and not U._same_decoded(before["Scale"], after.get("Scale")):
            T.rbx_set_props(_show(list(tparts) + [ANIM_SCALE]), {"Scale": before["Scale"]})
        after = _anim_state(tparts)
    seen = []
    for s_ in samples:
        v = json.dumps(s_.get(key), sort_keys=True)
        if not seen or seen[-1] != v:
            seen.append(v)
    changes = len(events.get("events") or []) if events.get("ok") else None
    if seq == "open":
        want = U._same_decoded(end.get("Scale"), 1) and end.get("Visible") is True
    elif seq == "close":
        want = end.get("Visible") is False
    elif seq == "pop":
        want = U._same_decoded(end.get("Scale"), before.get("Scale", 1))
    else:
        want = U._same_decoded(end.get("Position"), before.get("Position"))
    back = all(U._same_decoded(before.get(k), after.get(k)) for k in ("Position", "Visible", "Scale") if k in before)
    animated = (changes or 0) >= 3
    return {"sequence": seq, "ok": animated and want and back, "slowedBy": PREVIEW_SLOW, "changes": changes, "watched": "%s.%s" % (
                _show(watch_on), key), "watchError": None if events.get("ok") else events.get("error"),
            "samples": len(samples), "distinctSampled": len(seen), "animated": animated, "endState": {k: end.get(k) for k in ("Scale", "Visible", "Position")},
            "endAsExpected": want, "restoredBy": "cancel" if restored else "set_props", "restored": back,
            "cancelled": cancelled, "trace": [{"t": s_["t"], key: s_.get(key)} for s_ in samples[:: max(1, len(samples) // 12)]]}


@_tool
def rbx_ui_animate(sequences: Any = None, parent: Any = "ReplicatedStorage", name: str = "MifUiAnim", target: Any = None,
                   preview: list = None, replace: bool = False) -> dict:
    "Roblox Studio: UI tween sequences written as a ModuleScript and previewed in edit mode. sequences is a list of names - open (UIScale from fromScale to 1, Visible on), close (UIScale to toScale, then Visible off and the scale put back), pop (UIScale up to scale and back), shake (Position offset by amplitude pixels, shakes times, decaying, then home) - or {name: {param: value}} over the defaults (open duration 0.25 fromScale 0.85 style Back; close 0.18 toScale 0.85 Quad; pop 0.2 scale 1.12 Quad; shake 0.4 amplitude 8 shakes 6; duration 0.02-5 s, style an Enum.EasingStyle). Default all four. The module parent.name (default ReplicatedStorage.MifUiAnim) is written from fixed templates, checked to compile first, in one undo step, and read back by sha256: M.open(gui, params?), M.close(gui)..., M.play(gui or 'Path.From.Game', name, slow?), M.SEQUENCES (the parameters, readable with rbx_module_values); every function starts its tweens and returns at once (Completed chains, nothing yields). A module of that name this tool did not write is refused; replace true rewrites ours. target (a GuiObject) gets its UIScale MifAnimScale in the same step when missing. preview (a list of sequence names, needs target) then runs each on target in edit mode, 4 times slower so Studio's edit-mode frames catch it (slowedBy) - module_require calls play, so it runs in full mode or on MifBridge's scratch place - inside an undo recording, counts every change of the animated property (an rbx_watch on the UIScale's Scale, or the element's Position for shake, started before the call) and samples the element while it runs, then cancels the recording so the element is as it was (put back with rbx_set_props if a cancel did not, and restoredBy says which). Each preview row: changes, animated (3 or more changes), endAsExpected (open ends at scale 1 and visible, close hidden, pop and shake back where they began), restored and a trace."
    cat, err = _cat()
    if err:
        return err
    if sequences is None:
        sequences = list(SEQ_DEFAULTS)
    if isinstance(sequences, list):
        if not sequences or not all(isinstance(x, str) for x in sequences) or len(set(sequences)) != len(sequences):
            return _no("sequences is a list of distinct names: open, close, pop, shake")
        sequences = {n: {} for n in sequences}
    src, params, why = anim_source(sequences, cat.enums)
    if why:
        return _no(why)
    if not isinstance(name, str) or not name or "." in name:
        return _no("name is a non-empty name without a dot")
    if not isinstance(replace, bool):
        return _no("replace is true or false")
    pparts, err = U._parts(parent, "parent")
    if err:
        return err
    if not U._exists(pparts):
        return _no("the parent %s does not exist" % _show(pparts), refusedRule="not-found")
    tparts = None
    if target is not None:
        tparts, err = U._parts(target, "target")
        if err:
            return err
        tcls, err = U._class_of(tparts)
        if err:
            return err
        if not cat.is_a(tcls, "GuiObject"):
            return _no("target %s is a %s: the sequences animate a GuiObject" % (_show(tparts), tcls), refusedRule="wrong-class")
    if preview is not None:
        if tparts is None:
            return _no("preview needs target")
        if not isinstance(preview, list) or not preview or any(p not in params for p in preview):
            return _no("preview is a list of the sequences written: %s" % ", ".join(params))
    from mif_roblox import luau_syntax as LS
    mparts = list(pparts) + [name]
    bad = LS.refusal(_show(mparts), src)
    if bad:
        return dict(bad, error="the module template does not compile: %s" % bad.get("error"))
    there = U._exists(mparts)
    if there:
        sr = T.rbx_script_read(mparts)
        ours = sr.get("ok") and isinstance(sr.get("source"), str) and sr["source"].startswith(ANIM_MARK)
        if not ours:
            return _no("%s is there and MifBridge did not write it: nothing was changed" % _show(mparts), refusedRule="exists")
        if not replace:
            return _no("%s is there (ours): pass replace true to rewrite it" % _show(mparts), refusedRule="exists")
    need_scale = tparts is not None and not U._exists(list(tparts) + [ANIM_SCALE])
    with U._Group("MifBridge ui animate") as g:
        if not g.open:
            return g.refused()
        if there:
            d = T._rbx("destroy", target=mparts)
            if not d.get("ok"):
                return _no("the old module could not be removed: %s" % d.get("error"), cancelled=g.cancel())
        r = T._rbx("create", parent=list(pparts), className="ModuleScript", name=name, props={"Source": src}, tags=[])
        if not r.get("ok"):
            return _no("the module could not be made: %s" % r.get("error"), cancelled=g.cancel())
        if need_scale:
            r = T._rbx("create", parent=list(tparts), className="UIScale", name=ANIM_SCALE, props={}, tags=[])
            if not r.get("ok"):
                return _no("the UIScale could not be made: %s" % r.get("error"), cancelled=g.cancel())
        end = g.end(True)
        if not (end or {}).get("ok"):
            return _no("the recording could not be committed: %s" % (end or {}).get("error"))
    sr = T.rbx_script_read(mparts)
    sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    out = {"ok": sr.get("sha256") == sha, "verified": sr.get("sha256") == sha, "module": _show(mparts), "sha256": sha,
           "replaced": there, "sequences": params, "undoSteps": 1,
           "uiScale": _show(list(tparts) + [ANIM_SCALE]) if tparts else None, "uiScaleMade": need_scale,
           "usage": "local anim = require(%s); anim.open(frame)" % ".".join(
               ["game:GetService(\"%s\")" % mparts[0]] + mparts[1:])}
    if not out["ok"]:
        return dict(out, error="the module's source reads back otherwise (sha256 %s)" % sr.get("sha256"))
    if need_scale and not U._exists(list(tparts) + [ANIM_SCALE]):
        return dict(out, ok=False, verified=False, error="the UIScale is not there after the write")
    if preview:
        rows = [_preview(mparts, tparts, s, params[s]) for s in preview]
        out["preview"] = rows
        if not all(r.get("ok") for r in rows):
            out.update(ok=False, error="preview: %s" % "; ".join("%s %s" % (r["sequence"], r.get("error") or (
                "animated %s, end as expected %s, restored %s" % (r.get("animated"), r.get("endAsExpected"),
                                                                  r.get("restored")))) for r in rows if not r.get("ok")))
    return out


def _register():
    """Join tools.TOOLS and PACK when this module finished loading after tools.py did: imported first, it loads tools.py
    (through domain_geo), whose own import line then finds this module half-made and takes no names from it."""
    if isinstance(vars(T).get("TOOLS"), dict):
        for n in __all__:
            if n not in T.TOOLS:
                setattr(T, n, globals()[n])
                T.TOOLS[n] = globals()[n]
        T.PACK["tools"] = sorted(T.TOOLS)


_register()
