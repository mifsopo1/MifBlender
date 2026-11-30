# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox Studio: change control on instances - named checkpoints of a subtree, and a cleanup of what a place should not
keep.

    rbx_checkpoint  save a named copy of a subtree (Clone) under ServerStorage.MifBridgeCheckpoints, list them, restore
                    one over the subtree in one undo step, drop one. ServerStorage, never Workspace: a cloned Script
                    under Workspace would run in the next play test. Clone keeps scripts' sources, attributes and tags.
    rbx_cleanup     empty Folders and Models, the bridge's own leftovers (Workspace.MifScratch, the checkpoints folder)
                    and top-level names held more than once, under a root; dry run by default; an apply removes only
                    what it listed as removable, in one undo group, each removal read back

Built on rbx_clone, rbx_destroy (Parent = nil inside the recording, so rbx_undo brings it back), rbx_reparent,
rbx_set_props, rbx_undo_group and the query and read_many ops. No plugin change. NEVER RAISE.
"""
import functools
import re
import time
from typing import Any

from mif_roblox import values as V

__all__ = []

STORE = ["ServerStorage", "MifBridgeCheckpoints"]
NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
MAX_REMOVE = 2000


def _T():
    from mif_roblox import tools as T
    return T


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


def _exists(parts):
    return bool(_T()._rbx("resolve", target=list(parts)).get("ok"))


def _count(parts):
    """Descendants under parts (query's total), or None when it cannot be read."""
    q = _T()._rbx("query", root=list(parts), page=0, pageSize=1)
    return q.get("total") if q.get("ok") else None


def _attrs(parts):
    r = _T().rbx_attributes(V.join_path(list(parts)))
    a = r.get("attributes") if r.get("ok") else None
    return a if isinstance(a, dict) else {}


@_tool
def rbx_checkpoint(action: str, name: str = None, target: Any = None, replace: bool = False) -> dict:
    "Roblox Studio: named checkpoints of a subtree - the safety net before a big change. action save copies target (a path) with Clone into ServerStorage.MifBridgeCheckpoints.<name> (a Folder holding the copy, with attributes Source, the path it came from, SavedAt and Descendants), read back by its class and descendant count; a name already saved is refused unless replace true. action list answers every checkpoint with its source path, time, descendant count and whether its source still exists. action restore puts checkpoint name back over its source in ONE undo step (rbx_undo_group): the subtree now at the source path is removed (Parent = nil, so rbx_undo brings it back) and a clone of the checkpoint's copy is put in its place under the same parent with the same name, then read back by class and descendant count; the checkpoint itself is kept. action drop removes checkpoint name. name is 1-40 letters, digits, _ or -. Clone keeps scripts' sources, attributes and tags; an instance whose Archivable is false is not copied by Clone (Roblox's rule), so a count that differs after save is answered with the numbers. The checkpoints live in ServerStorage, never Workspace (a cloned Script there would run in the next play test), so save, restore and drop need the panel in full mode; rbx_place_publish's preflight warns on bridge objects, and rbx_cleanup lists the folder. Read only for list."
    T = _T()
    if action not in ("save", "list", "restore", "drop"):
        return _no("action is save, list, restore or drop")
    if not isinstance(replace, bool):
        return _no("replace is true or false")
    if action == "list":
        if not _exists(STORE):
            return {"ok": True, "ran": True, "checkpoints": [], "count": 0, "note": "no checkpoint has been saved"}
        q = T._rbx("query", root=STORE, className="Folder", page=0, pageSize=500)
        if not q.get("ok"):
            return q
        rows = []
        for m in q.get("matches") or []:
            p = m.get("path") if isinstance(m.get("path"), list) else V.split_path(str(m.get("path")))
            if not p or len(p) != len(STORE) + 1:
                continue
            a = _attrs(p)
            src = a.get("Source")
            rows.append({"name": p[-1], "source": src, "savedAt": a.get("SavedAt"), "descendants": a.get("Descendants"),
                         "sourceExists": _exists(V.split_path(src)) if isinstance(src, str) and src else None})
        return {"ok": True, "ran": True, "checkpoints": rows, "count": len(rows)}
    if not isinstance(name, str) or not NAME.match(name):
        return _no("name is 1-40 letters, digits, _ or -")
    home = STORE + [name]
    if action == "save":
        parts = V.split_path(target) if isinstance(target, str) else None
        if not parts:
            return _no("save needs target, the path of the subtree to keep")
        if parts[:len(STORE)] == STORE:
            return _no("target is inside the checkpoints folder")
        if not _exists(parts):
            return _no("%s does not exist" % V.join_path(parts), refusedRule="not-found")
        if _exists(home):
            if not replace:
                return _no("checkpoint %s exists; replace true writes over it" % name, refusedRule="exists")
        before = _count(parts)
        g = T.rbx_undo_group("begin", "MifBridge checkpoint %s" % name)
        if not g.get("ok"):
            return dict(g, ok=False)
        try:
            if _exists(home):
                d = T.rbx_destroy(V.join_path(home))
                if not d.get("ok"):
                    raise RuntimeError("the old checkpoint could not be removed: %s" % d.get("error"))
            if not _exists(STORE):
                c = T.rbx_create("Folder", "ServerStorage", name=STORE[-1])
                if not c.get("ok"):
                    raise RuntimeError("ServerStorage.%s could not be made: %s" % (STORE[-1], c.get("error")))
            f = T.rbx_create("Folder", V.join_path(STORE), name=name)
            if not f.get("ok"):
                raise RuntimeError(f.get("error"))
            c = T.rbx_clone(V.join_path(parts), parent=V.join_path(home))
            if not c.get("ok"):
                raise RuntimeError("Clone failed: %s" % c.get("error"))
            copy = home + [parts[-1]]
            after = _count(copy)
            a = T.rbx_attributes(V.join_path(home), set={"Source": V.join_path(parts),
                                                         "SavedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                         "Descendants": before if before is not None else -1})
            if not a.get("ok"):
                raise RuntimeError("the checkpoint's attributes did not read back: %s" % a.get("error"))
        except Exception as exc:  # noqa: BLE001 - a half-made checkpoint is cancelled whole
            T.rbx_undo_group("cancel")
            return {"ok": False, "ran": True, "error": "save failed and was cancelled: %s" % exc}
        T.rbx_undo_group("commit")
        out = {"ok": before == after, "ran": True, "action": "save", "name": name, "source": V.join_path(parts),
               "checkpoint": V.join_path(copy), "descendants": before, "descendantsCopied": after}
        if before != after:
            out["error"] = ("the copy holds %s descendants and the source %s: an instance with Archivable false is not "
                            "cloned, so it is not in the checkpoint" % (after, before))
        return out
    if not _exists(home):
        return _no("no checkpoint %s" % name, refusedRule="not-found")
    if action == "drop":
        d = T.rbx_destroy(V.join_path(home))
        return {"ok": bool(d.get("ok")) and not _exists(home), "ran": True, "action": "drop", "name": name,
                **({"error": d.get("error")} if not d.get("ok") else {})}
    a = _attrs(home)
    src = V.split_path(a.get("Source")) if isinstance(a.get("Source"), str) else None
    if not src:
        return _no("checkpoint %s holds no Source attribute: it was not made by rbx_checkpoint" % name)
    q = T._rbx("query", root=home, page=0, pageSize=50)
    kids = [m for m in q.get("matches") or [] if isinstance(m.get("path"), list) and len(m["path"]) == len(home) + 1]
    if len(kids) != 1:
        return _no("checkpoint %s should hold one copy and holds %d" % (name, len(kids)))
    copy = kids[0]["path"]
    parent = src[:-1]
    if not _exists(parent):
        return _no("the source's parent %s no longer exists: make it first" % V.join_path(parent), refusedRule="not-found")
    want = _count(copy)
    g = T.rbx_undo_group("begin", "MifBridge restore %s" % name)
    if not g.get("ok"):
        return dict(g, ok=False)
    try:
        removed = False
        if _exists(src):
            d = T.rbx_destroy(V.join_path(src))
            if not d.get("ok"):
                raise RuntimeError("the current %s could not be removed: %s" % (V.join_path(src), d.get("error")))
            removed = True
        c = T.rbx_clone(V.join_path(copy), parent=V.join_path(parent), name=src[-1])
        if not c.get("ok"):
            raise RuntimeError("Clone failed: %s" % c.get("error"))
        got = _count(src)
    except Exception as exc:  # noqa: BLE001 - a half-done restore is cancelled whole
        T.rbx_undo_group("cancel")
        return {"ok": False, "ran": True, "error": "restore failed and was cancelled (Studio put it back): %s" % exc}
    cm = T.rbx_undo_group("commit")
    return {"ok": got == want and bool(cm.get("ok")), "ran": True, "action": "restore", "name": name,
            "restored": V.join_path(src), "replacedCurrent": removed, "descendants": got, "expected": want,
            "undo": "one rbx_undo puts the subtree that was there back",
            **({"error": "the restored subtree holds %s descendants, the checkpoint %s" % (got, want)} if got != want else {})}


@_tool
def rbx_cleanup(root: Any = "game", dry_run: bool = True, remove: list = None, max_items: int = 2000) -> dict:
    "Roblox Studio: what a place should not keep, listed and, on request, removed. Under root (default the services a place's content lives in), found and listed by kind: emptyFolder and emptyModel (a Folder or a Model with no children), bridge (MifBridge's own working objects: Workspace.MifScratch and ServerStorage.MifBridgeCheckpoints) and stacked (a name held more than once among one parent's children under Workspace, ReplicatedStorage or ServerStorage at the top level - a server's start-up folders stack one copy per Run-mode run - listed only, never removed, since which copy is right is the person's call). dry_run true (the default) removes nothing. With dry_run false, remove names the kinds to take away from emptyFolder, emptyModel and bridge (default emptyFolder and emptyModel): each listed instance of those kinds is removed with rbx_destroy (Parent = nil) inside ONE undo group, so one rbx_undo brings all of it back, and each is read back gone; an empty Folder or Model named in a script string is kept and listed under kept, since a script may fill it at run time. max_items (1-2000) caps the rows read and removed. ok false when an apply's removal fails (the group is cancelled, Studio puts it back). A place with nothing to clean answers ok true with every list empty."
    T = _T()
    if not isinstance(dry_run, bool):
        return _no("dry_run is true or false")
    kinds = ["emptyFolder", "emptyModel"] if remove is None else remove
    if not isinstance(kinds, list) or not all(k in ("emptyFolder", "emptyModel", "bridge") for k in kinds):
        return _no("remove is a list of emptyFolder, emptyModel and bridge")
    if not isinstance(max_items, int) or isinstance(max_items, bool) or not 1 <= max_items <= MAX_REMOVE:
        return _no("max_items is 1-%d" % MAX_REMOVE)
    from mif_roblox import domain_audit as DA
    from mif_roblox import domain_geo as DG
    roots = [[s] for s in DA.PLACE_SERVICES] if root in ("game", None) else [V.split_path(root)]
    if roots[0] is None:
        return T._target(root, "root")[1]
    rows = {"emptyFolder": [], "emptyModel": [], "bridge": [], "stacked": [], "kept": []}
    cands = []
    for rp in roots:
        if not _exists(rp):
            continue
        for cls in ("Folder", "Model"):
            page = 0
            while len(cands) < max_items:
                q = T._rbx("query", root=rp, className=cls, page=page, pageSize=500)
                if not q.get("ok"):
                    return q
                for m in q.get("matches") or []:
                    if isinstance(m.get("path"), list) and m.get("className") == cls:
                        cands.append((m["path"], cls))
                if not q.get("more"):
                    break
                page += 1
    cands = cands[:max_items]
    if cands:
        got, _r = DG._many([{"target": list(p)} for p, _c in cands], calls=[{"method": "GetChildren", "args": []}])
        names_in_scripts = set()
        scan = T._rbx("script_scan", root=[])
        for s in scan.get("sources") or []:
            names_in_scripts |= set(re.findall(r"[\"']([^\"'\n]{1,80})[\"']", s.get("source") or ""))
        for (p, cls), g in zip(cands, got or []):
            rets = g.get("returns") if isinstance(g, dict) else None
            kids = V.decode(rets[0][0]) if isinstance(rets, list) and rets and rets[0] else None
            if not isinstance(kids, list) or kids:
                continue
            path = V.join_path(p)
            if p == ["Workspace", "MifScratch"] or p[:len(STORE)] == STORE:
                continue          # the bridge's own folders are listed under bridge, and checkpoints are kept whole
            if p[-1] in names_in_scripts:
                rows["kept"].append({"path": path, "className": cls, "why": "a script names %r" % p[-1]})
                continue
            rows["emptyFolder" if cls == "Folder" else "emptyModel"].append({"path": path})
    for b in (["Workspace", "MifScratch"], STORE):
        if _exists(b) and (root in ("game", None) or V.split_path(root) == b[:len(V.split_path(root))]):
            rows["bridge"].append({"path": V.join_path(b), "descendants": _count(b)})
    for svc in ("Workspace", "ReplicatedStorage", "ServerStorage"):
        if root not in ("game", None) and V.split_path(root)[0] != svc:
            continue
        t = T._rbx("tree", root=[svc], depth=1, limit=2000)
        names = {}
        for c in ((t.get("root") or {}).get("children") or []):
            names[c.get("name")] = names.get(c.get("name"), 0) + 1
        for n, k in sorted(names.items()):
            if k > 1:
                rows["stacked"].append({"parent": svc, "name": n, "count": k})
    out = {"ran": True, "dryRun": dry_run, "remove": kinds, **rows, "counts": {k: len(v) for k, v in rows.items()},
           "scannedContainers": len(cands)}
    todo = [r["path"] for k in kinds for r in rows[k]]
    if dry_run or not todo:
        out["ok"] = True
        return out
    g = T.rbx_undo_group("begin", "MifBridge cleanup")
    if not g.get("ok"):
        return dict(out, ok=False, error="the undo group did not open: %s" % g.get("error"))
    done = []
    for p in todo:
        d = T.rbx_destroy(p)
        if not d.get("ok") or _exists(V.split_path(p)):
            T.rbx_undo_group("cancel")
            return dict(out, ok=False, failedAt=p, removed=[], error="removing %s failed (%s); the group was cancelled "
                                                                     "and Studio put back what was removed"
                                                                     % (p, d.get("error") or "still there"))
        done.append(p)
    c = T.rbx_undo_group("commit")
    out.update(ok=bool(c.get("ok")), removed=done, undo="one rbx_undo brings every removed instance back")
    return out
