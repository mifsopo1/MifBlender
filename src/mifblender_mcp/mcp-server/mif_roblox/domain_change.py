# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox Studio: change control on instances - named checkpoints of a subtree, and a cleanup of what a place should not
keep.

    rbx_checkpoint  save a named copy of a subtree (Clone) under ServerStorage.MifBridgeCheckpoints, list them, restore
                    one over the subtree in one undo step, drop one. ServerStorage, never Workspace: a cloned Script
                    under Workspace would run in the next play test. Clone keeps scripts' sources, attributes and tags.
    rbx_place_copies the marked copies rbx_launch left in places/<port>/copies: list them with their markers and the
                    Studio that has each open, move ones no Studio has open aside, and back
    rbx_cleanup     empty Folders and Models, the bridge's own leftovers (Workspace.MifScratch, the checkpoints folder)
                    and top-level names held more than once, under a root; dry run by default; an apply removes only
                    what it listed as removable, in one undo group, each removal read back

Built on rbx_clone, rbx_destroy (Parent = nil inside the recording, so rbx_undo brings it back), rbx_reparent,
rbx_set_props, rbx_undo_group and the query and read_many ops. No plugin change. NEVER RAISE.
"""
import functools
import os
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


# ---------------------------------------------------------------- the marked copies rbx_launch left on disk
MAX_PATHS = 50
PLACE_EXTS = (".rbxl", ".rbxlx")


def _L():
    from mif_roblox import launch as L
    return L


def _places_root():
    from mif_roblox import daemon as D
    return os.path.join(D.home(), "places")


def _default_port():
    from mif_roblox import daemon as D
    return D.DEFAULT_PORT


def _norm(path):
    return os.path.normcase(os.path.abspath(path))


def _stamp(path):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(path)))


def _markers(path):
    """(markerPort, launched, note) read from a place file; None values and a note when it cannot be read."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
        if path.lower().endswith(".rbxlx"):
            text = data.decode("utf-8")
            return _L()._port_marker(text)[1], _L()._launched_text(text), None
        from mif_roblox import rbxl as RB
        return RB.read_marker(data), RB.read_launched(data), None
    except Exception as exc:  # noqa: BLE001 - an unreadable file is listed with why, never skipped
        return None, None, "the file could not be read as a place (%s: %s)" % (type(exc).__name__, exc)


def _lock(path):
    """Studio's <place>.lock beside a place file: {path, pid, live} or None. Studio writes the opening Studio's pid on its
    first line (with its image name, the user and a GUID) and leaves the file after that Studio exits, so a lock names
    the last opener, live or not."""
    lk = path + ".lock"
    if not os.path.isfile(lk):
        return None
    try:
        with open(lk, encoding="utf-8", errors="replace") as fh:
            first = (fh.read(200).split() or [""])[0]
        pid = int(first)
    except (OSError, ValueError):
        return {"path": lk, "pid": None, "live": None}
    return {"path": lk, "pid": pid, "live": pid in {q for q, _s in _L().running()}}


def _open_places():
    """(opened, unknown, starting): the normalized place each running edit Studio opened with -localPlaceFile -> its pid,
    the pids whose place cannot be known (command line unreadable, or no local file), and the places of launches still
    starting. Play-test processes are skipped."""
    L = _L()
    opened, unknown = {}, []
    for pid, _start in L.running():
        args = L.CMD_ARGS(pid)
        if args is None:
            unknown.append(pid)
            continue
        if "-playTestSessionGuid" in args:
            continue
        place = L._place_arg(args)
        if place is None:
            unknown.append(pid)
        else:
            opened[_norm(place)] = pid
    starting = set()
    try:
        now = time.time()
        for r in L._read_records():
            if r.get("pending") and now - r.get("t0", 0) <= L.PENDING_SECONDS and r.get("place"):
                starting.add(_norm(r["place"]))
    except Exception:  # noqa: BLE001 - unreadable records: no launch is known to be starting
        pass
    return opened, sorted(unknown), starting


def _rows(sub, port):
    """(port, path) of every file under places/<port>/<sub> (copies, or copies_removed/<when>)."""
    root, out = _places_root(), []
    if not os.path.isdir(root):
        return out
    for p in sorted(os.listdir(root)):
        if not p.isdigit() or (port is not None and int(p) != int(port)):
            continue
        base = os.path.join(root, p, sub)
        if not os.path.isdir(base):
            continue
        for dirpath, _dirs, files in os.walk(base):
            names = set(files)
            for f in sorted(files):
                if f.lower().endswith(".lock") and f[:-5] in names:
                    continue                     # a copy's lock travels in its copy's row
                out.append((int(p), os.path.join(dirpath, f)))
    return out


def _describe(port, path, opened, starting):
    if path.lower().endswith(PLACE_EXTS):
        mp, launched, note = _markers(path)
    else:
        mp, launched, note = None, None, "not a place file"
    row = {"path": path, "port": port, "name": os.path.basename(path), "bytes": os.path.getsize(path),
           "modified": _stamp(path), "markerPort": mp, "launched": launched,
           "openBy": opened.get(_norm(path)), "launchStarting": _norm(path) in starting, "lock": _lock(path)}
    if row["openBy"] is None and row["lock"] and row["lock"]["live"]:
        row["openBy"] = row["lock"]["pid"]
    if mp is not None and mp != port and port != _default_port():
        row["markerMismatch"] = "the file carries MifBridgePort = %s but sits in port %d's folder" % (mp, port)
    if note:
        row["note"] = note
    return row


def _check_paths(paths, sub):
    """(rows, refusal): each path an existing file directly in places/<port>/copies (sub copies) or in
    places/<port>/copies_removed/<when> (sub copies_removed)."""
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
        return None, _no("paths is a list of 1-%d file paths from the list action" % MAX_PATHS)
    if len(paths) > MAX_PATHS:
        return None, _no("%d paths is more than %d" % (len(paths), MAX_PATHS), refusedRule="too-many")
    root, rows, seen = _norm(_places_root()), [], set()
    want = 3 if sub == "copies" else 4
    for p in paths:
        n = _norm(p)
        if n in seen:
            return None, _no("%s is named twice" % p, refusedRule="duplicate-path")
        seen.add(n)
        rel = os.path.relpath(n, root).split(os.sep) if n.startswith(root + os.sep) else None
        if not rel or len(rel) != want or not rel[0].isdigit() or rel[1] != os.path.normcase(sub):
            return None, _no("%s is not a file in MifBridge's places/<port>/%s folder" % (
                p, sub if sub == "copies" else sub + "/<when>"), refusedRule="not-a-copy")
        if not os.path.isfile(p):
            return None, _no("%s does not exist" % p, refusedRule="missing")
        rows.append((int(rel[0]), os.path.abspath(p)))
    return rows, None


@_tool
def rbx_place_copies(action: str = "list", port: int = None, paths: Any = None, confirm: bool = False) -> dict:
    """Roblox Studio: list the marked copies rbx_launch(place_file=...) left in MifBridge's places/<port>/copies folders,
    and move ones no Studio has open aside, or back. No Studio or daemon is needed: this reads and moves files only.

    rbx_launch opens a person's place as a copy in places/<port>/copies/, carrying ServerStorage.MifBridgePort (on a lane
    port) and MifBridgeLaunched. A copy stays after its Studio closes, and a later rbx_launch of a place with that file
    name refuses (copy-exists) when the copy differs from a fresh one, because a save in a lane Studio lands in the copy.
    So a stale copy blocks the next launch until it is opened as itself, replaced with fresh true, or moved aside here.

    action "list" (the default): every file under places/<port>/copies and places/<port>/copies_removed (all ports, or
    port's), each with path, port, name, bytes, modified, markerPort and launched (read from the file; .rbxlx and binary
    .rbxl), openBy (the pid of a running edit Studio that opened it with -localPlaceFile, else null), launchStarting (a
    launch still starting names it, or a lock naming a running Studio), lock (Studio's <name>.lock beside it: the pid of
    the last Studio that opened it, and whether that pid is a running Studio; Studio leaves the lock after it exits), and
    markerMismatch when the marker names another lane port. unknownStudios lists
    running Studios whose place cannot be known (command line unreadable, or a place opened from inside Studio).

    action "remove": paths (1-50 files from the list's copies) are MOVED to places/<port>/copies_removed/<when>/, never
    deleted, each with its lock, and each move is read back (gone from copies, there with the same size). Needs confirm true, since a copy
    may hold work saved in a lane Studio. Refused whole, before anything moves: a copy a running Studio has open or a
    launch still starting names (open-in-studio); any running Studio whose place cannot be known (studio-place-unknown:
    it could have the copy open); a copy in the default port's folder (default-port: the person's own Studio opened it,
    so the person moves it); a path not directly in a places/<port>/copies folder (not-a-copy).

    action "restore": paths from the list's removed rows are moved back into places/<port>/copies; refused whole when a
    file of that name is already there (copy-exists), so nothing is written over.

    Answers ok, action, copies and removed (list), or moved [{from, to, bytes}] (remove, restore), with unknownStudios."""
    if action not in ("list", "remove", "restore"):
        return _no("action is list, remove or restore")
    if port is not None and (not isinstance(port, int) or isinstance(port, bool) or port <= 0):
        return _no("port is a positive whole number, or omitted for every port")
    opened, unknown, starting = _open_places()
    if action == "list":
        copies = [_describe(p, f, opened, starting) for p, f in _rows("copies", port)]
        removed = [_describe(p, f, opened, starting) for p, f in _rows("copies_removed", port)]
        return {"ok": True, "action": "list", "count": len(copies), "copies": copies, "removed": removed,
                "unknownStudios": unknown, "folder": _places_root()}
    if confirm is not True:
        return _no("%s moves files in MifBridge's places folder: pass confirm true (a copy may hold work saved in a lane "
                   "Studio; remove moves it aside and restore brings it back)" % action, refusedRule="needs-confirm")
    rows, bad = _check_paths(paths, "copies" if action == "remove" else "copies_removed")
    if bad:
        return bad
    if port is not None and any(p != port for p, _f in rows):
        return _no("a path is not in port %d's folder" % port, refusedRule="other-port")
    plan = []
    if action == "remove":
        dp = _default_port()
        for p, f in rows:
            if p == dp:
                return _no("%s is in the default port's folder (%d): the person's own Studio opened it, so the person "
                           "moves it; nothing was moved" % (f, dp), refusedRule="default-port")
            lk = _lock(f)
            by = opened.get(_norm(f)) or (lk["pid"] if lk and lk["live"] else None)
            if by is not None or _norm(f) in starting:
                return _no("%s is open in Studio pid %s (or a launch naming it is starting): close that Studio first; "
                           "nothing was moved" % (f, by or "starting"), refusedRule="open-in-studio", openBy=by)
        if unknown:
            return _no("running Studio pid(s) %s opened a place this cannot read, so any of them could have a copy "
                       "open; nothing was moved" % ", ".join(str(x) for x in unknown),
                       refusedRule="studio-place-unknown", unknownStudios=unknown)
        when = time.strftime("%Y%m%d-%H%M%S")
        for p, f in rows:
            plan.append((f, os.path.join(_places_root(), str(p), "copies_removed", when, os.path.basename(f))))
    else:
        for p, f in rows:
            dest = os.path.join(_places_root(), str(p), "copies", os.path.basename(f))
            if os.path.exists(dest) or os.path.exists(dest + ".lock"):
                return _no("%s already exists, so %s was not moved back over it; nothing was moved" % (dest, f),
                           refusedRule="copy-exists", copy=dest)
            plan.append((f, dest))
        if len({_norm(d) for _s, d in plan}) != len(plan):
            return _no("two of the paths would restore to one file name; nothing was moved", refusedRule="copy-exists")
    plan = plan + [(a + ".lock", b + ".lock") for a, b in plan if os.path.isfile(a + ".lock")]
    moved = []
    for src, dest in plan:
        size = os.path.getsize(src)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            os.replace(src, dest)
        except OSError as exc:
            return {"ok": False, "ran": True, "action": action, "moved": moved,
                    "error": "moving %s to %s failed (%s); %d moved before it" % (src, dest, exc, len(moved))}
        if os.path.exists(src) or not os.path.isfile(dest) or os.path.getsize(dest) != size:
            return {"ok": False, "ran": True, "action": action, "moved": moved,
                    "error": "%s did not read back at %s with %d bytes" % (src, dest, size)}
        moved.append({"from": src, "to": dest, "bytes": size})
    return {"ok": True, "ran": True, "action": action, "moved": moved, "verified": True, "unknownStudios": unknown}
