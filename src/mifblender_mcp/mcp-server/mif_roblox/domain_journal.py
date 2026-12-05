# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox Studio: change control of the bridge's own writes - what it changed this session, and putting chosen changes
back.

    rbx_change_log     every write this process sent to Studio and Studio answered: tool, target, property or op, before
                       and after where known, request id, time; filtered by since, tool and target; exported to JSON
    rbx_change_revert  chosen entries put back, newest first, each only while its target still holds what the entry
                       wrote; instance writes in one undo group, script sources through a replace_log record

THE RECORD. tools._rbx is the one call path every plugin op takes, so it hands each answered op to note() here and
nothing per tool records anything. note() keeps a write op (WRITE_OPS, and a call whose member was not judged read
only) and remembers each script_read's source for the script_write that follows it on the same thread - rbx_script_write
always reads first, so its before is that read, with no extra round trip. set_props' own reply carries before and
after (the plugin reads both inside the recording), so a property write costs nothing extra either. What is NOT
recorded, and why, is NOT_RECORDED, which rbx_change_log answers with every listing. The record is this process's
memory (MAX_ENTRIES, oldest dropped first and counted); an export writes it to a file.

THE REVERT. A set_props entry is put back by sending its before values (the plugin's own wire values, so nothing is
re-encoded) when every property still reads its after; a create or clone by removing what it made (rbx_destroy,
Parent = nil) when the made path still resolves to that class; a reparent by moving it back when it is still at the
new path, its old parent exists and its old path is free. These run in ONE undo group, so one rbx_undo brings the
reverted state back. A script_write entry is put back by writing the before source with expect_sha256 the after's sha,
so a script edited since is refused, never overwritten - after a replace_log record of it is written and read back:
a script editor write is not an undo step on Studio 0.748 (RB3089), and rbx_script_replace(revert=<id>) undoes it.
Scripts run first, then the instance group: a script made by a create and then written unwinds in that order.

Built on tools._rbx, rbx_destroy, rbx_reparent, rbx_script_write, begin_group / rbx_undo_group, values.same, and
domain_edit's replace_log record. No plugin change. NEVER RAISE.
"""
import functools
import hashlib
import json
import os
import sys
import threading
import time
from typing import Any

from mif_roblox import values as V

__all__ = []

MAX_ENTRIES = 5000          # entries kept in memory; older ones are dropped and counted
SOURCE_KEEP = 262144        # characters of a script's before and after source kept per entry
SOURCE_BUDGET = 64 << 20    # characters of script source kept over the whole record; oldest dropped past it
MAX_REVERT = 200            # entries one revert may take
READ_FRESH = 30.0           # seconds a script_read's source stands as the before of a script_write after it

# The plugin's own write ops (its WRITE_OPS), plus batch, undo and redo. A call is a write unless the MCP side sent it
# readOnly true, as the plugin's gate judges it.
WRITE_OPS = ("create", "clone", "destroy", "reparent", "set_props", "script_write", "mesh_build", "step_physics",
             "voxels_write", "batch", "call", "undo", "redo")
REVERTABLE = ("set_props", "create", "clone", "reparent", "script_write")
NOT_RECORDED = [
    {"what": "play_probe, run_mode and coverage_run", "why": "they stage under Workspace.MifScratch and remove it in "
     "the same op, and play runs on a copy of the place"},
    {"what": "module_require", "why": "it runs a ModuleScript's own code, whose writes the bridge never sees"},
    {"what": "selection, the editor camera and script tabs", "why": "they change the person's editor, not the place"},
    {"what": "writes by the person in Studio, and by other processes on the same daemon", "why": "the record is what "
     "this process sent"},
    {"what": "a write the plugin refused or that failed", "why": "the plugin cancels its recording, so nothing changed"},
]
COVERAGE = {
    "set_props": "before and after of every property, from the plugin's own reply",
    "script_write": "after source, and before source when this thread read the script within %d s before "
                    "(rbx_script_write always does); otherwise before is unknown" % READ_FRESH,
    "create, clone": "the path made and its class; before is absent",
    "reparent": "the path before and after, and both parents",
    "destroy": "the path and class removed (Parent = nil); not revertable here - no path reaches it, rbx_undo does",
    "batch": "each step as its own entry, the same as the op alone, sharing the batch's request id",
    "call (a write)": "the member, target and arguments; before unknown, not revertable",
    "mesh_build, step_physics, voxels_write": "the op and its target or argument names; not revertable",
    "undo, redo": "the step Studio names; not revertable - it may change what earlier entries describe, which a "
                  "revert's read finds",
}

_LOCK = threading.Lock()
_ENTRIES = []
_STATE = {"next": 1, "dropped": 0, "sourceChars": 0, "started": time.time()}
_READS = threading.local()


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


def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest() if isinstance(s, str) else None


def _path(x):
    """A joined path for a list target, "handle:<id>" for a {handle}, else None."""
    if isinstance(x, list):
        return V.join_path(x)
    if isinstance(x, dict) and isinstance(x.get("handle"), str):
        return "handle:" + x["handle"]
    return None


def _callers():
    """(outermost, innermost) rbx_ tool on this thread's stack: the tool the caller called, and the one that sent."""
    names = []
    f = sys._getframe(2)
    while f is not None:
        n = f.f_code.co_name
        if n.startswith("rbx_"):
            names.append(n)
        f = f.f_back
    return (names[-1], names[0]) if names else (None, None)


def _iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) + (".%03d" % int((t % 1) * 1000))


def _keep_source(text):
    """The source kept for an entry, or None past SOURCE_KEEP (its sha256 is kept either way)."""
    return text if isinstance(text, str) and len(text) <= SOURCE_KEEP else None


# ---------------------------------------------------------------- the record (tools._rbx calls note)
def note(op, args, out):
    """Record one answered op. Called by tools._rbx for every op; never raises, never changes out."""
    try:
        if op == "script_read":
            if out.get("ok") and isinstance(out.get("source"), str):
                _READS.last = (_path(args.get("target")), out["source"], time.time())
            return
        if op not in WRITE_OPS or (op == "call" and args.get("readOnly") is True):
            return
        unknown = bool(out.get("outcomeUnknown"))
        if not out.get("ok") and not unknown:
            return
        tool, via = _callers()
        t = time.time()
        base = {"t": t, "at": _iso(t), "tool": tool, "op": op, "requestId": out.get("requestId"),
                "state": "outcomeUnknown" if unknown else "done"}
        if via and via != tool:
            base["via"] = via
        T = sys.modules.get("mif_roblox.tools")
        groups = getattr(T, "_OPEN_GROUPS", None) if T else None
        if groups:
            base["group"] = groups[-1][0]
        if op == "batch":
            results = out.get("results") if isinstance(out.get("results"), list) else []
            rows = []
            for i, step in enumerate(args.get("ops") or []):
                if not isinstance(step, dict):
                    continue
                res = results[i] if i < len(results) and isinstance(results[i], dict) else {}
                row = _row(step.get("op"), step.get("args") or {}, res, unknown or not res)
                if row is not None:
                    rows.append(dict(base, op=step.get("op"), batch=True, step=i + 1, **row))
        else:
            row = _row(op, args, out, unknown)
            rows = [dict(base, **row)] if row is not None else []
        _add(rows)
    except Exception:  # noqa: BLE001 - the record is a view: it never fails a call
        pass


def _row(op, args, out, unknown):
    """The op-specific fields of one entry."""
    target = _path(args.get("target"))
    if op == "set_props":
        before = out.get("before") if isinstance(out.get("before"), dict) else {}
        after = out.get("after") if isinstance(out.get("after"), dict) else {}
        names = sorted((args.get("props") or {}).keys())
        undecodable = [n for n in names if isinstance(before.get(n), dict) and "str" in before[n] and "v" not in before[n]]
        row = {"target": target, "className": out.get("className"), "properties": names,
               "before": {n: V.decode(before[n]) for n in names if n in before},
               "after": {n: V.decode(after[n]) for n in names if n in after},
               "_wire": {"before": {n: before[n] for n in names if n in before},
                         "after": {n: after[n] for n in names if n in after}}}
        why = ("the outcome is unknown" if unknown else "a target held by handle has no path to read again"
               if target and target.startswith("handle:") else "before was not read for %s" % ", ".join(
                   n for n in names if n not in before) if any(n not in before for n in names) else
               "Studio's before value of %s could not be encoded" % ", ".join(undecodable) if undecodable else None)
        return _mark(row, why)
    if op in ("create", "clone"):
        made = out.get("path") if isinstance(out.get("path"), list) else None
        row = {"target": V.join_path(made) if made else None, "className": out.get("className"),
               "before": None, "after": {"made": V.join_path(made) if made else None, "className": out.get("className")}}
        if op == "create":
            row.update(parent=_path(args.get("parent")), name=args.get("name"),
                       properties=sorted((args.get("props") or {}).keys()))
        else:
            row.update(source=target, parent=_path(args.get("parent")))
        if out.get("outside"):
            return _mark(dict(row, target="handle:" + str(out.get("handle"))), "made outside the place: no undo, no path")
        return _mark(row, "the outcome is unknown" if unknown else None if made else "Studio answered no path made")
    if op == "reparent":
        old = args.get("target") if isinstance(args.get("target"), list) else None
        new = out.get("path") if isinstance(out.get("path"), list) else None
        row = {"target": V.join_path(new) if new else None, "before": {"path": target,
               "parent": V.join_path(old[:-1]) if old else None},
               "after": {"path": V.join_path(new) if new else None, "parent": _path(args.get("parent"))}}
        return _mark(row, "the outcome is unknown" if unknown else None if old and new else
                     "the path before or after is not known (a handle target)")
    if op == "destroy":
        row = {"target": target, "className": out.get("className"), "before": {"path": target,
               "className": out.get("className"), "count": out.get("count")}, "after": None,
               "removedBy": out.get("removedBy"), "all": bool(args.get("all"))}
        return _mark(row, "removed with Parent = nil: no path reaches it to put it back here; rbx_undo does")
    if op == "script_write":
        src = args.get("source")
        last = getattr(_READS, "last", None)
        before = (last[1] if last and last[0] == target and time.time() - last[2] <= READ_FRESH else None)
        if last and last[0] == target:
            _READS.last = None           # a read stands for the one write after it, never a later one
        row = {"target": target, "className": out.get("className"),
               "before": {"sha256": _sha(before), "chars": len(before)} if before is not None else None,
               "after": {"sha256": _sha(out.get("source") if isinstance(out.get("source"), str) else src),
                         "chars": len(src) if isinstance(src, str) else None},
               "_source": {"before": _keep_source(before), "after": _keep_source(src)}}
        why = ("the outcome is unknown" if unknown else "before is unknown: no read of this script came just before "
               "the write" if before is None else "the before source is over %d characters and was not kept"
               % SOURCE_KEEP if row["_source"]["before"] is None else None)
        return _mark(row, why)
    if op == "call":
        try:
            a = json.dumps(args.get("args"), default=str)
        except (TypeError, ValueError):
            a = str(args.get("args"))
        return _mark({"target": target, "method": args.get("method"), "args": a[:500], "before": None,
                      "after": None}, "a generic call's effect is not read: before is unknown")
    if op in ("undo", "redo"):
        return _mark({"target": None, "step": out.get("waypoint") or out.get("name"), "before": None, "after": None},
                     "an undo or redo is put back by its opposite, rbx_redo or rbx_undo")
    return _mark({"target": target, "argNames": sorted(args), "before": None, "after": None},
                 "%s's effect is not read: before is unknown" % op)


def _mark(row, why):
    row["revertable"] = why is None
    if why:
        row["notRevertable"] = why
    return row


def _add(rows):
    if not rows:
        return
    with _LOCK:
        for r in rows:
            r["id"] = _STATE["next"]
            _STATE["next"] += 1
            for k in ("before", "after"):
                s = (r.get("_source") or {}).get(k)
                _STATE["sourceChars"] += len(s) if isinstance(s, str) else 0
            _ENTRIES.append(r)
        while len(_ENTRIES) > MAX_ENTRIES:
            _drop_source(_ENTRIES.pop(0))
            _STATE["dropped"] += 1
        i = 0
        while _STATE["sourceChars"] > SOURCE_BUDGET and i < len(_ENTRIES):
            if _ENTRIES[i].get("_source") and _drop_source(_ENTRIES[i]):
                _ENTRIES[i].update(revertable=False, notRevertable="its sources were dropped to keep the record's size")
            i += 1


def _drop_source(r):
    src = r.get("_source")
    if not src:
        return False
    n = sum(len(v) for v in src.values() if isinstance(v, str))
    _STATE["sourceChars"] -= n
    r["_source"] = {"before": None, "after": None}
    return n > 0


def writes_since(t=None):
    """{count, from, outcomeUnknown}: the writes this process sent and Studio answered (the record's entries) after epoch
    seconds t, or since the record started when t is None or before it. Read by rbx_status (bridgeWritesSince) and
    rbx_close. An entry dropped for size still counts in dropped, which is added when t is before the oldest kept."""
    with _LOCK:
        start = _STATE["started"]
        rows = [r for r in _ENTRIES if t is None or r["t"] > t]
        dropped = _STATE["dropped"] if (t is None or (_ENTRIES and t < _ENTRIES[0]["t"])) else 0
    return {"count": len(rows) + dropped, "from": _iso(t if t is not None and t >= start else start),
            "fromRecordStart": t is None or t < start,
            "outcomeUnknown": sum(1 for r in rows if r.get("state") == "outcomeUnknown")}


def clear():
    """Forget the record (an offline suite's fresh start)."""
    with _LOCK:
        _ENTRIES.clear()
        _STATE.update(next=1, dropped=0, sourceChars=0, started=time.time())


def _public(r):
    return {k: v for k, v in r.items() if not k.startswith("_") and k != "t"}


def _since(since):
    """(epoch seconds, None) or (None, refusal) for since: None, epoch seconds, or local 'YYYY-MM-DDTHH:MM:SS'."""
    if since is None:
        return 0.0, None
    if isinstance(since, (int, float)) and not isinstance(since, bool) and since >= 0:
        return float(since), None
    if isinstance(since, str):
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
            try:
                return time.mktime(time.strptime(since.split(".")[0], fmt)), None
            except ValueError:
                continue
    return None, _no("since is a local time 'YYYY-MM-DDTHH:MM:SS' (or a date), or epoch seconds, got %r" % (since,))


def _session():
    return {"pid": os.getpid(), "started": _iso(_STATE["started"]), "kept": len(_ENTRIES), "dropped": _STATE["dropped"],
            "maxEntries": MAX_ENTRIES}


@_tool
def rbx_change_log(since: Any = None, tool: str = None, target: str = None, limit: int = 200, export: str = None,
                   overwrite: bool = False) -> dict:
    "Roblox Studio: every write the bridge made to the connected Studio in this session (this MCP process), newest last: entries with id, at (local time), tool (the rbx_ tool called; via names the inner one that sent, such as rbx_script_write under rbx_script_replace), op, target (path), properties, before and after where known, className, requestId (the daemon's, which rbx_status request_id reads), group (the undo group it joined), state (done, or outcomeUnknown when the plugin took the call and its answer was lost) and revertable (with notRevertable saying why not). The record is kept in the one call path every plugin op passes through, so nothing per tool records it: set_props' before and after come from the plugin's own reply (read inside the same recording); a script write's before is the read rbx_script_write makes just before it (no extra round trip), and its sources are kept for rbx_change_revert; create and clone record the path and class made; reparent the path and parent before and after; destroy the path and class removed; a batch one entry per step sharing its requestId; a generic call that writes, mesh_build, step_physics and voxels_write their member or op with before unknown; undo and redo the step Studio named. Not recorded, said in notRecorded with each reason: play probes, Run mode and coverage runs (staged and removed in one op, play on a copy), module_require (the module's own code), selection, camera and script tabs (the editor, not the place), writes by the person or by other processes, and writes the plugin refused or that failed (nothing changed). The record is memory: the newest 5000 entries, dropped counted in session. since keeps entries at or after a local time 'YYYY-MM-DDTHH:MM:SS' (or a date) or epoch seconds; tool keeps one tool's entries (tool or via); target keeps entries whose path is target or under it; limit (1-5000, default 200) keeps the newest of those. export, a .json file path (the temp folder, the bridge's home folder or a folder the person lists for writes), writes the filtered entries with session and coverage, then reads the file back and compares the count; a file already there is refused unless overwrite true. No entry matching answers ok false (nothing recorded is not a clean answer). Read only in Studio: nothing is sent to the plugin."
    for k, v in (("overwrite", overwrite),):
        if not isinstance(v, bool):
            return _no("%s is true or false" % k)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 5000:
        return _no("limit is 1-5000")
    if tool is not None and not (isinstance(tool, str) and tool):
        return _no("tool is a tool name such as rbx_set_props")
    tparts = None
    if target is not None:
        tparts = V.split_path(target)
        if not tparts:
            return _no("target is a dot path from game, such as Workspace.MifScratch")
    t0, err = _since(since)
    if err:
        return err
    with _LOCK:
        rows = list(_ENTRIES)
        session = _session()

    def under(r):
        p = V.split_path(r.get("target")) if isinstance(r.get("target"), str) else None
        return bool(p) and p[:len(tparts)] == tparts
    rows = [r for r in rows if r["t"] >= t0 and (tool is None or tool in (r.get("tool"), r.get("via")))
            and (tparts is None or under(r))]
    matched = len(rows)
    rows = [_public(r) for r in rows[-limit:]]
    out = {"ran": True, "count": len(rows), "matched": matched, "entries": rows, "session": session,
           "coverage": COVERAGE, "notRecorded": NOT_RECORDED,
           "filter": {"since": since, "tool": tool, "target": target, "limit": limit}}
    if not rows:
        return dict(out, ok=False, error="no write is recorded in this session%s: nothing to list, which is not a clean "
                                         "answer" % ("" if since is None and tool is None and target is None
                                                     else " that matches the filter"))
    out["ok"] = True
    if export is not None:
        ex = _export(export, overwrite, {"session": session, "coverage": COVERAGE, "notRecorded": NOT_RECORDED,
                                         "filter": out["filter"], "entries": rows})
        out["export"] = ex
        if not ex.get("ok"):
            out.update(ok=False, error=ex.get("error"))
    return out


def _export(path, overwrite, doc):
    if not isinstance(path, str) or not path.lower().endswith(".json"):
        return {"ok": False, "error": "export is a .json file path"}
    path = os.path.abspath(path)
    if not os.path.isdir(os.path.dirname(path)):
        return {"ok": False, "error": "the folder %s does not exist" % os.path.dirname(path)}
    if os.path.exists(path) and not overwrite:
        return {"ok": False, "refusedRule": "exists", "error": "%s exists; overwrite true writes over it" % path}
    import tempfile
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if not any(
        os.path.isfile(os.path.join(p, "mif_write_roots.py")) for p in sys.path if isinstance(p, str)) else None
    import mif_write_roots as W
    from mif_roblox import daemon as D
    refused = W.check(path, project=None, scratch=[tempfile.gettempdir(), D.home()])
    if refused:
        return refused
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, default=str)
    with open(path, encoding="utf-8") as fh:
        back = json.load(fh)
    n = len(back.get("entries") or [])
    ok = n == len(doc["entries"]) and [e.get("id") for e in back["entries"]] == [e.get("id") for e in doc["entries"]]
    return {"ok": ok, "file": path, "entries": n, "bytes": os.path.getsize(path),
            **({} if ok else {"error": "the export read back %d entries, not %d" % (n, len(doc["entries"]))})}


# ---------------------------------------------------------------- the revert
def _get(entry_id):
    with _LOCK:
        for r in _ENTRIES:
            if r["id"] == entry_id:
                return r
    return None


def _resolve(path, view):
    """(exists, className) of path: the dry run's view first, else Studio."""
    if path in view:
        return view[path]
    r = _T()._rbx("resolve", target=V.split_path(path))
    if r.get("ok"):
        return True, r.get("className")
    if r.get("refusedRule") == "not-found" or "not found" in str(r.get("error") or "").lower() \
            or "no child" in str(r.get("error") or "").lower():
        return False, None
    raise RuntimeError("%s could not be read: %s" % (path, r.get("error")))


def _check(e, view):
    """None when entry e may be reverted now, else why not. view holds what a dry run's earlier steps would leave."""
    T = _T()
    op = e["op"]
    if op == "set_props":
        wire = e["_wire"]
        names = sorted(wire["after"])
        cur = {}
        missing = [n for n in names if (e["target"], n) not in view]
        if missing:
            live = view.get(("moved", e["target"]), e["target"])     # a dry run's earlier step moved it back here
            r = T._rbx("get_props", target=V.split_path(live), props=missing)
            if not r.get("ok"):
                return "%s could not be read: %s" % (e["target"], r.get("error"))
            cur.update(r.get("values") if isinstance(r.get("values"), dict) else {})
        cur.update({n: view[(e["target"], n)] for n in names if (e["target"], n) in view})
        changed = [n for n in names if not V.same(wire["after"][n], cur.get(n, {"$t": "missing"}))]
        if changed:
            return "changed since: %s now reads %s, not what the entry wrote (%s)" % (
                ", ".join(changed), {n: V.decode(cur.get(n)) for n in changed},
                {n: e["after"].get(n) for n in changed})
        return None
    if op in ("create", "clone"):
        ok, cls = _resolve(e["target"], view)
        if not ok:
            return "changed since: %s is gone" % e["target"]
        if e.get("className") and cls != e["className"]:
            return "changed since: %s is a %s now, not the %s made" % (e["target"], cls, e["className"])
        return None
    if op == "reparent":
        ok, _c = _resolve(e["after"]["path"], view)
        if not ok:
            return "changed since: nothing is at %s" % e["after"]["path"]
        if not _resolve(e["before"]["parent"], view)[0]:
            return "its old parent %s is gone" % e["before"]["parent"]
        if _resolve(e["before"]["path"], view)[0]:
            return "its old path %s is taken by another instance: moving it back would make two of that name" % (
                e["before"]["path"])
        return None
    if op == "script_write":
        sha = view.get(("script", e["target"]))
        if sha is None:
            r = T._rbx("script_read", target=V.split_path(e["target"]))
            if not r.get("ok"):
                return "%s could not be read: %s" % (e["target"], r.get("error"))
            sha = _sha(r.get("source"))
        if sha != e["after"]["sha256"]:
            return "changed since: %s's source is sha256 %s now, not the %s the entry wrote" % (
                e["target"], (sha or "")[:12], e["after"]["sha256"][:12])
        return None
    return e.get("notRevertable") or "%s is not revertable" % op


def _effect(e, view):
    """What reverting e leaves, written into a dry run's view."""
    op = e["op"]
    if op == "set_props":
        for n, w in e["_wire"]["before"].items():
            view[(e["target"], n)] = w
    elif op in ("create", "clone"):
        view[e["target"]] = (False, None)
    elif op == "reparent":
        view[e["before"]["path"]] = _resolve(e["after"]["path"], view)
        view[("moved", e["before"]["path"])] = view.get(("moved", e["after"]["path"]), e["after"]["path"])
        view[e["after"]["path"]] = (False, None)
    elif op == "script_write":
        view[("script", e["target"])] = e["before"]["sha256"]


def _plan_row(e):
    row = {"id": e["id"], "op": e["op"], "tool": e.get("tool"), "target": e.get("target")}
    if e["op"] == "set_props":
        row.update(set=e["before"], was=e["after"])
    elif e["op"] in ("create", "clone"):
        row["remove"] = e["target"]
    elif e["op"] == "reparent":
        row.update(move=e["after"]["path"], to=e["before"]["parent"])
    elif e["op"] == "script_write":
        row.update(sha256Now=e["after"]["sha256"], sha256Back=e["before"]["sha256"])
    return row


def _apply(e):
    """Revert one instance entry. -> (ok, detail)."""
    T = _T()
    if e["op"] == "set_props":
        wire = e["_wire"]["before"]
        r = T._rbx("set_props", target=V.split_path(e["target"]), props=wire)
        if not r.get("ok"):
            return False, r.get("error") or r
        good, bad = T._judge(wire, r.get("after"))
        return good, ({"readBack": {k: V.decode(v) for k, v in (r.get("after") or {}).items()}} if good
                      else {"mismatch": bad})
    if e["op"] in ("create", "clone"):
        d = T.rbx_destroy(e["target"])
        gone = not _resolve(e["target"], {})[0] if d.get("ok") else False
        return bool(d.get("ok")) and gone, {"removed": e["target"], "readBack": "gone" if gone else d.get("error")
                                            or "still there"}
    if e["op"] == "reparent":
        m = T.rbx_reparent(e["after"]["path"], e["before"]["parent"])
        return bool(m.get("ok")), {"path": m.get("path"), "error": m.get("error")}
    return False, "not an instance entry"


@_tool
def rbx_change_revert(ids: list, dry_run: bool = True) -> dict:
    "Roblox Studio: put chosen rbx_change_log entries back, newest first, each only while its target still holds what the entry wrote. ids is a list of 1-200 entry ids from rbx_change_log. Each entry's target is read first: a set_props entry is reverted when every property still reads its after value (the plugin's own values are sent back, so nothing is re-encoded); a create or clone when the path it made still resolves to the class made (it is removed with rbx_destroy, Parent = nil); a reparent when the instance is still at its new path, its old parent exists and its old path is free; a script_write when the script's sha256 is still the one written and the before source was kept. Any other entry, or one whose target changed since (a later write, a person's edit, an undo), is refused and listed under refused with the reason and the value read now; the rest still go. Entries are taken newest first, so two entries on one property unwind in order. dry_run true (the default) changes nothing and answers plan and refused, judging each later entry against what the earlier ones would leave. dry_run false applies: script sources first - a replace_log record of each script's source now and the source to put back is written and read back, then each is written by rbx_script_write with expect_sha256 the entry's after, so a script edited in between is refused, never overwritten; STUDIO'S UNDO DOES NOT REACH SCRIPT EDITOR WRITES (RB3089), so the answer's scriptRevertId undoes them through rbx_script_replace(revert=<id>). Then every instance entry in ONE undo group (rbx_undo_group), each read back (properties by value, removals by path, moves by parent); a failure cancels the group, so Studio puts every instance entry back as it was, and the answer names it. One rbx_undo undoes the instance part. A revert's own writes enter the change log as rbx_change_revert entries. ok false when an id is unknown, when nothing could be reverted, or when an apply's write fails; refused entries alone leave ok true with the others reverted. Writes need the panel's write mode (scratch mode allows Workspace.MifScratch only)."
    T = _T()
    if not isinstance(dry_run, bool):
        return _no("dry_run is true or false")
    if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_REVERT or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in ids):
        return _no("ids is a list of 1-%d entry ids (whole numbers) from rbx_change_log" % MAX_REVERT)
    if len(set(ids)) != len(ids):
        return _no("ids names an entry more than once")
    entries, unknown = [], []
    for i in ids:
        e = _get(i)
        (entries if e is not None else unknown).append(e if e is not None else i)
    if unknown:
        return _no("no entry %s in this session's change log (rbx_change_log lists them; the newest %d are kept)"
                   % (", ".join(str(i) for i in unknown), MAX_ENTRIES), unknown=unknown)
    entries.sort(key=lambda e: -e["id"])
    plan, refused, view = [], [], {}
    for e in entries:
        if not e.get("revertable"):
            refused.append({"id": e["id"], "op": e["op"], "target": e.get("target"),
                            "why": e.get("notRevertable") or "not revertable"})
            continue
        if not dry_run:
            plan.append(e)          # an apply reads each target right before its own write, in order
            continue
        try:
            why = _check(e, view)
        except RuntimeError as exc:
            why = str(exc)
        if why:
            refused.append({"id": e["id"], "op": e["op"], "target": e.get("target"), "why": why})
        else:
            plan.append(e)
            _effect(e, view)
    out = {"ran": True, "dryRun": dry_run, "refused": refused}
    if dry_run:
        out.update(ok=bool(plan), plan=[_plan_row(e) for e in plan])
        if not plan:
            out["error"] = "none of the %d entries can be reverted now (refused lists why)" % len(entries)
        return out
    scripts = [e for e in plan if e["op"] == "script_write"]
    inst = [e for e in plan if e["op"] != "script_write"]
    done = []
    if scripts:
        ready = []
        for e in scripts:
            try:
                why = _check(e, {})
            except RuntimeError as exc:
                why = str(exc)
            if why:
                refused.append({"id": e["id"], "op": e["op"], "target": e["target"], "why": why})
            else:
                ready.append(e)
        if ready:
            from mif_roblox import domain_edit as DE
            rid = hashlib.sha256(("%s|change-revert|%r" % (time.time(), [e["id"] for e in ready])).encode("utf-8")
                                 ).hexdigest()[:16]
            rec = {"id": rid, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "find": None, "replace": None,
                   "pattern": False, "from": "rbx_change_revert", "entries": [e["id"] for e in ready],
                   "scripts": [{"path": V.split_path(e["target"]), "before": e["_source"]["after"],
                                "sha256Before": e["after"]["sha256"], "after": e["_source"]["before"],
                                "sha256After": e["before"]["sha256"]} for e in ready]}
            if any(x["before"] is None for x in rec["scripts"]):
                bad = [e["id"] for e, x in zip(ready, rec["scripts"]) if x["before"] is None]
                return dict(out, ok=False, error="the after source of entries %s was not kept, so the record that undoes "
                                                 "this revert could not be written: nothing was written" % bad)
            try:
                out["scriptRecord"] = DE._write_record(rec)
            except Exception as exc:  # noqa: BLE001 - no record, no write: it is the only way back
                return dict(out, ok=False, error="the replace_log record could not be written (%s: %s), so nothing was "
                                                 "written" % (type(exc).__name__, exc))
            out["scriptRevertId"] = rid
            for e in ready:
                w = T.rbx_script_write(e["target"], e["_source"]["before"], expect_sha256=e["after"]["sha256"],
                                       allow_syntax_errors=True)
                row = {"id": e["id"], "op": "script_write", "target": e["target"], "verified": bool(w.get("verified")),
                       "sha256": w.get("sha256")}
                if not w.get("ok"):
                    row["error"] = w.get("refusedRule") or w.get("error")
                    out.update(done=done + [row], ok=False, failedAt=e["id"],
                               error="writing %s back failed (%s); scripts written before it are undone by "
                                     "rbx_script_replace(revert=%r)" % (e["target"], row["error"], rid))
                    return out
                done.append(row)
            out["scriptUndo"] = ("rbx_script_replace(revert=%r): Studio's undo does not reach script editor writes"
                                 % rid)
    if inst:
        g = T.begin_group("MifBridge change revert")
        if not g.get("ok"):
            return dict(out, done=done, ok=False, error="the undo group did not open: %s" % g.get("error"))
        applied = []
        try:
            for e in inst:
                why = _check(e, {})
                if why:
                    refused.append({"id": e["id"], "op": e["op"], "target": e.get("target"), "why": why})
                    continue
                good, detail = _apply(e)
                if not good:
                    raise RuntimeError("entry %d (%s %s): %s" % (e["id"], e["op"], e.get("target"), detail))
                applied.append(dict({"id": e["id"], "op": e["op"], "target": e.get("target"), "verified": True},
                                    **(detail if isinstance(detail, dict) else {})))
        except Exception as exc:  # noqa: BLE001 - a half-done revert is cancelled whole
            T.rbx_undo_group("cancel")
            return dict(out, done=done, ok=False, cancelled=True,
                        error="the instance revert failed and its group was cancelled (Studio put those back): %s%s"
                              % (exc, "; the script writes stand - rbx_script_replace(revert=%r) undoes them"
                                 % out["scriptRevertId"] if out.get("scriptRevertId") else ""))
        c = T.rbx_undo_group("commit")
        if not c.get("ok"):
            return dict(out, done=done + applied, ok=False, error="the undo group did not commit: %s" % c.get("error"))
        done += applied
        if applied:
            out["undo"] = "one rbx_undo puts the %d instance entries back as they were before this revert" % len(applied)
    out.update(done=done, reverted=len(done), ok=bool(done))
    if not done:
        out["error"] = "nothing was reverted (refused lists why)"
    return out
