# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox Studio: models to and from local .rbxm files, with no dialog - a kept library of a game's pieces.

    rbx_model_export  instances serialized by SerializationService:SerializeInstancesAsync (plugin-reachable, security
                      None, 0.748 catalog) and written to a .rbxm file, read back by MifBridge's binary reader
    rbx_model_import  a .rbxm file deserialized by SerializationService:DeserializeInstancesAsync and parented under a
                      scratch parent in one undo step, then scanned with rbx_backdoor_scan before anything is moved
                      into the game

Measured 2026-11-29 on Studio 0.748 (RB3092): SerializeInstancesAsync with a list of paths answers a buffer whose bytes
are a binary model ("<roblox!" header) - the same format a saved .rbxm holds. A buffer crosses the plugin at most 1 MB a
call, so a larger model is refused by name (export it in parts). Plugin:PromptSaveSelectionAsync would open a save
dialog, which the bridge never does (catalog OPENS_DIALOG). No plugin change. NEVER RAISE.
"""
import base64
import functools
import hashlib
import os
from typing import Any

from mif_roblox import values as V

__all__ = []

LIMIT = 1048576
MAGIC = b"<roblox!"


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


def read_model(blob):
    """(rows [{path, className}], None) of a binary model's instances by MifBridge's place reader, or (None, why)."""
    if not blob.startswith(MAGIC):
        return None, "not a binary model (no <roblox! header)"
    try:
        from mif_roblox import place_manifest as PM
        _fmt, rows, _und = PM.read(blob, ".rbxl")
    except Exception as exc:  # noqa: BLE001 - an unreadable file is named with its reason
        return None, "the model does not read: %s: %s" % (type(exc).__name__, exc)
    return [{"path": list(r["path"]), "className": r["className"]} for r in rows], None


def _count(parts):
    q = _T()._rbx("query", root=list(parts), page=0, pageSize=1)
    return q.get("total") if q.get("ok") else None


@_tool
def rbx_model_export(targets: list, file: str, overwrite: bool = False) -> dict:
    "Roblox Studio: write instances to a local .rbxm file with no dialog, as a kept library entry of a game's pieces. targets is a list of 1-50 paths (each instance is written with its descendants); file is the .rbxm path to write. The instances are serialized by SerializationService:SerializeInstancesAsync in the connected Studio (a binary model, the format Studio's own Save to File writes, measured 2026-11-29) and the bytes written to file, then read back from disk by MifBridge's binary reader: instances and classes (each class with its count), and the file's sha256 and size. The count is checked against Studio's own (each target plus its descendants); a mismatch is answered with both numbers. A file already there is refused unless overwrite true. A buffer crosses the plugin at most 1 MB a call, so a model over 1 MB is refused over-limit: export it in parts. Scripts keep their Source, and attributes and tags are kept (rbx_model_import brings them back). Read only in Studio; writes the file only."
    T = _T()
    if not isinstance(targets, list) or not 1 <= len(targets) <= 50 or not all(isinstance(t, str) and t for t in targets):
        return _no("targets is a list of 1-50 instance paths")
    if not isinstance(file, str) or not file.lower().endswith(".rbxm"):
        return _no("file is the .rbxm path to write")
    if not isinstance(overwrite, bool):
        return _no("overwrite is true or false")
    file = os.path.abspath(file)
    if not os.path.isdir(os.path.dirname(file)):
        return _no("the folder %s does not exist" % os.path.dirname(file))
    if os.path.exists(file) and not overwrite:
        return _no("%s exists; overwrite true replaces it" % file, refusedRule="exists")
    parts = []
    for t in targets:
        p = V.split_path(t)
        if not p or not T._rbx("resolve", target=p).get("ok"):
            return _no("%s is not an instance in the open place" % t, refusedRule="not-found")
        parts.append(p)
    want = 0
    for p in parts:
        c = _count(p)
        want = None if c is None or want is None else want + c + 1
    r = T.rbx_call("SerializationService", "SerializeInstancesAsync", [[V.join_path(p) for p in parts]], timeout=60)
    if not r.get("ok"):
        return dict(r, ok=False)
    val = r.get("value") if isinstance(r.get("value"), dict) else {}
    if not val.get("base64"):
        if (val.get("length") or 0) > LIMIT or "1 MB" in str(r.get("value")):
            return {"ok": False, "ran": True, "refusedRule": "over-limit", "bytes": val.get("length"),
                    "error": "the model is %s bytes; a buffer crosses the plugin at most 1 MB a call: export the "
                             "targets in parts" % val.get("length")}
        return {"ok": False, "ran": True, "error": "SerializeInstancesAsync answered no bytes: %r" % (r.get("value"),)}
    blob = base64.b64decode(val["base64"])
    rows, why = read_model(blob)
    if rows is None:
        return {"ok": False, "ran": True, "error": "Studio's bytes are %s" % why}
    with open(file, "wb") as fh:
        fh.write(blob)
    with open(file, "rb") as fh:
        back = fh.read()
    if back != blob:
        return {"ok": False, "ran": True, "error": "%s reads back different from what was written" % file}
    classes = {}
    for x in rows:
        classes[x["className"]] = classes.get(x["className"], 0) + 1
    out = {"ok": want is None or want == len(rows), "ran": True, "file": file, "bytes": len(blob),
           "sha256": hashlib.sha256(blob).hexdigest(), "instances": len(rows), "classes": classes,
           "instancesInStudio": want, "targets": [V.join_path(p) for p in parts]}
    if want is not None and want != len(rows):
        out["error"] = ("the file holds %d instances and Studio %d: an instance whose Archivable is false is not "
                        "serialized" % (len(rows), want))
    return out


@_tool
def rbx_model_import(file: str, parent: Any = "Workspace.MifScratch", scan: bool = True) -> dict:
    "Roblox Studio: bring a local .rbxm file into the open place under a scratch parent, to check it before it is moved into the game. file is a binary model (.rbxm, as rbx_model_export or Studio writes; checked by its <roblox! header and read by MifBridge's binary reader first, so its instances and classes are known before anything is sent); parent is where its top instances go (default Workspace.MifScratch, the scratch folder; made when it is the default and missing). The bytes go to SerializationService:DeserializeInstancesAsync in the connected Studio and the instances it answers are parented under parent inside ONE undo group, so one rbx_undo removes the import; each top instance is read back by path, and the count under them is checked against the file's. With scan true (the default) rbx_backdoor_scan runs over the imported scripts and its findings are answered in scan (loadstring, require by asset id, HTTP to unknown hosts, obfuscated strings...): a free model's planted script is found before the model leaves the scratch folder. ok false when the import fails or the scan has a finding not warned. A file over 1 MB is refused over-limit (a buffer crosses the plugin at most 1 MB a call). Writes need the panel's write mode (scratch mode allows Workspace.MifScratch only)."
    T = _T()
    if not isinstance(file, str) or not os.path.isfile(file):
        return _no("file is an existing .rbxm file: %r" % (file,))
    if not isinstance(scan, bool):
        return _no("scan is true or false")
    with open(file, "rb") as fh:
        blob = fh.read()
    if len(blob) > LIMIT:
        return _no("%s is %d bytes; a buffer crosses the plugin at most 1 MB a call" % (file, len(blob)),
                   refusedRule="over-limit")
    rows, why = read_model(blob)
    if rows is None:
        return _no("%s is %s" % (os.path.basename(file), why))
    tops = [r for r in rows if len(r["path"]) == 1]
    pparts = V.split_path(parent) if isinstance(parent, str) else None
    if not pparts:
        return _no("parent is a path")
    if not T._rbx("resolve", target=pparts).get("ok"):
        if pparts == ["Workspace", "MifScratch"]:
            c = T.rbx_create("Folder", "Workspace", name="MifScratch")
            if not c.get("ok"):
                return dict(c, ok=False)
        else:
            return _no("parent %s does not exist" % parent, refusedRule="not-found")
    names = [t["path"][0] for t in tops]
    clash = [n for n in names if T._rbx("resolve", target=pparts + [n]).get("ok")]
    if clash:
        return _no("%s already holds %s: import under another parent, or remove them first" % (parent, ", ".join(clash)),
                   refusedRule="exists")
    g = T.rbx_undo_group("begin", "MifBridge import %s" % os.path.basename(file))
    if not g.get("ok"):
        return dict(g, ok=False)
    try:
        d = T.rbx_call("SerializationService", "DeserializeInstancesAsync",
                       [base64.b64encode(blob).decode("ascii")], timeout=60)     # a buffer argument is base64 text
        if not d.get("ok"):
            raise RuntimeError("DeserializeInstancesAsync: %s" % (d.get("error") or d))
        made = d.get("value")
        handles = made if isinstance(made, list) else (made.get("v") if isinstance(made, dict) else None)
        if not isinstance(handles, list) or len(handles) != len(tops):
            raise RuntimeError("DeserializeInstancesAsync answered %r for %d top instances" % (str(made)[:200], len(tops)))
        for h in handles:
            # DeserializeInstancesAsync answers each top instance as {handle, className} (measured, RB3092); a
            # handle target is {handle} alone
            if not (isinstance(h, dict) and h.get("handle")):
                raise RuntimeError("an imported instance came back as %r, not a handle" % (h,))
            tgt = {"handle": h["handle"]}
            m = T.rbx_reparent(tgt, V.join_path(pparts))
            if not m.get("ok"):
                raise RuntimeError("parenting an imported instance failed: %s" % m.get("error"))
    except Exception as exc:  # noqa: BLE001 - a half import is cancelled whole
        T.rbx_undo_group("cancel")
        return {"ok": False, "ran": True, "error": "the import failed and was cancelled: %s" % exc}
    T.rbx_undo_group("commit")
    placed = [V.join_path(pparts + [n]) for n in names]
    got = sum((_count(pparts + [n]) or 0) + 1 for n in names)
    out = {"ran": True, "file": os.path.abspath(file), "placed": placed, "instances": got, "instancesInFile": len(rows),
           "undo": "one rbx_undo removes the import"}
    ok = got == len(rows) and all(T._rbx("resolve", target=V.split_path(p)).get("ok") for p in placed)
    if not ok:
        out["error"] = "Studio holds %d instances under the import and the file %d" % (got, len(rows))
    if scan:
        has_scripts = any(r["className"] in ("Script", "LocalScript", "ModuleScript") for r in rows)
        if has_scripts:
            hits = []
            for p in placed:
                b = T.rbx_backdoor_scan(root=p)
                hits += [f for f in b.get("findings") or [] if f.get("kind") != "script-in-model"]
            hard = [f for f in hits if f.get("severity") not in ("warn", "info")]
            out["scan"] = {"findings": hits, "count": len(hits), "blocking": len(hard)}
            if hard:
                ok = False
                out["error"] = "the imported scripts hold %d backdoor-scan finding(s): %s" % (
                    len(hard), "; ".join("%s line %s (%s)" % (f["script"], f["line"], f["kind"]) for f in hard[:5]))
        else:
            out["scan"] = {"note": "the model holds no script"}
    out["ok"] = ok
    return out
