# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox Studio: a place's scripts as a folder of files in Studio Script Sync's naming, and a folder applied back by hash.

    rbx_project_export  every script under the given roots written to a folder: one .luau file per script in Script
                        Sync's naming, a directory per container, a default.project.json mapping the top folders to
                        services, and mifbridge_project.json (path, class, RunContext, file, sha256 of each script)
    rbx_project_apply   the folder compared with the connected Studio by sha256: what changed, what is new, what was
                        removed; dry run by default; changes written through rbx_script_write with the sha256 Studio
                        held at export, new scripts created under a parent that exists, removals only with
                        allow_delete

THE NAMING is Roblox's Script Sync table (create.roblox.com/docs/scripting/sync, read 2026-11-29, RB3091): name.luau a
ModuleScript; name.server.luau, name.client.luau, name.legacy.luau and name.plugin.luau a Script with RunContext Server,
Client, Legacy and Plugin; name.local.luau a LocalScript; name/init.<type>.luau a script with children; a directory a
Folder. This is NOT the Rojo naming save_audit.sources_from_folder reads (there .client is a LocalScript), so this module
parses its own. Script Sync keeps no attributes or tags; a script carrying any is listed in dropsMetadata, and a
container that is not a Folder (a Model holding a script) is a directory here and listed in containers with its class.

Script-editor writes are not Studio undo steps (RB3089), so an apply keeps the same record rbx_script_replace keeps
(replace_log) and answers a revertId for rbx_script_replace(revert=...). NEVER RAISE.
"""
import functools
import hashlib
import json
import os
import re
import time

from mif_roblox import values as V

__all__ = []

MANIFEST = "mifbridge_project.json"
PROJECT = "default.project.json"
FORMAT = "mifbridge-project/1"
SUFFIX = {("Script", "Server"): ".server.luau", ("Script", "Client"): ".client.luau",
          ("Script", "Legacy"): ".legacy.luau", ("Script", "Plugin"): ".plugin.luau",
          ("LocalScript", None): ".local.luau", ("ModuleScript", None): ".luau"}
BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]|^\s|[\s.]$|^(con|prn|aux|nul|com\d|lpt\d)$', re.I)
MAX_APPLY = 500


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
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def kind_of(name):
    """A file name -> (script name, className, runContext) by Script Sync's table, or None for a file that is not a
    script ('init' as the name means the script is its directory)."""
    for (cls, rc), suf in sorted(SUFFIX.items(), key=lambda kv: -len(kv[1])):
        if name.endswith(suf) and len(name) > len(suf):
            return name[:-len(suf)], cls, rc
    return None


def file_for(path, cls, rc, has_children):
    """The relative file of a script at path (names from the service down): <dirs>/<name><suffix>, or
    <dirs>/<name>/init<suffix> when the script has children."""
    suf = SUFFIX.get((cls, rc if cls == "Script" else None))
    if suf is None:
        return None
    if has_children:
        return "/".join(path) + "/init" + suf
    return "/".join(path[:-1] + [path[-1] + suf])


def plan_export(scripts, tree=None):
    """scripts [{path, className, runContext?, source, tags?, attributes?}] -> (files [{path, file, ...}], skipped)."""
    paths = [tuple(s["path"]) for s in scripts]
    classes = {tuple(r["path"]): r.get("className") for r in tree or []}
    files, skipped, seen = [], [], {}
    for s in scripts:
        p = list(s["path"])
        why = None
        bad = [n for n in p if BAD_NAME.search(n or " ") or n in ("", ".", "..")]
        if bad:
            why = "the name %r cannot be a file name (Script Sync's rule: names compatible with the file system)" % bad[0]
        has_children = any(len(q) > len(p) and q[:len(p)] == tuple(p) for q in paths)
        rc = s.get("runContext") or ("Legacy" if s.get("className") == "Script" else None)
        f = None if why else file_for(p, s.get("className"), rc, has_children)
        if not why and f is None:
            why = "a %s with RunContext %s has no Script Sync name" % (s.get("className"), rc)
        if not why:
            key = f.lower()
            if key in seen:
                why = "two scripts would be the same file %s (same-named siblings, or names differing only in case): " \
                      "Script Sync refuses duplicate names" % f
                skipped.append({"path": V.join_path(seen[key]), "why": why})
            seen[key] = p
        if why:
            skipped.append({"path": V.join_path(p), "why": why})
            continue
        row = {"path": p, "className": s.get("className"), "runContext": rc if s.get("className") == "Script" else None,
               "file": f, "sha256": _sha(s.get("source")), "source": s.get("source") or ""}
        meta = {k: s.get(k) for k in ("tags", "attributes") if s.get(k)}
        if meta:
            row["dropsMetadata"] = meta
        containers = [{"path": V.join_path(p[:i]), "className": classes.get(tuple(p[:i]))}
                      for i in range(2, len(p)) if classes.get(tuple(p[:i])) not in (None, "Folder", "StarterPlayerScripts",
                                                                             "StarterCharacterScripts")
                      and tuple(p[:i]) not in paths]
        if containers:
            row["containers"] = containers
        files.append(row)
    dup = {V.join_path(x["path"]) for x in skipped}
    return [f for f in files if V.join_path(f["path"]) not in dup], skipped


def read_folder(folder):
    """The scripts in a folder by Script Sync's naming: {(path tuple): {path, className, runContext, file, source}}."""
    out = {}
    for dirpath, _dirs, names in os.walk(folder):
        rel = os.path.relpath(dirpath, folder).replace("\\", "/")
        parts = [] if rel == "." else rel.split("/")
        for n in sorted(names):
            k = kind_of(n)
            if k is None:
                continue
            name, cls, rc = k
            p = parts if name == "init" else parts + [name]
            if not p:
                continue
            with open(os.path.join(dirpath, n), encoding="utf-8", newline="") as fh:
                src = fh.read()
            out[tuple(p)] = {"path": list(p), "className": cls, "runContext": rc,
                             "file": "/".join(parts + [n]), "source": src}
    return out


def _scan(roots):
    """Scripts under each root from the connected Studio, with RunContext, tags and attributes (read_many)."""
    from mif_roblox import domain_geo as DG
    T = _T()
    found = []
    for root in roots:
        r = T._rbx("script_scan", root=root)
        if not r.get("ok"):
            return None, r
        if r.get("truncated"):
            return None, _no("the script read under %s was cut short (truncated, Studio's 4 MB a call): export a "
                             "narrower root" % (V.join_path(root) or "game"), ran=True, refusedRule="truncated")
        found += [s for s in r.get("sources") or [] if isinstance(s, dict) and isinstance(s.get("source"), str)]
    if found:
        rows, _route = DG._many([{"target": list(s["path"])} for s in found],
                                calls=[{"method": "GetTags", "args": []}, {"method": "GetAttributes", "args": []}])
        rc_rows, _r = DG._many([{"target": list(s["path"])} for s in found if s.get("className") == "Script"],
                               props=["RunContext"])
        it = iter(rc_rows or [])
        for s, got in zip(found, rows or [None] * len(found)):
            rets = got.get("returns") if isinstance(got, dict) else None
            if isinstance(rets, list) and len(rets) >= 2:
                tags = V.decode(rets[0][0]) if rets[0] else None
                attrs = V.decode(rets[1][0]) if rets[1] else None
                s["tags"] = tags if isinstance(tags, list) else []
                s["attributes"] = attrs if isinstance(attrs, dict) else {}
            if s.get("className") == "Script":
                g = next(it, None)
                v = (g.get("values") or {}).get("RunContext") if isinstance(g, dict) else None
                v = V.decode(v) if isinstance(v, dict) else v
                s["runContext"] = str(v).rsplit(".", 1)[-1] if v is not None else None
    return found, None


def _roots(roots):
    if roots is None:
        from mif_roblox import domain_audit as DA
        return [[s] for s in DA.PLACE_SERVICES], None
    if not isinstance(roots, list) or not roots:
        return None, "roots is a list of paths (such as ['ServerScriptService', 'ReplicatedStorage.Shared']), or omitted"
    out = []
    for r in roots:
        p = V.split_path(r) if isinstance(r, str) else None
        if not p:
            return None, "roots holds %r, not a path" % (r,)
        out.append(p)
    return out, None


@_tool
def rbx_project_export(folder: str, roots: list = None, file: str = None, overwrite: bool = False) -> dict:
    "Roblox Studio: write a place's scripts to a folder of files in Studio Script Sync's naming, for version control and review as a diff. Each script under roots (paths; default every service a place's content lives in) becomes one .luau file at its path - name.luau a ModuleScript, name.server.luau, name.client.luau, name.legacy.luau and name.plugin.luau a Script by its RunContext, name.local.luau a LocalScript, and a script with children name/init.<type>.luau - with a directory for every container (Roblox's own Script Sync table on its Creator documentation, read 2026-11-29). Also written: default.project.json (a project file mapping each top folder to its service) and mifbridge_project.json, the manifest rbx_project_apply reads (format, roots, and per script path, className, runContext, file, sha256). Read from the connected Studio (script_scan, RunContext, tags and attributes by read_many), or with file from a saved place (.rbxlx or binary .rbxl) with no Studio. Script Sync keeps only scripts and folders: a script carrying tags or attributes is listed in dropsMetadata (they are not in the files), a script under a container that is not a Folder (a Model) is listed in containers with its class, and a script whose name cannot be a file name, or two that would be the same file (same-named siblings, or names differing only in case), are not written and are listed in skipped. folder must be empty or missing, or hold an earlier export's mifbridge_project.json and overwrite true (its files are replaced, nothing else in it is touched). Every file is read back and its sha256 checked; written counts them. A read of Studio that is cut short refuses the export; nothing read fails. Writes files only; nothing in Studio is changed."
    if not isinstance(folder, str) or not folder.strip():
        return _no("folder is the folder to write the project to")
    if not isinstance(overwrite, bool):
        return _no("overwrite is true or false")
    folder = os.path.abspath(folder)
    if os.path.isdir(folder) and os.listdir(folder):
        if not os.path.isfile(os.path.join(folder, MANIFEST)):
            return _no("%s is not empty and holds no %s: give an empty or new folder" % (folder, MANIFEST),
                       refusedRule="folder-not-empty")
        if not overwrite:
            return _no("%s holds an earlier export: overwrite true replaces its files" % folder, refusedRule="exists")
    rts, why = _roots(roots)
    if rts is None:
        return _no(why)
    tree = None
    if file is not None:
        from mif_roblox import save_audit as SA
        from mif_roblox import domain_audit as DA
        if not os.path.isfile(file) or os.path.splitext(file)[1].lower() not in (".rbxlx", ".rbxl"):
            return _no("file is an existing .rbxlx or .rbxl place: %r" % (file,))
        sources, _o = SA.sources_from_file(file)
        tree = DA._tree_from_file(file)
        meta = {tuple(r["path"]): r for r in tree}
        scripts = []
        for s in sources:
            if not any(list(s["path"][:len(r)]) == r for r in rts):
                continue
            m = meta.get(tuple(s["path"]), {})
            scripts.append(dict(s, runContext=m.get("runContext"), tags=m.get("tags"), attributes=m.get("attributes")))
        origin = "file"
    else:
        scripts, refusal = _scan(rts)
        if scripts is None:
            return refusal
        origin = "studio"
    if not scripts:
        return _no("no scripts were read under %s: nothing to export" % ", ".join(V.join_path(r) for r in rts), ran=True)
    files, skipped = plan_export(scripts, tree)
    os.makedirs(folder, exist_ok=True)
    written = 0
    for f in files:
        path = os.path.join(folder, *f["file"].split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(f["source"])
        with open(path, encoding="utf-8", newline="") as fh:
            if _sha(fh.read()) != f["sha256"]:
                return _no("%s reads back different from what was written" % path, ran=True)
        written += 1
    tops = sorted({f["file"].split("/")[0] for f in files})
    project = {"name": os.path.basename(folder), "tree": dict({"$className": "DataModel"},
                                                              **{t: {"$path": t} for t in tops})}
    with open(os.path.join(folder, PROJECT), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(project, fh, indent=2)
    man = {"format": FORMAT, "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%S"), "origin": origin,
           "roots": [V.join_path(r) for r in rts],
           "scripts": [{k: f[k] for k in ("path", "className", "runContext", "file", "sha256")} for f in files]}
    with open(os.path.join(folder, MANIFEST), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(man, fh, indent=1)
    with open(os.path.join(folder, MANIFEST), encoding="utf-8") as fh:
        if len(json.load(fh)["scripts"]) != len(files):
            return _no("the manifest reads back different", ran=True)
    drops = [{"path": V.join_path(f["path"]), **f["dropsMetadata"]} for f in files if f.get("dropsMetadata")]
    cont = [{"path": V.join_path(f["path"]), "containers": f["containers"]} for f in files if f.get("containers")]
    out = {"ok": not skipped, "ran": True, "folder": folder, "origin": origin, "scripts": len(scripts),
           "written": written, "skipped": skipped, "dropsMetadata": drops, "containers": cont,
           "manifest": os.path.join(folder, MANIFEST), "project": os.path.join(folder, PROJECT),
           "naming": "Studio Script Sync, as Roblox's Creator documentation names it (read 2026-11-29)"}
    if skipped:
        out["error"] = "%d script(s) could not be written as files (skipped): %s" % (
            len(skipped), "; ".join("%s: %s" % (x["path"], x["why"][:80]) for x in skipped[:5]))
    return out


@_tool
def rbx_project_apply(folder: str, dry_run: bool = True, allow_delete: bool = False) -> dict:
    "Roblox Studio: apply a folder written by rbx_project_export back to the connected Studio, writing only what differs. The folder's .luau files are read by Studio Script Sync's naming (name.luau ModuleScript; .server, .client, .legacy, .plugin a Script by RunContext; .local a LocalScript; name/init.<type>.luau a script with children) and compared by sha256 with the scripts Studio holds now and with mifbridge_project.json (what was exported). Each script is one of: same; changed (the file differs and Studio still holds what was exported: written through rbx_script_write with expect_sha256 the exported sha256, compile-checked, read back); conflict (both the file and Studio changed since the export: never written, listed); new (a file with no script in Studio: created with its class and RunContext under its parent, which must exist - else needsParent - then its source written); removed (in the manifest, gone from the folder: listed, and destroyed only with allow_delete true and only while Studio still holds what was exported); kindChanged (the file's suffix names another class or RunContext than Studio's: listed, not applied). dry_run true (the default) answers the lists and writes nothing. An apply writes at most 500 scripts; before the first write it keeps a record of every source it will replace (the bridge's replace_log) and answers revertId: rbx_script_replace(revert=revertId) puts the changed scripts back, because Studio's undo does not reach a script editor write (RB3089); creates and deletes are Studio undo steps. ok false on a conflict, needsParent or kindChanged row, or when a write fails (failedAt). A folder with no manifest, or one whose files name no script, is refused. Writes need the panel's write mode (scratch mode allows Workspace.MifScratch only)."
    T = _T()
    if not isinstance(folder, str) or not os.path.isfile(os.path.join(folder, MANIFEST)):
        return _no("folder is a folder rbx_project_export wrote (it holds %s)" % MANIFEST)
    for k, v in (("dry_run", dry_run), ("allow_delete", allow_delete)):
        if not isinstance(v, bool):
            return _no("%s is true or false" % k)
    try:
        with open(os.path.join(folder, MANIFEST), encoding="utf-8") as fh:
            man = json.load(fh)
    except (OSError, ValueError) as exc:
        return _no("%s does not read: %s" % (MANIFEST, exc))
    if man.get("format") != FORMAT:
        return _no("%s is format %r; this reads %s" % (MANIFEST, man.get("format"), FORMAT))
    disk = read_folder(folder)
    if not disk:
        return _no("no file in %s names a script by Script Sync's naming" % folder, ran=True)
    exported = {tuple(s["path"]): s for s in man.get("scripts") or []}
    rts = [V.split_path(r) for r in man.get("roots") or []]
    studio, refusal = _scan([r for r in rts if r])
    if studio is None:
        return refusal
    now = {tuple(s["path"]): s for s in studio}
    rows = {k: [] for k in ("same", "changed", "conflict", "new", "removed", "kindChanged", "needsParent")}
    for key, d in sorted(disk.items()):
        p = V.join_path(list(key))
        fsha = _sha(d["source"])
        cur, exp = now.get(key), exported.get(key)
        if cur is None:
            parent = list(key[:-1])
            have = T._rbx("resolve", target=parent).get("ok") if parent else False
            rows["new" if have else "needsParent"].append({"path": p, "className": d["className"],
                                                           "runContext": d["runContext"], "file": d["file"],
                                                           "_d": d})
            continue
        crc = cur.get("runContext") if cur.get("className") == "Script" else None
        if cur.get("className") != d["className"] or (d["className"] == "Script" and (crc or "Legacy") != d["runContext"]):
            rows["kindChanged"].append({"path": p, "studio": [cur.get("className"), crc],
                                        "file": [d["className"], d["runContext"]]})
            continue
        ssha = _sha(cur.get("source"))
        if ssha == fsha:
            rows["same"].append(p)
        elif exp is not None and ssha == exp["sha256"]:
            rows["changed"].append({"path": p, "file": d["file"], "sha256Studio": ssha, "sha256File": fsha, "_d": d,
                                    "_cur": cur})
        else:
            rows["conflict"].append({"path": p, "file": d["file"], "sha256Studio": ssha, "sha256File": fsha,
                                     "sha256Exported": (exp or {}).get("sha256"),
                                     "why": "Studio's script changed since the export as well as the file" if exp
                                     else "the script is not in the manifest and Studio's differs from the file"})
    for key, exp in exported.items():
        if key not in disk:
            cur = now.get(key)
            rows["removed"].append({"path": V.join_path(list(key)), "inStudio": cur is not None,
                                    "unchangedInStudio": cur is not None and _sha(cur.get("source")) == exp["sha256"]})

    def public(lst):
        return [{k: v for k, v in x.items() if not k.startswith("_")} if isinstance(x, dict) else x for x in lst]
    out = {"ran": True, "dryRun": dry_run, "folder": os.path.abspath(folder), "files": len(disk),
           **{k: public(v) for k, v in rows.items()}, "counts": {k: len(v) for k, v in rows.items()}}
    blocking = rows["conflict"] or rows["kindChanged"] or rows["needsParent"]
    todo = len(rows["changed"]) + len(rows["new"]) + (len(rows["removed"]) if allow_delete else 0)
    if dry_run or not todo:
        out["ok"] = not blocking
        if blocking:
            out["error"] = "%d conflict, %d kindChanged, %d needsParent row(s): read them before an apply" % (
                len(rows["conflict"]), len(rows["kindChanged"]), len(rows["needsParent"]))
        return out
    if todo > MAX_APPLY:
        return dict(out, ok=False, refusedRule="budget", error="%d writes; one apply makes at most %d" % (todo, MAX_APPLY))
    from mif_roblox import luau_syntax
    from mif_roblox import domain_edit as DE
    for x in rows["changed"] + rows["new"]:
        bad = luau_syntax.refusal(x["path"], x["_d"]["source"])
        if bad:
            return dict(out, ok=False, refusedRule="syntax", script=x["path"], line=bad.get("line"),
                        error="%s does not compile (line %s: %s); nothing was written" % (x["path"], bad.get("line"),
                                                                                         bad.get("message")))
    rid = hashlib.sha256(("%s|%s" % (time.time(), folder)).encode("utf-8")).hexdigest()[:16]
    rec = {"id": rid, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "find": "rbx_project_apply", "replace": folder,
           "pattern": False, "scripts": [{"path": x["_cur"]["path"], "before": x["_cur"]["source"],
                                          "sha256Before": x["sha256Studio"], "after": x["_d"]["source"],
                                          "sha256After": x["sha256File"]} for x in rows["changed"]]}
    try:
        record = DE._write_record(rec) if rec["scripts"] else None
    except Exception as exc:  # noqa: BLE001 - no record, no apply
        return dict(out, ok=False, error="the apply record could not be written (%s); nothing was written" % exc)
    done = {"changed": [], "created": [], "deleted": []}
    fail = None
    for x in rows["changed"]:
        w = T.rbx_script_write(x["_cur"]["path"], x["_d"]["source"], expect_sha256=x["sha256Studio"])
        if not w.get("ok"):
            fail = (x["path"], w)
            break
        done["changed"].append({"path": x["path"], "sha256": w.get("sha256"), "verified": w.get("verified")})
    if fail is None:
        for x in rows["new"]:
            d = x["_d"]
            parent, name = d["path"][:-1], d["path"][-1]
            w = T.rbx_script_create(d["className"], V.join_path(parent), name, d["source"],
                                    run_context=d["runContext"] if d["className"] == "Script" else None)
            if not w.get("ok"):
                fail = (x["path"], w)
                break
            done["created"].append({"path": x["path"], "className": d["className"], "sha256": w.get("sha256")})
    if fail is None and allow_delete:
        for x in rows["removed"]:
            if not x["inStudio"]:
                continue
            if not x["unchangedInStudio"]:
                x["leftBecause"] = "Studio's script changed since the export"
                continue
            r = T.rbx_destroy(x["path"])
            if not r.get("ok"):
                fail = (x["path"], r)
                break
            done["deleted"].append(x["path"])
    out.update(done=done, revertId=rid if record else None, record=record)
    if fail is not None:
        out.update(ok=False, failedAt=fail[0], write=fail[1],
                   error="applying %s failed (%s): what was done before it is in done; revert the changed scripts with "
                         "rbx_script_replace(revert=%r)" % (fail[0], fail[1].get("refusedRule") or fail[1].get("error"),
                                                            rid))
        return out
    out["ok"] = not blocking and all(c.get("verified") for c in done["changed"])
    if blocking:
        out["error"] = "applied what could be; %d conflict, %d kindChanged, %d needsParent row(s) were not" % (
            len(rows["conflict"]), len(rows["kindChanged"]), len(rows["needsParent"]))
    return out
