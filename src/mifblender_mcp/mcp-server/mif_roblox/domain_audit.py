# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox static audits of a game's scripts (script_audits.py does the checks; this module reads the scripts and the place).

The scripts come from the connected Studio (script_scan under root), a saved place (file: .rbxlx or binary .rbxl) or a
folder of .lua/.luau files - the same three routes as rbx_save_audit (domain_logic._audit_sources). Audits that compare
the scripts with the place (rbx_reference_audit, rbx_remote_map, rbx_context_audit's RunContext, rbx_secrets_scan's
values) read the place's instances from the file (place_manifest's reader) or from Studio (query, read_many); a folder
has no place, and what that leaves unchecked is said in notChecked.
Read only. NEVER RAISE.
"""
import functools
import os
from typing import Any

from mif_roblox import script_audits as SX
from mif_roblox import values as V

__all__ = []

TREE_CAP = 50000            # instances read from a place for a comparison
# The services a place's own content lives in, as a saved place holds them. Studio's own services (CoreGui,
# StylingService, CorePackages...) are not the place: measured live 2026-11-29 on 0.748, StylingService.AvatarSettings
# carries dozens of string attributes of Studio's own, which a whole-game read took for the place's (RB3088).
PLACE_SERVICES = ("Workspace", "Lighting", "MaterialService", "ReplicatedFirst", "ReplicatedStorage",
                  "ServerScriptService", "ServerStorage", "StarterGui", "StarterPack", "StarterPlayer", "Teams",
                  "SoundService", "Chat", "TextChatService", "LocalizationService")
VALUE_CAP = 5000            # StringValues and attribute holders read back from Studio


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


def _sources(root, file, folder, max_scripts):
    from mif_roblox import domain_logic as DL
    return DL._audit_sources(root, file, folder, max_scripts)


RUN_CONTEXT = {"0": "Legacy", "1": "Server", "2": "Client", "3": "Plugin"}
TEXT_CLASSES = ("TextLabel", "TextButton", "TextBox")


def _tree_from_file(file):
    """[{path, className, runContext?, attributes, tags, value?}] of every instance in a saved place, under
    PLACE_SERVICES (what a Studio read covers too, so the two routes compare the same instances)."""
    from mif_roblox import place_manifest as PM
    with open(file, "rb") as fh:
        blob = fh.read()
    _fmt, rows, _und = PM.read(blob, os.path.splitext(file)[1].lower())
    out = []
    for r in rows:
        if not r["path"] or r["path"][0] not in PLACE_SERVICES:
            continue
        props = r.get("properties") or {}
        row = {"path": list(r["path"]), "className": r["className"], "tags": list(r.get("tags") or []),
               "attributes": r.get("attributes") if isinstance(r.get("attributes"), dict) else {}}
        rc = props.get("RunContext")
        if isinstance(rc, dict) and rc.get("v") is not None:
            row["runContext"] = RUN_CONTEXT.get(str(rc["v"]), str(rc["v"]))
        if r["className"] in TEXT_CLASSES and isinstance(props.get("Text"), dict) \
                and isinstance(props["Text"].get("v"), str):
            row["text"] = props["Text"]["v"]
        if r["className"] == "StringValue" and isinstance(props.get("Value"), dict):
            v = props["Value"].get("v")
            if isinstance(v, str):
                row["value"] = v
            else:
                row["valueUnread"] = True     # the manifest reader keeps a long string as its sha256 only
        out.append(row)
    return out


def _tree_from_studio(root_parts, cap=TREE_CAP):
    """([{path, className}], None) of every instance under root in the connected Studio - for the whole game, under
    each of PLACE_SERVICES (the service itself included) - or (None, refusal)."""
    T, out = _T(), []
    roots = [list(root_parts)] if root_parts else [[s] for s in PLACE_SERVICES]
    for rp in roots:
        if not root_parts:
            g = T._rbx("get_props", target=rp, props=["ClassName"])
            if not g.get("ok"):
                continue            # a service this Studio does not have (or has not made yet) holds nothing
            out.append({"path": list(rp), "className": rp[0]})
        page = 0
        while True:
            q = T._rbx("query", root=rp, page=page, pageSize=500, timeout=120)
            if not q.get("ok"):
                if not root_parts and q.get("refusedRule") in ("not-found", "missing"):
                    break
                return None, q
            for m in q.get("matches") or []:
                if isinstance(m, dict) and isinstance(m.get("path"), list):
                    out.append({"path": [str(x) for x in m["path"]], "className": m.get("className")})
            if not q.get("more") or len(out) >= cap:
                break
            page += 1
        if len(out) >= cap:
            break
    return out[:cap], None


def _studio_details(tree, want_runcontext=False, want_values=False, want_tags=False, want_text=False):
    """Fill runContext (Scripts), value (StringValues), tags and attributes from Studio for up to VALUE_CAP instances.
    -> notChecked list."""
    from mif_roblox import domain_geo as DG
    missing = []

    def failed(what, rows_):
        bad = [x for x in rows_ if not isinstance(x, dict) or x.get("error") is not None]
        if bad:
            missing.append("%s of %d instance(s) (read_many: %s)" % (what, len(bad), bad[0].get("error")
                                                                      if isinstance(bad[0], dict) else bad[0]))

    def value(got, name):
        v = (got.get("values") or {}).get(name) if isinstance(got, dict) else None
        try:
            return V.decode(v) if isinstance(v, dict) else v
        except Exception:  # noqa: BLE001 - an undecodable value is unread, not a crash
            return None
    # read_many takes each target as its path, a list of names (resolve's shape), never a dotted string
    if want_runcontext:
        scripts = [r for r in tree if r["className"] == "Script"][:VALUE_CAP]
        rows, _route = DG._many([{"target": list(r["path"])} for r in scripts], props=["RunContext"]) \
            if scripts else ([], None)
        if rows is None:
            missing.append("RunContext of Scripts (read_many failed): every Script counted as Legacy")
        else:
            failed("RunContext", rows)
            for r, got in zip(scripts, rows):
                v = value(got, "RunContext")
                if v is not None:
                    r["runContext"] = str(v).rsplit(".", 1)[-1]
    if want_values:
        vals = [r for r in tree if r["className"] == "StringValue"][:VALUE_CAP]
        rows, _route = DG._many([{"target": list(r["path"])} for r in vals], props=["Value"]) if vals else ([], None)
        if rows is None:
            missing.append("StringValue values (read_many failed)")
        else:
            failed("StringValue values", rows)
            for r, got in zip(vals, rows):
                v = value(got, "Value")
                if isinstance(v, str):
                    r["value"] = v
    if want_text:
        texts = [r for r in tree if r["className"] in TEXT_CLASSES][:VALUE_CAP]
        rows, _route = DG._many([{"target": list(r["path"])} for r in texts], props=["Text"]) if texts else ([], None)
        if rows is None:
            missing.append("UI text (read_many failed)")
        else:
            failed("UI text", rows)
            for r, got in zip(texts, rows):
                v = value(got, "Text")
                if isinstance(v, str):
                    r["text"] = v
    if want_tags:
        some = tree[:VALUE_CAP]
        rows, _route = DG._many([{"target": list(r["path"])} for r in some],
                                calls=[{"method": "GetTags", "args": []}, {"method": "GetAttributes", "args": []}]) \
            if some else ([], None)
        if rows is None:
            missing.append("tags and attributes (read_many failed)")
        else:
            failed("tags and attributes", rows)
            for r, got in zip(some, rows):
                # each call's return is the list of its encoded values: [{"$t": "Array", ...}], [{"$t": "Dictionary", ...}]
                rets = got.get("returns") if isinstance(got, dict) else None
                if isinstance(rets, list) and len(rets) >= 2:
                    tags = V.decode(rets[0][0]) if isinstance(rets[0], list) and rets[0] else None
                    attrs = V.decode(rets[1][0]) if isinstance(rets[1], list) and rets[1] else None
                    r["tags"] = [str(x) for x in tags] if isinstance(tags, list) else []
                    r["attributes"] = attrs if isinstance(attrs, dict) else {}
        if len(tree) > VALUE_CAP:
            missing.append("tags and attributes past the first %d instances" % VALUE_CAP)
    return missing


def _place(root, file, folder, need):
    """(tree or None, notChecked [why], refusal or None) for the audits that compare scripts with the place."""
    if folder is not None:
        return None, ["the place itself: a folder holds scripts only, so nothing was compared with instances (give "
                      "file, or run with a Studio connected)"], None
    if file is not None:
        try:
            return _tree_from_file(file), [], None
        except Exception as exc:  # noqa: BLE001 - an unreadable place is named
            return None, ["the place's instances: %s could not be read (%s: %s)" % (os.path.basename(file),
                                                                                  type(exc).__name__, exc)], None
    parts = [] if root in ("game", None) else V.split_path(root)
    # a reference names paths from the services, so the whole place is read whatever root the scripts came from
    tree, refusal = _tree_from_studio([] if need.get("whole") else (parts or []))
    if tree is None:
        return None, [], refusal
    missing = _studio_details(tree, want_runcontext=need.get("runContext"), want_values=need.get("values"),
                              want_tags=need.get("tags"), want_text=need.get("text"))
    if len(tree) >= TREE_CAP:
        missing.append("instances past the first %d" % TREE_CAP)
    return tree, missing, None


def _go(name, root, file, folder, max_scripts, run, need=None):
    got, refusal = _sources(root, file, folder, max_scripts)
    if got is None:
        return refusal
    sources, origin, truncated, where = got
    if not sources:
        out = SX.answer(name, sources, origin, {"findings": []})
        out.update(where)
        return out
    tree, not_checked = None, []
    if need:
        tree, not_checked, refusal = _place(root, file, folder, need)
        if refusal is not None:
            return refusal
    res = run(sources, tree)
    if res.get("empty"):
        out = SX.answer(name, sources, origin, {"findings": []}, truncated=truncated)
        out.update(ok=False, error=res.get("emptyWhy") or "nothing of the kind this audit checks was found in %d "
                                                          "scripts: nothing checked is not clean" % len(sources))
        out.update(where)
        return out
    out = SX.answer(name, sources, origin, res, truncated=truncated)
    if not_checked:
        out["notChecked"] = not_checked
    out.update(where)
    return out


def _severity_gate(out):
    """ok stays false only for findings without a softer severity: warn and info rows are listed, not failed."""
    if out.get("ok") is False and out.get("findings") is not None and out.get("count"):
        hard = [f for f in out["findings"] if f.get("severity") not in ("warn", "info")]
        if not hard and not out.get("truncated"):
            out["ok"] = True
            out["note"] = "warn and info rows only (%d): read them, nothing here is certain to break" % out["count"]
            out.pop("error", None)
    return out




@_tool
def rbx_context_audit(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: a static check that each script runs where it is and uses only its own side's API. Findings, each with its script, line, kind, why and fix: client-api-on-server (a server Script naming LocalPlayer, UserInputService, ContextActionService, GetMouse, RenderStepped, BindToRenderStep, SetCore, FireServer, InvokeServer or OnClientEvent; also a module under ServerStorage or ServerScriptService naming one), server-api-on-client (a LocalScript, or a Script whose RunContext is Client, naming DataStoreService, ServerStorage, ServerScriptService, MessagingService, MemoryStoreService, FireClient, FireAllClients, OnServerEvent, OnServerInvoke, FilterStringAsync, ProcessReceipt, BanAsync, GetSecret, AwardBadgeAsync, TeleportAsync, PostAsync or RequestAsync), localscript-will-not-run (a LocalScript outside StarterPlayerScripts, StarterCharacterScripts, StarterGui, StarterPack, ReplicatedFirst, PlayerGui or Backpack; under Workspace it is warned, since a character model runs one), script-will-not-run (a Script with RunContext Legacy outside Workspace and ServerScriptService) and mixed-module (a ModuleScript naming both sides' members, warned). A member the scanned scripts define as their own (function M:SetCore) is left out, and code only reached in Studio is skipped. RunContext is read from the place: the file's instances, or read_many from the connected Studio; with folder, every Script counts as Legacy and notChecked says so. modules lists each module's client and server members. ok false on a finding that is not warned; a run that read no scripts fails. Static: a ModuleScript's side is where it is required, which is not traced (cannotSee). Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    def run(sources, tree):
        return SX.context_audit(sources, tree)
    return _severity_gate(_go("rbx_context_audit", root, file, folder, max_scripts, run,
                              need={"runContext": True, "whole": False}))


@_tool
def rbx_deprecated_scan(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: every use of a deprecated member, class or global in a game's scripts, with what replaced it. Findings, each with its script, line, kind, the member and the fix: deprecated-member (a .x or :x( whose name is tagged Deprecated on every class that has a member of that name in the catalog of the Studio build MifBridge was generated from - so FindPartOnRay, GetPrimaryPartCFrame, FilterStringForPlayerAsync are found, and Velocity, deprecated on BasePart and live elsewhere, is not; the classes carrying it are named, and rbx_describe_member gives the replacement), deprecated-class (a class the catalog tags Deprecated named as a string to Instance.new, IsA, FindFirstChildOfClass, FindFirstChildWhichIsA, FindFirstAncestorOfClass or GetService: BodyVelocity, BodyGyro, BodyPosition, Hint, Message, Hat...), deprecated-global (wait, spawn, delay, ypcall, elapsedTime and their capitalised forms called as globals - task.wait, task.spawn, task.delay, pcall, os.clock replace them) and deprecated-alias (the lower-case method aliases :connect, :disconnect, :wait, :remove, :children, :clone, :destroy, :findFirstChild, :getChildren, :isA, :service). A name a scanned script defines as its own function or table field, or as a local, is left out. ok false when anything is found; a run that read no scripts fails. deprecatedMembers and deprecatedClasses count what the catalog holds. Static (cannotSee): saved property values are not read, only scripts. Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    T = _T()
    cat, err = T._catalog()
    if err:
        return err

    def run(sources, _tree):
        return SX.deprecated_scan(sources, cat.classes)
    return _go("rbx_deprecated_scan", root, file, folder, max_scripts, run)


@_tool
def rbx_backdoor_scan(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000,
                      allow_hosts: list = None, own_ids: list = None) -> dict:
    "Roblox: a static scan for the patterns inserted free-model malware is known by, before a model is kept or a place is published. Findings, each with its script, line, kind, why and fix: loadstring (runs text as code), fenv (getfenv or setfenv), require-by-id (require of an asset id number, or of tonumber(...): a Creator Store module its owner can change; ids of the person's own modules go in own_ids), http-unknown-host (an HttpService GetAsync, PostAsync or RequestAsync to a literal URL whose host is not roblox.com, rbxcdn.com or one named in allow_hosts), http-computed-url (a URL built at run time, warned), insert-at-runtime (InsertService LoadAsset, LoadAssetVersion or game:GetObjects, warned), prompt-in-model (a purchase prompt from a script inside a Workspace model, warned), obfuscated-string (string.char of 12 or more numbers, or 20 or more escaped bytes on a line), obfuscated-line (a line over 3,000 characters, warned), suspicious-name (a script named like malware or a fix: Vaccine, Virus, Infected, Spread, Anti-Lag, Fix Lag, Loader, a name of only dots or spaces..., warned) and script-in-model (a Script or LocalScript inside a Workspace model, info: free models carry their own). httpHosts lists every host a literal URL reaches, by script and line. allow_hosts is a list of host names (a host matches itself and its subdomains); own_ids a list of asset ids. ok false on any finding not warned or info; a run that read no scripts fails. Static (cannotSee): code fetched or built at run time is not read, and absence is not proven. Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    if allow_hosts is not None and (not isinstance(allow_hosts, list) or not all(isinstance(h, str) and h and "/" not in h
                                                                                  for h in allow_hosts)):
        return _no("allow_hosts is a list of host names such as ['api.example.com'] (no scheme, no path)")
    if own_ids is not None and (not isinstance(own_ids, list) or not all(
            (isinstance(i, int) and not isinstance(i, bool)) or (isinstance(i, str) and i.isdigit()) for i in own_ids)):
        return _no("own_ids is a list of asset ids (numbers)")

    def run(sources, _tree):
        return SX.backdoor_scan(sources, allow_hosts, own_ids)
    return _severity_gate(_go("rbx_backdoor_scan", root, file, folder, max_scripts, run))


@_tool
def rbx_perf_lint(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: a static performance lint of a game's scripts. A frame function is one connected to RunService's Heartbeat, Stepped, RenderStepped, PreRender, PreAnimation, PreSimulation or PostSimulation, bound with BindToRenderStep, or a while or repeat loop whose only wait is one frame. Findings, each with its script, line, kind, where (the frame signal) and the fix: tree-walk-per-frame (GetChildren or GetDescendants in a frame function), lookup-per-frame (FindFirstChild, WaitForChild, FindFirstChildOfClass, FindFirstChildWhichIsA, FindFirstAncestor or GetService there, warned), connect-per-frame (a :Connect or :Once there), instance-per-frame (Instance.new there), queries-per-frame (3 or more Raycast, GetPartsInPart, GetPartBoundsInBox, GetPartBoundsInRadius, Blockcast or Spherecast in one frame function, warned), instance-new-parent (Instance.new with a parent argument, warned), wait-polling (while wait() do, warned) and concat-in-loop (s = s .. x or ..= inside a loop, warned). ok false on a finding not warned; a run that read no scripts fails. Static (cannotSee): what a frame costs depends on the instances it touches - rbx_script_profile and rbx_play_probe's frame times measure it. Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."

    def run(sources, _tree):
        return SX.perf_lint(sources)
    return _severity_gate(_go("rbx_perf_lint", root, file, folder, max_scripts, run))


@_tool
def rbx_leak_audit(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: a static check for what piles up as players join and leave. Findings, each with its script, line, kind and the fix: connection-never-disconnected (a :Connect to a signal of a service - RunService, Players, game, workspace, ReplicatedStorage, UserInputService, Lighting, CollectionService, TextChatService or a local bound with GetService - made inside a function connected to PlayerAdded, CharacterAdded, OnServerEvent or ChildAdded, whose connection is not kept in a variable, a table or an argument), player-table-never-cleared (a table indexed by player, plr, character or a .UserId and assigned, with no [key] = nil, table.remove or table.clear of that table anywhere in the script), loop-without-exit (a while true loop started inside such a per-player handler with no break, return or Parent check) and touched-no-debounce (a Touched handler whose body has no if reading a value the handler sets - not a local it makes or a parameter, which start fresh on every call - and reads no clock or attribute, warned). ok false on a finding not warned; a run that read no scripts fails. Static, by name (cannotSee): a connection kept and disconnected through another module is taken as kept; growth over real joins needs rbx_play_probe and rbx_stats. Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."

    def run(sources, _tree):
        return SX.leak_audit(sources)
    return _severity_gate(_go("rbx_leak_audit", root, file, folder, max_scripts, run))


@_tool
def rbx_remote_map(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: every RemoteEvent, RemoteFunction, UnreliableRemoteEvent, BindableEvent and BindableFunction with who uses it - the map rbx_remote_fuzz and rbx_remote_audit aim with. remotes has one row per name: instances (the place's instances of that name and class), handlers (OnServerEvent and OnServerInvoke, with script, line and the handler's arguments after the player), callers (FireServer and InvokeServer, with the argument text sent), senders (FireClient, FireAllClients, InvokeClient), listeners (OnClientEvent, OnClientInvoke) and bindable (Fire, Event, Invoke, OnInvoke). A use is matched to a remote by the string a local was bound to with WaitForChild or FindFirstChild, a .Name set on an Instance.new, or the last name of the chain before the member. Findings: invoked-never-handled (InvokeServer with no OnServerInvoke anywhere: the client yields forever), fired-never-handled (warned), handled-never-fired (info), argument-count-differs (warned) and remote-not-in-place (a name the scripts use that the place holds no remote of, warned; read only from a file or Studio). ok false only on invoked-never-handled. Instances are read from the file, or every instance of the connected Studio (query); with folder there is no place (notChecked). Static, by name (cannotSee): remotes passed through tables or a networking module are not followed. Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."

    def run(sources, tree):
        return SX.remote_map(sources, tree)
    return _severity_gate(_go("rbx_remote_map", root, file, folder, max_scripts, run, need={"whole": True}))


@_tool
def rbx_remote_audit(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: a static check of every server remote handler (OnServerEvent connected, OnServerInvoke set) for what it trusts from the client - the static twin of rbx_remote_fuzz. For each argument after the player: argument-type-unchecked (used with no typeof, type, IsA, tonumber, tostring, assert or a check/validate call on it, and never compared with == or ~=), argument-range-unchecked (used in + - * / or += with no < > <= >= comparison, math.clamp, min, max, floor, or a lookup in a table) and client-names-player (an argument named player, plr, target, victim, user, userId, owner, who or recipient whose members the handler reads: the first parameter is already the sender); and per handler no-cooldown (it changes a value named Cash, Coins, Money, Gems, leaderstats, Value, Points, Gold, XP or Level with += -= or .Value = and reads no os.clock, tick or time, nor a name with cooldown, debounce or rate). audited lists each handler with its arguments, what was checked on each, cooldown and changesValues. ok false on any finding; a run whose scripts hold no server handler fails, since nothing was checked. Static, inside the handler (cannotSee): a check in a function the handler calls is not seen, and a state check before a reward is not judged - rbx_remote_fuzz is the run-time proof. Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."

    def run(sources, _tree):
        r = SX.remote_audit(sources)
        if r.get("empty"):
            r["emptyWhy"] = ("no OnServerEvent or OnServerInvoke handler was found in %d scripts: no remote was audited, "
                             "which is not clean" % len(sources))
        return r
    return _go("rbx_remote_audit", root, file, folder, max_scripts, run)


@_tool
def rbx_reference_audit(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: every name a script looks up from a service, checked against the place. A lookup is a chain from game:GetService(\"X\"), game.X or workspace, or from a local bound to one, through .Name (capitalised), :WaitForChild(\"Name\") and :FindFirstChild(\"Name\"). Findings, each with its script, line, kind, the reference and the fix: infinite-yield (a WaitForChild with no timeout on a name the place does not hold there: it waits forever), name-nowhere (no instance of that name anywhere in the place), path-moved (an instance of that name exists elsewhere, warned), tag-nowhere (CollectionService GetTagged or HasTag of a tag no instance carries and no script adds with AddTag) and attribute-nowhere (GetAttribute of a name no instance holds and no script sets with SetAttribute, warned). A name a scanned script gives an instance (.Name = \"...\") is taken as made at run time and skipped, and a chain through LocalPlayer, Character, PlayerGui, Backpack, leaderstats, Humanoid, HumanoidRootPart, PlayerScripts or CurrentCamera stops there. The place is the file's instances with their tags and attributes, or every instance of the connected Studio (query), with tags and attributes read for the first 5,000 (read_many GetTags and GetAttributes); a folder has no place, so the call is refused. lookups counts the chains checked, instances the place's size. ok false on a finding not warned. Static (cannotSee): lookups through a player, script.Parent or a function's argument are not checked. Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    if folder is not None:
        return _no("rbx_reference_audit compares the scripts with the place's instances: give file (a saved place) or "
                   "run it with a Studio connected; a folder holds scripts only")

    def run(sources, tree):
        if tree is None:
            return {"empty": True, "emptyWhy": "the place's instances could not be read, so no name was checked"}
        tags = sorted({t for r in tree for t in r.get("tags") or []})
        attrs = sorted({a for r in tree for a in (r.get("attributes") or {})})
        return SX.reference_audit(sources, tree, tags=tags, attributes=attrs)
    return _severity_gate(_go("rbx_reference_audit", root, file, folder, max_scripts, run,
                              need={"whole": True, "tags": True}))


@_tool
def rbx_secrets_scan(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: API keys, webhook URLs, tokens and cookies in a game's scripts and stored strings, before a publish or a Creator Store listing; each is reported by place and line, never its text. Shapes: the person's own Open Cloud key (matched exactly, from their key file, never shown), an x-api-key header, a Roblox .ROBLOSECURITY cookie, a JWT, a long secret-shaped token (40+ characters mixing digits, lower and upper case) - the same scan rbx_place_publish's preflight runs - plus a Discord or Slack webhook URL, a Bearer token, an Authorization header value and a Trello key or token. findings: secret-in-script (script, line, secretKind) and secret-in-value (a StringValue's Value or a string attribute holding one, by instance path and the property or attribute name). Values are read from the file, or from the connected Studio (read_many: every StringValue's Value and the attributes of the first 5,000 instances); with folder only scripts are read (notChecked). shapes lists what is looked for. ok false when anything is found; a run that read no scripts fails. The fix for each: revoke it, put the new one in the experience's Secrets and read it with HttpService:GetSecret on the server. Static (cannotSee): a key built from pieces or encoded is not seen, and a short password is not a known shape. Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    from mif_roblox import opencloud as OC

    def run(sources, tree):
        own, _e = OC.read_key()
        vals = None
        if tree is not None:
            vals = []
            for r in tree:
                if isinstance(r.get("value"), str):
                    vals.append({"path": r["path"], "name": "Value", "value": r["value"]})
                for k, v in (r.get("attributes") or {}).items():
                    if isinstance(v, str):
                        vals.append({"path": r["path"], "name": "attribute %s" % k, "value": v})
        r = SX.secrets_scan(sources, vals, own)
        long_ = sum(1 for x in tree or [] if x.get("valueUnread"))
        if long_:
            r["valuesNotRead"] = ("%d StringValue(s) over 160 bytes in the file are kept as a hash by the place reader "
                                  "and were not scanned" % long_)
        return r
    return _go("rbx_secrets_scan", root, file, folder, max_scripts, run, need={"whole": False, "values": True,
                                                                              "tags": True})


@_tool
def rbx_script_metrics(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000,
                       limit: int = 50) -> dict:
    "Roblox: size and shape of a game's scripts, ranked, to find what to split or type first. total: scripts, lines, codeLines (not blank, not a -- line), functions, strict (scripts whose first line is --!strict) and strictShare; byFolder the same per top-level service; ranked the first limit scripts (1-1000, default 50) by their most complex function, each with className, lines, codeLines, functions, strict, maxNesting (deepest block nesting), longestFunction (name, line, lines) and maxComplexity (value, name, line). Complexity is cyclomatic by keyword: 1 plus each if, elseif, while, for, repeat, and, or in a function's own body (complexityRule). A script that does not tokenize is named in unreadable. ok true when scripts were read; a run that read none fails. Counts text only; types and strict errors are rbx_script_analyze's (cannotSee). Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
        return _no("limit is 1-1000")

    def run(sources, _tree):
        return SX.script_metrics(sources, limit)
    return _go("rbx_script_metrics", root, file, folder, max_scripts, run)


@_tool
def rbx_policy_audit(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: experience-guideline checks over a game's scripts and UI text, each answered pass, fail, warn, unread or notApplicable with what it read, in checks. paidRandomItems: a script that sells for Robux (ProcessReceipt, PromptProductPurchase, PromptGamePassPurchase, PromptPurchase, PromptBundlePurchase) and also rolls a random outcome (math.random, Random's NextInteger or NextNumber, Shuffle) fails unless some script reads PolicyService's ArePaidRandomItemsRestricted (finding paid-random-unchecked). paidItemTrading: a game that sells and names trading is warned unless IsPaidItemTradingAllowed is read. externalLinks: a web address, www., or a Discord, YouTube, Twitter/X, TikTok, Twitch, Instagram, Facebook, Patreon, PayPal or Cash App link in a script string (external-link, by line) or in a TextLabel, TextButton or TextBox's Text (external-link-in-text, by path) fails; roblox.com and rbxcdn.com are allowed. textFilter: rbx_text_filter_audit run on the same scripts, its findings as unfiltered-player-text. maturityQuestionnaire is always unread: it is answered on the Creator Hub, which a plugin cannot read (the person's step). The UI text is read from the file, or from the connected Studio (read_many Text of the first 5,000 text objects); with folder only scripts are read and externalLinks is warned. ok false on any fail. A run that reads no scripts fails. Static (cannotSee): a roll sold in one module and rolled in another reads as two scripts, and odds shown in the UI are not read. Read only. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    from mif_roblox import text_filter_audit as TFA

    def run(sources, tree):
        tf = TFA.answer(sources, "same")
        texts = None if tree is None else [{"path": r["path"], "text": r["text"]} for r in tree if r.get("text")]
        r = SX.policy_audit(sources, texts, tf)
        r["failed"] = sorted(k for k, v in r["checks"].items() if v["result"] == "fail")
        return r
    out = _go("rbx_policy_audit", root, file, folder, max_scripts, run, need={"whole": True, "text": True})
    if out.get("ran") and out.get("checks") is not None:
        out["ok"] = not out.get("failed") and not out.get("truncated")
        if out["ok"]:
            out.pop("error", None)
    return out


HEALTH_AUDITS = ("save", "analytics", "text_filter", "context", "deprecated", "backdoor", "perf", "leak", "remote_map",
                 "remote_audit", "reference", "secrets", "policy")


@_tool
def rbx_health_report(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000,
                      out: str = None, skip: list = None) -> dict:
    "Roblox: every static audit of a game in one run, over one read of its scripts and one read of its place, scored - for a publish decision. Runs save (rbx_save_audit: the save layer and game-pass grants), analytics (rbx_analytics_audit), text_filter (rbx_text_filter_audit), context, deprecated, backdoor, perf, leak, remote_map, remote_audit, reference, secrets and policy (the rbx_*_audit, _scan and _lint tools of the same names); skip is a list of those names to leave out. audits has one row per audit: result (pass, fail, warn when only warn and info rows, notApplicable when the audit found nothing of its kind to check - no remote handler, no player text - or unread when it could not run, such as reference with a folder), count, byKind and its first 3 rows. score is the share of audits that ran and passed (pass or warn), 0-100; worst lists up to 25 rows that fail, the order following the audit list. With out, a .json path, the whole report (every row of every audit) is written there and read back (out, outBytes). ok false when any audit fails; a run that reads no scripts fails. Each audit's own tool gives its detail and cannotSee. Read only apart from out. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    import json as _json
    from mif_roblox import save_audit as SA
    from mif_roblox import analytics_audit as AA
    from mif_roblox import text_filter_audit as TFA
    from mif_roblox import opencloud as OC
    skip = list(skip or [])
    if not all(x in HEALTH_AUDITS for x in skip):
        return _no("skip names audits from %s" % ", ".join(HEALTH_AUDITS))
    if out is not None:
        if not isinstance(out, str) or not out.lower().endswith(".json"):
            return _no("out is a .json file to write the report to")
        if not os.path.isdir(os.path.dirname(os.path.abspath(out))):
            return _no("out's folder does not exist: %s" % os.path.dirname(os.path.abspath(out)))
    got, refusal = _sources(root, file, folder, max_scripts)
    if got is None:
        return refusal
    sources, origin, truncated, where = got
    if not sources:
        return dict(SX.answer("rbx_health_report", sources, origin, {"findings": []}), **where)
    tree, not_checked, refusal = _place(root, file, folder, {"whole": True, "tags": True, "values": True,
                                                              "runContext": True, "text": True})
    if refusal is not None:
        return refusal
    T = _T()
    rows, full = {}, {}

    def put(name, ans, applicable=True):
        f = ans.get("findings") or []
        hard = [x for x in f if x.get("severity") not in ("warn", "info")]
        if not applicable:
            res = "notApplicable"
        elif ans.get("unread"):
            res = "unread"
        else:
            res = "fail" if hard else ("warn" if f else "pass")
        by = {}
        for x in f:
            by[x.get("kind")] = by.get(x.get("kind"), 0) + 1
        rows[name] = {"result": res, "count": len(f), "byKind": by, "first": f[:3]}
        if ans.get("error") and res in ("unread", "notApplicable"):
            rows[name]["why"] = ans["error"]
        full[name] = f

    for name in HEALTH_AUDITS:
        if name in skip:
            continue
        if name == "save":
            put(name, SA.answer(sources, origin, truncated=truncated))
        elif name == "analytics":
            put(name, AA.answer(sources, origin, truncated=truncated))
        elif name == "text_filter":
            a = TFA.answer(sources, origin, truncated=truncated)
            put(name, a, applicable=bool(a.get("findings")) or a.get("ok") is True)
        elif name == "context":
            put(name, SX.context_audit(sources, tree))
        elif name == "deprecated":
            cat, err = T._catalog()
            put(name, {"unread": True, "error": (err or {}).get("error")} if err else SX.deprecated_scan(sources, cat.classes))
        elif name == "backdoor":
            put(name, SX.backdoor_scan(sources))
        elif name == "perf":
            put(name, SX.perf_lint(sources))
        elif name == "leak":
            put(name, SX.leak_audit(sources))
        elif name == "remote_map":
            put(name, SX.remote_map(sources, tree))
        elif name == "remote_audit":
            a = SX.remote_audit(sources)
            put(name, a, applicable=not a.get("empty"))
        elif name == "reference":
            if tree is None:
                put(name, {"unread": True, "error": "no place to compare with (a folder)"})
            else:
                put(name, SX.reference_audit(sources, tree, tags=sorted({t for r in tree for t in r.get("tags") or []}),
                                             attributes=sorted({k for r in tree for k in (r.get("attributes") or {})})))
        elif name == "secrets":
            own, _e = OC.read_key()
            vals = None if tree is None else [
                {"path": r["path"], "name": "Value", "value": r["value"]} for r in tree if isinstance(r.get("value"), str)] + [
                {"path": r["path"], "name": "attribute %s" % k, "value": v} for r in tree
                for k, v in (r.get("attributes") or {}).items() if isinstance(v, str)]
            put(name, SX.secrets_scan(sources, vals, own))
        elif name == "policy":
            texts = None if tree is None else [{"path": r["path"], "text": r["text"]} for r in tree if r.get("text")]
            pol = SX.policy_audit(sources, texts, TFA.answer(sources, origin))
            failed = [k for k, v in pol["checks"].items() if v["result"] == "fail"]
            pol["findings"] = [dict(f, severity=None if failed else "warn") for f in pol["findings"]]
            put(name, pol)
    ran = [r for r in rows.values() if r["result"] in ("pass", "warn", "fail")]
    passed = [r for r in ran if r["result"] != "fail"]
    worst = []
    for name in HEALTH_AUDITS:
        for f in full.get(name, []):
            if f.get("severity") not in ("warn", "info") and len(worst) < 25:
                worst.append(dict({"audit": name}, **{k: f.get(k) for k in ("script", "line", "kind", "why", "fix")}))
    ans = {"ran": True, "origin": origin, "truncated": truncated, "scanned": len(sources), "audits": rows,
           "score": round(100.0 * len(passed) / len(ran)) if ran else None, "ran_": len(ran),
           "failed": sorted(n for n, r in rows.items() if r["result"] == "fail"), "worst": worst}
    ans["auditsRun"] = ans.pop("ran_")
    if not_checked:
        ans["notChecked"] = not_checked
    ans.update(where)
    ans["ok"] = not ans["failed"] and not truncated and bool(ran)
    if ans["failed"]:
        ans["error"] = "%d audit(s) failed: %s" % (len(ans["failed"]), ", ".join(ans["failed"]))
    elif truncated:
        ans["error"] = "the script read was cut short (truncated): scripts past it were not audited"
    if out is not None:
        doc = dict(ans, rows=full)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            _json.dump(doc, fh, indent=1, default=str)
        try:
            with open(out, encoding="utf-8") as fh:
                back = _json.load(fh)
        except Exception as exc:  # noqa: BLE001 - a report that does not read back is not written
            return dict(ans, ok=False, error="the report written to %s does not read back: %s" % (out, exc))
        if back.get("score") != ans["score"] or sorted(back.get("audits") or {}) != sorted(rows):
            return dict(ans, ok=False, error="the report written to %s reads back different" % out)
        ans.update(out=out, outBytes=os.path.getsize(out))
    return ans
