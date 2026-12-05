# Copyright 2026 Mifsopo. All Rights Reserved.
"""Static audits of a game's scripts: what runs on the wrong side, what leaks, what is slow, deprecated or planted, how the
remotes are wired and what each server handler trusts, which names a script looks up that the place does not hold.

Each audit reads source text only (save_audit's tokenizer and block finder), never runs a script, and answers findings by
script, line, kind, why and fix. The tools are in domain_audit.py; this module has no Studio and no I/O, so the offline
suite runs every audit on fixture folders.

Sources are [{path: [names], className, source}] as script_scan, sources_from_file and sources_from_folder give them.
A tree (reference audit, remote map, context audit) is [{path: [names], className, runContext?, attributes?, tags?}].
NEVER RAISE: an audit that cannot tokenize a script names it under unreadable and carries on.
"""
import re

from mif_roblox import save_audit as SA

# ---------------------------------------------------------------- shared
FRAME_SIGNALS = ("Heartbeat", "Stepped", "RenderStepped", "PreRender", "PreAnimation", "PreSimulation", "PostSimulation")
CLIENT_CONTAINERS = ("StarterPlayerScripts", "StarterCharacterScripts", "StarterGui", "StarterPack", "ReplicatedFirst",
                     "PlayerGui", "Backpack", "PlayerScripts")
SERVER_RUN = ("Workspace", "ServerScriptService")         # where a Legacy-context Script runs
REMOTE_CLASSES = ("RemoteEvent", "RemoteFunction", "UnreliableRemoteEvent", "BindableEvent", "BindableFunction")


def _path(src):
    p = src.get("path")
    return ".".join(str(x) for x in p) if isinstance(p, list) else str(p)


def _scripts(sources):
    """[(src, Script)] and [unreadable] for the sources that tokenize."""
    out, bad = [], []
    for src in sources:
        if not isinstance(src, dict) or not isinstance(src.get("source"), str):
            continue
        try:
            out.append((src, SA.Script(_path(src), src["source"], src.get("className"))))
        except Exception as exc:  # noqa: BLE001 - a source that does not tokenize is named, never dropped
            bad.append({"script": _path(src), "error": "%s: %s" % (type(exc).__name__, exc)})
    return out, bad


def side_of(src, tree_ctx=None):
    """'client', 'server' or 'module' for a script: a LocalScript is the client; a Script is the server unless its
    RunContext (from tree_ctx {path: runContext}) is Client; a ModuleScript runs where it is required."""
    cls = src.get("className")
    if cls == "LocalScript":
        return "client"
    if cls == "Script":
        rc = (tree_ctx or {}).get(_path(src)) or src.get("runContext")
        return "client" if str(rc) in ("Client", "2", "Enum.RunContext.Client") else "server"
    return "module"


def _params(sc, fn):
    k = fn.start + 1
    while k < len(sc.toks) and not sc.is_(k, "(", "op"):
        k += 1
    if k >= len(sc.toks):
        return []
    end = sc.match_paren(k)
    return [t.text for t in sc.toks[k + 1:end] if t.kind == "name"]


def _body(sc, fn):
    k = fn.start + 1
    while k < len(sc.toks) and not sc.is_(k, "(", "op"):
        k += 1
    return (sc.match_paren(k) + 1 if k < len(sc.toks) else fn.start + 1), (fn.end if fn.end is not None else len(sc.toks))


def _funcs(sc):
    return [nd for nd in sc.nodes if nd.kind == "function" and nd.end is not None]


def _innermost_fn(sc, k):
    best = None
    for nd in _funcs(sc):
        if nd.start < k <= nd.end and (best is None or nd.start > best.start):
            best = nd
    return best


def _connections(sc):
    """[(signal chain, token index of Connect, [function nodes])] of every :Connect/:Once/ConnectParallel call."""
    out = []
    for k, t in enumerate(sc.toks):
        if t.kind == "name" and t.text in ("Connect", "Once", "ConnectParallel") and sc.is_(k - 1, ":", "op") \
                and sc.is_(k + 1, "(", "op") and sc.t(k - 2) is not None:
            _s, chain = sc.chain_back(k - 2)
            if chain is None and sc.is_(k - 2, ")", "op"):
                # x:GetPropertyChangedSignal("Text"):Connect( / x.Changed etc.
                j, depth = k - 2, 0
                while j > 0:
                    if sc.is_(j, ")", "op"):
                        depth += 1
                    elif sc.is_(j, "(", "op"):
                        depth -= 1
                        if depth == 0:
                            break
                    j -= 1
                _s, chain = sc.chain_back(j - 1)
            a = k + 2
            if sc.is_(a, "function", "kw"):
                fns = [nd for nd in sc.nodes if nd.kind == "function" and nd.start == a]
            else:
                _e, name = sc.chain_fwd(a)
                fns = SA._functions_named(sc, name) if name else []
            out.append((chain or "", k, fns))
    return out


def _frame_regions(sc):
    """[(start, end, what)] token ranges that run every frame: functions connected to a per-frame signal or bound with
    BindToRenderStep, and while/repeat loops whose only wait is one frame (wait(), task.wait(), a frame signal's Wait)."""
    out = []
    for chain, _k, fns in _connections(sc):
        last = chain.replace(":", ".").rsplit(".", 1)[-1]
        if last in FRAME_SIGNALS:
            out += [(f.start, f.end, "RunService.%s" % last) for f in fns]
    for k, t in enumerate(sc.toks):
        if t.kind == "name" and t.text == "BindToRenderStep" and sc.is_(k + 1, "(", "op"):
            close = sc.match_paren(k + 1)
            for nd in _funcs(sc):
                if k + 1 < nd.start < close:
                    out.append((nd.start, nd.end, "BindToRenderStep"))
            # BindToRenderStep("x", prio, fnName)
            if sc.t(close - 1) is not None and sc.t(close - 1).kind == "name":
                _s, name = sc.chain_back(close - 1)
                out += [(f.start, f.end, "BindToRenderStep") for f in SA._functions_named(sc, name or "")]
    for nd in sc.nodes:
        if nd.end is None or not (nd.kind == "repeat" or (nd.kind == "loop" and sc.is_(nd.start, "while", "kw"))):
            continue
        inner = [x for x in _funcs(sc) if nd.start < x.start < nd.end]
        frame = slow = False
        for k in range(nd.start, nd.end + 1):
            t = sc.toks[k]
            if t.kind != "name" or not sc.is_(k + 1, "(", "op") or sc.in_functions(k, inner):
                continue
            if t.text == "Wait" and sc.is_(k - 1, ":", "op") and sc.t(k - 2) is not None and sc.t(k - 2).text in FRAME_SIGNALS:
                frame = True
            elif t.text == "wait" and not sc.is_(k - 1, ":", "op"):
                close = sc.match_paren(k + 1)
                arg = sc.toks[k + 2:close]
                if not arg:
                    frame = True
                elif len(arg) == 1 and arg[0].kind == "num":
                    try:
                        frame, slow = (True, slow) if float(arg[0].text) <= 1 / 30.0 else (frame, True)
                    except ValueError:
                        slow = True
                else:
                    slow = True
        if frame and not slow:
            out.append((nd.start, nd.end, "a loop that waits one frame"))
    return out


def _in(regions, k):
    for a, b, what in regions:
        if a < k <= b:
            return what
    return None


def _calls(sc, a=0, b=None):
    """[(k, name, is_method)] of every call x(...) / x:y(...) / x.y(...) in tokens a..b, definitions left out."""
    b = len(sc.toks) if b is None else b
    out = []
    for k in range(a, b):
        t = sc.toks[k]
        if t.kind == "name" and (sc.is_(k + 1, "(", "op") or (sc.t(k + 1) is not None and sc.t(k + 1).kind == "str"
                                                               and sc.is_(k - 1, ":", "op"))) and not sc.is_definition(k):
            out.append((k, t.text, sc.is_(k - 1, ":", "op")))
    return out


def _finding(sc, kind, k_or_line, why, fix, **kw):
    line = sc.toks[k_or_line].line if isinstance(k_or_line, int) and k_or_line < len(sc.toks) and not kw.pop("is_line", False) \
        else k_or_line
    return dict({"script": sc.path, "kind": kind, "line": line, "text": sc.line_text(line), "why": why, "fix": fix}, **kw)


def _dedupe(findings):
    """One row per script, line, kind and member: two calls of one kind on a line are one finding."""
    seen, out = set(), []
    for f in findings:
        key = (f.get("script"), f.get("line"), f.get("kind"), f.get("member"), f.get("argument"), f.get("where")
               if f.get("kind") == "secret-in-value" else None)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def answer(name, sources, origin, result, truncated=False):
    """The common answer shape: ok false on a finding and on no scripts read; unreadable scripts are named."""
    if not sources:
        return {"ok": False, "ran": True, "origin": origin, "scanned": 0,
                "error": "no scripts were read from the %s: nothing was checked, which is not clean" % origin}
    findings = _dedupe(result.pop("findings", []))
    out = dict({"ran": True, "origin": origin, "truncated": bool(truncated), "scanned": len(sources),
                "findings": findings[:1000], "count": len(findings)}, **result)
    out["ok"] = not findings
    if findings:
        by = {}
        for f in findings:
            by[f["kind"]] = by.get(f["kind"], 0) + 1
        out["byKind"] = by
        out["error"] = "%d finding(s): %s" % (len(findings), "; ".join(
            "%s line %s (%s)" % (f.get("script"), f.get("line"), f["kind"]) for f in findings[:8]))
    if truncated and out["ok"]:
        out.update(ok=False, error="the script read was cut short (truncated): scripts it did not send were not checked, "
                                   "so none found is not clean")
    return out


# ---------------------------------------------------------------- rbx_context_audit
# Members only a client may use, and only a server. Read from the 0.748 catalog's descriptions and Roblox's client-server
# model: a server has no LocalPlayer, no input and no camera of its own; a client cannot reach server storage, data
# stores, messaging or a remote's server side.
CLIENT_ONLY = {
    "LocalPlayer": "Players.LocalPlayer is nil on a server",
    "UserInputService": "input arrives only on a client",
    "ContextActionService": "actions bind only on a client",
    "GetMouse": "Player:GetMouse answers only the local player's client",
    "RenderStepped": "RunService.RenderStepped fires only on a client",
    "BindToRenderStep": "RunService:BindToRenderStep runs only on a client",
    "SetCore": "StarterGui:SetCore is a client call",
    "SetCoreGuiEnabled": "StarterGui:SetCoreGuiEnabled is a client call",
    "FireServer": "a server cannot FireServer: it is the client's side of a RemoteEvent",
    "InvokeServer": "a server cannot InvokeServer: it is the client's side of a RemoteFunction",
    "OnClientEvent": "OnClientEvent fires only on a client",
    "OnClientInvoke": "OnClientInvoke is set on a client",
}
SERVER_ONLY = {
    "DataStoreService": "data stores answer only a server",
    "ServerStorage": "ServerStorage does not replicate: a client sees it empty",
    "ServerScriptService": "ServerScriptService does not replicate: a client sees it empty",
    "MessagingService": "MessagingService is a server service",
    "MemoryStoreService": "MemoryStoreService is a server service",
    "FireClient": "a client cannot FireClient: it is the server's side of a RemoteEvent",
    "FireAllClients": "a client cannot FireAllClients",
    "InvokeClient": "a client cannot InvokeClient",
    "OnServerEvent": "OnServerEvent fires only on a server",
    "OnServerInvoke": "OnServerInvoke is set on a server",
    "FilterStringAsync": "TextService:FilterStringAsync is a server call",
    "ProcessReceipt": "MarketplaceService.ProcessReceipt is set on a server",
    "BanAsync": "Players:BanAsync is a server call",
    "GetSecret": "HttpService:GetSecret answers only a server",
    "AwardBadgeAsync": "BadgeService:AwardBadgeAsync is a server call",
    "TeleportAsync": "TeleportService:TeleportAsync is a server call",
    "PostAsync": "HttpService:PostAsync is a server call",
    "RequestAsync": "HttpService:RequestAsync is a server call",
}
CONTEXT_FIX = {
    "client-api-on-server": "move this to a LocalScript (or a Script with RunContext Client), and send what the server "
                            "needs over a RemoteEvent the server checks",
    "server-api-on-client": "do this on the server; the client asks over a RemoteEvent or RemoteFunction and the server "
                            "checks the request",
    "localscript-will-not-run": "a LocalScript runs only under StarterPlayerScripts, StarterCharacterScripts, StarterGui, "
                                "StarterPack, ReplicatedFirst or a player's character, PlayerGui or Backpack: move it "
                                "there, or make it a Script with RunContext Client",
    "script-will-not-run": "a Script with RunContext Legacy runs only under Workspace and ServerScriptService: move it to "
                           "ServerScriptService, or set RunContext Server (or Client) so it runs where it is",
    "mixed-module": "split the module: a shared module may hold types and pure functions only, with the server's and the "
                    "client's halves in modules of their own",
}


def _member_uses(sc, table):
    """[(k, name)] for tokens naming a key of table as a member (.x / :x( / GetService("x") / a bare service name)."""
    out = []
    for k, t in enumerate(sc.toks):
        if t.kind == "name" and t.text in table and (sc.is_(k - 1, ".", "op") or sc.is_(k - 1, ":", "op")):
            if sc.is_(k + 1, "=", "op") and t.text not in ("OnServerInvoke", "OnClientInvoke", "ProcessReceipt"):
                continue        # a field of the script's own table, assigned
            out.append((k, t.text))
        elif t.kind == "str" and t.text in table and sc.is_(k - 1, "(", "op") and sc.t(k - 2) is not None \
                and sc.t(k - 2).text in ("GetService", "FindService", "WaitForChild", "FindFirstChild"):
            out.append((k, t.text))
    return out


def _defined_members(scripts):
    """Names any scanned script defines as its own function or table field (function M:Insert, M.Leave = function):
    a module's own method of that name is not Roblox's."""
    names = set()
    for _src, sc in scripts:
        for nd in _funcs(sc):
            if nd.name:
                names.add(re.split(r"[.:]", nd.name)[-1])
        for k, t in enumerate(sc.toks):
            if t.kind == "name" and sc.is_(k - 1, ".", "op") and sc.is_(k + 1, "=", "op") and sc.is_(k + 2, "function", "kw"):
                names.add(t.text)
    return names


def context_audit(sources, tree=None):
    scripts, bad = _scripts(sources)
    rc = {".".join(r["path"]): r.get("runContext") for r in tree or [] if isinstance(r, dict) and r.get("runContext")}
    own = _defined_members(scripts)
    findings, modules = [], []
    for src, sc in scripts:
        side = side_of(src, rc)
        path = src.get("path") if isinstance(src.get("path"), list) else _path(src).split(".")
        if src.get("className") == "LocalScript" and not any(p in CLIENT_CONTAINERS for p in path[:-1]):
            if path[0] == "Workspace":
                findings.append(_finding(sc, "localscript-will-not-run", 1, "a LocalScript under Workspace runs only "
                                         "inside a player's character model; anywhere else in Workspace it never runs",
                                         CONTEXT_FIX["localscript-will-not-run"], is_line=True, severity="warn"))
            else:
                findings.append(_finding(sc, "localscript-will-not-run", 1, "a LocalScript under %s never runs" % path[0],
                                         CONTEXT_FIX["localscript-will-not-run"], is_line=True))
        if src.get("className") == "Script" and side == "server" and path[0] not in SERVER_RUN \
                and str(rc.get(_path(src)) or src.get("runContext") or "Legacy") in ("Legacy", "0", "Enum.RunContext.Legacy"):
            if not any(p in ("StarterCharacterScripts", "StarterPack") for p in path):
                findings.append(_finding(sc, "script-will-not-run", 1, "a Script with RunContext Legacy under %s never "
                                         "runs" % path[0], CONTEXT_FIX["script-will-not-run"], is_line=True))
        if side == "server":
            for k, name in _member_uses(sc, CLIENT_ONLY):
                if name in own and name not in ("LocalPlayer",):
                    continue
                if sc.studio_only(k):
                    continue
                findings.append(_finding(sc, "client-api-on-server", k, CLIENT_ONLY[name],
                                         CONTEXT_FIX["client-api-on-server"], member=name))
        elif side == "client":
            for k, name in _member_uses(sc, SERVER_ONLY):
                if name in own:
                    continue
                findings.append(_finding(sc, "server-api-on-client", k, SERVER_ONLY[name],
                                         CONTEXT_FIX["server-api-on-client"], member=name))
        else:
            cl = [(k, n) for k, n in _member_uses(sc, CLIENT_ONLY) if n not in own]
            sv = [(k, n) for k, n in _member_uses(sc, SERVER_ONLY) if n not in own]
            modules.append({"script": sc.path, "clientMembers": sorted({n for _k, n in cl}),
                            "serverMembers": sorted({n for _k, n in sv})})
            if cl and sv:
                findings.append(_finding(sc, "mixed-module", sv[0][0], "this ModuleScript names client-only %s and "
                                         "server-only %s: whichever side requires it, one half fails or is nil there"
                                         % (", ".join(sorted({n for _k, n in cl})[:4]),
                                            ", ".join(sorted({n for _k, n in sv})[:4])),
                                         CONTEXT_FIX["mixed-module"], severity="warn"))
            elif path[0] in ("ServerStorage", "ServerScriptService") and cl:
                findings.append(_finding(sc, "client-api-on-server", cl[0][0], "a module under %s is required only by "
                                         "servers (a client cannot see it), and it names %s" % (path[0], cl[0][1]),
                                         CONTEXT_FIX["client-api-on-server"], member=cl[0][1]))
    return {"findings": findings, "unreadable": bad, "modules": modules[:300],
            "runContextRead": bool(rc), "cannotSee": [
                "static: a member reached through a variable that holds a service under another name is followed only "
                "when GetService names it; a ModuleScript's side is where it is required, and that is not traced",
                "a Script's RunContext is read from the place tree when one is given (file, or the connected Studio); "
                "without it a Script counts as Legacy"]}


# ---------------------------------------------------------------- rbx_deprecated_scan
# Luau globals Roblox deprecated, with the replacement (Roblox's task library notes; not in the API dump, which lists
# classes and members only).
DEPRECATED_GLOBALS = {"wait": "task.wait", "spawn": "task.spawn", "delay": "task.delay", "Delay": "task.delay",
                      "Spawn": "task.spawn", "Wait": "task.wait", "ypcall": "pcall", "elapsedTime": "os.clock",
                      "Version": "version", "printidentity": "print", "settings": "UserSettings or the place's "
                      "settings services", "stats": "game:GetService(\"Stats\")"}
LOWER_ALIASES = {"connect": "Connect", "disconnect": "Disconnect", "wait": "Wait", "remove": "Destroy",
                 "children": "GetChildren", "clone": "Clone", "destroy": "Destroy", "findFirstChild": "FindFirstChild",
                 "getChildren": "GetChildren", "isA": "IsA", "service": "GetService"}


def deprecated_index(catalog_classes):
    """({member name: [classes]} for names every reachable member of which is tagged Deprecated, {class: True} for
    classes tagged Deprecated) from the catalog's classes table."""
    dep, live, dclasses = {}, set(), set()
    for cn, cl in (catalog_classes or {}).items():
        if "Deprecated" in (cl.get("t") or []):
            dclasses.add(cn)
        for m, r in (cl.get("m") or {}).items():
            if r[2] not in ("None", "PluginSecurity"):
                continue
            if "Deprecated" in r[4]:
                dep.setdefault(m, []).append(cn)
            else:
                live.add(m)
    return {m: sorted(v) for m, v in dep.items() if m not in live}, dclasses


def deprecated_scan(sources, catalog_classes):
    scripts, bad = _scripts(sources)
    members, dclasses = deprecated_index(catalog_classes)
    own = _defined_members(scripts)
    findings = []
    for src, sc in scripts:
        locals_ = {sc.toks[k + 1].text for k, t in enumerate(sc.toks) if t.kind == "kw" and t.text == "local"
                   and sc.t(k + 1) is not None and sc.t(k + 1).kind == "name"}
        locals_ |= {nd.name for nd in _funcs(sc) if nd.name and "." not in nd.name and ":" not in nd.name}
        for k, t in enumerate(sc.toks):
            if t.kind == "name" and t.text in DEPRECATED_GLOBALS and t.text not in locals_ \
                    and not sc.is_(k - 1, ".", "op") and not sc.is_(k - 1, ":", "op") and sc.is_(k + 1, "(", "op") \
                    and not sc.is_definition(k):
                findings.append(_finding(sc, "deprecated-global", k, "%s is deprecated" % t.text,
                                         "use %s" % DEPRECATED_GLOBALS[t.text], member=t.text,
                                         replacement=DEPRECATED_GLOBALS[t.text]))
            elif t.kind == "name" and (sc.is_(k - 1, ":", "op") or sc.is_(k - 1, ".", "op")) and t.text in members \
                    and t.text not in own and not sc.is_(k + 1, "=", "op"):
                findings.append(_finding(sc, "deprecated-member", k, "%s is tagged Deprecated on %s in the catalog"
                                         % (t.text, ", ".join(members[t.text][:3])),
                                         "rbx_describe_member %s %s names what replaced it" % (members[t.text][0], t.text),
                                         member=t.text, classes=members[t.text][:5]))
            elif t.kind == "name" and sc.is_(k - 1, ":", "op") and t.text in LOWER_ALIASES and t.text not in own \
                    and sc.is_(k + 1, "(", "op"):
                findings.append(_finding(sc, "deprecated-alias", k, ":%s is the deprecated lower-case alias" % t.text,
                                         "use :%s" % LOWER_ALIASES[t.text], member=t.text,
                                         replacement=LOWER_ALIASES[t.text]))
            elif t.kind == "str" and t.text in dclasses and sc.is_(k - 1, "(", "op") and sc.t(k - 2) is not None \
                    and sc.t(k - 2).text in ("new", "IsA", "FindFirstChildOfClass", "FindFirstChildWhichIsA",
                                             "FindFirstAncestorOfClass", "GetService"):
                findings.append(_finding(sc, "deprecated-class", k, "%s is a class the catalog tags Deprecated" % t.text,
                                         "rbx_describe_class %s, and use its replacement (a BodyMover's is a "
                                         "constraint mover: LinearVelocity, AlignOrientation, VectorForce...)" % t.text,
                                         member=t.text))
    return {"findings": findings, "unreadable": bad, "deprecatedMembers": len(members),
            "deprecatedClasses": len(dclasses), "cannotSee": [
                "static, by name: a member counts only when every member of that name in the catalog is Deprecated "
                "(so Velocity, Deprecated on BasePart and live elsewhere, is not reported); a script's own function of "
                "the same name is left out",
                "properties set in the place file (a deprecated property's saved value) are not read, only scripts"]}


# ---------------------------------------------------------------- rbx_backdoor_scan
BACKDOOR_NAMES = re.compile(r"^(vaccine|virus|infected|spread|anti[-_ ]?(lag|virus|exploit)|fix ?lag|"
                            r"lag ?fix|antilag|bypass|ss ?(exec|executor)|backdoor|\.+|_+|\s+)$", re.I)
HTTP_CALLS = ("GetAsync", "PostAsync", "RequestAsync")
ALLOWED_HOSTS = ("roblox.com", "rbxcdn.com", "robloxlabs.com")


def _url_host(s):
    m = re.match(r"\s*https?://([^/\s:]+)", s)
    return m.group(1).lower() if m else None


def backdoor_scan(sources, allow_hosts=None, own_ids=None):
    scripts, bad = _scripts(sources)
    allow = tuple(h.lower() for h in (allow_hosts or ())) + ALLOWED_HOSTS
    own_ids = {str(x) for x in own_ids or ()}
    findings, hosts = [], {}
    for src, sc in scripts:
        name = _path(src).rsplit(".", 1)[-1]
        if BACKDOOR_NAMES.match(name or " "):
            findings.append(_finding(sc, "suspicious-name", 1, "the script is named %r, a name inserted malware uses to "
                                     "look like a fix or to hide" % name, "read it, and delete it if nothing of yours "
                                     "put it there", is_line=True, severity="warn"))
        path = src.get("path") if isinstance(src.get("path"), list) else _path(src).split(".")
        for k, nm, method in _calls(sc):
            if nm in ("loadstring",) and not method:
                findings.append(_finding(sc, "loadstring", k, "loadstring runs text as code; malware uses it to run "
                                         "what it downloads (ServerScriptService.LoadStringEnabled)", "remove it; a "
                                         "game never needs to run text as code"))
            elif nm in ("getfenv", "setfenv") and not method:
                findings.append(_finding(sc, "fenv", k, "%s reaches into another function's environment, the trick "
                                         "obfuscated malware uses to hide what it calls" % nm, "remove it"))
            elif nm == "require" and not method:
                close = sc.match_paren(k + 1) if sc.is_(k + 1, "(", "op") else k + 1
                arg = sc.toks[k + 2:close]
                if arg and arg[0].kind == "num" or (arg and arg[0].text in ("tonumber",)):
                    aid = arg[0].text if arg[0].kind == "num" else None
                    if aid not in own_ids:
                        findings.append(_finding(sc, "require-by-id", k, "require(%s) loads a module from the Creator "
                                                 "Store by asset id, which its owner can change at any time to anything"
                                                 % (aid or sc.text(k + 2, close)), "copy the module into the place "
                                                 "and require that copy; or name the id in own_ids if it is yours",
                                                 assetId=aid))
            elif nm in HTTP_CALLS and method:
                close = sc.match_paren(k + 1)
                strs = [t.text for t in sc.toks[k + 2:close] if t.kind == "str"]
                host = next((_url_host(s) for s in strs if _url_host(s)), None)
                if host:
                    hosts.setdefault(host, []).append({"script": sc.path, "line": sc.toks[k].line})
                    if not any(host == h or host.endswith("." + h) for h in allow):
                        findings.append(_finding(sc, "http-unknown-host", k, "an HTTP %s to %s: data or code leaves "
                                                 "for a host the game does not name in allow_hosts" % (nm, host),
                                                 "if the host is yours, name it in allow_hosts; if not, remove the call",
                                                 host=host))
                elif strs == [] and sc.toks[k + 2:close]:
                    findings.append(_finding(sc, "http-computed-url", k, "an HTTP %s to a URL built at run time: where "
                                             "it goes is not in the script" % nm, "build the URL from constants you "
                                             "name in allow_hosts", severity="warn"))
            elif nm in ("LoadAsset", "GetObjects", "LoadAssetVersion") and method:
                findings.append(_finding(sc, "insert-at-runtime", k, "%s pulls an asset into the running game; malware "
                                         "uses it to fetch the rest of itself" % nm, "insert assets in Studio and "
                                         "keep them in the place", severity="warn"))
            elif nm in ("PromptPurchase", "PromptProductPurchase", "PromptGamePassPurchase") and method \
                    and path[0] == "Workspace":
                findings.append(_finding(sc, "prompt-in-model", k, "a purchase prompt from a script inside a Workspace "
                                         "model: an inserted model selling something for someone else",
                                         "check whose id it sells; remove it if not yours", severity="warn"))
            elif nm == "char" and sc.is_(k - 1, ".", "op") and sc.is_(k - 2, "string", "name"):
                close = sc.match_paren(k + 1)
                if sum(1 for t in sc.toks[k + 2:close] if t.kind == "num") >= 12:
                    findings.append(_finding(sc, "obfuscated-string", k, "string.char of a long list of numbers builds "
                                             "text the script hides from a reader", "decode it and read what it says; "
                                             "remove it if it is not yours"))
        for i, line in enumerate(sc.lines, 1):
            if len(line) > 3000 and not line.lstrip().startswith("--"):
                findings.append(_finding(sc, "obfuscated-line", i, "a line of %d characters: obfuscated code is packed "
                                         "onto one line" % len(line), "read what it does; remove it if not yours",
                                         is_line=True, severity="warn"))
                break
            if len(re.findall(r"\\x[0-9A-Fa-f]{2}|\\\d{2,3}", line)) >= 20:
                findings.append(_finding(sc, "obfuscated-string", i, "a string of escaped bytes hides its text",
                                         "decode it; remove it if not yours", is_line=True))
                break
        if path[0] == "Workspace" and src.get("className") in ("Script", "LocalScript") and len(path) > 2:
            findings.append(_finding(sc, "script-in-model", 1, "a %s inside a Workspace model (%s): free models carry "
                                     "their own scripts" % (src.get("className"), ".".join(path[:-1])),
                                     "read it before keeping the model; move game code to ServerScriptService",
                                     is_line=True, severity="info"))
    return {"findings": findings, "unreadable": bad, "httpHosts": hosts, "allowHosts": list(allow), "cannotSee": [
        "static: code fetched or built at run time is not read; a module required by id is not downloaded",
        "the patterns are the ones inserted malware is known by; code that hides better is not proven absent"]}


# ---------------------------------------------------------------- rbx_perf_lint
def perf_lint(sources):
    scripts, bad = _scripts(sources)
    findings = []
    for _src, sc in scripts:
        regions = _frame_regions(sc)
        loops = [nd for nd in sc.nodes if nd.end is not None and nd.kind in ("loop", "repeat")]
        for k, nm, method in _calls(sc):
            where = _in(regions, k)
            if where and nm in ("GetChildren", "GetDescendants") and method:
                findings.append(_finding(sc, "tree-walk-per-frame", k, "%s inside %s walks the tree every frame"
                                         % (nm, where), "keep the list once, and update it on ChildAdded / "
                                         "DescendantAdded, or tag the parts and use CollectionService", where=where))
            elif where and nm in ("FindFirstChild", "WaitForChild", "FindFirstChildOfClass", "FindFirstChildWhichIsA",
                                  "FindFirstAncestor", "GetService") and method:
                findings.append(_finding(sc, "lookup-per-frame", k, "%s inside %s looks the same thing up every frame"
                                         % (nm, where), "look it up once outside the frame function and keep it in a "
                                         "local", where=where, severity="warn"))
            elif where and nm in ("Connect", "Once") and method:
                findings.append(_finding(sc, "connect-per-frame", k, "a :%s inside %s makes a new connection every "
                                         "frame, and none is disconnected" % (nm, where), "connect once, outside",
                                         where=where))
            elif where and nm == "new" and sc.is_(k - 1, ".", "op") and sc.is_(k - 2, "Instance", "name"):
                findings.append(_finding(sc, "instance-per-frame", k, "Instance.new inside %s makes an instance every "
                                         "frame" % where, "make it once and reuse it, or pool them", where=where))
            if nm == "new" and sc.is_(k - 1, ".", "op") and sc.is_(k - 2, "Instance", "name"):
                close = sc.match_paren(k + 1)
                if any(sc.is_(j, ",", "op") for j in range(k + 2, close)):
                    findings.append(_finding(sc, "instance-new-parent", k, "Instance.new with a parent argument "
                                             "parents it before its properties are set, so each set replicates and "
                                             "re-lays-out", "set the properties first and Parent last",
                                             severity="warn"))
        for nd in loops:
            if not sc.is_(nd.start, "while", "kw"):
                continue
            # while wait() do / while true do wait() polling
            if sc.is_(nd.start + 1, "wait", "name") and sc.is_(nd.start + 2, "(", "op"):
                findings.append(_finding(sc, "wait-polling", nd.start, "while wait() do polls on the deprecated wait",
                                         "wait for the event that changes the thing (a Changed signal, an attribute "
                                         "signal, a BindableEvent) instead of looping; task.wait(n) with a real n if "
                                         "a timer is meant", severity="warn"))
        # s = s .. x inside a loop
        for k, t in enumerate(sc.toks):
            if t.kind == "op" and t.text in ("=", "..=") and any(nd.start < k < nd.end for nd in loops):
                if t.text == "..=" or (sc.t(k - 1) is not None and sc.t(k - 1).kind == "name"
                                       and sc.is_(k + 1, sc.t(k - 1).text, "name") and sc.is_(k + 2, "..", "op")):
                    findings.append(_finding(sc, "concat-in-loop", k, "a string grown with .. inside a loop copies "
                                             "the whole string each turn", "collect the parts in a table and "
                                             "table.concat once", severity="warn"))
        for a, b, what in regions:
            n = sum(1 for k, nm, m in _calls(sc, a, b) if nm in ("Raycast", "GetPartsInPart", "GetPartBoundsInBox",
                                                                 "GetPartBoundsInRadius", "Blockcast", "Spherecast"))
            if n >= 3:
                findings.append(_finding(sc, "queries-per-frame", a, "%d spatial queries inside %s each frame"
                                         % (n, what), "query less often (a timer, or on movement), or merge them",
                                         where=what, severity="warn"))
    return {"findings": findings, "unreadable": bad, "cannotSee": [
        "static: what a frame function costs depends on how many instances it touches, which only a run shows "
        "(rbx_script_profile, rbx_play_probe frame times)", "a Touched handler on many parts is not counted"]}


# ---------------------------------------------------------------- rbx_leak_audit
PER_PLAYER = ("PlayerAdded", "CharacterAdded", "OnServerEvent", "ChildAdded")
LONG_LIVED_ROOTS = ("RunService", "Players", "game", "workspace", "Workspace", "ReplicatedStorage", "UserInputService",
                    "Lighting", "CollectionService", "TextChatService")


def _handlers_of(sc, names):
    out = []
    for chain, k, fns in _connections(sc):
        last = chain.replace(":", ".").rsplit(".", 1)[-1]
        if last in names:
            out += [(last, k, f) for f in fns]
    return out


def debounced(sc, f):
    """Whether a handler function has a debounce: an if whose condition reads a name (or table) the handler assigns
    and did not declare local itself (nor take as a parameter), or a read of a clock (os.clock, tick, time) or an
    attribute. rbx_leak_audit and rbx_hazard_audit share it."""
    a, b = _body(sc, f)
    # a local made inside the handler starts fresh on every call, so it cannot hold a debounce (local h = ...; if h)
    fresh = set(_params(sc, f))
    for i in range(a, b):
        if sc.is_(i, "local", "kw"):
            j = i + 1
            if sc.is_(j, "function", "kw"):
                j += 1
            while sc.t(j) is not None and sc.toks[j].kind == "name":
                fresh.add(sc.toks[j].text)
                if not sc.is_(j + 1, ",", "op"):
                    break
                j += 2
    assigned = {sc.toks[i - 1].text for i in range(a, b) if sc.is_(i, "=", "op") and sc.t(i - 1) is not None
                and sc.t(i - 1).kind == "name"} - fresh
    assigned |= {sc.toks[i].text for i in range(a, b) if sc.t(i) is not None and sc.toks[i].kind == "name"
                 and sc.is_(i + 1, "[", "op") and sc.is_(sc.match_paren(i + 1) + 1, "=", "op")}
    if any(sc.toks[i].text in ("clock", "tick", "time", "GetAttribute") for i in range(a, b)):
        return True
    cond = set()
    for i in range(a, b):
        if sc.is_(i, "if", "kw"):
            j = i
            while j < b and not sc.is_(j, "then", "kw"):
                if sc.toks[j].kind == "name":
                    cond.add(sc.toks[j].text)
                j += 1
    return bool(assigned & cond)


def leak_audit(sources):
    scripts, bad = _scripts(sources)
    findings = []
    for _src, sc in scripts:
        service_vars = set(LONG_LIVED_ROOTS)
        for k, t in enumerate(sc.toks):
            if t.kind == "str" and sc.t(k - 2) is not None and sc.t(k - 2).text == "GetService":
                j = k
                while j > 0 and not sc.is_(j, "=", "op") and sc.toks[j].line == t.line:
                    j -= 1
                if sc.is_(j, "=", "op") and sc.t(j - 1) is not None and sc.t(j - 1).kind == "name":
                    service_vars.add(sc.t(j - 1).text)
        per_player = _handlers_of(sc, PER_PLAYER)
        # 1. a connection to a long-lived signal made inside a per-player handler, result not kept
        for chain, k, _fns in _connections(sc):
            root = re.split(r"[.:]", chain)[0] if chain else ""
            if root not in service_vars:
                continue
            outer = [f for _s, _k2, f in per_player if f.start < k <= f.end]
            if not outer:
                continue
            j = sc.chain_back(k - 2)[0]
            kept = j is not None and (sc.is_(j - 1, "=", "op") or sc.is_(j - 1, "(", "op") or sc.is_(j - 1, ",", "op")
                                      or sc.is_(j - 1, "return", "kw"))
            if not kept:
                findings.append(_finding(sc, "connection-never-disconnected", k, "a connection to %s made inside a "
                                         "per-player handler is never kept, so it outlives the player and piles up "
                                         "one per join" % chain, "keep it (local c = ...:Connect(...)) and "
                                         ":Disconnect() it on PlayerRemoving / the character's Destroying, or connect "
                                         "once outside the handler", signal=chain))
        # 2. tables keyed by player never cleared
        writes, clears = {}, set()
        for k, t in enumerate(sc.toks):
            if t.kind == "name" and sc.is_(k + 1, "[", "op"):
                close = sc.match_paren(k + 1)
                key = sc.text(k + 2, close)
                if not re.match(r"^(player|plr|p|client|user|character|char)( \. UserId)?$", key, re.I) \
                        and "UserId" not in key:
                    continue
                if sc.is_(close + 1, "=", "op"):
                    if sc.is_(close + 2, "nil", "kw"):
                        clears.add(t.text)
                    elif not sc.is_(k - 1, ".", "op"):
                        writes.setdefault(t.text, k)
            if t.kind == "name" and t.text in ("remove",) and sc.is_(k - 1, ".", "op") and sc.is_(k - 2, "table", "name"):
                close = sc.match_paren(k + 1)
                if sc.t(k + 2) is not None:
                    clears.add(sc.t(k + 2).text)
            if t.kind == "name" and t.text == "clear" and sc.is_(k - 2, "table", "name") and sc.t(k + 2) is not None:
                clears.add(sc.t(k + 2).text)
        for name, k in writes.items():
            if name in clears:
                continue
            findings.append(_finding(sc, "player-table-never-cleared", k, "%s is keyed by player and nothing in the "
                                     "script sets that key back to nil, so every player who ever joined stays in it"
                                     % name, "set %s[player] = nil (or [player.UserId]) in Players.PlayerRemoving"
                                     % name, table=name))
        # 3. a while true loop with no exit inside a per-player handler
        for nd in sc.nodes:
            if nd.end is None or nd.kind != "loop" or not sc.is_(nd.start, "while", "kw") \
                    or not sc.is_(nd.start + 1, "true", "kw"):
                continue
            outer = [f for _s, _k2, f in per_player if f.start < nd.start <= f.end]
            if not outer:
                continue
            body = [sc.toks[i] for i in range(nd.start, nd.end)]
            if any(t.kind == "kw" and t.text in ("break", "return") for t in body) \
                    or any(t.text in ("Parent", "IsDescendantOf", "Destroying") for t in body):
                continue
            findings.append(_finding(sc, "loop-without-exit", nd.start, "a while true loop started per player has no "
                                     "break, return or Parent check, so it keeps running after the player leaves",
                                     "loop while player.Parent (or character.Parent) and stop on leave"))
        # 4. Touched with no debounce
        for chain, k, fns in _connections(sc):
            if not chain.endswith("Touched"):
                continue
            for f in fns:
                if not debounced(sc, f):
                    findings.append(_finding(sc, "touched-no-debounce", k, "a Touched handler with no debounce runs "
                                             "for every part of every limb that touches, many times a second",
                                             "keep a per-player cooldown (a table of os.clock times, or an attribute) "
                                             "and return early inside it", severity="warn"))
    return {"findings": findings, "unreadable": bad, "cannotSee": [
        "static, by name: a connection kept in a table and disconnected elsewhere is taken as kept; a per-player "
        "table cleared through another module is reported", "a leak a run shows (memory growing over joins) needs "
        "rbx_play_probe and rbx_stats"]}


# ---------------------------------------------------------------- rbx_remote_map / rbx_remote_audit
SERVER_SIDE = {"OnServerEvent": "handler", "OnServerInvoke": "handler", "FireClient": "sends", "FireAllClients": "sends",
               "InvokeClient": "sends"}
CLIENT_SIDE = {"FireServer": "calls", "InvokeServer": "calls", "OnClientEvent": "listens", "OnClientInvoke": "listens"}
BINDABLE = {"Fire": "fires", "Event": "listens", "Invoke": "calls", "OnInvoke": "handler"}


def _bindings(sc):
    """{local name: remote name} for locals bound to X:WaitForChild("Name"), X:FindFirstChild("Name"), X.Name or
    Instance.new("RemoteEvent") with a .Name set later."""
    out = {}
    for k, t in enumerate(sc.toks):
        if t.kind != "op" or t.text != "=":
            continue
        lhs = sc.t(k - 1)
        if lhs is None or lhs.kind != "name" or sc.is_(k - 2, ".", "op"):
            continue
        end = k + 1
        while end < len(sc.toks) and sc.toks[end].line == sc.toks[k].line:
            end += 1
        rhs = sc.toks[k + 1:end]
        strs = [x.text for i, x in enumerate(rhs) if x.kind == "str" and i > 0 and rhs[i - 1].text == "("
                and i > 1 and rhs[i - 2].text in ("WaitForChild", "FindFirstChild")]
        if strs:
            out[lhs.text] = strs[-1]
        elif rhs and rhs[-1].kind == "name" and len(rhs) >= 3 and rhs[-2].text == ".":
            out[lhs.text] = rhs[-1].text
        elif any(x.kind == "str" and x.text in REMOTE_CLASSES for x in rhs) and any(x.text == "new" for x in rhs):
            out[lhs.text] = None
    for k, t in enumerate(sc.toks):     # x.Name = "Buy" for x = Instance.new("RemoteEvent")
        if t.kind == "name" and t.text == "Name" and sc.is_(k - 1, ".", "op") and sc.is_(k + 1, "=", "op") \
                and sc.t(k + 2) is not None and sc.t(k + 2).kind == "str" and sc.t(k - 2) is not None \
                and sc.t(k - 2).text in out and out[sc.t(k - 2).text] is None:
            out[sc.t(k - 2).text] = sc.t(k + 2).text
    return out


def _remote_name(sc, k, binds):
    """The remote a member at token k (…:FireServer / .OnServerEvent) is on: its binding's name, or the chain's last
    name before the member."""
    s, chain = sc.chain_back(k - 2) if sc.t(k - 2) is not None else (None, None)
    if not chain:
        # x:WaitForChild("Buy"):FireServer(
        if sc.is_(k - 2, ")", "op"):
            j = k - 2
            while j > 0 and not sc.is_(j, "(", "op"):
                j -= 1
            if sc.t(j + 1) is not None and sc.t(j + 1).kind == "str":
                return sc.t(j + 1).text
        return None
    parts = re.split(r"[.:]", chain)
    if parts[-1] in binds and binds[parts[-1]]:
        return binds[parts[-1]]
    if len(parts) == 1 and parts[0] in binds:
        return binds[parts[0]]
    return parts[-1]


def remote_sites(scripts):
    """{remote name: {handlers, callers, senders, listeners}} over every script."""
    out = {}
    for src, sc in scripts:
        binds = _bindings(sc)
        side = side_of(src)
        for k, t in enumerate(sc.toks):
            if t.kind != "name" or not (sc.is_(k - 1, ".", "op") or sc.is_(k - 1, ":", "op")):
                continue
            role = SERVER_SIDE.get(t.text) or CLIENT_SIDE.get(t.text)
            bind = BINDABLE.get(t.text)
            if not role and not bind:
                continue
            name = _remote_name(sc, k, binds)
            if not name:
                continue
            row = out.setdefault(name, {"handlers": [], "callers": [], "senders": [], "listeners": [], "bindable": []})
            site = {"script": sc.path, "line": t.line, "member": t.text, "side": side}
            if role in ("handler",):
                fns = SA._handler_nodes(sc, k) if t.text == "OnServerEvent" else (
                    [nd for nd in sc.nodes if nd.kind == "function" and nd.start == k + 2] if sc.is_(k + 2, "function", "kw")
                    else SA._functions_named(sc, sc.chain_fwd(k + 2)[1] or ""))
                site["arguments"] = _params(sc, fns[0])[1:] if fns else None
                site["_fn"] = (sc, fns[0]) if fns else None
                row["handlers"].append(site)
            elif role == "calls":
                close = sc.match_paren(k + 1) if sc.is_(k + 1, "(", "op") else k + 1
                site["arguments"] = [a.strip() for a in sc.text(k + 2, close).split(" , ")] if close > k + 2 else []
                row["callers"].append(site)
            elif role == "sends":
                row["senders"].append(site)
            elif role == "listens":
                row["listeners"].append(site)
            elif bind and t.text in ("Fire", "Invoke", "Event", "OnInvoke") and sc.is_(k - 1, ":" if t.text in ("Fire", "Invoke") else ".", "op"):
                site["role"] = bind
                row["bindable"].append(site)
    for row in out.values():
        if not row["bindable"]:
            row.pop("bindable")
    return out


def remote_map(sources, tree=None):
    scripts, bad = _scripts(sources)
    sites = remote_sites(scripts)
    remotes = [r for r in tree or [] if isinstance(r, dict) and r.get("className") in REMOTE_CLASSES]
    by_name = {}
    for r in remotes:
        by_name.setdefault(r["path"][-1], []).append(r)
    rows, findings = [], []
    names = sorted(set(sites) | set(by_name))
    for n in names:
        s = sites.get(n, {"handlers": [], "callers": [], "senders": [], "listeners": []})
        inst = by_name.get(n, [])
        if not inst and tree is not None and not any(s[x] for x in ("handlers", "callers", "senders", "listeners")):
            continue
        if not inst and tree is not None and not (s["handlers"] or s["callers"] or s["senders"] or s["listeners"]):
            continue
        is_remote = bool(s["handlers"] or s["callers"] or s["senders"] or s["listeners"]) or any(
            i["className"] in REMOTE_CLASSES[:3] for i in inst)
        if not inst and not is_remote:
            continue
        row = {"name": n, "instances": [{"path": ".".join(i["path"]), "className": i["className"]} for i in inst],
               "handlers": [{k: v for k, v in h.items() if not k.startswith("_")} for h in s["handlers"]],
               "callers": s["callers"], "senders": s["senders"], "listeners": s["listeners"]}
        if s.get("bindable"):
            row["bindable"] = s["bindable"]
        rows.append(row)
        if tree is not None and not inst and (s["handlers"] or s["callers"]):
            findings.append({"script": (s["handlers"] or s["callers"])[0]["script"], "kind": "remote-not-in-place",
                             "line": (s["handlers"] or s["callers"])[0]["line"], "remote": n,
                             "why": "scripts use a remote named %s and the place holds no remote of that name (it "
                                    "may be made at run time)" % n,
                             "fix": "create it in ReplicatedStorage, or check the name", "severity": "warn"})
        if s["callers"] and not s["handlers"] and any(c["member"] == "InvokeServer" for c in s["callers"]):
            c = s["callers"][0]
            findings.append({"script": c["script"], "kind": "invoked-never-handled", "line": c["line"], "remote": n,
                             "why": "InvokeServer on %s and no script sets its OnServerInvoke: the client yields "
                                    "forever" % n, "fix": "set OnServerInvoke on the server, or remove the call"})
        elif s["callers"] and not s["handlers"]:
            c = s["callers"][0]
            findings.append({"script": c["script"], "kind": "fired-never-handled", "line": c["line"], "remote": n,
                             "why": "FireServer on %s and no script connects its OnServerEvent" % n,
                             "fix": "connect OnServerEvent on the server, or remove the call", "severity": "warn"})
        if s["handlers"] and not s["callers"] and not s["senders"]:
            h = s["handlers"][0]
            findings.append({"script": h["script"], "kind": "handled-never-fired", "line": h["line"], "remote": n,
                             "why": "a server handler for %s and no script fires it: dead, or fired by code the scan "
                                    "did not read" % n, "fix": "remove it if nothing fires it", "severity": "info"})
        for h in s["handlers"]:
            for c in s["callers"]:
                if h.get("arguments") is not None and c.get("arguments") is not None \
                        and len(c["arguments"]) != len(h["arguments"]):
                    findings.append({"script": c["script"], "kind": "argument-count-differs", "line": c["line"],
                                     "remote": n, "why": "%s sends %d argument(s) and the handler at %s line %d takes "
                                                         "%d after the player" % (c["member"], len(c["arguments"]),
                                                                                  h["script"], h["line"],
                                                                                  len(h["arguments"])),
                                     "fix": "make the two agree", "severity": "warn"})
                    break
    return {"findings": findings, "remotes": rows, "unreadable": bad,
            "placeRead": tree is not None, "cannotSee": [
                "static, by name: a remote is matched by the last name in the chain or the WaitForChild/FindFirstChild "
                "string a local was bound to; remotes passed through tables or a networking module are not followed",
                "argument shapes are the handler's parameter names and the caller's argument text, not types"]}


TYPE_CHECKS = ("typeof", "type", "IsA", "tonumber", "tostring", "assert", "check", "validate", "t")
TRUST_NAMES = re.compile(r"^(player|plr|target|targetplayer|victim|user|userid|owner|who|recipient)$", re.I)
REWARD_HINTS = ("Cash", "Coins", "Money", "Gems", "leaderstats", "Value", "Points", "Gold", "XP", "Level")


def remote_audit(sources):
    scripts, bad = _scripts(sources)
    sites = remote_sites(scripts)
    findings, audited = [], []
    for name, row in sorted(sites.items()):
        for h in row["handlers"]:
            if not h.get("_fn") or h.get("side") == "client":
                continue
            sc, fn = h["_fn"]
            params = _params(sc, fn)
            args = params[1:]
            a, b = _body(sc, fn)
            body = sc.toks[a:b]
            timed = any(t.text in ("clock", "tick", "time") for t in body) or any(
                t.kind == "name" and re.search(r"cooldown|debounce|lastfire|last_?used|rate", t.text, re.I) for t in body)
            entry = {"remote": name, "script": sc.path, "line": h["line"], "arguments": args, "checked": {}}
            for arg in args:
                uses = [i for i in range(a, b) if sc.toks[i].kind == "name" and sc.toks[i].text == arg]
                if not uses:
                    continue
                typed = False
                ranged = False
                for i in uses:
                    if sc.is_(i - 1, "(", "op") and sc.t(i - 2) is not None and sc.t(i - 2).text in TYPE_CHECKS:
                        typed = True
                    if sc.t(i + 1) is not None and sc.t(i + 1).text in ("<", ">", "<=", ">=") \
                            or sc.t(i - 1) is not None and sc.t(i - 1).text in ("<", ">", "<=", ">="):
                        ranged = True
                    if sc.t(i - 2) is not None and sc.t(i - 2).text in ("clamp", "min", "max", "floor"):
                        ranged = True
                    if sc.is_(i + 1, "[", "op") is False and sc.is_(i - 1, "[", "op") and sc.is_(i + 1, "]", "op"):
                        ranged = True        # used as a key into a table of allowed values: a lookup checks it
                    if sc.is_(i + 1, "==", "op") or sc.is_(i - 1, "==", "op") or sc.is_(i + 1, "~=", "op") \
                            or sc.is_(i - 1, "~=", "op"):
                        ranged = typed = True
                arith = any(sc.t(i - 1) is not None and sc.t(i - 1).text in ("+", "-", "*", "/", "+=", "-=", "*=")
                            or sc.t(i + 1) is not None and sc.t(i + 1).text in ("+", "-", "*", "/") for i in uses)
                entry["checked"][arg] = {"type": typed, "range": ranged, "arithmetic": arith}
                if not typed:
                    findings.append(_finding(sc, "argument-type-unchecked", uses[0], "%s's argument %s is used with no "
                                             "type check: a client can send any value (a table, nil, NaN, a huge "
                                             "string)" % (name, arg), "check typeof(%s) first and return if it is not "
                                             "what the handler expects" % arg, remote=name, argument=arg))
                if arith and not ranged:
                    findings.append(_finding(sc, "argument-range-unchecked", uses[0], "%s's argument %s is used in "
                                             "arithmetic with no range check: a client sends -1e9 or inf" % (name, arg),
                                             "clamp it, or compare it to the allowed range and return outside it",
                                             remote=name, argument=arg))
                if TRUST_NAMES.match(arg) and any(sc.t(i + 1) is not None and sc.t(i + 1).text in (".", ":")
                                                  for i in uses):
                    findings.append(_finding(sc, "client-names-player", uses[0], "%s takes %s from the client and acts "
                                             "on it: the first parameter is already the player who sent it, and a "
                                             "client can name anyone" % (name, arg), "use the handler's own player "
                                             "parameter; if a target is meant, check it is in range and allowed",
                                             remote=name, argument=arg))
            rewards = [t for t in body if t.kind == "name" and t.text in REWARD_HINTS]
            changes = any(t.text in ("+=", "-=") for t in body) or any(
                sc.toks[i].text == "Value" and sc.is_(i + 1, "=", "op") for i in range(a, b))
            if not timed and (rewards and changes):
                findings.append(_finding(sc, "no-cooldown", fn.start, "%s changes %s with no time check: a client can "
                                         "fire it hundreds of times a second" % (name, rewards[0].text),
                                         "keep the last time per player and refuse inside the cooldown", remote=name))
            entry["cooldown"] = timed
            entry["changesValues"] = bool(rewards and changes)
            audited.append(entry)
    if not audited and not bad:
        return {"findings": [], "audited": [], "unreadable": bad, "empty": True, "cannotSee": []}
    return {"findings": findings, "audited": audited[:300], "unreadable": bad, "cannotSee": [
        "static, inside the handler: a check done in a function the handler calls is not seen (the argument reads as "
        "unchecked); rbx_remote_fuzz fires forged arguments at a running server for the proof",
        "a state check before a reward (owning the item, being in range) is not judged here"]}


# ---------------------------------------------------------------- rbx_reference_audit
SERVICE_ROOTS = ("Workspace", "ReplicatedStorage", "ServerStorage", "ServerScriptService", "StarterGui", "StarterPack",
                 "StarterPlayer", "Lighting", "ReplicatedFirst", "SoundService", "Teams", "Chat", "TextChatService",
                 "MaterialService")
RUNTIME_ROOTS = ("LocalPlayer", "Character", "PlayerGui", "Backpack", "leaderstats", "Humanoid", "HumanoidRootPart",
                 "PlayerScripts", "CurrentCamera")


def _lookup_chains(sc):
    """[(token index, [names], waits)] for each lookup chain rooted at a service: game:GetService("X"), game.X,
    workspace, or a local bound to one, followed by .Name / :WaitForChild("Name") / :FindFirstChild("Name")."""
    roots, out = {}, []

    def walk(i):
        """From token i (the root's end), [names], waits, last index."""
        names, waits, j = [], [], i
        while True:
            if sc.is_(j + 1, ".", "op") and sc.t(j + 2) is not None and sc.t(j + 2).kind == "name" \
                    and not sc.is_(j + 3, "(", "op") and not sc.is_(j + 3, "=", "op") and sc.t(j + 2).text[0].isupper():
                names.append(sc.t(j + 2).text)
                waits.append(False)
                j += 2
            elif sc.is_(j + 1, ":", "op") and sc.t(j + 2) is not None and sc.t(j + 2).text in ("WaitForChild", "FindFirstChild") \
                    and sc.is_(j + 3, "(", "op") and sc.t(j + 4) is not None and sc.t(j + 4).kind == "str":
                close = sc.match_paren(j + 3)
                names.append(sc.t(j + 4).text)
                waits.append("wait" if sc.t(j + 2).text == "WaitForChild" and close == j + 5 else
                              ("timeout" if sc.t(j + 2).text == "WaitForChild" else "find"))
                j = close
            else:
                return names, waits, j

    for k, t in enumerate(sc.toks):
        root = None
        if t.kind == "name" and t.text in ("workspace", "Workspace") and not sc.is_(k - 1, ".", "op") \
                and not sc.is_(k - 1, ":", "op"):
            root, end = "Workspace", k
        elif t.kind == "name" and t.text == "game" and sc.is_(k + 1, ":", "op") and sc.is_(k + 2, "GetService", "name") \
                and sc.t(k + 4) is not None and sc.t(k + 4).kind == "str":
            root, end = sc.t(k + 4).text, sc.match_paren(k + 3)
        elif t.kind == "name" and t.text == "game" and sc.is_(k + 1, ".", "op") and sc.t(k + 2) is not None \
                and sc.t(k + 2).text in SERVICE_ROOTS:
            root, end = sc.t(k + 2).text, k + 2
        elif t.kind == "name" and t.text in roots and not sc.is_(k - 1, ".", "op") and not sc.is_(k - 1, ":", "op") \
                and not sc.is_(k + 1, "=", "op"):
            base = roots[t.text]
            names, waits, j = walk(k)
            if names:
                out.append((k, base + names, [False] * len(base) + waits))
            continue
        if root is None or root not in SERVICE_ROOTS:
            continue
        names, waits, j = walk(end)
        full = [root] + names
        # local X = <chain>: bind X to it
        if sc.is_(k - 1, "=", "op") and sc.t(k - 2) is not None and sc.t(k - 2).kind == "name":
            nxt = sc.t(j + 1)
            if nxt is None or nxt.line != sc.toks[j].line or nxt.kind in ("kw",) or nxt.text in (")", ",", ";"):
                roots[sc.t(k - 2).text] = full
        if names:
            out.append((k, full, [False] + waits))
    return out


def reference_audit(sources, tree, tags=None, attributes=None):
    scripts, bad = _scripts(sources)
    paths = {tuple(r["path"]) for r in tree or [] if isinstance(r, dict) and isinstance(r.get("path"), list)}
    names = {p[-1] for p in paths}
    made = set()           # names a script gives an instance at run time
    tag_set = set(tags or ())
    attr_set = set(attributes or ())
    for _src, sc in scripts:
        for k, t in enumerate(sc.toks):
            if t.kind == "name" and t.text == "Name" and sc.is_(k + 1, "=", "op") and sc.t(k + 2) is not None \
                    and sc.t(k + 2).kind == "str":
                made.add(sc.t(k + 2).text)
            if t.kind == "name" and t.text in ("AddTag",) and sc.t(k + 2) is not None and sc.t(k + 2).kind == "str":
                tag_set.add(sc.t(k + 2).text)
            if t.kind == "name" and t.text == "SetAttribute" and sc.t(k + 2) is not None and sc.t(k + 2).kind == "str":
                attr_set.add(sc.t(k + 2).text)
    findings, checked = [], 0
    for _src, sc in scripts:
        for k, chain, waits in _lookup_chains(sc):
            checked += 1
            for depth in range(1, len(chain)):
                pre = tuple(chain[:depth + 1])
                if pre in paths:
                    continue
                nm = chain[depth]
                if nm in made or any(r in RUNTIME_ROOTS for r in chain[:depth + 1]):
                    break
                w = waits[depth] if depth < len(waits) else False
                where = ".".join(chain[:depth + 1])
                if nm in names:
                    kind, why = "path-moved", "%s is not in the place; an instance named %s is, elsewhere" % (where, nm)
                else:
                    kind, why = "name-nowhere", "no instance named %s is anywhere in the place, and no script names one "\
                                                "that at run time" % nm
                if w == "wait":
                    kind = "infinite-yield"
                    why += ": WaitForChild with no timeout waits forever (Studio warns 'Infinite yield possible')"
                findings.append(_finding(sc, kind, k, why, "fix the name or the path; if it is made at run time by "
                                         "code this scan did not read, give WaitForChild a timeout and handle nil",
                                         reference=where, severity=None if kind != "path-moved" else "warn"))
                break
        for k, t in enumerate(sc.toks):
            if t.kind == "name" and t.text in ("GetTagged", "HasTag") and sc.t(k + 2) is not None \
                    and sc.t(k + 2).kind == "str" and tags is not None and sc.t(k + 2).text not in tag_set:
                findings.append(_finding(sc, "tag-nowhere", k, "no instance in the place carries the tag %r and no "
                                         "script adds it" % sc.t(k + 2).text, "tag the instances (rbx_tags), or fix "
                                         "the name", tag=sc.t(k + 2).text))
            if t.kind == "name" and t.text == "GetAttribute" and sc.t(k + 2) is not None and sc.t(k + 2).kind == "str" \
                    and attributes is not None and sc.t(k + 2).text not in attr_set:
                findings.append(_finding(sc, "attribute-nowhere", k, "no instance holds the attribute %r and no script "
                                         "sets it" % sc.t(k + 2).text, "set it (rbx_attributes), or fix the name; "
                                         "GetAttribute answers nil", attribute=sc.t(k + 2).text, severity="warn"))
    return {"findings": findings, "unreadable": bad, "lookups": checked, "instances": len(paths),
            "tagsRead": tags is not None, "attributesRead": attributes is not None, "cannotSee": [
                "static: a lookup counts from a service root (game:GetService, game.X, workspace) or a local bound to "
                "one; lookups through a player, a character, script.Parent or a function's argument are not checked",
                "a name made at run time is known only from a literal .Name = \"...\" in a scanned script; a clone of a "
                "template keeps the template's name, which the place holds"]}


# ---------------------------------------------------------------- rbx_secrets_scan
WEBHOOK_SHAPES = [
    ("Discord webhook URL", r"discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_-]{20,}"),
    ("Slack webhook URL", r"hooks\.slack\.com/services/[A-Za-z0-9/]{20,}"),
    ("Bearer token", r"""["']Bearer\s+[A-Za-z0-9._~+/=-]{20,}["']"""),
    ("authorization header", r"""["'][Aa]uthorization["']\s*\]?\s*[=:]\s*["'][^"']{12,}["']"""),
    ("Trello key or token", r"api\.trello\.com/.+(?:key|token)=[A-Za-z0-9]{24,}"),
]


def secrets_scan(sources, values=None, own_key=None):
    """values: [{path, name, value}] of string values and string attributes from the place. Never the matched text."""
    from mif_roblox import domain_store as DS
    rows = DS.scan_secrets(sources, own_key)
    pats = [(k, re.compile(p)) for k, p in WEBHOOK_SHAPES]
    seen = {(r["script"], r["line"]) for r in rows}
    for s in sources:
        if not isinstance(s, dict):
            continue
        src = s.get("source") if isinstance(s.get("source"), str) else ""
        for i, line in enumerate(src.split("\n"), 1):
            if (_path(s), i) in seen:
                continue
            for kind, rx in pats:
                if rx.search(line):
                    rows.append({"script": _path(s), "line": i, "kind": kind})
                    break
    findings = [{"script": r["script"], "kind": "secret-in-script", "line": r["line"], "secretKind": r["kind"],
                 "why": "a %s in a script ships to every server that runs it, and with the place to anyone who gets a "
                        "copy" % r["kind"],
                 "fix": "revoke it, put the new one in the experience's Secrets (Creator Hub) and read it with "
                        "HttpService:GetSecret on the server"} for r in rows]
    shapes = [(k, re.compile(p)) for k, p in DS.KEY_SHAPES + WEBHOOK_SHAPES]
    for v in values or []:
        val = v.get("value")
        if not isinstance(val, str):
            continue
        kind = "the person's own Open Cloud key" if own_key and own_key in val else next(
            (k for k, rx in shapes if rx.search(val)), None)
        if kind:
            findings.append({"script": ".".join(v["path"]) if isinstance(v.get("path"), list) else str(v.get("path")),
                             "kind": "secret-in-value", "line": None, "where": v.get("name"), "secretKind": kind,
                             "why": "a %s stored in %s replicates or ships with the place" % (kind, v.get("name")),
                             "fix": "revoke it and move it to the experience's Secrets"})
    return {"findings": findings, "valuesRead": values is not None, "values": len(values or []),
            "shapes": [k for k, _p in DS.KEY_SHAPES + WEBHOOK_SHAPES], "cannotSee": [
                "a key built at run time from pieces, or encoded, is not seen; shapes are known key formats and long "
                "random tokens, so a short password is not found", "the matched text is never answered"]}


# ---------------------------------------------------------------- rbx_script_metrics
BRANCH_KW = ("if", "elseif", "while", "for", "repeat", "and", "or")


def script_metrics(sources, limit=50):
    scripts, bad = _scripts(sources)
    rows, folders = [], {}
    for src, sc in scripts:
        fns = _funcs(sc)
        lines = sc.lines
        code = [ln for ln in lines if ln.strip() and not ln.strip().startswith("--")]
        longest = max(fns, key=lambda f: sc.toks[f.end].line - sc.toks[f.start].line, default=None)
        cx_max, cx_fn = 0, None
        for f in fns:
            inner = [g for g in fns if g is not f and f.start < g.start < f.end]
            cx = 1 + sum(1 for i in range(f.start, f.end) if sc.toks[i].kind == "kw" and sc.toks[i].text in BRANCH_KW
                         and not sc.in_functions(i, inner))
            if cx > cx_max:
                cx_max, cx_fn = cx, f
        depth = 0
        for nd in sc.nodes:
            if nd.end is None:
                continue
            d = sum(1 for o in sc.nodes if o.end is not None and o.start < nd.start and nd.end <= o.end)
            depth = max(depth, d + 1)
        strict = bool(re.match(r"\s*--!strict", sc.source))
        row = {"script": sc.path, "className": src.get("className"), "lines": len(lines), "codeLines": len(code),
               "functions": len(fns), "strict": strict, "maxNesting": depth,
               "longestFunction": {"name": longest.name or "(anonymous)", "line": sc.toks[longest.start].line,
                                   "lines": sc.toks[longest.end].line - sc.toks[longest.start].line + 1} if longest else None,
               "maxComplexity": {"value": cx_max, "name": (cx_fn.name or "(anonymous)") if cx_fn else None,
                                 "line": sc.toks[cx_fn.start].line if cx_fn else None}}
        rows.append(row)
        top = _path(src).split(".")[0]
        f = folders.setdefault(top, {"scripts": 0, "lines": 0, "functions": 0, "strict": 0})
        f["scripts"] += 1
        f["lines"] += row["lines"]
        f["functions"] += row["functions"]
        f["strict"] += 1 if strict else 0
    rows.sort(key=lambda r: (-(r["maxComplexity"]["value"] or 0), -r["lines"]))
    total = {"scripts": len(rows), "lines": sum(r["lines"] for r in rows), "codeLines": sum(r["codeLines"] for r in rows),
             "functions": sum(r["functions"] for r in rows), "strict": sum(1 for r in rows if r["strict"])}
    total["strictShare"] = round(total["strict"] / total["scripts"], 3) if total["scripts"] else None
    return {"findings": [], "total": total, "byFolder": folders, "ranked": rows[:limit], "unreadable": bad,
            "complexityRule": "1 + each if, elseif, while, for, repeat, and, or in the function's own body (cyclomatic, "
                              "by keyword)", "cannotSee": ["types and strict-mode errors are the Luau analyzer's "
                                                           "(rbx_script_analyze); this counts text"]}


# ---------------------------------------------------------------- rbx_policy_audit
PURCHASE = ("ProcessReceipt", "PromptProductPurchase", "PromptGamePassPurchase", "PromptPurchase", "PromptBundlePurchase")
RANDOM = ("random", "NextInteger", "NextNumber", "Shuffle")
LINK = re.compile(r"(?i)\b(?:https?://|www\.)[^\s\"'<>]+|\b(?:discord\.gg|discord\.com/invite|youtube\.com|youtu\.be|"
                  r"twitter\.com|x\.com|tiktok\.com|twitch\.tv|instagram\.com|facebook\.com|patreon\.com|paypal\.me|"
                  r"cash\.app)/[^\s\"'<>]*")
LINK_OK = re.compile(r"(?i)^(?:https?://)?(?:[\w-]+\.)*(?:roblox\.com|rbxcdn\.com)(?:/|$)")


def _names(sc):
    return {t.text for t in sc.toks if t.kind in ("name", "str")}


def _links(text):
    return [m.group(0) for m in LINK.finditer(text or "") if not LINK_OK.match(m.group(0))]


def policy_audit(sources, texts=None, text_filter=None):
    """checks: {name: {result: pass|fail|warn|unread|notApplicable, read, why, fix}}; texts: [{path, text}] of the
    place's TextLabel/TextButton/TextBox Text, or None when the place was not read; text_filter: rbx_text_filter_audit's
    answer over the same sources."""
    scripts, bad = _scripts(sources)
    checks, findings = {}, []
    names_all = set()
    for _src, sc in scripts:
        names_all |= _names(sc)
    paid = [(sc.path, sorted(_names(sc) & set(PURCHASE))) for _s, sc in scripts if _names(sc) & set(PURCHASE)]
    rand = [sc.path for _s, sc in scripts if any(t.kind == "name" and t.text in RANDOM for t in sc.toks)]
    paid_random = [p for p, _m in paid if p in rand]
    policy_read = "ArePaidRandomItemsRestricted" in names_all
    if not paid:
        checks["paidRandomItems"] = {"result": "notApplicable", "read": {"purchaseScripts": 0},
                                     "why": "no script names a purchase prompt or ProcessReceipt"}
    elif paid_random and not policy_read:
        checks["paidRandomItems"] = {
            "result": "fail", "read": {"purchaseAndRandom": paid_random[:20]},
            "why": "a script that sells for Robux also rolls a random outcome, and no script reads PolicyService's "
                   "ArePaidRandomItemsRestricted: paid random items must be hidden where they are restricted and their "
                   "odds shown before purchase",
            "fix": "read PolicyService:GetPolicyInfoForPlayerAsync(player).ArePaidRandomItemsRestricted on the server and "
                   "hide the paid roll for that player; show the odds in the purchase UI"}
        for p in paid_random:
            findings.append({"script": p, "kind": "paid-random-unchecked", "line": None, "why": checks["paidRandomItems"]["why"],
                             "fix": checks["paidRandomItems"]["fix"]})
    else:
        checks["paidRandomItems"] = {"result": "pass", "read": {"purchaseAndRandom": paid_random[:20],
                                                                "policyRead": policy_read},
                                     "why": "no paid random roll in one script" if not paid_random else
                                            "the policy is read (ArePaidRandomItemsRestricted)"}
    trade = [sc.path for _s, sc in scripts if any(t.kind in ("name", "str") and re.search(r"(?i)trade", t.text)
                                                  for t in sc.toks)]
    if trade and paid and "IsPaidItemTradingAllowed" not in names_all:
        checks["paidItemTrading"] = {"result": "warn", "read": {"tradeScripts": trade[:20]},
                                     "why": "the game sells items and names trading, and no script reads PolicyService's "
                                            "IsPaidItemTradingAllowed",
                                     "fix": "read IsPaidItemTradingAllowed per player and turn trading of paid items off "
                                            "where it is false"}
    else:
        checks["paidItemTrading"] = {"result": "notApplicable" if not trade else "pass",
                                     "read": {"tradeScripts": trade[:20]}}
    links = []
    for _src, sc in scripts:
        for t in sc.toks:
            if t.kind == "str":
                for u in _links(t.text):
                    links.append({"script": sc.path, "line": t.line, "link": u[:120]})
    ui_links = []
    for x in texts or []:
        for u in _links(x.get("text")):
            ui_links.append({"path": ".".join(x["path"]) if isinstance(x.get("path"), list) else x.get("path"),
                             "link": u[:120]})
    if links or ui_links:
        checks["externalLinks"] = {
            "result": "fail", "read": {"inScripts": links[:50], "inText": ui_links[:50]},
            "why": "a link off Roblox (a web address, an invite, a social or payment site) in the experience: Roblox's "
                   "rules allow off-platform links only through the experience's own social links",
            "fix": "remove it; put the experience's social links on its page (Creator Hub) and read them with "
                   "PolicyService's AllowedExternalLinkReferences per player"}
        for x in links:
            findings.append({"script": x["script"], "kind": "external-link", "line": x["line"], "link": x["link"],
                             "why": checks["externalLinks"]["why"], "fix": checks["externalLinks"]["fix"]})
        for x in ui_links:
            findings.append({"script": x["path"], "kind": "external-link-in-text", "line": None, "link": x["link"],
                             "why": checks["externalLinks"]["why"], "fix": checks["externalLinks"]["fix"]})
    else:
        checks["externalLinks"] = {"result": "pass" if texts is not None else "warn",
                                   "read": {"scripts": len(scripts), "texts": None if texts is None else len(texts)},
                                   "why": None if texts is not None else "the place's UI text was not read (a folder): "
                                                                         "scripts only"}
    if text_filter is None:
        checks["textFilter"] = {"result": "unread", "why": "rbx_text_filter_audit did not run"}
    elif text_filter.get("ok") is False and not text_filter.get("findings"):
        checks["textFilter"] = {"result": "notApplicable", "why": text_filter.get("error")}
    elif text_filter.get("findings"):
        checks["textFilter"] = {"result": "fail", "read": {"count": len(text_filter["findings"])},
                                "why": "player text reaches others or a save unfiltered (rbx_text_filter_audit)",
                                "fix": "filter it on the server with TextService:FilterStringAsync"}
        for f in text_filter["findings"]:
            findings.append(dict(f, kind="unfiltered-player-text"))
    else:
        checks["textFilter"] = {"result": "pass", "read": {"traced": len(text_filter.get("traced") or [])}}
    checks["maturityQuestionnaire"] = {"result": "unread", "why": "the experience's maturity and compliance "
                                                                  "questionnaire is answered on the Creator Hub, which a "
                                                                  "plugin cannot read",
                                       "fix": "answer it truthfully for what the game holds (the person's step)"}
    return {"findings": findings, "checks": checks, "unreadable": bad, "cannotSee": [
        "static: a paid random roll split across modules (sold in one, rolled in another) is read as two scripts; odds "
        "shown in the UI are not read", "the questionnaire and the experience's age settings are not readable here"]}
