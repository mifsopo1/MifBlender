# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox analyses of a game's numbers, scripts and trees (analysis.py does the work; this module reads the inputs).

rbx_jump_check reads platform boxes and the character's numbers from Studio (query, read_many, get_props) or takes them
as given; rbx_economy_sim takes a values table or a ModuleScript's returned table (rbx_module_values); rbx_dead_code and
rbx_module_api read scripts the three ways the static audits do (domain_logic._audit_sources: Studio, a saved place, a
folder); rbx_script_diff reads a script from Studio and a file from disk; rbx_tree_diff reads instances from Studio
(domain_audit's tree readers) and a saved place's rows (place_manifest). Read only, all of them. NEVER RAISE.
"""
import functools
import os
import re
import time
from typing import Any

from mif_roblox import analysis as AN
from mif_roblox import values as V

__all__ = []

PART_CAP = 2000             # platforms read for one jump check
TREE_DIFF_CAP = 5000        # instances per side of a tree diff
COMPARED_TYPES = ("bool", "float", "double", "int", "int64", "string", "Vector3", "Vector2", "UDim2", "CFrame",
                  "Color3", "BrickColor", "Content")
SKIP_PROPS = ("Parent", "Name", "ClassName", "Source", "Archivable")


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


def _DA():
    from mif_roblox import domain_audit as DA
    return DA


def _read_many(items):
    """[{values, errors}] per item of read_many (each prop's failure kept apart, so one unreadable property never costs
    the instance's others - domain_geo._many fails the whole row on one), or (None, refusal)."""
    from mif_roblox import domain_geo as DG
    T, out = _T(), []
    for i in range(0, len(items), DG.MANY_CHUNK):
        chunk = items[i:i + DG.MANY_CHUNK]
        r = T._rbx("read_many", items=[{"target": it["target"], "props": it.get("props") or [], "calls": []}
                                       for it in chunk], timeout=120)
        if not r.get("ok"):
            return None, r
        got = r.get("items") if r.get("items") is not None else r.get("results")
        if not isinstance(got, list) or len(got) != len(chunk):
            return None, _no("read_many answered %s rows for %d items" % (
                len(got) if isinstance(got, list) else "no", len(chunk)), refusedRule="failed")
        for x in got:
            x = x if isinstance(x, dict) else {}
            if x.get("error") is not None:
                out.append({"values": {}, "errors": {"*": x.get("error")}, "className": None})
            else:
                out.append({"values": T._obj(x.get("values")), "errors": T._obj(x.get("errors")),
                            "className": x.get("className")})
    return out, None


# ---------------------------------------------------------------- rbx_jump_check
JUMP_PROPS = {"walk_speed": ("StarterPlayer", "CharacterWalkSpeed"), "jump_power": ("StarterPlayer", "CharacterJumpPower"),
              "jump_height": ("StarterPlayer", "CharacterJumpHeight"),
              "use_jump_power": ("StarterPlayer", "CharacterUseJumpPower"), "gravity": ("Workspace", "Gravity")}


def _jump_settings(given, studio):
    """(settings, settingsFrom, None) or (None, None, refusal)."""
    T = _T()
    out, src = {}, {}
    for k, v in given.items():
        if v is None:
            continue
        if k == "use_jump_power":
            if not isinstance(v, bool):
                return None, None, _no("use_jump_power is true or false")
        elif not AN._finite(v) or v < 0 or (k == "gravity" and v <= 0):
            return None, None, _no("%s is a number %s (got %r)" % (k, "above 0" if k == "gravity" else ">= 0", v))
        out[k], src[k] = (v if isinstance(v, bool) else float(v)), "given"
    missing = [k for k in JUMP_PROPS if k not in out]
    if missing and studio:
        by = {}
        for k in missing:
            by.setdefault(JUMP_PROPS[k][0], []).append(k)
        for svc, keys in by.items():
            g = T._rbx("get_props", target=[svc], props=[JUMP_PROPS[k][1] for k in keys])
            if not g.get("ok"):
                return None, None, g
            vals = T._obj(g.get("values"))
            for k in keys:
                v = V.decode(vals.get(JUMP_PROPS[k][1]))
                if v is None:
                    return None, None, _no("%s.%s was not read" % JUMP_PROPS[k], refusedRule="failed")
                out[k], src[k] = v, "%s.%s" % JUMP_PROPS[k]
    for k in JUMP_PROPS:
        if k not in out:
            out[k], src[k] = AN.JUMP_DEFAULTS[k], "default"
    return out, src, None


def _jump_boxes_given(platforms):
    out = []
    for i, p in enumerate(platforms):
        nm = str(p.get("name") or "platform%d" % (i + 1))
        if isinstance(p.get("min"), list) and isinstance(p.get("max"), list):
            mn, mx = p["min"], p["max"]
        else:
            pos, size, rot = p.get("position"), p.get("size"), p.get("rotation")
            if not (isinstance(pos, list) and isinstance(size, list) and len(pos) == 3 and len(size) == 3):
                return None, _no("platform %s is {name, position: [x, y, z], size: [x, y, z], rotation?: [9 numbers]} or "
                                 "{name, min, max}" % nm)
            if rot is not None and not (isinstance(rot, list) and len(rot) == 9 and all(AN._finite(x) for x in rot)):
                return None, _no("platform %s rotation is the CFrame's 9 matrix numbers, row by row" % nm)
            if not all(AN._finite(x) for x in pos + size):
                return None, _no("platform %s position and size are numbers" % nm)
            mn, mx = AN.box(pos, size, rot)
        if not (len(mn) == 3 and len(mx) == 3 and all(AN._finite(x) for x in mn + mx)):
            return None, _no("platform %s min and max are [x, y, z]" % nm)
        out.append({"name": nm, "min": [float(x) for x in mn], "max": [float(x) for x in mx]})
    return out, None


def _jump_boxes_studio(paths):
    rows, refusal = _read_many([{"target": p, "props": ["CFrame", "Size"]} for p in paths])
    if rows is None:
        return None, refusal
    out = []
    for p, r in zip(paths, rows):
        cf, size = r["values"].get("CFrame"), r["values"].get("Size")
        if r["errors"] or not (isinstance(cf, dict) and isinstance(size, dict)):
            return None, _no("%s has no CFrame and Size to read (a BasePart is needed): %s" % (
                V.join_path(p), r["errors"] or r.get("className")), refusedRule="not-a-part")
        v = cf.get("v")
        mn, mx = AN.box(v[:3], size.get("v"), v[3:12])
        out.append({"name": V.join_path(p), "min": mn, "max": mx})
    return out, None


@_tool
def rbx_jump_check(platforms: list = None, root: Any = None, walk_speed: float = None, jump_power: float = None,
                   jump_height: float = None, use_jump_power: bool = None, gravity: float = None) -> dict:
    "Roblox: can a character make each jump of an obby or parkour course? Every gap and height step between consecutive platforms is checked against the Humanoid's jump by the closed-form arc: launch speed v0 = JumpPower when use_jump_power, else sqrt(2 g JumpHeight); the time to come down onto a top rise studs above the take-off t = (v0 + sqrt(v0^2 - 2 g rise)) / g; reach = WalkSpeed t; the gap is the horizontal distance between the two platforms' footprints, edge to edge (a rotated part's world box). pairs has, per consecutive pair, from, to, gap, rise, reach (the reach the jump gives at that rise), margin (reach - gap) and reachable; a rise above the jump's maximum height (v0^2 / 2g) is unreachable with heightShort. jump has launchSpeed, maxHeight, airTime and flatReach; tightest the five smallest margins; settingsFrom says where each number came from. platforms is a list in jump order: paths of BaseParts in the connected Studio (their CFrame and Size read with read_many), or boxes given offline as {name, position: [x, y, z], size: [x, y, z], rotation?: the CFrame's 9 matrix numbers} or {name, min, max}. root instead takes every BasePart under that Studio path, in natural name order (Stage2 before Stage10). walk_speed, jump_power, jump_height, use_jump_power and gravity override; any not given is read from `StarterPlayer.CharacterWalkSpeed`, `StarterPlayer.CharacterJumpPower`, `StarterPlayer.CharacterJumpHeight`, `StarterPlayer.CharacterUseJumpPower` and `Workspace.Gravity` when Studio is read, else is Roblox's default (16, 50, 7.2, false, 196.2) and named default. ok false when a jump falls short; fewer than two platforms fails. A point model (model, cannotSee): a character is about 2 studs wide, so a margin just under 0 may still be made - rbx_play_probe is the run-time proof. Read only."
    if (platforms is None) == (root is None):
        return _no("give platforms (a list in jump order: Studio paths, or boxes {name, position, size}) or root (a "
                   "Studio path whose BaseParts are the course), one of the two")
    given = {"walk_speed": walk_speed, "jump_power": jump_power, "jump_height": jump_height,
             "use_jump_power": use_jump_power, "gravity": gravity}
    T = _T()
    if root is not None:
        parts = V.split_path(root)
        if not parts:
            return _no("root is a Studio path such as Workspace.Course")
        paths, page = [], 0
        while True:
            q = T._rbx("query", root=parts, className="BasePart", page=page, pageSize=500, timeout=120)
            if not q.get("ok"):
                return q
            paths += [[str(x) for x in m["path"]] for m in q.get("matches") or [] if isinstance(m.get("path"), list)]
            if not q.get("more") or len(paths) >= PART_CAP:
                break
            page += 1
        paths.sort(key=lambda p: AN.natural_key(V.join_path(p)))
        studio = True
    else:
        if not isinstance(platforms, list) or not platforms:
            return _no("platforms is a non-empty list")
        kinds = {"path" if isinstance(p, (str, list)) else "box" if isinstance(p, dict) else "?" for p in platforms}
        if kinds - {"path", "box"} or len(kinds) != 1:
            return _no("platforms is all Studio paths or all boxes {name, position, size}, not a mix")
        studio = kinds == {"path"}
        paths = [V.split_path(p) if isinstance(p, str) else [str(x) for x in p] for p in platforms] if studio else None
        if studio and any(not p for p in paths):
            return _no("each platform path is a path such as Workspace.Course.Stage1")
    if len(paths if studio else platforms) < 2:
        return _no("%d platform(s) read: a jump needs two, so nothing was checked" % len(paths if studio else platforms),
                   ran=True)
    if len(paths if studio else platforms) > PART_CAP:
        return _no("at most %d platforms" % PART_CAP)
    settings, src, refusal = _jump_settings(given, studio)
    if refusal:
        return refusal
    boxes, refusal = _jump_boxes_studio(paths) if studio else _jump_boxes_given(platforms)
    if refusal:
        return refusal
    res = AN.jump_check(boxes, settings)
    out = dict({"ok": res["failing"] == 0, "ran": True, "platforms": len(boxes), "settings": settings,
                "settingsFrom": src, "origin": "studio" if studio else "given"}, **res)
    if root is not None:
        out["root"] = V.join_path(V.split_path(root))
        out["orderedBy"] = "natural name order of the BaseParts under root"
    if res["failing"]:
        bad = [p for p in res["pairs"] if not p["reachable"]]
        out["error"] = "%d jump(s) cannot be made: %s" % (len(bad), "; ".join(
            "%s -> %s (gap %s, rise %s, margin %s)" % (p["from"], p["to"], p["gap"], p["rise"], p.get("margin"))
            for p in bad[:6]))
    return out


# ---------------------------------------------------------------- rbx_economy_sim
def _dig(value, key):
    cur = value
    for k in str(key).split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        elif isinstance(cur, list) and k.isdigit() and 0 < int(k) <= len(cur):
            cur = cur[int(k) - 1]
        else:
            return None, "key %r is not in the values (stopped at %r)" % (key, k)
    return cur, None


@_tool
def rbx_economy_sim(values: dict = None, module: Any = None, keys: dict = None, item_fields: dict = None,
                    change: dict = None) -> dict:
    "Roblox: an idle or tycoon economy run forward in closed form - the time a player needs to each purchase, and what one changed number does to every one of them. values is {income: currency per second before anything is bought, start: starting cash (default 0), boosts: [{name, multiplier}] always on (a game pass, a group bonus), items: the purchases in the order a player makes them, each {name, price, income (added per second), multiplier (on all income), rebirth (true: cash goes back to start and item income and item multipliers are lost, the rebirth's multiplier stays)}}; items may also be a table keyed by name (bought cheapest first, orderedBy price). The rate is (income + the items' income) x the items' multipliers x the rebirths' x the boosts', and each purchase waits (price - cash) / rate seconds. Or module, a ModuleScript in the connected Studio, whose returned table is read with rbx_module_values (it runs the module, so full mode, or scratch mode on MifBridge's scratch place). keys maps the shape's names to dotted keys into the values or the module's table ({income: 'Economy.BaseIncome', items: 'Shop.Items'}); item_fields names an item's own fields ({price: 'Cost', income: 'Cps'}), matched case-insensitively (Price and price are one). change {key, value} reruns with one number changed - key income, start, boosts.<name>.multiplier or items.<name>.price, .income, .multiplier or .rebirth - and compare has each purchase's time before and after, the delta and the ratio. Answers rows (name, price, wait, at seconds and atText, ratePerSecond before and rateAfter, cashAfter), totalSeconds, and unreachable (purchases never reached because nothing is earned). ok false when a purchase is never reached; values with no items fails. Offline unless module is given. A model: income a player earns by playing, random drops and offline earnings are not in it (cannotSee). Read only."
    if (values is None) == (module is None):
        return _no("give values (a table: income, start, boosts, items) or module (a ModuleScript path in Studio), one of "
                   "the two. " + AN.ECON_SHAPE)
    if keys is not None and not (isinstance(keys, dict) and all(k in ("income", "start", "boosts", "items") and
                                                                isinstance(v, str) for k, v in keys.items())):
        return _no("keys maps income, start, boosts and items to dotted keys into the values ({items: 'Shop.Items'})")
    if item_fields is not None and not (isinstance(item_fields, dict) and all(
            k in ("name", "price", "income", "multiplier", "rebirth") and isinstance(v, str) for k, v in item_fields.items())):
        return _no("item_fields maps name, price, income, multiplier and rebirth to an item's field names ({price: 'Cost'})")
    origin, where = "values", {}
    if module is not None:
        T = _T()
        got = T.rbx_module_values(module)
        if not got.get("ok"):
            return got
        values, origin, where = got.get("value"), "module", {"module": got.get("path")}
    if keys:
        picked = {}
        for k, dotted in keys.items():
            v, e = _dig(values, dotted)
            if e:
                return _no(e, ran=True)
            picked[k] = v
        base = {k: v for k, v in (values.items() if isinstance(values, dict) else []) if k.lower() not in keys}
        values = dict(base, **picked)
    norm, why = AN.econ_normalize(values, item_fields)
    if norm is None:
        return _no(why, ran=True, origin=origin, **where)
    run = AN.econ_run(norm)
    out = dict({"ok": not run["unreachable"], "ran": True, "origin": origin, "orderedBy": norm["orderedBy"],
                "economy": norm}, **run)
    out.update(where)
    if change is not None:
        changed, why = AN.econ_change(norm, change)
        if changed is None:
            return _no(why, ran=True)
        after = AN.econ_run(changed)
        out.update(change=change, after={"totalSeconds": after["totalSeconds"], "totalText": after["totalText"],
                                         "unreachable": after["unreachable"]},
                   compare=AN.econ_compare(run, after))
        if after["unreachable"]:
            out["ok"] = False
    if out["ok"] is False:
        out["error"] = "never reached: %s" % ", ".join(run["unreachable"] or out.get("after", {}).get("unreachable"))
    out["cannotSee"] = ["income from playing (a kill, an obby stage, a quest), random drops, offline earnings and "
                        "anything a script adds while the game runs: only the numbers given are in the model"]
    return out


# ---------------------------------------------------------------- rbx_dead_code
def _disabled_from_file(file, sources):
    from mif_roblox import place_manifest as PM
    with open(file, "rb") as fh:
        blob = fh.read()
    _f, rows, _u = PM.read(blob, os.path.splitext(file)[1].lower())
    out = []
    for r in rows:
        if r["className"] not in ("Script", "LocalScript"):
            continue
        p = r.get("properties") or {}
        dis, en = (p.get("Disabled") or {}).get("v"), (p.get("Enabled") or {}).get("v")
        if str(dis).lower() == "true" or str(en).lower() == "false":
            out.append(".".join(r["path"]))
    return out


def _disabled_from_studio(sources):
    runnable = [s for s in sources if s.get("className") in ("Script", "LocalScript")]
    if not runnable:
        return [], None
    rows, refusal = _read_many([{"target": list(s["path"]), "props": ["Enabled"]} for s in runnable])
    if rows is None:
        return None, "Enabled of the Scripts and LocalScripts (read_many: %s)" % refusal.get("error")
    out = [".".join(s["path"]) for s, r in zip(runnable, rows) if r["values"].get("Enabled") is False]
    unread = [".".join(s["path"]) for s, r in zip(runnable, rows) if not isinstance(r["values"].get("Enabled"), bool)]
    return out, ("Enabled of %d script(s): %s" % (len(unread), unread[:5]) if unread else None)


@_tool
def rbx_dead_code(root: Any = "game", file: str = None, folder: str = None, max_scripts: int = 5000) -> dict:
    "Roblox: what in a game's scripts nothing uses, to delete before it confuses the next change. Findings, each with its script, kind, line, why and fix: unused-module (a ModuleScript no script requires - a require resolved to a path, through script, .Parent, :WaitForChild, game:GetService or a local bound to one once, as rbx_require_graph resolves it - or required only by modules that are themselves unused), uncalled-local-function (a local function, or local f = function, whose name its script never calls, passes or stores; a call inside its own body does not count), never-fired-remote (a RemoteEvent, RemoteFunction or bindable that has an OnServerEvent, OnServerInvoke, OnClientEvent, Event or OnInvoke and that no script fires or invokes - rbx_remote_map's rows), unused-remote (a remote or bindable instance in the place that no script names at all) and disabled-script (a Script or LocalScript whose Enabled is false and that no script enables with .Enabled = true or .Disabled = false on its name; warned when an enable on a variable the scan cannot name exists, listed in enablersByVariable). maybeRequired names modules a computed require may reach (its name is in the expression), left out of unused-module. counted has the modules, local functions, remotes and disabled scripts looked at. Enabled is read from the file, or with read_many from the connected Studio; with folder it is not read and notChecked says so. ok false on a finding not warned; a run that read no scripts fails. Static, by name (cannotSee): a package, a plugin or a script outside what was read may use what is listed. Read only.  Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000)."
    DA = _DA()
    extra = {}

    def run(sources, tree):
        disabled, note = None, None
        if folder is not None:
            note = "Enabled of the scripts: a folder holds no properties, so no disabled script was looked for"
        elif file is not None:
            try:
                disabled = _disabled_from_file(file, sources)
            except Exception as exc:  # noqa: BLE001 - an unreadable property is named, the rest still runs
                note = "Enabled of the scripts: %s: %s" % (type(exc).__name__, exc)
        else:
            disabled, note = _disabled_from_studio(sources)
        if note:
            extra.setdefault("notChecked", []).append(note)
        res = AN.dead_code(sources, disabled, tree)
        if not res["counted"]["modules"] and not res["counted"]["localFunctions"] and not res["counted"]["remotes"] \
                and not res["counted"]["disabled"]:
            res["empty"] = True
            res["emptyWhy"] = ("%d scripts read and none holds a module, a local function, a remote or a disabled "
                               "script: nothing was checked, which is not clean" % len(sources))
        return res
    out = DA._go("rbx_dead_code", root, file, folder, max_scripts, run, need={"whole": True})
    if extra.get("notChecked"):
        out["notChecked"] = (out.get("notChecked") or []) + extra["notChecked"]
    return DA._severity_gate(out)


# ---------------------------------------------------------------- rbx_module_api
@_tool
def rbx_module_api(target: Any, file: str = None, folder: str = None) -> dict:
    "Roblox: a ModuleScript's public surface as data, so a module is called without reading it. target is the module's path (ReplicatedStorage.Shop). functions has each exported function - function M.f(...), function M:f(...) (method true: called with a colon), M.f = function(...), a field of the returned table constructor ({f = function(...) end}, or {f = f} naming a local function) and function M.Sub.f (name Sub.f) - with its line, params (each {name, type}: the type annotation as written, or null), returns (the return type annotation on the signature's line, or null), generics and typed (any annotation present). values has each exported non-function field by name, kind (number, string, boolean, nil, table, call, expression) and, for a literal, value. types has each export type with its line and text. returns says what the module returns: a table constructor, a local (return M) or setmetatable(M, ...). strict is the --!strict first line. Static, from the text only (cannotSee): fields added in a loop or by another module, and a returned call's result, are not seen. Refused when the module is not found, is not a ModuleScript, returns nothing at its top level or returns something other than a table; an empty surface fails. Reads target from the connected Studio (script_scan of that path), or with file a saved place (.rbxlx or .rbxl), or with folder a folder of .lua/.luau files (Rojo names give the path: folder/ReplicatedStorage/Shop.luau is ReplicatedStorage.Shop) - file and folder need no Studio. Read only."
    from mif_roblox import domain_logic as DL
    parts = V.split_path(target) if isinstance(target, str) else ([str(x) for x in target] if isinstance(target, list)
                                                                  else None)
    if not parts:
        return _no("target is the module's path, such as ReplicatedStorage.Shop")
    root = "game" if (file is not None or folder is not None) else V.join_path(parts)
    got, refusal = DL._audit_sources(root, file, folder, 20000)
    if got is None:
        return refusal
    sources, origin, _trunc, where = got
    hit = [s for s in sources if list(s.get("path") or []) == parts]
    if not hit:
        near = sorted(".".join(s["path"]) for s in sources if s.get("className") == "ModuleScript")[:20]
        return dict(_no("no script at %s in the %s (%d scripts read)" % (V.join_path(parts), origin, len(sources)),
                        ran=True, refusedRule="not-found", modules=near), **where)
    if len(hit) > 1:
        return dict(_no("%d scripts share the path %s: give a path that names one" % (len(hit), V.join_path(parts)),
                        ran=True, refusedRule="ambiguous"), **where)
    src = hit[0]
    if src.get("className") != "ModuleScript":
        return dict(_no("%s is a %s, not a ModuleScript: only a module exports anything" % (
            V.join_path(parts), src.get("className")), ran=True, refusedRule="not-a-module"), **where)
    api = AN.module_api(src)
    if api.get("error"):
        return dict(_no(api["error"], ran=True, path=V.join_path(parts), origin=origin), **where)
    out = dict({"ok": True, "ran": True, "path": V.join_path(parts), "origin": origin}, **api)
    out["counts"] = {"functions": len(api["functions"]), "values": len(api["values"]), "types": len(api["types"])}
    out["cannotSee"] = ["fields added in a loop, by a function at run time or by another module, and what a returned "
                        "call answers: the surface is read from the text"]
    if not api["functions"] and not api["values"]:
        out.update(ok=False, error="the module returns a table with no field this reads: an empty surface is not an API")
    out.update(where)
    return out


# ---------------------------------------------------------------- rbx_script_diff
@_tool
def rbx_script_diff(target: Any, file: str = None, context: int = 3, sha256: str = None) -> dict:
    "Roblox Studio: a script in the connected Studio against a .lua or .luau file on disk, as a line diff - did the file in the repo and the script in the place drift apart. target is the Script, LocalScript or ModuleScript (read with script_read: the editor's source, with its sha256 as rbx_script_write takes it); file is the file's path. Line endings are set aside (CRLF, CR and LF are one line break) and a missing last newline is not a line; lineEndings and finalNewline say what each side has. Answers same, added and removed (lines), hunks (each changed run: op replace, delete or insert, studioLines and fileLines as [first, last]), unified (a unified diff, studio as the old side and the file as the new, with context lines around each hunk, 0-20, default 3; cut at 2,000 lines, unifiedTruncated), lines per side, and studioSha256 and fileSha256 (the file's of its bytes as UTF-8 text). ok true when they match; a difference answers ok false with the counts. Instead of file, sha256 names a source this MCP server read earlier with rbx_script_read (it keeps the last 64, 8 MB at most): the script now is diffed against that text, the earlier read as the old side and the script now as the new, so added and removed are what changed since (against: read, readPath, readAgoSeconds) - did my edit, or someone else's, change it since I read it. Refused when target is not a script, when neither or both of file and sha256 are given, when file is not an existing .lua/.luau file, or when no source read in this session has that sha256 (refusedRule unknown-sha256, naming how many are kept). Read only: nothing is written to either side."
    if not isinstance(context, int) or isinstance(context, bool) or not 0 <= context <= 20:
        return _no("context is 0-20 lines")
    if (file is None) == (sha256 is None):
        return _no("give file (a .lua/.luau file) or sha256 (a source rbx_script_read answered earlier), not %s"
                   % ("both" if file is not None else "neither"))
    T = _T()
    kept = None
    if sha256 is not None:
        if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
            return _no("sha256 is the 64 hex digits rbx_script_read answered")
        kept = T.READ_SOURCES.get(sha256.lower())
        if kept is None:
            return _no("no source read with rbx_script_read in this session has sha256 %s (%d kept, the newest last): "
                       "read the script before the edit to diff against it later" % (sha256, len(T.READ_SOURCES)),
                       refusedRule="unknown-sha256")
    else:
        if not isinstance(file, str) or not os.path.isfile(file):
            return _no("file is an existing .lua or .luau file: %r" % (file,))
        if os.path.splitext(file)[1].lower() not in (".lua", ".luau"):
            return _no("file is a .lua or .luau file (got %s)" % (os.path.splitext(file)[1] or "no extension"))
    keep_before = T.READ_SOURCES.get(sha256.lower()) if sha256 else None
    r = T.rbx_script_read(target)
    if keep_before is not None and sha256.lower() not in T.READ_SOURCES:
        T._remember_source(sha256.lower(), keep_before["source"], keep_before["path"])   # this read pushed it out
    if not r.get("ok"):
        return r
    if not isinstance(r.get("source"), str):
        return _no("script_read answered no source for %r" % (target,), ran=True)
    import hashlib
    path = V.join_path(V.split_path(target)) if isinstance(target, str) else str(target)
    if kept is not None:
        d = AN.line_diff(kept["source"], r["source"], "read:" + sha256.lower()[:12], "studio:" + path, context=context)
        out = dict({"ok": d["same"], "ran": True, "target": path, "against": "read", "readSha256": sha256.lower(),
                    "readPath": V.join_path(kept["path"]) if isinstance(kept["path"], list) else kept["path"],
                    "readAgoSeconds": round(time.time() - kept["at"], 1), "studioSha256": r.get("sha256")}, **d)
        if not d["same"]:
            out["error"] = "the script changed since that read: %d line(s) added, %d removed in %d hunk(s)" % (
                d["added"], d["removed"], d["hunks"])
        return out
    with open(file, "rb") as fh:
        raw = fh.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return _no("%s is not UTF-8 text: %s" % (os.path.basename(file), exc), ran=True)
    d = AN.line_diff(r["source"], text, "studio:" + path, "file:" + os.path.basename(file), context=context)
    out = dict({"ok": d["same"], "ran": True, "target": path, "file": file, "studioSha256": r.get("sha256"),
                "fileSha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}, **d)
    if not d["same"]:
        out["error"] = "the script and the file differ: %d line(s) added, %d removed in %d hunk(s)" % (
            d["added"], d["removed"], d["hunks"])
    return out


# ---------------------------------------------------------------- rbx_tree_diff
def _studio_props(cat, cls, only=None):
    """The properties a tree diff reads on cls: readable by a plugin, scriptable, not read-only, deprecated or hidden,
    of a type it compares."""
    out = []
    for name, (_owner, row) in sorted(cat.members_of(cls).items()):
        if row[0] != "P" or name in SKIP_PROPS or (only and name not in only):
            continue
        if cat.read_refusal(cls, name) is not None or set(row[4]) & {"ReadOnly", "Deprecated", "Hidden", "NotScriptable"}:
            continue
        typ = str(row[1])
        if typ in COMPARED_TYPES or typ.startswith("Enum.") or typ.startswith("Class."):
            out.append(name)
    return out


def _studio_side(parts, cat, props_for, rel):
    """(rows, notes, None) of the instances under parts in Studio as manifest rows, or (None, None, refusal).
    props_for(path, className) -> [property names] to read; rel turns an absolute path into the row's path."""
    DA, T = _DA(), _T()
    tree, refusal = DA._tree_from_studio(parts, cap=TREE_DIFF_CAP)
    if tree is None:
        return None, None, refusal
    if parts:
        g = T._rbx("get_props", target=parts, props=["ClassName"])
        if not g.get("ok"):
            return None, None, g
        tree = [{"path": list(parts), "className": V.decode(T._obj(g.get("values")).get("ClassName"))
                 or g.get("className")}] + tree
    tree = [r for r in tree if not any(m in r["path"] for m in AN.MARKERS)]
    notes = []
    if len(tree) >= TREE_DIFF_CAP:
        notes.append("instances past the first %d" % TREE_DIFF_CAP)
    notes += DA._studio_details(tree, want_tags=True)
    seen = {}
    for r in tree:
        seen[tuple(r["path"])] = seen.get(tuple(r["path"]), 0) + 1
    dup = {p for p, n in seen.items() if n > 1}
    scan = T._rbx("script_scan", root=list(parts))
    if not scan.get("ok"):
        return None, None, scan
    srcs = {tuple(s["path"]): s.get("source") for s in scan.get("sources") or [] if isinstance(s, dict)}
    items = [{"target": r["path"], "props": props_for(r["path"], r["className"])} for r in tree
             if tuple(r["path"]) not in dup]
    got, refusal = _read_many([it for it in items if it["props"]])
    if got is None:
        return None, None, refusal
    by = {tuple(it["target"]): g for it, g in zip([it for it in items if it["props"]], got)}
    rows, unread = [], {}
    for r in tree:
        key = tuple(r["path"])
        vals = by.get(key, {"values": {}, "errors": {}})
        props = {}
        for name, w in vals["values"].items():
            c = AN.canon_studio(w)
            if c is None:
                unread[name] = unread.get(name, 0) + 1
                continue
            if c[0] == "path" and isinstance(c[1], list):
                c = ["path", rel(c[1])]
            props[name] = c
        for name in vals.get("errors") or {}:
            unread[name] = unread.get(name, 0) + 1
        script = AN.script_row(srcs[key]) if key in srcs and r["className"] in ("Script", "LocalScript",
                                                                                   "ModuleScript") else None
        rows.append({"abs": list(r["path"]), "path": rel(r["path"]), "className": r["className"], "props": props,
                     "attributes": r.get("attributes") or {}, "tags": r.get("tags") or [], "script": script,
                     "dup": key in dup})
    if dup:
        notes.append("%d path(s) more than one instance shares (%s): matched by class only, their properties not read"
                     % (len(dup), [".".join(p) for p in sorted(dup)[:5]]))
    return rows, {"notes": notes, "unread": unread}, None


@_tool
def rbx_tree_diff(a: Any = "game", b: Any = None, file: str = None, props: list = None, limit: int = 200) -> dict:
    "Roblox Studio: what differs between two instance trees - two subtrees of the connected Studio (a and b: a level copied to a test and its original, a model before and after a rebuild kept side by side), or the open place (or the subtree a) against a saved place file (file: .rbxlx or binary .rbxl, read with place_manifest's rows). Instances are matched by path (relative to a and b for two subtrees); added (on the second side only: b, or Studio against a file), removed (on the first only: a, or the file) and changed rows, each changed row naming its properties with was and now (ClassName, Attributes, Tags and Source among them; Source compared by sha256), siblings of one path matched equal rows first, an added or removed subtree one row with its descendants counted - the same diff rbx_place_manifest gives two files. Two subtrees compare every property a plugin can read on each class (the catalog's: scriptable, not read-only, deprecated or hidden; bool, number, string, Vector2, Vector3, UDim2, CFrame, Color3, BrickColor, Content, enums and references, a reference inside each subtree compared by its path from the subtree's root), or only props, a list of property names. Against a file, each property the file stores is read from Studio under its script name (size is Size, Color3uint8 is Color, shape is Shape...) and compared when both sides are readable; an enum (the file stores its number, Studio answers its name), a type this does not compare and a name with no Studio property are listed in notCompared with how many instances carry each. Numbers are compared to 3 decimals and colors to 1/255. MifBridge's own ServerStorage.MifBridgePort and MifBridgeLaunched markers are left out, and a path more than one instance shares is matched by class only. Answers same, counts (added, removed, changed), the rows (at most limit each, 1-5000, default 200; truncated when cut) and instances per side. ok true when the two are the same; a difference answers ok false with the counts. Refused: a and b both or neither with file, a path that is not found, two files (rbx_place_manifest diffs those), a side with no instance. Read only."
    from mif_roblox import place_manifest as PM
    T = _T()
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 5000:
        return _no("limit is 1-5000")
    if (b is None) == (file is None):
        return _no("give b (a second Studio subtree) or file (a saved place to compare the open place or a with), one "
                   "of the two; two files are rbx_place_manifest's (file and against)")
    if props is not None and not (isinstance(props, list) and props and all(isinstance(p, str) for p in props)):
        return _no("props is a list of property names")
    cat, err = T._catalog()
    if err:
        return err
    pa = [] if a in ("game", None) else V.split_path(a)
    if pa is None:
        return T._target(a, "a")[1]
    notes, not_compared = [], {}
    if b is not None:
        pb = V.split_path(b)
        if not pb or not pa:
            return _no("a and b are two Studio paths (two subtrees), such as Workspace.LevelA and Workspace.LevelB")
        if pa[:len(pb)] == pb or pb[:len(pa)] == pa:
            return _no("a and b are two separate subtrees: one holds the other")

        def relf(root):
            def rel(p):
                p = [str(x) for x in p]
                return ["(root)"] + p[len(root):] if p[:len(root)] == root else p
            return rel

        def props_for(_p, cls):
            return _studio_props(cat, cls, props)
        sides = []
        for parts in (pa, pb):
            rows, info, refusal = _studio_side(parts, cat, props_for, relf(parts))
            if rows is None:
                return refusal
            for r in rows:
                r["path"] = r["path"][1:]             # the root is the empty path, its children one name each
            sides.append((rows, info))
            notes += info["notes"]
            for k, n in info["unread"].items():
                not_compared[k] = not_compared.get(k, 0) + n
        (ra, _ia), (rb, _ib) = sides
        old = [AN.row(r["path"], r["className"], {} if r["dup"] else r["props"], r["attributes"], r["tags"], r["script"])
               for r in ra]
        new = [AN.row(r["path"], r["className"], {} if r["dup"] else r["props"], r["attributes"], r["tags"], r["script"])
               for r in rb]
        where = {"a": V.join_path(pa), "b": V.join_path(pb)}
    else:
        if not isinstance(file, str) or not os.path.isfile(file):
            return _no("file is an existing place file (.rbxlx or .rbxl): %r" % (file,))
        ext = os.path.splitext(file)[1].lower()
        if ext not in (".rbxlx", ".rbxl"):
            return _no("file is a .rbxlx or .rbxl place (got %s)" % (ext or "no extension"))
        try:
            with open(file, "rb") as fh:
                _fmt, frows, undecoded = PM.read(fh.read(), ext)
        except Exception as exc:  # noqa: BLE001 - an unreadable place is named with its reason
            return _no("%s could not be read as a place: %s: %s" % (os.path.basename(file), type(exc).__name__, exc),
                       ran=True)
        DA = _DA()
        frows = [r for r in frows if r["path"] and (r["path"][:len(pa)] == pa if pa else r["path"][0] in DA.PLACE_SERVICES)
                 and not any(m in r["path"] for m in AN.MARKERS)]
        if not frows:
            return _no("the file holds nothing under %s" % (V.join_path(pa) or "the place's services"), ran=True)
        if undecoded:
            notes.append("properties the place reader does not decode: %s" % undecoded[:5])
        fmap = {}                       # path -> {studio name: (file canonical)}
        for r in frows:
            cls = r["className"]
            readable = {n.lower(): n for n in _studio_props(cat, cls)}
            want = {}
            for name, pv in (r.get("properties") or {}).items():
                if name in AN.FILE_ONLY:
                    continue
                sname = AN.SERIALIZED.get(name) if AN.SERIALIZED.get(name, "").lower() in readable else None
                sname = sname or readable.get(name.lower())
                if props and (sname or name) not in props:
                    continue
                c = AN.canon_file(pv.get("t"), pv.get("v"))
                if sname is None or c is None:
                    key = "%s (%s)" % (name, "no Studio property of that name" if sname is None else
                                       "type %s not compared" % pv.get("t"))
                    not_compared[key] = not_compared.get(key, 0) + 1
                    continue
                want[sname] = c
            fmap[tuple(r["path"])] = want

        def props_for(p, _cls):
            return sorted(fmap.get(tuple(p), {}))
        rows, info, refusal = _studio_side(pa, cat, props_for, lambda p: [str(x) for x in p])
        if rows is None:
            return refusal
        notes += info["notes"]
        for k, n in info["unread"].items():
            key = "%s (not read from Studio)" % k
            not_compared[key] = not_compared.get(key, 0) + n
        sby = {tuple(r["path"]): r for r in rows}
        old, new = [], []
        for r in frows:
            key = tuple(r["path"])
            s = sby.get(key)
            fp, keep = fmap.get(key, {}), {}
            if s is not None and not s["dup"]:
                for nm, c in fp.items():
                    sc_ = s["props"].get(nm)
                    if AN.comparable(c, sc_):
                        keep[nm] = c
                    else:
                        why = "enum: the file stores its number, Studio answers its name" if sc_ is not None and \
                            {c[0], sc_[0]} == {"enumNumber", "enumName"} else "not read from Studio"
                        k2 = "%s (%s)" % (nm, why)
                        not_compared[k2] = not_compared.get(k2, 0) + 1
            undecodable = bool(r.get("attributesAs"))
            if undecodable and s is not None:
                k2 = "Attributes (a value that is not a string, number or boolean)"
                not_compared[k2] = not_compared.get(k2, 0) + 1
            attrs = {} if undecodable or not isinstance(r.get("attributes"), dict) else r["attributes"]
            old.append(AN.row(r["path"], r["className"], keep, attrs, r.get("tags") or [], r.get("script")))
            if s is not None:
                s["keep"] = {nm: s["props"][nm] for nm in keep}
                s["attrs"] = {} if undecodable else s["attributes"]
        for s in rows:
            new.append(AN.row(s["path"], s["className"], s.get("keep", {}), s.get("attrs", s["attributes"]), s["tags"],
                              s["script"]))
        where = {"a": V.join_path(pa) or "game", "file": file}
    if not old or not new:
        return _no("one side holds no instance: nothing compared is not the same", ran=True)
    res = AN.tree_answer(old, new, limit)
    out = dict({"ok": res["same"], "ran": True, "instances": {"first": len(old), "second": len(new)}}, **res)
    out.update(where)
    if not_compared:
        out["notCompared"] = dict(sorted(not_compared.items(), key=lambda kv: -kv[1])[:60])
    if notes:
        out["notes"] = notes
    if not res["same"]:
        out["error"] = "the two differ: %d added, %d removed, %d changed" % (
            res["counts"]["added"], res["counts"]["removed"], res["counts"]["changed"])
    return out
