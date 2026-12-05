# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox cross-checks of what a game names against what Roblox holds, a saved place's size, and an FBX against the
MeshParts made from it.

    rbx_badge_award_audit  every BadgeService award (and badge check) in the scripts and the badge id it names, held
                           against rbx_badge_info for the experience: disabled, another experience's, unknown, awarded on
                           the client, or an id the audit cannot resolve
    rbx_pass_check_audit   every MarketplaceService UserOwnsGamePassAsync / PromptGamePassPurchase id, held against the
                           experience's passes from rbx_game_pass list (an Open Cloud read with the person's key, never
                           shown): not a pass of this experience, sold but never checked, on sale and never checked
    rbx_place_size_report  offline: a .rbxl or .rbxlx's bytes by service, class, property, the heaviest instances and the
                           heaviest scripts, through place_manifest's reader; a binary file's chunks give exact on-disk
                           bytes by class
    rbx_import_verify      an FBX against the MeshParts made from it in the open place: mesh size, the pivot an import
                           puts at the box center, orientation and triangle count (fbx_mesh's reader, read_many,
                           rbx_mesh_inspect); no upload

Not built here, and why (lane rbxgrow-o, 2026-11-29): rbx_team_setup is rbx_game_setup's teams and spawns (TeamColor,
AutoAssignable, a team's SpawnLocation, one undo step, read back); rbx_prompt_set is rbx_interactions kind prompt with a
list, and its Triggered stub is rbx_script_create's.

The scripts come from the three routes every static audit uses (domain_logic._audit_sources): the connected Studio, a
saved place file, a folder. The id resolver reads source text only (save_audit's tokenizer). Read only. NEVER RAISE.
"""
import functools
import math
import os
from typing import Any

from mif_roblox import script_audits as SX
from mif_roblox import values as V

__all__ = []

MAX_IDS = 100                 # badge ids read by id in one rbx_badge_info call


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


def _pos_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


# ================================================================ the id resolver (static)
def _num(tok):
    """A number token's whole value, or None (1_000, 0x10 and 1e3 read; a fraction is not an id)."""
    if tok is None or tok.kind != "num":
        return None
    s = tok.text.replace("_", "")
    try:
        return int(s, 0)
    except ValueError:
        try:
            f = float(s)
        except ValueError:
            return None
        return int(f) if f.is_integer() and f > 0 else None


def _expr_chain(sc, a, b):
    """The tokens a..b as a dotted chain (a.b.c, a["b"], a:WaitForChild("b") read as a.b), or None."""
    if a >= b or sc.t(a) is None or sc.t(a).kind != "name":
        return None
    parts, k = [sc.t(a).text], a + 1
    while k < b:
        if sc.is_(k, ".", "op") and sc.t(k + 1) is not None and sc.t(k + 1).kind == "name":
            parts.append(sc.t(k + 1).text)
            k += 2
        elif sc.is_(k, "[", "op") and sc.t(k + 1) is not None and sc.t(k + 1).kind == "str" and sc.is_(k + 2, "]", "op"):
            parts.append(sc.t(k + 1).text)
            k += 3
        elif sc.is_(k, ":", "op") and sc.t(k + 1) is not None and sc.t(k + 1).text in ("WaitForChild", "FindFirstChild") \
                and sc.is_(k + 2, "(", "op") and sc.t(k + 3) is not None and sc.t(k + 3).kind == "str":
            parts.append(sc.t(k + 3).text)
            k = sc.match_paren(k + 2) + 1
        else:
            return None
    return ".".join(parts)


def _table_fields(sc, i, prefix, out):
    """Every numeric field of the table constructor opening at token i, as {prefix.key: value} (nested tables
    flattened; an array entry's key is its index)."""
    end = sc.match_paren(i)
    idx = 0
    for s, e in SX.SA._top_commas(sc, i + 1, end):
        if s >= e:
            continue
        key, vs = None, s
        if sc.t(s).kind == "name" and sc.is_(s + 1, "=", "op"):
            key, vs = sc.t(s).text, s + 2
        elif sc.is_(s, "[", "op") and sc.t(s + 1) is not None and sc.t(s + 1).kind in ("str", "num") \
                and sc.is_(s + 2, "]", "op") and sc.is_(s + 3, "=", "op"):
            key, vs = sc.t(s + 1).text, s + 4
        else:
            idx += 1
            key = str(idx)
        full = prefix + "." + key
        if vs < e and sc.is_(vs, "{", "op") and sc.match_paren(vs) == e - 1:
            _table_fields(sc, vs, full, out)
        elif e - vs == 1 and _num(sc.t(vs)) is not None:
            out.setdefault(full, set()).add(_num(sc.t(vs)))


class _Index:
    """What a set of scripts binds to numbers: per script, names and dotted chains assigned a number or a table of
    numbers, aliases of required modules, and a module's returned table under the module's own name."""

    def __init__(self, scripts):
        self.per = {}          # script path -> {chain: {values}}
        self.alias = {}        # script path -> {local: module name}
        self.glob = {}         # chain -> {values}, every script's (a module's returned table by its name)
        self.scripts = scripts
        for src, sc in scripts:
            vals, al = {}, {}
            name = src["path"][-1] if isinstance(src.get("path"), list) and src["path"] else None
            for k, tk in enumerate(sc.toks):
                if tk.kind == "op" and tk.text == "=" and not sc.is_(k - 1, "=", "op"):
                    s, lhs = sc.chain_back(k - 1)
                    if lhs is None or ":" in lhs:
                        continue
                    if sc.is_(k + 1, "{", "op"):
                        _table_fields(sc, k + 1, lhs, vals)
                    elif _num(sc.t(k + 1)) is not None and (sc.t(k + 2) is None or sc.t(k + 2).text not in (
                            "+", "-", "*", "/", "..", "%", "^", "//")):
                        vals.setdefault(lhs, set()).add(_num(sc.t(k + 1)))
                    elif sc.is_(k + 1, "require", "name") and sc.is_(k + 2, "(", "op"):
                        close = sc.match_paren(k + 2)
                        ch = _expr_chain(sc, k + 3, close)
                        if ch:
                            al[lhs] = ch.split(".")[-1]
                elif tk.kind == "kw" and tk.text == "return" and sc.is_(k + 1, "{", "op") and name:
                    _table_fields(sc, k + 1, name, vals)
            self.per[sc.path] = vals
            self.alias[sc.path] = al
            for ch, vs in vals.items():
                self.glob.setdefault(ch, set()).update(vs)

    def lookup(self, sc, chain):
        """(values, how) for a chain, or (None, None)."""
        mine = self.per.get(sc.path) or {}
        if chain in mine:
            return mine[chain], "constant" if "." not in chain else "table"
        head, _d, rest = chain.partition(".")
        mod = (self.alias.get(sc.path) or {}).get(head)
        if mod and rest and mod + "." + rest in self.glob:
            return self.glob[mod + "." + rest], "module"
        if "." in chain and chain in self.glob:
            return self.glob[chain], "table"
        return None, None

    def table_values(self, sc, chain):
        """Every number under a table chain (T[k] with k unknown is one of them)."""
        mine = self.per.get(sc.path) or {}
        head, _d, rest = chain.partition(".")
        mod = (self.alias.get(sc.path) or {}).get(head)
        keys = [chain] + ([mod + ("." + rest if rest else "")] if mod else [])
        out = set()
        for key in keys:
            for src in (mine, self.glob):
                for ch, vs in src.items():
                    if ch.startswith(key + "."):
                        out |= vs
        return out


def _resolve(idx, sc, a, b, depth=0):
    """The ids an argument a..b can be: {ids, how, expr}; ids empty when it cannot be read."""
    expr = sc.text(a, b)
    if b - a == 1 and _num(sc.t(a)) is not None:
        return {"ids": [_num(sc.t(a))], "how": "literal", "expr": expr}
    if sc.is_(a, "tonumber", "name") and sc.is_(a + 1, "(", "op") and sc.t(a + 2) is not None \
            and sc.t(a + 2).kind == "str" and sc.match_paren(a + 1) == b - 1:
        try:
            return {"ids": [int(sc.t(a + 2).text)], "how": "literal", "expr": expr}
        except ValueError:
            pass
    ch = _expr_chain(sc, a, b)
    if ch:
        vals, how = idx.lookup(sc, ch)
        if vals:
            return {"ids": sorted(vals), "how": how if len(vals) == 1 else how + " (assigned more than one value)",
                    "expr": expr}
        if "." not in ch and depth == 0:
            got = _from_callers(idx, sc, a, ch)
            if got is not None:
                return dict(got, expr=expr)
    # T[k]: any number in table T
    if sc.t(b - 1) is not None and sc.is_(b - 1, "]", "op"):
        j = b - 1
        d = 0
        while j > a:
            if sc.is_(j, "]", "op"):
                d += 1
            elif sc.is_(j, "[", "op"):
                d -= 1
                if d == 0:
                    break
            j -= 1
        base = _expr_chain(sc, a, j)
        if base:
            vs = idx.table_values(sc, base)
            if vs:
                return {"ids": sorted(vs), "how": "one of table %s" % base, "expr": expr}
    return {"ids": [], "how": "unresolved", "expr": expr}


def _from_callers(idx, sc, k, name):
    """name is a parameter of the function holding token k: the ids its callers pass, one call out."""
    fn = SX._innermost_fn(sc, k)
    if fn is None or not getattr(fn, "name", None):
        return None
    params = SX._params(sc, fn)
    if name not in params:
        return None
    pos = params.index(name)
    short = fn.name.replace(":", ".").split(".")[-1]
    ids, callers = set(), []
    for _src, other in idx.scripts:
        for j, tk in enumerate(other.toks):
            if tk.kind != "name" or tk.text != short or not other.is_(j + 1, "(", "op") or other.is_definition(j):
                continue
            close = other.match_paren(j + 1)
            args = [x for x in SX.SA._top_commas(other, j + 2, close) if x[0] < x[1]]
            if pos < len(args):
                r = _resolve(idx, other, args[pos][0], args[pos][1], depth=1)
                ids |= set(r["ids"])
                callers.append({"script": other.path, "line": tk.line, "ids": r["ids"], "how": r["how"]})
    if not callers:
        return None
    if any(not c["ids"] for c in callers):
        return {"ids": sorted(ids), "how": "parameter %s of %s, a caller passes what is not read" % (name, fn.name),
                "callers": callers[:20], "partial": True}
    return {"ids": sorted(ids), "how": "parameter %s of %s, from its callers" % (name, fn.name), "callers": callers[:20]}


def id_sites(sources, methods, tree_ctx=None):
    """Every call x:Method(...) of methods {name: (role, argument index)} in sources: [{script, line, text, method, role,
    side, ids, how, expr}] and the scripts that did not tokenize."""
    scripts, bad = SX._scripts(sources)
    idx = _Index(scripts)
    out = []
    for src, sc in scripts:
        side = SX.side_of(src, tree_ctx)
        for k, tk in enumerate(sc.toks):
            if tk.kind != "name" or tk.text not in methods or not sc.is_(k - 1, ":", "op") \
                    or not sc.is_(k + 1, "(", "op") or sc.is_definition(k):
                continue
            role, pos = methods[tk.text]
            close = sc.match_paren(k + 1)
            args = [x for x in SX.SA._top_commas(sc, k + 2, close) if x[0] < x[1]]
            if role == "info" and tk.text == "GetProductInfo" and not (
                    len(args) > 1 and "GamePass" in sc.text(args[1][0], args[1][1])):
                continue
            row = {"script": sc.path, "line": tk.line, "text": sc.line_text(tk.line), "method": tk.text, "role": role,
                   "side": side, "studioOnly": bool(sc.studio_only(k))}
            if pos < len(args):
                row.update(_resolve(idx, sc, args[pos][0], args[pos][1]))
            else:
                row.update(ids=[], how="unresolved", expr="(no argument %d)" % (pos + 1))
            out.append(row)
    return out, bad


# ================================================================ shared audit plumbing
def _read_scripts(root, file, folder, max_scripts, need_context):
    """(sources, origin, truncated, where, tree_ctx, notChecked) or (None, refusal)."""
    from mif_roblox import domain_audit as DA
    got, refusal = DA._sources(root, file, folder, max_scripts)
    if got is None:
        return None, refusal
    sources, origin, truncated, where = got
    ctx, missing = {}, []
    if need_context and sources:
        tree, missing, refusal = DA._place(root, file, folder, {"runContext": True})
        if refusal is not None:
            return None, refusal
        for r in tree or []:
            if r.get("runContext"):
                ctx[".".join(r["path"])] = r["runContext"]
    return (sources, origin, truncated, where, ctx, missing), None


def _finding(site, kind, why, fix, severity=None, **kw):
    f = {"script": site["script"], "line": site["line"], "text": site["text"], "kind": kind, "why": why, "fix": fix,
         "method": site["method"], "id": kw.pop("id", None)}
    if f["id"] is not None:
        f["member"] = f["id"]        # one row per id: two ids on one line are two findings (script_audits._dedupe)
    if severity:
        f["severity"] = severity
    f.update(kw)
    return f


def _answer(name, sources, origin, truncated, where, not_checked, findings, extra):
    from mif_roblox import domain_audit as DA
    out = SX.answer(name, sources, origin, dict({"findings": findings}, **extra), truncated=truncated)
    if not_checked:
        out["notChecked"] = not_checked
    out.update(where)
    return DA._severity_gate(out)


def _site_view(s):
    return {k: s.get(k) for k in ("script", "line", "method", "role", "side", "ids", "how", "expr") if k in s}


# ================================================================ rbx_badge_award_audit
BADGE_METHODS = {"AwardBadgeAsync": ("award", 1), "AwardBadge": ("award", 1), "UserHasBadgeAsync": ("check", 1),
                 "UserHasBadge": ("check", 1), "GetBadgeInfoAsync": ("info", 0)}


@_tool
def rbx_badge_award_audit(universe_id: int, root: Any = "game", file: str = None, folder: str = None,
                          max_scripts: int = 5000) -> dict:
    "Roblox: a static check of every badge a game's scripts award, against the experience's badges. Every BadgeService AwardBadgeAsync and AwardBadge call (role award), UserHasBadgeAsync and UserHasBadge (check) and GetBadgeInfoAsync (info) is found, and the badge id it names resolved from the source: a number, a local or global name assigned one number, a field of a table of numbers (nested tables, a ModuleScript's returned table by the module's name through a local bound to require), any number of a table indexed by a value it cannot read (T[k], every one listed), or a parameter of the function holding the call, followed one call out to what its callers pass. Each id is held against rbx_badge_info for universe_id (the experience's badges, then the remaining ids by id - a public read, no key). Findings, each with script, line, text, kind, id, why and fix: badge-not-found (Roblox knows no such badge), badge-other-experience (it belongs to another universe: awarding it fails), badge-disabled (it is the experience's but disabled: the award fails until it is enabled in Creator Hub), badge-award-on-client (an award in a LocalScript or a Client RunContext Script: AwardBadgeAsync runs on the server only; RunContext read from the place as rbx_context_audit reads it) and badge-id-unresolved (warn: the id is built at run time). sites lists every call with its ids and how each was read; badges the experience's badges; notAwarded the enabled badges no award names (listed, not failed). Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000). ok false on a finding that is not warned, on a badge read that failed, and when no award call is found (nothing checked is not clean); a run that read no scripts fails. Static (cannotSee): an id passed through more than one call, read from a DataStore or an attribute, or built by arithmetic is unresolved, and code that never runs is still read. Read only."
    T = _T()
    if not _pos_int(universe_id):
        return _no("universe_id is the experience's universe id, a positive whole number")
    got, refusal = _read_scripts(root, file, folder, max_scripts, True)
    if got is None:
        return refusal
    sources, origin, truncated, where, ctx, missing = got
    if not sources:
        return dict(SX.answer("rbx_badge_award_audit", sources, origin, {"findings": []}), **where)
    sites, bad = id_sites(sources, BADGE_METHODS, ctx)
    awards = [s for s in sites if s["role"] == "award"]
    if not awards:
        out = SX.answer("rbx_badge_award_audit", sources, origin, {"findings": []}, truncated=truncated)
        out.update(where, ok=False, sites=[_site_view(s) for s in sites], unreadable=bad,
                   error="no AwardBadgeAsync or AwardBadge call was found in %d scripts: nothing was checked, which is "
                         "not clean" % len(sources))
        return out
    lst = T.rbx_badge_info(universe_id=universe_id)
    if not lst.get("ok"):
        return {"ok": False, "ran": True, "step": "rbx_badge_info", "universeId": universe_id, "status": lst.get("status"),
                "error": "the experience's badges were not read: %s" % lst.get("error"), "sites": [_site_view(s) for s in sites]}
    known = {b["id"]: b for b in lst.get("badges") or [] if isinstance(b, dict) and b.get("id") is not None}
    ids = sorted({i for s in sites for i in s.get("ids") or []})
    elsewhere = [i for i in ids if i not in known]
    not_found = set()
    for c in range(0, len(elsewhere), MAX_IDS):
        r = T.rbx_badge_info(badge_ids=elsewhere[c:c + MAX_IDS])
        if r.get("ok") is False and not r.get("notFound"):
            return {"ok": False, "ran": True, "step": "rbx_badge_info", "status": r.get("status"),
                    "error": "badge ids outside the experience were not read: %s" % r.get("error"),
                    "sites": [_site_view(s) for s in sites]}
        for b in r.get("badges") or []:
            if isinstance(b, dict) and b.get("id") is not None:
                known[b["id"]] = b
        not_found |= set(r.get("notFound") or [])
    findings = []
    for s in sites:
        if s["role"] == "award" and s["side"] == "client" and not s["studioOnly"]:
            findings.append(_finding(s, "badge-award-on-client", "%s runs on the server only; this %s runs on a client, "
                                     "so the call errors and no badge is given" % (s["method"], "script"),
                                     "award from a server Script (fire a RemoteEvent that the server checks, then award)"))
        if not s.get("ids"):
            findings.append(_finding(s, "badge-id-unresolved", "the badge id (%s) is built at run time: %s" % (
                s.get("expr"), s.get("how")), "name the id as a number or a table field the audit can read, or check "
                "it by hand against rbx_badge_info", severity="warn"))
            continue
        for i in s["ids"]:
            b = known.get(i)
            if i in not_found or b is None:
                findings.append(_finding(s, "badge-not-found", "Roblox knows no badge %d" % i,
                                         "use the id Creator Hub shows for the badge (Engagement > Badges)", id=i))
            elif b.get("universeId") not in (None, universe_id):
                findings.append(_finding(s, "badge-other-experience", "badge %d (%r) belongs to universe %s, not %d: "
                                         "an experience awards only its own badges" % (i, b.get("name"), b.get("universeId"),
                                                                                       universe_id),
                                         "make the badge in this experience and use its id", id=i,
                                         badgeUniverse=b.get("universeId")))
            elif b.get("enabled") is False:
                findings.append(_finding(s, "badge-disabled", "badge %d (%r) is disabled: %s fails until it is enabled"
                                         % (i, b.get("name"), "an award" if s["role"] == "award" else "a player cannot "
                                            "earn it, so this check never passes for a new player"),
                                         "enable it in Creator Hub > Engagement > Badges, or stop naming it", id=i))
    awarded = {i for s in awards for i in s.get("ids") or []}
    own = [b for b in lst.get("badges") or [] if isinstance(b, dict)]
    extra = {"universeId": universe_id, "sites": [_site_view(s) for s in sites][:500], "siteCount": len(sites),
             "awardSites": len(awards), "idsNamed": ids,
             "badges": [{k: b.get(k) for k in ("id", "name", "enabled", "awardedCount")} for b in own],
             "notAwarded": [{"id": b["id"], "name": b.get("name")} for b in own if b.get("enabled") and b["id"] not in awarded],
             "cannotSee": ["an id passed through more than one call, read from a DataStore, an attribute or a value, or "
                           "built by arithmetic is unresolved", "code that never runs is read like any other"]}
    if lst.get("truncated"):
        missing = list(missing) + ["badges past the first 1,000 of the experience (read by id instead)"]
    if bad:
        extra["unreadable"] = bad
    return _answer("rbx_badge_award_audit", sources, origin, truncated, where, missing, findings, extra)


# ================================================================ rbx_pass_check_audit
PASS_METHODS = {"UserOwnsGamePassAsync": ("check", 1), "PromptGamePassPurchase": ("sell", 1),
                "GetProductInfo": ("info", 0)}


@_tool
def rbx_pass_check_audit(universe_id: int, root: Any = "game", file: str = None, folder: str = None,
                         max_scripts: int = 5000) -> dict:
    "Roblox: a static check of every game-pass id a game's scripts check and sell, against the experience's own passes. Every MarketplaceService UserOwnsGamePassAsync call (role check), PromptGamePassPurchase (sell) and GetProductInfo with Enum.InfoType.GamePass (info) is found and its pass id resolved from the source as rbx_badge_award_audit resolves a badge id (a number, a name or table field assigned one, a required module's table, any number of a table indexed at run time, or a parameter followed one call out). The experience's passes are read with rbx_game_pass action list for universe_id (Roblox Open Cloud with the person's own key, read from their key file and never shown; the key needs game-pass:read on the experience). Findings, each with script, line, text, kind, id, why and fix: pass-not-in-experience (the id is not one of this experience's passes: a check of it is false for everyone and a prompt sells another creator's pass), pass-sold-unchecked (an id a prompt sells that no UserOwnsGamePassAsync checks: the buyer gets nothing on the next join; warned when some check's id is unresolved), pass-on-sale-unchecked (a pass of the experience that is on sale and that no check names: warned when some check's id is unresolved), pass-prompted-not-for-sale (warn: the prompt shows the pass as not for sale) and pass-id-unresolved (warn). sites lists every call with its ids; passes the experience's passes (gamePassId, name, isForSale, price); uncheckedPasses the passes no check names. rbx_save_audit's passes check judges the grant path; this one judges the ids. Reads the scripts under root in the connected Studio (script_scan), or with file a saved place (.rbxlx, or binary .rbxl), or with folder every .lua/.luau file under it (Rojo names give the class) - file and folder need no Studio; max_scripts caps how many are read (1-20000, default 5000). ok false on a finding that is not warned, on a pass read that failed (the key's refusal named, never the key) and when no check or prompt is found; a run that read no scripts fails. Static (cannotSee): ids from a DataStore, an attribute or arithmetic are unresolved. Read only: the pass list is a GET."
    T = _T()
    if not _pos_int(universe_id):
        return _no("universe_id is the experience's universe id, a positive whole number")
    got, refusal = _read_scripts(root, file, folder, max_scripts, False)
    if got is None:
        return refusal
    sources, origin, truncated, where, _ctx, missing = got
    if not sources:
        return dict(SX.answer("rbx_pass_check_audit", sources, origin, {"findings": []}), **where)
    sites, bad = id_sites(sources, PASS_METHODS, None)
    if not [s for s in sites if s["role"] in ("check", "sell")]:
        out = SX.answer("rbx_pass_check_audit", sources, origin, {"findings": []}, truncated=truncated)
        out.update(where, ok=False, sites=[_site_view(s) for s in sites], unreadable=bad,
                   error="no UserOwnsGamePassAsync or PromptGamePassPurchase call was found in %d scripts: nothing was "
                         "checked, which is not clean" % len(sources))
        return out
    lst = T.rbx_game_pass("list", universe_id)
    if not lst.get("ok"):
        return {"ok": False, "ran": True, "step": "rbx_game_pass list", "universeId": universe_id,
                "status": lst.get("status"), "refusedRule": lst.get("refusedRule"),
                "error": "the experience's passes were not read: %s" % lst.get("error"),
                "sites": [_site_view(s) for s in sites]}
    passes = {}
    for p in lst.get("passes") or []:
        try:
            passes[int(p.get("gamePassId"))] = p
        except (TypeError, ValueError):
            continue
    checked = {i for s in sites if s["role"] == "check" for i in s.get("ids") or []}
    blind = [s for s in sites if s["role"] == "check" and not s.get("ids")]
    findings, sold_seen = [], set()
    for s in sites:
        if not s.get("ids"):
            findings.append(_finding(s, "pass-id-unresolved", "the pass id (%s) is built at run time: %s" % (
                s.get("expr"), s.get("how")), "name the id as a number or a table field the audit can read",
                severity="warn"))
            continue
        for i in s["ids"]:
            p = passes.get(i)
            if p is None:
                findings.append(_finding(s, "pass-not-in-experience", "%d is not a game pass of universe %d (its %d "
                                         "passes were read)" % (i, universe_id, len(passes)),
                                         "use the id Creator Hub shows under this experience's Monetization > Passes",
                                         id=i))
                continue
            if s["role"] == "sell":
                if p.get("isForSale") is False:
                    findings.append(_finding(s, "pass-prompted-not-for-sale", "pass %d (%r) is not for sale: the "
                                             "prompt shows it as unavailable" % (i, p.get("name")),
                                             "put it on sale (rbx_game_pass price) or stop prompting it", id=i,
                                             severity="warn"))
                if i not in checked and i not in sold_seen:
                    sold_seen.add(i)
                    findings.append(_finding(s, "pass-sold-unchecked", "pass %d (%r) is sold here and no "
                                             "UserOwnsGamePassAsync names it: a buyer's perk is not given back on the "
                                             "next join" % (i, p.get("name")),
                                             "check UserOwnsGamePassAsync(player.UserId, %d) on every join and grant "
                                             "only when it is true" % i, id=i, severity="warn" if blind else None))
    unchecked = [p for i, p in sorted(passes.items()) if i not in checked]
    for p in unchecked:
        if p.get("isForSale") and int(p["gamePassId"]) not in sold_seen:
            findings.append({"script": None, "line": None, "text": None, "method": None, "kind": "pass-on-sale-unchecked",
                             "id": int(p["gamePassId"]), "member": int(p["gamePassId"]), "why": "pass %s (%r) is on sale and no UserOwnsGamePassAsync "
                             "in the scripts names it: a player can buy it and get nothing" % (p.get("gamePassId"),
                                                                                               p.get("name")),
                             "fix": "check it on join and grant its perk, or take it off sale",
                             **({"severity": "warn"} if blind else {})})
    extra = {"universeId": universe_id, "sites": [_site_view(s) for s in sites][:500], "siteCount": len(sites),
             "idsNamed": sorted({i for s in sites for i in s.get("ids") or []}),
             "passes": [{"gamePassId": p.get("gamePassId"), "name": p.get("name"), "isForSale": p.get("isForSale"),
                         "price": (p.get("priceInformation") or {}).get("defaultPriceInRobux")
                         if isinstance(p.get("priceInformation"), dict) else None} for _i, p in sorted(passes.items())],
             "uncheckedPasses": [{"gamePassId": p.get("gamePassId"), "name": p.get("name"),
                                  "isForSale": p.get("isForSale")} for p in unchecked],
             "cannotSee": ["an id passed through more than one call, read from a DataStore, an attribute or a value, or "
                           "built by arithmetic is unresolved", "a pass checked only through a web call or another "
                           "experience's server is not seen"]}
    if bad:
        extra["unreadable"] = bad
    return _answer("rbx_pass_check_audit", sources, origin, truncated, where, missing, findings, extra)


# ================================================================ rbx_place_size_report
# Bytes a value of each type takes in the binary format (its own bytes, before compression); the XML tag names map to
# the same widths. A type not listed is measured by its leaves (text by its UTF-8 bytes, a number 4) and counted under
# estimated.
WIDTH = {"Bool": 1, "bool": 1, "Int32": 4, "int": 4, "Float32": 4, "float": 4, "Float64": 8, "double": 8, "Int64": 8,
         "int64": 8, "Enum": 4, "token": 4, "BrickColor": 4, "Color3": 12, "Color3uint8": 3, "Vector2": 8, "Vector3": 12,
         "Vector3int16": 6, "CFrame": 48, "CoordinateFrame": 48, "OptionalCFrame": 49, "OptionalCoordinateFrame": 49,
         "UDim": 8, "UDim2": 16, "Rect": 16, "Rect2D": 16, "NumberRange": 8, "Faces": 1, "Axes": 1, "Ray": 24,
         "UniqueId": 16, "SecurityCapabilities": 8, "Ref": 4, "PhysicalProperties": 1}


def _leaf_bytes(v):
    if isinstance(v, str):
        parts = v.split()
        try:
            if parts:
                [float(x) for x in parts]
                return 4 * len(parts)
        except ValueError:
            pass
        return len(v.encode("utf-8", "surrogatepass"))
    if isinstance(v, bool):
        return 1
    if isinstance(v, (int, float)):
        return 4
    if isinstance(v, (bytes, bytearray)):
        return len(v)
    if isinstance(v, dict):
        return sum(_leaf_bytes(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return sum(_leaf_bytes(x) for x in v)
    return 0


def _value_bytes(kind, tname, value):
    """(bytes, exact): a string or binary value's own length; a fixed type's width; else its leaves (an estimate)."""
    if kind == "str":
        return len(value.encode("utf-8", "surrogatepass")), True
    if kind == "bytes":
        return len(value or b""), True
    if kind == "ref":
        return 4, True
    if tname in WIDTH:
        if tname == "PhysicalProperties" and isinstance(value, list) and len(value) > 1:
            return 21, True
        return WIDTH[tname], True
    return _leaf_bytes(value), False


def _paths(instances):
    names = []
    for r in instances:
        nm = r["props"].get("Name")
        names.append(nm[2] if nm and nm[0] == "str" else r["cls"])
    paths = [None] * len(instances)
    for i in range(len(instances)):
        chain, at, seen = [], i, set()
        while at is not None and paths[at] is None and at not in seen:
            seen.add(at)
            chain.append(at)
            at = instances[at]["parent"]
        base = list(paths[at]) if at is not None and paths[at] is not None else []
        for j in reversed(chain):
            base = base + [names[j]]
            paths[j] = base
    return paths


def size_report(blob, ext, top=25):
    """The report over a place file's bytes (raises place_manifest.ManifestError on a file that is not a place)."""
    from mif_roblox import place_manifest as PM
    from mif_roblox import rbxl as B
    if not blob:
        raise PM.ManifestError("the file is empty (0 bytes)")
    binary = blob.startswith(b"<roblox!")
    if not binary and ext == ".rbxl":
        raise PM.ManifestError("a .rbxl with no <roblox! signature: not a binary place")
    instances, undecoded = PM.read_rbxl(blob) if binary else PM.read_rbxlx(blob)
    if not instances:
        raise PM.ManifestError("the file holds no instance: nothing was read, so nothing can be sized")
    paths = _paths(instances)
    per = []
    est = {}
    for i, r in enumerate(instances):
        total, heavy = 0, (None, -1)
        for name, (kind, tname, value) in r["props"].items():
            nb, exact = _value_bytes(kind, tname, value)
            total += nb
            if not exact:
                est[tname] = est.get(tname, 0) + nb
            if nb > heavy[1]:
                heavy = (name, nb)
        script = None
        if r["cls"] in PM.SCRIPT_CLASSES and "Source" in r["props"]:
            k, _t, v = r["props"]["Source"]
            src = v.encode("utf-8", "surrogatepass") if k == "str" else (v or b"")
            script = {"bytes": len(src), "lines": src.count(b"\n") + (1 if src else 0)}
        per.append({"path": paths[i], "className": r["cls"], "bytes": total, "heaviest": heavy, "script": script})
    all_bytes = sum(p["bytes"] for p in per) or 1
    svc, cls = {}, {}
    for p in per:
        s = svc.setdefault(p["path"][0], {"service": p["path"][0], "instances": 0, "bytes": 0, "scripts": 0,
                                           "scriptBytes": 0})
        s["instances"] += 1
        s["bytes"] += p["bytes"]
        if p["script"]:
            s["scripts"] += 1
            s["scriptBytes"] += p["script"]["bytes"]
        c = cls.setdefault(p["className"], {"className": p["className"], "instances": 0, "bytes": 0})
        c["instances"] += 1
        c["bytes"] += p["bytes"]
    prop = {}
    for r in instances:
        for name, (kind, tname, value) in r["props"].items():
            key = (r["cls"], name)
            prop[key] = prop.get(key, 0) + _value_bytes(kind, tname, value)[0]

    def share(n):
        return round(100.0 * n / all_bytes, 2)
    services = sorted(svc.values(), key=lambda s: -s["bytes"])
    for s in services:
        s["share"] = share(s["bytes"])
    classes = sorted(cls.values(), key=lambda c: -c["bytes"])
    for c in classes:
        c["share"] = share(c["bytes"])
    out = {"format": "rbxl" if binary else "rbxlx", "fileBytes": len(blob), "instances": len(instances),
           "valueBytes": sum(p["bytes"] for p in per),
           "byService": services, "byClass": classes[:max(top, 50)], "classCount": len(classes),
           "heaviestInstances": [{"path": V.join_path(p["path"]), "className": p["className"], "bytes": p["bytes"],
                                  "heaviestProperty": p["heaviest"][0], "heaviestPropertyBytes": p["heaviest"][1]}
                                 for p in sorted(per, key=lambda p: -p["bytes"])[:top]],
           "heaviestScripts": [{"path": V.join_path(p["path"]), "className": p["className"], "bytes": p["script"]["bytes"],
                                "lines": p["script"]["lines"]}
                               for p in sorted((p for p in per if p["script"]), key=lambda p: -p["script"]["bytes"])[:top]],
           "heaviestProperties": [{"className": c, "property": n, "bytes": b}
                                  for (c, n), b in sorted(prop.items(), key=lambda kv: -kv[1])[:top]],
           "scripts": sum(1 for p in per if p["script"]), "scriptBytes": sum(p["script"]["bytes"] for p in per if p["script"]),
           "estimated": {"types": sorted(est), "bytes": sum(est.values())},
           "method": "valueBytes is each instance's own stored values before compression: a string or binary value (a "
                     "script's Source, terrain voxels, a union's mesh data, attributes, tags) by its length, a fixed "
                     "type by its width in the binary format, the same rule for both formats; a type with no fixed "
                     "width is measured by its leaves and listed under estimated. A service's bytes are its whole "
                     "subtree's."}
    if undecoded:
        out["undecoded"] = undecoded[:50]
        out["complete"] = False
    else:
        out["complete"] = True
    if binary:
        _ncls, _ninst, chunks, trailing = B.parse(blob)
        names = {}
        for c in chunks:
            if c.name == "INST":
                v = B._inst(c)
                names[v["id"]] = v["name"]
        disk, other, raw = {}, {}, {}
        for c in chunks:
            stored = 16 + (c.clen if c.clen else c.ulen)
            if c.name in ("INST", "PROP"):
                d = c.data()
                import struct
                (cid,) = struct.unpack_from("<I", d, 0)
                nm = names.get(cid, "?")
                disk[nm] = disk.get(nm, 0) + stored
                raw[nm] = raw.get(nm, 0) + c.ulen
            else:
                other[c.name] = other.get(c.name, 0) + stored
        accounted = 32 + sum(disk.values()) + sum(other.values()) + len(trailing)
        out["onDisk"] = {"byClass": [{"className": n, "bytes": b, "uncompressedBytes": raw[n],
                                      "share": round(100.0 * b / len(blob), 2)}
                                     for n, b in sorted(disk.items(), key=lambda kv: -kv[1])[:max(top, 50)]],
                         "otherChunks": other, "header": 32, "trailing": len(trailing), "accounted": accounted,
                         "exact": accounted == len(blob),
                         "note": "a binary place stores each class's instances and each property in their own "
                                 "(compressed) chunks, so its bytes on disk are exact by class, not by instance"}
    return out


@_tool
def rbx_place_size_report(file: str, top: int = 25) -> dict:
    "Roblox: where a saved place's bytes go, offline (no Studio): file is a .rbxl (binary) or .rbxlx (XML) place, read with place_manifest's reader. Answers fileBytes, instances, valueBytes and, each sorted heaviest first with its share: byService (each top-level service's whole subtree: instances, bytes, scripts and their scriptBytes), byClass, heaviestInstances (path, className, bytes and the heaviest property), heaviestScripts (path, className, Source bytes and lines) and heaviestProperties (a class's property over all its instances); top (1-500, default 25) caps each list. valueBytes is the same measure in both formats: each instance's own stored values before compression - a string or binary value (a script's Source, terrain voxel data, a union's mesh and physics data, attributes, tags) by its length, a fixed type by its width in the binary format, and a type with no fixed width by its leaves (named under estimated). A binary file also answers onDisk: the bytes each class's own chunks take in the file, compressed, exact (the chunks, the 32-byte header and what trails the last chunk add up to fileBytes: exact true) - a binary place keeps each property of a class in one compressed chunk, so its disk bytes are exact by class, never by instance. A property this reader does not decode is named under undecoded and complete is false. An empty or unreadable file and a place with no instance fail. Read only."
    from mif_roblox import place_manifest as PM
    if not isinstance(file, str) or not os.path.isfile(file):
        return _no("file is an existing place file (.rbxl or .rbxlx): %r" % (file,))
    ext = os.path.splitext(file)[1].lower()
    if ext not in (".rbxl", ".rbxlx"):
        return _no("file is a .rbxl or .rbxlx place (got %s)" % (ext or "no extension"))
    if not isinstance(top, int) or isinstance(top, bool) or not 1 <= top <= 500:
        return _no("top is 1-500")
    with open(file, "rb") as fh:
        blob = fh.read()
    try:
        rep = size_report(blob, ext, top)
    except PM.ManifestError as exc:
        return {"ok": False, "ran": True, "file": file, "error": "%s could not be sized: %s" % (os.path.basename(file), exc)}
    out = dict({"ok": True, "ran": True, "file": file}, **rep)
    if rep.get("onDisk") and not rep["onDisk"]["exact"]:
        out.update(ok=False, error="the binary file's chunks account for %d of its %d bytes: it was not read whole" % (
            rep["onDisk"]["accounted"], rep["fileBytes"]))
    return out


# ================================================================ rbx_import_verify
ANGLE_TOL = 0.5          # degrees a placed part may turn from the file's axes before orientation fails


def _angle(rot):
    """The rotation's angle from identity, degrees."""
    tr = rot[0] + rot[4] + rot[8]
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1) / 2.0))))


def _close(a, b, tol):
    return all(abs(x - y) <= max(tol * max(abs(x), abs(y)), 1e-3) for x, y in zip(a, b))


def verify_pairs(meshes, parts, tolerance):
    """meshes {name: {size, center, triangles}} from the file (Roblox axes), parts [{path, name, meshSize, size, cframe,
    pivotOffset, triangles}] read from Studio -> {pairs, unmatchedParts, unmatchedMeshes, failed}."""
    pairs, used = [], set()
    names = list(meshes)
    for p in parts:
        m = p["name"] if p["name"] in meshes else (names[0] if len(names) == 1 and len(parts) == 1 else None)
        if m is None:
            continue
        used.add(m)
        pairs.append((p, m))
    out_pairs, failed = [], []
    # the file's centers against the parts', both relative to their own group's box center
    if pairs:
        fc = [meshes[m]["center"] for _p, m in pairs]
        pc = [p["cframe"]["position"] for p, _m in pairs]
        f0 = [(min(c[k] for c in fc) + max(c[k] for c in fc)) / 2 for k in range(3)]
        p0 = [(min(c[k] for c in pc) + max(c[k] for c in pc)) / 2 for k in range(3)]
    for p, m in pairs:
        f = meshes[m]
        checks = {}
        ms = p.get("meshSize")
        if ms:
            ok = _close(ms, f["size"], tolerance)
            row = {"pass": ok, "file": f["size"], "studio": ms}
            if not ok and _close(sorted(ms), sorted(f["size"]), tolerance):
                row["why"] = ("the same three lengths on other axes: the file's axis settings or the part's turn put the "
                              "mesh on the wrong axes")
            checks["size"] = row
        scale = [round(s / m_, 6) if m_ else None for s, m_ in zip(p.get("size") or [], ms or [])] if ms else None
        rot = p["cframe"]["rotation"]
        ang = _angle(rot)
        checks["orientation"] = {"pass": ang <= ANGLE_TOL, "degrees": round(ang, 4),
                                 **({} if ang <= ANGLE_TOL else {"why": "the part is turned %.2f degrees from the file's "
                                                                       "axes: an import keeps them (file -X, +Y, -Z)" % ang})}
        po = p.get("pivotOffset")
        if po:
            off = math.sqrt(sum(x * x for x in po["position"]))
            pang = _angle(po["rotation"])
            checks["pivot"] = {"pass": off <= 1e-3 and pang <= ANGLE_TOL, "offset": [round(x, 6) for x in po["position"]],
                               "degrees": round(pang, 4)}
            if not checks["pivot"]["pass"]:
                checks["pivot"]["why"] = "an import puts the pivot at the mesh's box center; this one was moved"
        if len(pairs) > 1:
            want = [f["center"][k] - f0[k] for k in range(3)]
            s = scale if scale and all(x for x in scale) else [1, 1, 1]
            want = [w * s[k] for k, w in enumerate(want)]
            got = [p["cframe"]["position"][k] - p0[k] for k in range(3)]
            checks["placement"] = {"pass": _close(got, want, tolerance) if ang <= ANGLE_TOL else False,
                                   "file": [round(x, 6) for x in want], "studio": [round(x, 6) for x in got],
                                   "note": "each part's center from the group's box center, against the file's"}
        if p.get("triangles") is not None and f.get("triangles") is not None:
            checks["triangles"] = {"pass": p["triangles"] == f["triangles"], "file": f["triangles"],
                                   "studio": p["triangles"]}
        elif p.get("trianglesError"):
            checks["triangles"] = {"pass": None, "file": f.get("triangles"), "error": p["trianglesError"]}
        bad = [k for k, c in checks.items() if c.get("pass") is False]
        row = {"part": p["path"], "mesh": m, "pass": not bad, "checks": checks, "scale": scale}
        if bad:
            failed.append("%s: %s" % (p["path"], ", ".join(bad)))
        out_pairs.append(row)
    return {"pairs": out_pairs, "failed": failed,
            "unmatchedParts": [p["path"] for p in parts if p["path"] not in {r["part"] for r in out_pairs}],
            "unmatchedMeshes": [m for m in names if m not in used]}


@_tool
def rbx_import_verify(file: str, target: Any, tolerance: float = 0.01, triangles: bool = True) -> dict:
    "Roblox Studio: does a MeshPart in the open place hold what its FBX holds - for a static mesh, after an upload and an insert, or a preview. file is the .fbx (binary, the axis settings the import was measured on: file (-X, +Y, -Z) is Roblox (X, Y, Z), 1 stud per file unit, RB1156); target is a MeshPart's path, a list of them, or a Model or Folder whose MeshParts are read. Each MeshPart is paired with the file's mesh of the same Name (one part and one mesh pair whatever their names). Per pair, checks: size (MeshPart.MeshSize against the mesh's box on Roblox axes within tolerance, default 0.01 of each axis; the same lengths on other axes says the axes were swapped), orientation (the part's CFrame turned at most 0.5 degrees from the file's axes), pivot (PivotOffset zero: an import puts the pivot at the box center), placement (with several parts: each part's center from the group's box center against the file's, scaled by Size / MeshSize) and, with triangles true (the default), triangles (rbx_mesh_inspect's count, AssetService:CreateEditableMeshAsync, against the file's triangles). scale gives Size / MeshSize per axis (a scaled part is not a fault). unmatchedParts and unmatchedMeshes list what did not pair. ok false when a check fails, when nothing paired, when the file did not read or holds no mesh, or when its axes are not the measured ones. A skinned file's bones are rbx_rig_check's. Nothing is uploaded. Read only for the place."
    T = _T()
    from mif_roblox import domain_geo as G
    from mif_roblox import fbx_mesh as F
    if not isinstance(file, str) or not os.path.isfile(file):
        return _no("file is the .fbx the MeshParts were made from: %r" % (file,))
    if not (isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool) and 0 < tolerance < 0.5):
        return _no("tolerance is a fraction between 0 and 0.5")
    if not isinstance(triangles, bool):
        return _no("triangles is true or false")
    targets = target if isinstance(target, list) else [target]
    if not targets or not all(isinstance(t, str) and V.split_path(t) for t in targets):
        return _no("target is a MeshPart's path, a list of them, or a Model or Folder holding them")
    try:
        sc = F.load(file)
    except (OSError, ValueError) as exc:
        return _no("the FBX did not read: %s" % exc, ran=True)
    if not sc.meshes:
        return _no("the file holds no mesh: nothing to compare", ran=True)
    if not sc.rbx_axes():
        return _no("the file's axis settings %s are not the ones the import was measured on (RB1156): no mapping is "
                   "guessed" % sc.axis_settings, ran=True)
    meshes = {}
    for m in sc.meshes:
        size, center = F.rbx_box(m)
        meshes[m["name"]] = {"size": size, "center": center, "triangles": m["triangles"]}
    paths = []
    for t in targets:
        parts = V.split_path(t)
        g = T._rbx("get_props", target=parts, props=["ClassName"])
        if not g.get("ok"):
            return dict(g, ok=False, error="%s: %s" % (t, g.get("error")))
        if (g.get("values") or {}).get("ClassName") == "MeshPart":
            paths.append(parts)
            continue
        page = 0
        while True:
            q = T._rbx("query", root=parts, className="MeshPart", page=page, pageSize=500)
            if not q.get("ok"):
                return dict(q, ok=False)
            paths += [list(x["path"]) for x in q.get("matches") or [] if isinstance(x.get("path"), list)
                      and x.get("className") == "MeshPart"]
            if not q.get("more"):
                break
            page += 1
    if not paths:
        return {"ok": False, "ran": True, "error": "no MeshPart at or under %s" % ", ".join(targets)}
    rows, route = G._many([{"target": p} for p in paths], props=["Name", "MeshSize", "Size", "CFrame", "PivotOffset"])
    if rows is None:
        return dict(route, ok=False)
    parts, unread = [], []
    for p, r in zip(paths, rows):
        v = r.get("values") or {}
        cf, po = G._cf(v.get("CFrame")), G._cf(v.get("PivotOffset"))
        if r.get("error") or cf is None:
            unread.append({"part": V.join_path(p), "error": r.get("error") or "no CFrame read"})
            continue
        parts.append({"path": V.join_path(p), "name": v.get("Name") or p[-1], "meshSize": G._v3(v.get("MeshSize")),
                      "size": G._v3(v.get("Size")), "cframe": cf, "pivotOffset": po})
    if triangles:
        for p in parts:
            mi = T.rbx_mesh_inspect(p["path"])
            if mi.get("ok") and isinstance(mi.get("triangles"), int):
                p["triangles"] = mi["triangles"]
            else:
                p["trianglesError"] = mi.get("error") or "rbx_mesh_inspect answered no triangle count"
    res = verify_pairs(meshes, parts, float(tolerance))
    out = {"ok": bool(res["pairs"]) and not res["failed"] and not unread, "ran": True, "file": file,
           "meshes": {n: m for n, m in meshes.items()}, "parts": len(parts), "readRoute": route, **res}
    if unread:
        out["unread"] = unread
    not_read = [r["part"] for r in res["pairs"] if (r["checks"].get("triangles") or {}).get("pass") is None and triangles]
    if not_read:
        out["notChecked"] = ["triangles of %d part(s): %s" % (len(not_read), ", ".join(not_read[:5]))]
    if not res["pairs"]:
        out["error"] = "no MeshPart paired with a mesh of the file (meshes %s; parts %s): nothing was compared" % (
            ", ".join(meshes), ", ".join(p["name"] for p in parts))
    elif res["failed"] or unread:
        out["error"] = "; ".join(res["failed"] + ["%s not read: %s" % (u["part"], u["error"]) for u in unread])[:1500]
    return out
