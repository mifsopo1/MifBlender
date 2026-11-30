# Copyright 2026 Mifsopo. All Rights Reserved.
"""Offline analyses of a game's numbers, scripts and trees: the jump a platform layout asks for, an economy's time to
each purchase, dead code, a module's public surface, a script against a file, and two trees compared.

No Studio and no I/O: domain_analysis.py reads the scripts, the parts and the place (Studio, a saved place or a folder)
and hands plain data here, so the offline suite runs every check on fixtures. Scripts are read with save_audit's
tokenizer and block finder (SA.Script), remotes with script_audits.remote_sites, requires with requires.graph, and a
place's rows are place_manifest's - nothing here parses Luau or a place a second way.
NEVER RAISE on a script: one that does not tokenize is named under unreadable.
"""
import difflib
import hashlib
import json
import math
import re

from mif_roblox import requires as RQ
from mif_roblox import save_audit as SA
from mif_roblox import script_audits as SX


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ---------------------------------------------------------------- rbx_jump_check
# Roblox's StarterPlayer and Workspace defaults (a new place on 0.748): CharacterWalkSpeed 16, CharacterJumpPower 50,
# CharacterJumpHeight 7.2, CharacterUseJumpPower false, Workspace.Gravity 196.2. Used offline only for a number not given.
JUMP_DEFAULTS = {"walk_speed": 16.0, "jump_power": 50.0, "jump_height": 7.2, "use_jump_power": False, "gravity": 196.2}
JUMP_MODEL = ("a point jumping from the top of one platform's box to the next's: launch speed v0 = JumpPower (UseJumpPower) "
              "or sqrt(2 g JumpHeight), horizontal speed WalkSpeed held for the whole arc, no air control limit, no "
              "drag; time to come down to a top rise studs above the start t = (v0 + sqrt(v0^2 - 2 g rise)) / g, reach "
              "= WalkSpeed t; the gap is the horizontal distance between the two boxes' footprints (world axis-aligned "
              "boxes, a rotated part's box taken around its rotation), edge to edge")
JUMP_CANNOT_SEE = ["a character is about 2 studs wide and lands with a foot on an edge, so a real jump reaches a little "
                   "further than the point model: a margin a little under 0 may still be made, one above 0 is not "
                   "certain to be (rbx_play_probe is the run-time proof)",
                   "a ceiling over the arc, a moving platform, a truss or a wall to climb, and a speed a script sets "
                   "while the game runs"]


def jump_figures(walk_speed, gravity, use_jump_power, jump_power=None, jump_height=None):
    v0 = float(jump_power) if use_jump_power else math.sqrt(2.0 * gravity * float(jump_height))
    return {"launchSpeed": v0, "maxHeight": v0 * v0 / (2.0 * gravity), "airTime": 2.0 * v0 / gravity,
            "flatReach": walk_speed * 2.0 * v0 / gravity}


def box(position, size, rotation=None):
    """The world axis-aligned box of a part: (min [x, y, z], max [x, y, z]). rotation is the CFrame's 9 matrix numbers,
    row by row (R00 R01 R02 R10 ...), or None for an unrotated part."""
    rot = rotation or [1, 0, 0, 0, 1, 0, 0, 0, 1]
    half = [sum(abs(rot[3 * i + j]) * size[j] / 2.0 for j in range(3)) for i in range(3)]
    return [position[i] - half[i] for i in range(3)], [position[i] + half[i] for i in range(3)]


def jump_pair(a, b, fig, walk_speed, gravity):
    """One gap: a and b are {name, min, max}; fig is jump_figures'. -> the row."""
    dx = max(0.0, a["min"][0] - b["max"][0], b["min"][0] - a["max"][0])
    dz = max(0.0, a["min"][2] - b["max"][2], b["min"][2] - a["max"][2])
    gap = math.hypot(dx, dz)
    rise = b["max"][1] - a["max"][1]
    v0 = fig["launchSpeed"]
    row = {"from": a["name"], "to": b["name"], "gap": _r(gap), "rise": _r(rise)}
    disc = v0 * v0 - 2.0 * gravity * rise
    if disc < 0:
        row.update(reachable=False, reach=None, margin=None, heightShort=_r(rise - fig["maxHeight"]),
                   why="the next top is %.4g studs up and the jump rises %.4g" % (rise, fig["maxHeight"]))
        return row
    t = (v0 + math.sqrt(disc)) / gravity
    reach = walk_speed * t
    row.update(reachable=reach >= gap - 1e-9, reach=_r(reach), margin=_r(reach - gap), airTime=_r(t))
    if not row["reachable"]:
        row["why"] = "the gap is %.4g studs and the jump carries %.4g at this rise" % (gap, reach)
    return row


def jump_check(platforms, settings):
    """platforms [{name, min, max}] in jump order; settings {walk_speed, jump_power, jump_height, use_jump_power,
    gravity}. -> {jump, pairs, failing, ...}."""
    fig = jump_figures(settings["walk_speed"], settings["gravity"], settings["use_jump_power"],
                       settings.get("jump_power"), settings.get("jump_height"))
    pairs = [jump_pair(platforms[i], platforms[i + 1], fig, settings["walk_speed"], settings["gravity"])
             for i in range(len(platforms) - 1)]
    failing = [p for p in pairs if not p["reachable"]]
    tight = sorted((p for p in pairs if p["reachable"]), key=lambda p: p["margin"])[:5]
    return {"jump": {k: _r(v) for k, v in fig.items()}, "pairs": pairs, "failing": len(failing),
            "tightest": [{"from": p["from"], "to": p["to"], "margin": p["margin"]} for p in tight],
            "model": JUMP_MODEL, "cannotSee": JUMP_CANNOT_SEE}


def natural_key(name):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(name))]


# ---------------------------------------------------------------- rbx_economy_sim
ECON_SHAPE = ("values is {income: currency per second before anything is bought, start: cash at the start (default 0), "
              "boosts: [{name, multiplier}] always on (a game pass, a group bonus), items: the purchases in the order a "
              "player makes them, each {name, price, income (added per second), multiplier (on all income), rebirth "
              "(true: cash goes back to start, item income and item multipliers are lost, the multiplier stays)}} - "
              "items may be a table keyed by name, which is bought cheapest first")


def _num_field(d, want, fields):
    """d's field named fields[want] (case-insensitive), or None."""
    key = (fields or {}).get(want, want)
    for k, v in d.items():
        if str(k).lower() == str(key).lower():
            return v
    return None


def econ_normalize(values, item_fields=None):
    """(normalized, None) or (None, why). normalized {start, income, boosts [{name, multiplier}], items [{name,
    price, income, multiplier, rebirth}], orderedBy}."""
    if not isinstance(values, dict):
        return None, ECON_SHAPE

    def num(v, what, lo=None, positive=False):
        if v is None:
            return None, None
        if not _finite(v):
            return None, "%s is a finite number (got %r)" % (what, v)
        if (lo is not None and v < lo) or (positive and v <= 0):
            return None, "%s is %s (got %r)" % (what, "above 0" if positive else ">= %s" % lo, v)
        return float(v), None
    income, e = num(_num_field(values, "income", None), "income", lo=0)
    if e:
        return None, e
    start, e = num(_num_field(values, "start", None), "start", lo=0)
    if e:
        return None, e
    boosts_in = _num_field(values, "boosts", None) or []
    boosts = []
    if isinstance(boosts_in, dict):
        boosts_in = [dict(v, name=k) if isinstance(v, dict) else {"name": k, "multiplier": v}
                     for k, v in sorted(boosts_in.items())]
    if not isinstance(boosts_in, list):
        return None, "boosts is a list of {name, multiplier}"
    for b in boosts_in:
        if not isinstance(b, dict):
            return None, "each boost is {name, multiplier}"
        m, e = num(_num_field(b, "multiplier", None), "boost %s multiplier" % b.get("name"), positive=True)
        if e or m is None:
            return None, e or "boost %s has no multiplier" % b.get("name")
        boosts.append({"name": str(_num_field(b, "name", None) or "boost%d" % (len(boosts) + 1)), "multiplier": m})
    items_in = _num_field(values, "items", None)
    ordered = "listed"
    if isinstance(items_in, dict):
        rows = []
        for k, v in items_in.items():
            if not isinstance(v, dict):
                return None, "item %s is a table of its fields (price, income, multiplier, rebirth)" % k
            rows.append(dict(v, **{(item_fields or {}).get("name", "name"): k}))
        items_in, ordered = rows, "price"
    if not isinstance(items_in, list) or not items_in:
        return None, "values has no items: nothing is bought, so there is no time to compute. " + ECON_SHAPE
    items = []
    for i, it in enumerate(items_in):
        if not isinstance(it, dict):
            return None, "item %d is not a table" % (i + 1)
        name = _num_field(it, "name", item_fields)
        name = str(name) if name is not None else "item%d" % (i + 1)
        price, e = num(_num_field(it, "price", item_fields), "%s price" % name, lo=0)
        if e or price is None:
            return None, e or "%s has no price (item_fields names the field: {price: 'Cost'})" % name
        inc, e = num(_num_field(it, "income", item_fields), "%s income" % name, lo=0)
        if e:
            return None, e
        mult, e = num(_num_field(it, "multiplier", item_fields), "%s multiplier" % name, positive=True)
        if e:
            return None, e
        reb = _num_field(it, "rebirth", item_fields)
        if reb is not None and not isinstance(reb, bool):
            return None, "%s rebirth is true or false" % name
        items.append({"name": name, "price": price, "income": inc or 0.0, "multiplier": mult or 1.0,
                      "rebirth": bool(reb)})
    if ordered == "price":
        items.sort(key=lambda x: (x["price"], natural_key(x["name"])))
    names = [x["name"] for x in items]
    if len(set(names)) != len(names):
        return None, "two items share a name: %s" % sorted({n for n in names if names.count(n) > 1})
    if income is None and not any(x["income"] for x in items):
        return None, "values has no income: with nothing earned no purchase is ever reached"
    return {"start": start or 0.0, "income": income or 0.0, "boosts": boosts, "items": items, "orderedBy": ordered}, None


def clock(seconds):
    if seconds is None:
        return "never"
    s = int(round(seconds))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return " ".join(x for x in ("%dd" % d if d else "", "%dh" % h if h else "", "%dm" % m if m else "",
                                "%ds" % s if s or not (d or h or m) else "") if x)


def econ_run(norm):
    """The closed-form run: every purchase waits for (price - cash) / rate seconds at the rate the purchases before it
    set. -> {rows, totalSeconds, unreachable}."""
    boost = 1.0
    for b in norm["boosts"]:
        boost *= b["multiplier"]
    cash, t, item_inc, item_mult, reb_mult = norm["start"], 0.0, 0.0, 1.0, 1.0
    rows, dead = [], None
    for it in norm["items"]:
        rate = (norm["income"] + item_inc) * item_mult * reb_mult * boost
        need = it["price"] - cash
        if dead is not None or (need > 1e-12 and rate <= 0):
            dead = dead or it["name"]
            rows.append({"name": it["name"], "price": it["price"], "at": None, "atText": "never", "wait": None,
                         "ratePerSecond": _r(rate, 6), "why": "earns nothing before %s" % dead})
            continue
        wait = need / rate if need > 0 else 0.0
        t += wait
        cash += rate * wait - it["price"]
        if it["rebirth"]:
            cash, item_inc, item_mult = norm["start"], 0.0, 1.0
            reb_mult *= it["multiplier"]
        else:
            item_inc += it["income"]
            item_mult *= it["multiplier"]
        after = (norm["income"] + item_inc) * item_mult * reb_mult * boost
        rows.append({"name": it["name"], "price": it["price"], "wait": _r(wait, 3), "at": _r(t, 3), "atText": clock(t),
                     "ratePerSecond": _r(rate, 6), "rateAfter": _r(after, 6), "cashAfter": _r(cash, 3),
                     "rebirth": it["rebirth"] or None})
    for r in rows:
        if r.get("rebirth") is None:
            r.pop("rebirth", None)
    reached = [r for r in rows if r["at"] is not None]
    return {"rows": rows, "totalSeconds": reached[-1]["at"] if len(reached) == len(rows) else None,
            "totalText": clock(reached[-1]["at"]) if len(reached) == len(rows) else "never",
            "unreachable": [r["name"] for r in rows if r["at"] is None]}


def econ_change(norm, change):
    """(changed copy, None) or (None, why): change {key, value}, key 'income', 'start', 'boosts.<name>.multiplier' or
    'items.<name>.<price|income|multiplier|rebirth>'."""
    if not isinstance(change, dict) or not isinstance(change.get("key"), str) or "value" not in change:
        return None, "change is {key, value}: key income, start, boosts.<name>.multiplier or items.<name>.<price, " \
                     "income, multiplier or rebirth>"
    new = json.loads(json.dumps(norm))
    key, val = change["key"], change["value"]
    parts = key.split(".")
    if parts[0] in ("income", "start") and len(parts) == 1:
        if not _finite(val) or val < 0:
            return None, "%s is a number >= 0" % key
        new[key] = float(val)
        return new, None
    if parts[0] in ("boosts", "items") and len(parts) >= 3:
        name, field = ".".join(parts[1:-1]), parts[-1]
        hit = [x for x in new[parts[0]] if x["name"] == name]
        if not hit:
            return None, "no %s named %s (have %s)" % (parts[0][:-1], name, [x["name"] for x in new[parts[0]]])
        allowed = ("multiplier",) if parts[0] == "boosts" else ("price", "income", "multiplier", "rebirth")
        if field not in allowed:
            return None, "a %s's field is %s" % (parts[0][:-1], " or ".join(allowed))
        if field == "rebirth":
            if not isinstance(val, bool):
                return None, "rebirth is true or false"
        elif not _finite(val) or val < 0 or (field == "multiplier" and val <= 0):
            return None, "%s is a number %s" % (field, "above 0" if field == "multiplier" else ">= 0")
        hit[0][field] = val if isinstance(val, bool) else float(val)
        return new, None
    return None, "change key %r is not income, start, boosts.<name>.multiplier or items.<name>.<field>" % key


def econ_compare(before, after):
    rows = []
    for a, b in zip(before["rows"], after["rows"]):
        d = None if a["at"] is None or b["at"] is None else _r(b["at"] - a["at"], 3)
        rows.append({"name": a["name"], "before": a["at"], "after": b["at"], "beforeText": a["atText"],
                     "afterText": b["atText"], "delta": d,
                     "ratio": None if d is None or not a["at"] else _r(b["at"] / a["at"], 4)})
    return rows


# ---------------------------------------------------------------- rbx_dead_code
def _local_functions(sc):
    """[(name, node, def token index)] of `local function f` and `local f = function`."""
    out = []
    for nd in sc.nodes:
        if nd.kind != "function" or nd.end is None:
            continue
        if sc.is_(nd.start - 1, "local", "kw") and nd.name and "." not in nd.name and ":" not in nd.name:
            out.append((nd.name, nd, nd.start + 1))
        elif sc.is_(nd.start - 1, "=", "op") and sc.t(nd.start - 2) is not None and sc.t(nd.start - 2).kind == "name" \
                and sc.is_(nd.start - 3, "local", "kw"):
            out.append((sc.toks[nd.start - 2].text, nd, nd.start - 2))
    return out


def _uses(sc, name, skip, inside):
    """Token indexes naming the local `name` as a value: not the definition, not a .name / :name member, not a table
    key (name = inside a constructor), not inside its own body (a function calling itself is not called)."""
    out = []
    for k, t in enumerate(sc.toks):
        if t.kind != "name" or t.text != name or k == skip:
            continue
        if sc.is_(k - 1, ".", "op") or sc.is_(k - 1, ":", "op"):
            continue
        if sc.is_(k + 1, "=", "op") and (sc.is_(k - 1, "{", "op") or sc.is_(k - 1, ",", "op") or sc.is_(k - 1, ";", "op")):
            continue
        if inside.start < k <= inside.end:
            continue
        out.append(k)
    return out


def _enablers(sc, binds):
    """(names, unknown): the instance names a script sets .Enabled = true or .Disabled = false on, and the sites whose
    target is a bare variable the scan cannot name."""
    names, unknown = set(), []
    for k, t in enumerate(sc.toks):
        if t.kind != "name" or t.text not in ("Enabled", "Disabled") or not sc.is_(k - 1, ".", "op") \
                or not sc.is_(k + 1, "=", "op"):
            continue
        val = sc.t(k + 2)
        # .Enabled = true / .Disabled = false, or a value the scan cannot read (a variable, a call): either may enable
        if val is None or (val.kind == "kw" and val.text in ("true", "false", "nil")
                           and val.text != ("true" if t.text == "Enabled" else "false")):
            continue
        _s, chain = sc.chain_back(k - 2)
        if not chain:
            continue
        parts = re.split(r"[.:]", chain)
        if parts[-1] == "script":
            continue                                   # a disabled script cannot run its own enable
        if len(parts) == 1:
            if binds.get(parts[0]):
                names.add(binds[parts[0]])
            else:
                unknown.append({"script": sc.path, "line": t.line, "text": sc.line_text(t.line)})
            continue
        names.add(parts[-1])
    return names, unknown


def dead_code(sources, disabled=None, tree=None):
    """Findings of unused-module, uncalled-local-function, never-fired-remote, unused-remote and disabled-script.
    disabled: [path text] of Scripts and LocalScripts whose Enabled is false (None: not read). tree: the place's
    [{path, className}] (None: no place)."""
    scripts, bad = SX._scripts(sources)
    findings = []
    # -- modules nobody requires (require(...) resolved by requires.graph: a path, or a local bound to one once)
    g = RQ.graph([s for s, _sc in scripts])
    modules = {".".join(s["path"]): s for s, _sc in scripts if s.get("className") == "ModuleScript"}
    by_to = {}
    for e in g["edges"]:
        if e["from"] != e["to"]:
            by_to.setdefault(e["to"], set()).add(e["from"])
    dyn = [u["expr"] for u in g["unresolved"]]
    maybe, unused = [], set()
    for p in modules:
        last = p.rsplit(".", 1)[-1]
        if p not in by_to and any(re.search(r"(?<![\w])%s(?![\w])" % re.escape(last), x) for x in dyn):
            maybe.append(p)
    changed = True
    while changed:                       # a module required only by unused modules is unused too
        changed = False
        for p in modules:
            if p in unused or p in maybe:
                continue
            users = by_to.get(p, set()) - {p}
            if not users or users <= unused:
                unused.add(p)
                changed = True
    for p in sorted(unused):
        users = sorted(by_to.get(p, set()) - {p})
        findings.append({"script": p, "kind": "unused-module", "line": 1, "text": "",
                         "why": ("no script requires it" if not users else
                                 "required only by modules nothing uses: %s" % ", ".join(users)),
                         "fix": "delete it, or require it where it is meant to run"})
    # -- local functions never called
    for src, sc in scripts:
        for name, nd, at in _local_functions(sc):
            if not _uses(sc, name, at, nd):
                findings.append({"script": sc.path, "kind": "uncalled-local-function", "line": sc.toks[nd.start].line,
                                 "text": sc.line_text(sc.toks[nd.start].line), "function": name,
                                 "why": "local function %s is never called or passed anywhere in its script" % name,
                                 "fix": "delete it, or call it"})
    # -- remotes and bindables listened to and never fired (script_audits.remote_sites' rows)
    sites = SX.remote_sites(scripts)
    for n, s in sorted(sites.items()):
        bind = s.get("bindable") or []
        fires = s["callers"] + s["senders"] + [b for b in bind if b.get("role") in ("fires", "calls")]
        ears = s["handlers"] + s["listeners"] + [b for b in bind if b.get("role") in ("listens", "handler")]
        if ears and not fires:
            h = ears[0]
            findings.append({"script": h["script"], "kind": "never-fired-remote", "line": h["line"],
                             "text": "", "remote": n,
                             "why": "%s is listened to (%s) and no script fires or invokes it" % (
                                 n, ", ".join(sorted({x["member"] for x in ears}))),
                             "fix": "remove the handler and the remote, or fire it where it is meant to be"})
    if tree is not None:
        words = set()
        for _src, sc in scripts:
            words |= {t.text for t in sc.toks if t.kind in ("name", "str")}
        for r in tree:
            if r.get("className") in SX.REMOTE_CLASSES and r["path"][-1] not in sites and r["path"][-1] not in words:
                findings.append({"script": ".".join(r["path"]), "kind": "unused-remote", "line": None, "text": "",
                                 "remote": r["path"][-1], "className": r["className"],
                                 "why": "a %s no script names" % r["className"],
                                 "fix": "delete it, or wire it up"})
    # -- disabled scripts nothing enables
    enabled, unknown = set(), []
    for _src, sc in scripts:
        names, unk = _enablers(sc, SX._bindings(sc))
        enabled |= names
        unknown += unk
    for p in sorted(disabled or []):
        last = p.rsplit(".", 1)[-1]
        if last in enabled:
            continue
        f = {"script": p, "kind": "disabled-script", "line": None, "text": "",
             "why": "Enabled is false and no script sets %s.Enabled = true (or Disabled = false)" % last,
             "fix": "delete it if it is not needed, or enable it"}
        if unknown:
            f["severity"] = "warn"
            f["why"] += "; %d enable(s) on a variable the scan cannot name may reach it" % len(unknown)
        findings.append(f)
    return {"findings": findings, "unreadable": bad, "maybeRequired": maybe, "enablersByVariable": unknown[:50],
            "counted": {"modules": len(modules), "localFunctions": sum(len(_local_functions(sc)) for _s, sc in scripts),
                        "remotes": len(sites), "disabled": None if disabled is None else len(disabled)},
            "cannotSee": ["static, by name: a module reached by a computed require (named in maybeRequired when its "
                          "name is in the expression) or loaded by a package is not followed; a function stored and "
                          "called through a table or another module counts as used only when its name is passed",
                          "a remote fired by a script outside what was read, or by name through a networking module",
                          "a disabled script enabled through a variable (enablersByVariable) or by a plugin"]}


# ---------------------------------------------------------------- rbx_module_api
_TIGHT_BEFORE = {")", "]", "}", ",", ".", ":", "?", ">", "..."}
_TIGHT_AFTER = {"(", "[", "{", ".", "<", "..."}


def type_text(toks):
    """A type annotation's tokens as text: `{ [string]: number }`, `(number, string?) -> boolean`."""
    out = ""
    for i, t in enumerate(toks):
        s = '"%s"' % t.text if t.kind == "str" else t.text
        if i:
            prev = toks[i - 1].text
            if s in ("->", "|", "&", "="):
                out += " "
            elif prev in (",", ":", "->", "|", "&", "="):
                out += " "
            elif s in _TIGHT_BEFORE or prev in _TIGHT_AFTER or s == "<" or s == "(":
                pass
            elif toks[i - 1].kind in ("name", "kw", "num", "str") and t.kind in ("name", "kw", "num", "str"):
                out += " "
        out += s
    return out


def _split_commas(sc, a, b):
    parts, d, s = [], 0, a
    for k in range(a, b):
        tx = sc.toks[k]
        if tx.kind == "op" and tx.text in ("(", "[", "{", "<"):
            d += 1
        elif tx.kind == "op" and tx.text in (")", "]", "}", ">"):
            d -= 1
        elif d == 0 and tx.kind == "op" and tx.text in (",", ";"):
            parts.append((s, k))
            s = k + 1
    if s < b:
        parts.append((s, b))
    return parts


def signature(sc, fn):
    """{params [{name, type}], returns, generics} of a function node."""
    k = fn.start + 1
    while k < len(sc.toks) and not sc.is_(k, "(", "op"):
        k += 1
    generics = None
    lt = [j for j in range(fn.start + 1, k) if sc.is_(j, "<", "op")]
    if lt:
        generics = type_text(sc.toks[lt[0] + 1:k - 1])
    if k >= len(sc.toks):
        return {"params": [], "returns": None}
    close = sc.match_paren(k)
    params = []
    for a, b in _split_commas(sc, k + 1, close):
        if a >= b:
            continue
        name = sc.toks[a].text
        typ = type_text(sc.toks[a + 2:b]) if sc.is_(a + 1, ":", "op") else None
        params.append({"name": name, "type": typ})
    ret = None
    if sc.is_(close + 1, ":", "op"):
        line, j, d = sc.toks[close].line, close + 2, 0
        while j < len(sc.toks) and sc.toks[j].line == line:
            tx = sc.toks[j]
            if tx.kind == "op" and tx.text in ("(", "{", "<", "["):
                d += 1
            elif tx.kind == "op" and tx.text in (")", "}", ">", "]"):
                d -= 1
            elif d == 0 and tx.kind == "kw" and tx.text not in ("nil", "true", "false"):
                break
            j += 1
        ret = type_text(sc.toks[close + 2:j]) or None
    out = {"params": params, "returns": ret}
    if generics:
        out["generics"] = generics
    return out


def _value_kind(sc, a, b, local_fns):
    """(kind, literal or None, extra) of the expression in tokens a..b."""
    if a >= b:
        return "nil", None, None
    t = sc.toks[a]
    if t.kind == "kw" and t.text == "function":
        return "function", None, [nd for nd in sc.nodes if nd.kind == "function" and nd.start == a]
    if t.kind == "num" and b - a == 1:
        try:
            return "number", float(t.text) if any(c in t.text for c in ".eE") and not t.text.lower().startswith("0x") \
                else int(t.text, 0), None
        except ValueError:
            return "number", t.text, None
    if t.kind == "op" and t.text == "-" and b - a == 2 and sc.toks[a + 1].kind == "num":
        kind, v, _x = _value_kind(sc, a + 1, b, local_fns)
        return kind, -v if isinstance(v, (int, float)) else v, None
    if t.kind == "str" and b - a == 1:
        return "string", t.text[:200], None
    if t.kind == "kw" and t.text in ("true", "false") and b - a == 1:
        return "boolean", t.text == "true", None
    if t.kind == "kw" and t.text == "nil" and b - a == 1:
        return "nil", None, None
    if t.kind == "op" and t.text == "{":
        return "table", None, None
    if t.kind == "name" and b - a == 1 and t.text in local_fns:
        return "function", None, [local_fns[t.text]]
    if t.kind == "name" and sc.is_(b - 1, ")", "op"):
        return "call", None, None
    return "expression", None, None


def _fields(sc, open_k, local_fns):
    """[(key, value start, value end, key token)] of a table constructor at token open_k."""
    close = sc.match_paren(open_k)
    out = []
    for a, b in _split_commas(sc, open_k + 1, close):
        if a >= b:
            continue
        if sc.toks[a].kind == "name" and sc.is_(a + 1, "=", "op"):
            out.append((sc.toks[a].text, a + 2, b, a))
        elif sc.is_(a, "[", "op") and sc.t(a + 1) is not None and sc.t(a + 1).kind == "str" and sc.is_(a + 2, "]", "op") \
                and sc.is_(a + 3, "=", "op"):
            out.append((sc.toks[a + 1].text, a + 4, b, a))
    return out


def _expr_end(sc, a):
    """The end of the value starting at token a: a function's end, a constructor's close, or the end of its line
    (brackets opened on it followed to their close)."""
    if sc.is_(a, "function", "kw"):
        fn = [nd for nd in sc.nodes if nd.kind == "function" and nd.start == a]
        return (fn[0].end + 1) if fn and fn[0].end is not None else a + 1
    if sc.is_(a, "{", "op"):
        return sc.match_paren(a) + 1
    k, line = a, sc.toks[a].line if a < len(sc.toks) else 0
    while k < len(sc.toks) and sc.toks[k].line == line:
        if sc.toks[k].kind == "op" and sc.toks[k].text in ("(", "[", "{"):
            k = sc.match_paren(k)
            line = sc.toks[k].line if k < len(sc.toks) else line
        k += 1
    return k


def module_api(src):
    """The public surface of one ModuleScript: {returns, functions, values, types} or {error}."""
    try:
        sc = SA.Script(SX._path(src), src.get("source") or "", src.get("className"))
    except Exception as exc:  # noqa: BLE001 - a module that does not tokenize is named
        return {"error": "the module does not tokenize: %s: %s" % (type(exc).__name__, exc)}
    top = [k for k, t in enumerate(sc.toks) if t.kind == "kw" and t.text == "return"
           and not any(nd.kind == "function" and nd.start < k <= (nd.end or 0) for nd in sc.nodes)]
    if not top:
        return {"error": "no return at the module's top level: a ModuleScript that returns nothing exports nothing"}
    k = top[-1]
    local_fns = {}
    for name, nd, _at in _local_functions(sc):
        local_fns.setdefault(name, nd)
    returned, table_at, how = None, None, None
    if sc.is_(k + 1, "{", "op"):
        table_at, how = k + 1, "table constructor"
    elif sc.t(k + 1) is not None and sc.t(k + 1).kind == "name":
        e, chain = sc.chain_fwd(k + 1)
        if chain == "setmetatable" and sc.is_(k + 2, "(", "op") and sc.t(k + 3) is not None and sc.t(k + 3).kind == "name":
            returned, how = sc.toks[k + 3].text, "setmetatable(%s, ...)" % sc.toks[k + 3].text
        elif chain and "." not in chain and not sc.is_(e, "(", "op"):
            returned, how = chain, "the local %s" % chain
    if returned is None and table_at is None:
        return {"error": "the module returns %s, which is not a table this reads (a name or a constructor)"
                         % sc.line_text(sc.toks[k].line)}
    functions, values = [], []

    def add_fn(name, nd, line, method=False):
        sig = signature(sc, nd)
        typed = bool(sig.get("returns")) or any(p["type"] for p in sig["params"])
        functions.append(dict({"name": name, "line": line, "method": method, "typed": typed}, **sig))

    def add_value(name, a, b, line):
        kind, lit, fns = _value_kind(sc, a, b, local_fns)
        if kind == "function" and fns:
            add_fn(name, fns[0], line)
            return
        row = {"name": name, "kind": kind, "line": line}
        if lit is not None or kind in ("boolean",):
            row["value"] = lit
        values.append(row)
    # constructor fields: the returned one, or the one the returned local was first bound to
    if returned is not None:
        for j, t in enumerate(sc.toks):
            if t.kind == "name" and t.text == returned and sc.is_(j + 1, "=", "op") and sc.is_(j + 2, "{", "op") \
                    and not sc.is_(j - 1, ".", "op"):
                table_at = j + 2
                break
    if table_at is not None:
        for key, a, b, kt in _fields(sc, table_at, local_fns):
            add_value(key, a, b, sc.toks[kt].line)
    if returned is not None:
        seen = {f["name"] for f in functions} | {v["name"] for v in values}
        for nd in sc.nodes:              # function M.f / function M:f / function M.Sub.f
            if nd.kind == "function" and nd.name and nd.owner is not None and \
                    (nd.name.startswith(returned + ".") or nd.name.startswith(returned + ":")):
                rest = nd.name[len(returned) + 1:]
                method = ":" in nd.name
                name = rest.replace(":", ".") if method else rest
                if name not in seen:
                    add_fn(name, nd, sc.toks[nd.start].line, method=method)
                    seen.add(name)
        for j, t in enumerate(sc.toks):  # M.x = value as a statement
            if t.kind == "name" and t.text == returned and sc.is_(j + 1, ".", "op") and SA._stmt_if(sc.toks, j) \
                    and not sc.is_(j - 1, ".", "op"):
                e, chain = sc.chain_fwd(j)
                if sc.is_(e, "=", "op") and chain and chain.count(".") >= 1:
                    name = chain[len(returned) + 1:]
                    if name in seen:
                        continue
                    seen.add(name)
                    add_value(name, e + 1, _expr_end(sc, e + 1), t.line)
    types = []
    for j, t in enumerate(sc.toks):
        if t.kind == "name" and t.text == "export" and sc.t(j + 1) is not None and sc.toks[j + 1].text == "type" \
                and sc.t(j + 2) is not None:
            types.append({"name": sc.toks[j + 2].text, "line": t.line,
                          "text": re.sub(r"^\s*export\s+", "", sc.line_text(t.line))})
    functions.sort(key=lambda f: f["line"])
    values.sort(key=lambda v: v["line"])
    return {"returns": how, "functions": functions, "values": values, "types": types,
            "strict": bool(re.match(r"\s*--!strict", sc.source))}


# ---------------------------------------------------------------- rbx_script_diff
def _endings(text):
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    kinds = [k for k, n in (("CRLF", crlf), ("LF", lf), ("CR", cr)) if n]
    return "none" if not kinds else (kinds[0] if len(kinds) == 1 else "mixed")


def line_diff(a_text, b_text, a_name, b_name, context=3, max_lines=2000):
    """A unified line diff of two sources with line endings set aside: CRLF, CR and LF are one, and a missing last
    newline is not a line."""
    norm = [x.replace("\r\n", "\n").replace("\r", "\n") for x in (a_text, b_text)]
    a, b = norm[0].split("\n"), norm[1].split("\n")
    if a and a[-1] == "":
        a = a[:-1]
    if b and b[-1] == "":
        b = b[:-1]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    added = removed = 0
    hunks = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        removed += i2 - i1
        added += j2 - j1
        hunks.append({"op": tag, "studioLines": [i1 + 1, i2] if i2 > i1 else None,
                      "fileLines": [j1 + 1, j2] if j2 > j1 else None})
    uni = list(difflib.unified_diff(a, b, a_name, b_name, n=context, lineterm=""))
    return {"same": not hunks, "added": added, "removed": removed, "hunks": len(hunks), "changes": hunks[:200],
            "unified": "\n".join(uni[:max_lines]), "unifiedTruncated": len(uni) > max_lines,
            "lines": {"studio": len(a), "file": len(b)},
            "lineEndings": {"studio": _endings(a_text), "file": _endings(b_text)},
            "finalNewline": {"studio": norm[0].endswith("\n"), "file": norm[1].endswith("\n")}}


# ---------------------------------------------------------------- rbx_tree_diff
# A place file names some properties by their serialized name, not the one a script reads (rbx-dom's and Roblox's
# XML: BasePart's size and Color3uint8, Part's shape, FormFactorPart's formFactorRaw ...). The rest match by name.
SERIALIZED = {"size": "Size", "Color3uint8": "Color", "shape": "Shape", "formFactorRaw": "FormFactor",
              "MaterialVariantSerialized": "MaterialVariant", "heat_xml": "Heat", "size_xml": "Size",
              "opacity_xml": "Opacity", "riseVelocity_xml": "RiseVelocity", "Health_XML": "Health",
              "xmlRead_MaxDistance_3": "RollOffMaxDistance", "MaxDistance": "RollOffMaxDistance"}
FILE_ONLY = ("AttributesSerialize", "Tags", "Source", "Name", "SourceAssetId", "Capabilities", "DefinesCapabilities",
             "LinkedSource", "ScriptGuid", "UniqueId", "HistoryId")
MARKERS = ("MifBridgePort", "MifBridgeLaunched")
_XML_VECTORS = {"Vector3": "XYZ", "Vector2": "XY", "Color3": "RGB", "UDim2": None, "CoordinateFrame": None}
_CF_KEYS = ["X", "Y", "Z", "R00", "R01", "R02", "R10", "R11", "R12", "R20", "R21", "R22"]


def _q(x):
    return round(float(x), 3) + 0.0


def canon_file(t, v):
    """A place file's property {t, v} (place_manifest's row value) as a comparable canonical value, or None when this
    reader does not compare that type (the caller lists it under notCompared)."""
    try:
        if v is None:
            return ["nil"]
        if t in ("bool", "Bool"):
            return ["bool", v if isinstance(v, bool) else str(v).strip().lower() == "true"]
        if t in ("float", "double", "int", "int64", "Int32", "Int64", "Float32", "Float64"):
            return ["num", _q(v)]
        if t in ("BrickColor",):
            return ["brick", int(v)]
        if t in ("string", "ProtectedString", "String", "Content", "ContentId", "Url"):
            if isinstance(v, dict) and "sha256" in v:
                return ["sha", v["sha256"]]
            if isinstance(v, dict) and "uri" in v:
                return ["str", v["uri"]]
            if isinstance(v, list) and v and v[0][0] == "url":       # XML <Content><url>...</url></Content>
                return ["str", v[0][1]]
            if isinstance(v, list) and v and v[0][0] == "null":
                return ["str", ""]
            return ["str", v if isinstance(v, str) else str(v)]
        if t in ("token", "Enum"):
            return ["enumNumber", int(v)]
        if t == "Color3uint8":
            if isinstance(v, list):
                return ["color", [int(c) for c in v]]
            n = int(v) & 0xFFFFFF
            return ["color", [(n >> 16) & 255, (n >> 8) & 255, n & 255]]
        if t == "Color3":
            vals = [float(x[1]) for x in v] if isinstance(v[0], list) else [float(x) for x in v]
            return ["color", [int(round(c * 255)) for c in vals]]
        if t in ("Vector3", "Vector2"):
            vals = [float(x[1]) for x in v] if isinstance(v[0], list) else [float(x) for x in v]
            return ["vec", [_q(x) for x in vals]]
        if t == "UDim2":
            if isinstance(v[0], list):
                d = {k: float(x) for k, x in v}
                vals = [d["XS"], d["XO"], d["YS"], d["YO"]]
            else:
                vals = v
            return ["vec", [_q(x) for x in vals]]
        if t in ("CoordinateFrame", "CFrame"):
            if isinstance(v, dict):
                if not isinstance(v.get("rotation"), list):
                    return None            # a binary rotation id: not expanded here
                vals = list(v["position"]) + list(v["rotation"])
            else:
                d = {k: float(x) for k, x in v}
                vals = [d[k] for k in _CF_KEYS]
            return ["vec", [_q(x) for x in vals]]
        if t == "Ref":
            return ["path", v.get("path") if isinstance(v, dict) else None]
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    return None


def canon_studio(w):
    """A Studio wire value (read_many's, undecoded) as the same canonical value, or None when not compared."""
    if w is None:
        return ["nil"]
    if isinstance(w, bool):
        return ["bool", w]
    if isinstance(w, (int, float)):
        return ["num", _q(w)]
    if isinstance(w, str):
        b = w.encode("utf-8", "surrogatepass")
        return ["str", w] if len(b) <= 160 else ["sha", hashlib.sha256(b).hexdigest()]
    if not isinstance(w, dict):
        return None
    t, v = w.get("$t"), w.get("v")
    if t == "nil":
        return ["nil"]
    if t in ("Vector3", "Vector2", "UDim2", "CFrame") and isinstance(v, list):
        return ["vec", [_q(x) for x in v]]
    if t == "Color3" and isinstance(v, list):
        return ["color", [int(round(c * 255)) for c in v]]
    if t == "BrickColor":
        return ["brick", w.get("number")]
    if t == "EnumItem":
        return ["enumName", "%s.%s" % (str(w.get("enum")).replace("Enum.", ""), v)]
    if t == "Instance":
        return ["path", w.get("path")]
    if t == "Content":
        return ["str", w.get("uri") or ""]
    if t == "double" and v in ("inf", "-inf", "nan"):
        return ["num", v]
    return None


def comparable(a, b):
    """Whether two canonical values can be compared: a file's enum number and Studio's enum name cannot."""
    return a is not None and b is not None and not ({a[0], b[0]} == {"enumNumber", "enumName"})


def row(path, class_name, props, attributes, tags, script=None, attributes_as=None):
    """A manifest-shaped row (place_manifest.diff reads these) from canonical values."""
    r = {"path": list(path), "className": class_name,
         "properties": {k: {"t": v[0], "v": v[1] if len(v) > 1 else None} for k, v in sorted(props.items())},
         "attributes": attributes, "tags": sorted(tags or [])}
    if script is not None:
        r["script"] = script
    if attributes_as:
        r["attributesAs"] = attributes_as
    r["sha256"] = hashlib.sha256(json.dumps([r["className"], r["properties"], r["attributes"], r["tags"],
                                             r.get("script")], sort_keys=True, default=str).encode()).hexdigest()
    return r


def script_row(source):
    b = (source or "").encode("utf-8", "surrogatepass")
    return {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "lines": b.count(b"\n") + (1 if b else 0)}


def tree_answer(old, new, limit):
    """place_manifest's diff of two row sets, cut to limit rows per list, with counts."""
    from mif_roblox import place_manifest as PM
    d = PM.diff(old, new)
    counts = {k: len(v) for k, v in d.items()}
    out = {"same": not any(counts.values()), "counts": counts}
    for k, v in d.items():
        for x in v:
            x["path"] = ".".join(x["path"]) or "(root)"
        out[k] = v[:limit]
    out["truncated"] = any(c > limit for c in counts.values())
    return out
