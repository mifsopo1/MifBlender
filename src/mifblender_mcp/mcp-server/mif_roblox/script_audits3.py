# Copyright 2026 Mifsopo. All Rights Reserved.
"""Static reads of a game's scripts for receipts, data store keys, teleports, leaderstats, screens and inputs (lane
rbxgrow-p). The tools are in domain_audit3.py; this module has no Studio and no I/O, so the offline suite runs every check
on a fixture place.

Each check reads source text only (save_audit's tokenizer and block finder, script_audits' helpers), never runs a
script, and answers findings by script, line, kind, why and fix, with a severity: warn and info rows are listed and do
not fail (domain_audit._severity_gate), any other row fails. A check that finds nothing of its kind answers empty, and
the tool fails: nothing read is not clean.

Sources are [{path: [names], className, source}] as script_scan, sources_from_file and sources_from_folder give them. A
place (leaderstats, screens, inputs) is rows [{path: [names], className, props?}] from domain_audit or domain_audit2.
NEVER RAISE: a script that does not tokenize is named under unreadable.
"""
import re

from mif_roblox import save_audit as SA
from mif_roblox import script_audits as SX

STMT_KW = ("local", "return", "if", "end", "else", "elseif", "for", "while", "repeat", "until", "do", "then", "break",
           "function")
CONT_OPS = ("..", "=", ",", "(", "[", "{", "+", "-", "*", "/", "%", "^", "==", "~=", "<", ">", "<=", ">=", ".", ":")
DS_WRITES = ("SetAsync", "UpdateAsync", "IncrementAsync")
DS_KEYED = ("GetAsync", "SetAsync", "UpdateAsync", "IncrementAsync", "RemoveAsync")
SAVE_CALL = re.compile(r"(?i)save|persist|commit|flush")


# ---------------------------------------------------------------- shared token helpers
def stmt_end(sc, k):
    """The index after the expression that starts at token k: brackets balanced, ending at a statement keyword, a ';'
    or a new line that does not continue the expression."""
    d, j, n = 0, k, len(sc.toks)
    while j < n:
        t = sc.toks[j]
        if t.kind == "op" and t.text in ("(", "[", "{"):
            d += 1
        elif t.kind == "op" and t.text in (")", "]", "}"):
            if d == 0:
                return j
            d -= 1
        elif d == 0 and j > k:
            p = sc.toks[j - 1]
            if t.kind == "kw" and t.text in STMT_KW:
                return j
            if t.kind == "op" and t.text in (";", ","):
                return j
            if t.line != p.line and not (p.kind == "op" and p.text in CONT_OPS) \
                    and not (p.kind == "kw" and p.text in ("and", "or", "not")) \
                    and not (t.kind == "op" and t.text in ("..", ".", ":")) \
                    and not (t.kind == "kw" and t.text in ("and", "or")):
                return j
        j += 1
    return n


def top_args(sc, open_k):
    """([(start, end)] of the top-level arguments inside the bracket at open_k, close index)."""
    close = sc.match_paren(open_k)
    parts, d, s = [], 0, open_k + 1
    for k in range(open_k + 1, close):
        t = sc.toks[k]
        if t.kind == "op" and t.text in ("(", "[", "{"):
            d += 1
        elif t.kind == "op" and t.text in (")", "]", "}"):
            d -= 1
        elif d == 0 and t.kind == "op" and t.text == ",":
            parts.append((s, k))
            s = k + 1
    if close > open_k + 1:
        parts.append((s, close))
    return parts, close


def paren_owners(sc, k):
    """The names of the calls whose argument brackets hold token k, innermost first (pcall(function() ... k ... end)
    -> [..., 'pcall'])."""
    out, d = [], 0
    for j in range(k - 1, -1, -1):
        t = sc.toks[j]
        if t.kind != "op":
            continue
        if t.text in (")", "]", "}"):
            d += 1
        elif t.text in ("(", "[", "{"):
            if d == 0:
                p = sc.t(j - 1)
                if t.text == "(" and p is not None and p.kind == "name":
                    out.append(p.text)
            else:
                d -= 1
    return out


def in_pcall(sc, k):
    return any(n in ("pcall", "xpcall") for n in paren_owners(sc, k))


def service_vars(sc, service):
    """Names a script binds to game:GetService("service") (and the service's own name)."""
    names = {service}
    for k, t in enumerate(sc.toks):
        if t.kind == "str" and t.text == service and sc.is_(k - 1, "(", "op") and sc.t(k - 2) is not None \
                and sc.t(k - 2).text in ("GetService", "FindService", "WaitForChild", "FindFirstChild"):
            j = k - 2
            while j > 0 and not sc.is_(j, "=", "op") and sc.toks[j].line == t.line:
                j -= 1
            if sc.is_(j, "=", "op") and sc.t(j - 1) is not None and sc.t(j - 1).kind == "name":
                names.add(sc.t(j - 1).text)
    return names


def receiver(sc, k):
    """The receiver of the member at token k (x:Member / x.Member): (last name, chain text) - for a call result,
    game:GetService("X"):Member, the service name string."""
    if sc.t(k - 2) is None:
        return None, None
    if sc.is_(k - 2, ")", "op"):
        d, j = 0, k - 2
        while j > 0:
            if sc.is_(j, ")", "op"):
                d += 1
            elif sc.is_(j, "(", "op"):
                d -= 1
                if d == 0:
                    break
            j -= 1
        if sc.t(j + 1) is not None and sc.t(j + 1).kind == "str":
            return sc.t(j + 1).text, sc.text(j - 1, k - 1)
        _s, chain = sc.chain_back(j - 1)
        return (re.split(r"[.:]", chain)[-1] if chain else None), chain
    _s, chain = sc.chain_back(k - 2)
    if not chain:
        return None, None
    return re.split(r"[.:]", chain)[-1], chain


def assigned_rhs(sc, name, before):
    """(start, end) of the expression last assigned to the plain name before token index before, or None."""
    best = None
    for j in range(0, min(before, len(sc.toks))):
        t = sc.toks[j]
        if t.kind == "name" and t.text == name and sc.is_(j + 1, "=", "op") and not sc.is_(j - 1, ".", "op") \
                and not sc.is_(j - 1, ":", "op") and not sc.is_(j - 1, ",", "op"):
            best = (j + 2, stmt_end(sc, j + 2))
    return best


def method_calls(sc, names):
    """[(k, name)] of x:Name( calls (Name in names), definitions left out."""
    out = []
    for k, t in enumerate(sc.toks):
        if t.kind == "name" and t.text in names and sc.is_(k - 1, ":", "op") and sc.is_(k + 1, "(", "op") \
                and not sc.is_definition(k):
            out.append((k, t.text))
    return out


def fn_inner(sc, fn):
    return [g for g in SX._funcs(sc) if fn.start < g.start < fn.end]


def handler_fns(sc, k_eq):
    """The function nodes an assignment's right side at token k_eq ('=') names: an inline function or a function of
    this script by name."""
    a = k_eq + 1
    if sc.is_(a, "function", "kw"):
        return [nd for nd in sc.nodes if nd.kind == "function" and nd.start == a]
    _e, name = sc.chain_fwd(a)
    return SA._functions_named(sc, name) if name else []


def _sev(f):
    return f.get("severity") not in ("warn", "info")


# ---------------------------------------------------------------- rbx_receipt_audit
RECEIPT_FIX = ("save the grant first (UpdateAsync, retried), and return PurchaseGranted only when the save answered; "
               "return NotProcessedYet when the player is not in the server or the save failed, so Roblox asks again; "
               "keep each PurchaseId the save holds and answer PurchaseGranted at once for one already granted")
YIELDS = ("wait", "WaitForChild", "Wait", "delay")


def _returns(sc, fn):
    """[(k, 'granted' | 'notProcessedYet' | 'other', text)] of the handler's own returns (not its inner functions')."""
    a, b = SX._body(sc, fn)
    inner = fn_inner(sc, fn)
    out = []
    for k in range(a, b):
        if sc.is_(k, "return", "kw") and not sc.in_functions(k, inner):
            e = stmt_end(sc, k + 1)
            text = sc.text(k + 1, e)
            out.append((k, "granted" if "PurchaseGranted" in text else "notProcessedYet" if "NotProcessedYet" in text
                        else "other", text))
    return out


def _reach_tokens(sc, fns):
    return [sc.toks[k] for f in fns for k in range(f.start, f.end or f.start)]


def _saves_in(sc, a, b, writers):
    """Whether tokens a..b hold a data store write or a call to a save-named function or to a function of this script
    that writes."""
    for k in range(a, b):
        t = sc.toks[k]
        if t.kind != "name" or not sc.is_(k + 1, "(", "op"):
            continue
        if t.text in DS_WRITES or (SAVE_CALL.search(t.text) and not sc.is_definition(k)) or t.text in writers:
            return True
    return False


def _writers(sc):
    """Names of this script's functions that reach a data store write (four calls deep)."""
    out = set()
    for fn in SX._funcs(sc):
        if not fn.name:
            continue
        reach = SA._reach(sc, [fn])
        if any(t.kind == "name" and t.text in DS_WRITES for t in _reach_tokens(sc, reach)):
            out.add(fn.name.replace(":", ".").rsplit(".", 1)[-1])
            out.add(fn.name)
    return out


def _cond_has(sc, br, name, negated=None):
    """Whether a branch's condition names name (negated True: as `not name` or `name == nil`/`false`)."""
    if not br.cond:
        return False
    a, b = br.cond
    for k in range(a, b):
        if sc.is_(k, name, "name") and not sc.is_(k - 1, ".", "op"):
            neg = sc.is_(k - 1, "not", "kw") or (sc.is_(k + 1, "==", "op") and sc.t(k + 2) is not None
                                                 and sc.t(k + 2).text in ("nil", "false"))
            if negated is None or neg == negated:
                return True
    return False


def _guarded_by(sc, k, var, fn):
    """A return at k runs only when var is true: inside a branch whose condition names var (not negated), or after an
    `if not var ... return end` earlier in the handler."""
    for nd, br in sc.containers(k):
        if nd.kind == "if" and br is not None and _cond_has(sc, br, var, negated=False):
            return True
    for nd in sc.nodes:
        if nd.kind == "if" and nd.end is not None and fn.start < nd.start and nd.end < k:
            for br in nd.branches:
                if _cond_has(sc, br, var, negated=True) and sc._returns_in(br.body[0], br.body[1]):
                    return True
    return False


def receipt_audit(sources):
    scripts, bad = SX._scripts(sources)
    sites, sold = [], []
    for src, sc in scripts:
        for k, t in enumerate(sc.toks):
            if t.kind == "name" and t.text == "ProcessReceipt" and sc.is_(k - 1, ".", "op") and sc.is_(k + 1, "=", "op"):
                sites.append((src, sc, k, handler_fns(sc, k + 1)))
            elif t.kind == "name" and t.text == "ProcessReceipt" and sc.is_(k - 1, ".", "op") and sc.is_definition(k):
                s, _c = sc.chain_back(k)        # function MarketplaceService.ProcessReceipt(receipt)
                sites.append((src, sc, k, [nd for nd in sc.nodes if nd.kind == "function" and nd.start == s - 1]))
            if t.kind == "name" and t.text in ("PromptProductPurchase",) and sc.is_(k - 1, ":", "op"):
                sold.append({"script": sc.path, "line": t.line})
    if not sites and not sold:
        return {"findings": [], "handlers": [], "unreadable": bad, "empty": True, "cannotSee": []}
    findings, handlers = [], []
    server = [s for s in sites if SX.side_of(s[0]) != "client"]
    if not server and sold:
        sc0 = next(sc for _s, sc in scripts if sc.path == sold[0]["script"])
        findings.append(SX._finding(sc0, "receipt-no-handler", sold[0]["line"], "a developer product is sold "
                                    "(PromptProductPurchase) and no server script sets MarketplaceService.ProcessReceipt: "
                                    "every purchase is charged and never granted, and Roblox refunds it after three days",
                                    "set ProcessReceipt once, in one server Script", is_line=True))
    if len(server) > 1:
        where = ["%s line %d" % (sc.path, sc.toks[k].line) for _s, sc, k, _f in server]
        for _src, sc, k, _fns in server:
            findings.append(SX._finding(sc, "receipt-multiple-handlers", k, "ProcessReceipt is set %d times (%s): "
                                        "only the last one set is called, so the others' products are never granted"
                                        % (len(server), ", ".join(where[:5])), "set it once, in one server Script, "
                                        "and dispatch each ProductId from a table there"))
    for src, sc, k, fns in server:
        row = {"script": sc.path, "line": sc.toks[k].line, "resolved": bool(fns)}
        handlers.append(row)
        if not fns and sc.is_(k + 1, "=", "op"):
            # ProcessReceipt = Store.processReceipt: the one ModuleScript function of that name among the scanned scripts
            _e, chain = sc.chain_fwd(k + 2)
            last = re.split(r"[.:]", chain)[-1] if chain and ("." in chain or ":" in chain) else None
            found = [(osc, nd) for osrc, osc in scripts if osrc.get("className") == "ModuleScript"
                     for nd in SX._funcs(osc) if last and nd.name and re.split(r"[.:]", nd.name)[-1] == last]
            if len(found) == 1:
                sc, fns = found[0][0], [found[0][1]]
                row.update(resolved=True, handlerIn=sc.path, handlerLine=sc.toks[fns[0].start].line)
        if not fns:
            row["why"] = ("the handler is not a function this script defines, nor one ModuleScript function of its name "
                          "among the scanned scripts: not followed")
            continue
        fn = fns[0]
        reach = SA._reach(sc, [fn])
        toks = _reach_tokens(sc, reach)
        names = {t.text for t in toks if t.kind == "name"}
        rets = _returns(sc, fn)
        writers = _writers(sc)
        a, b = SX._body(sc, fn)
        row.update(granted=sum(1 for r in rets if r[1] == "granted"),
                   notProcessedYet=sum(1 for r in rets if r[1] == "notProcessedYet"),
                   purchaseId="PurchaseId" in names, saves=_saves_in(sc, fn.start, fn.end, writers))
        npy_any = any(t.text == "NotProcessedYet" for t in toks)
        if not npy_any:
            findings.append(SX._finding(sc, "receipt-no-not-processed", fn.start, "the handler never returns "
                                        "NotProcessedYet: a player who left, or a save that failed, is answered as "
                                        "granted (or with an error), and the purchase is lost", RECEIPT_FIX))
        if "PurchaseId" not in names:
            findings.append(SX._finding(sc, "receipt-no-purchase-id", fn.start, "the handler never reads the receipt's "
                                        "PurchaseId: Roblox calls ProcessReceipt again for a receipt it did not see "
                                        "answered (a server shut down, a timeout), and each call grants again",
                                        "keep the PurchaseIds granted in the player's save (or a store of their own) "
                                        "and answer PurchaseGranted without granting for one already kept"))
        # the player looked up and not checked
        for j in range(a, b):
            if sc.is_(j, "GetPlayerByUserId", "name") and sc.is_(j + 1, "(", "op"):
                s = j
                while s > a and not sc.is_(s, "=", "op") and sc.toks[s].line == sc.toks[j].line:
                    s -= 1
                var = sc.t(s - 1).text if sc.is_(s, "=", "op") and sc.t(s - 1) is not None \
                    and sc.t(s - 1).kind == "name" else None
                checked = var is not None and any(
                    nd.kind == "if" and fn.start < nd.start < fn.end and any(_cond_has(sc, br, var) for br in nd.branches)
                    for nd in sc.nodes) and npy_any
                if not checked:
                    findings.append(SX._finding(sc, "receipt-player-unchecked", j, "GetPlayerByUserId answers nil when "
                                                "the buyer has left this server, and the handler does not answer "
                                                "NotProcessedYet for that", "if not player then return "
                                                "Enum.ProductPurchaseDecision.NotProcessedYet end", member=var))
                break
        granted = [r for r in rets if r[1] == "granted"]
        for rk, _w, _text in granted:
            if not _saves_in(sc, a, rk, writers):
                findings.append(SX._finding(sc, "receipt-granted-before-save", rk, "PurchaseGranted is returned with no "
                                            "save before it in the handler: Roblox records the purchase as delivered "
                                            "while the grant is held only in memory, and a server that stops loses it",
                                            RECEIPT_FIX))
        # a save in a pcall whose result the grant does not wait on
        for j in range(a, b):
            if sc.is_(j, "pcall", "name") and sc.is_(j + 1, "(", "op") and sc.is_(j - 1, "=", "op"):
                close = sc.match_paren(j + 1)
                fnarg = sc.chain_fwd(j + 2)[1]
                saved = _saves_in(sc, j + 2, close, writers) or (fnarg and fnarg.rsplit(".", 1)[-1] in writers) \
                    or (fnarg and SAVE_CALL.search(fnarg)) or any(sc.toks[x].text in DS_WRITES for x in range(j, close))
                if not saved:
                    continue
                s = j - 1
                while s > a and not sc.is_(s, "local", "kw") and sc.toks[s].line == sc.toks[j].line:
                    s -= 1
                okvar = sc.t(s + 1).text if sc.is_(s, "local", "kw") and sc.t(s + 1) is not None else (
                    sc.t(s).text if sc.t(s) is not None and sc.t(s).kind == "name" else None)
                for rk, _w, _text in granted:
                    if rk > close and okvar and not _guarded_by(sc, rk, okvar, fn):
                        findings.append(SX._finding(sc, "receipt-save-result-ignored", rk, "the save runs in a pcall "
                                                    "(line %d) and PurchaseGranted is returned whether or not it "
                                                    "succeeded (%s is not checked)" % (sc.toks[j].line, okvar),
                                                    "if not %s then return Enum.ProductPurchaseDecision.NotProcessedYet "
                                                    "end, before the grant is answered" % okvar, member=okvar))
        # an unknown product id falling through to granted
        inner = fn_inner(sc, fn)
        for nd in sc.nodes:
            if nd.kind != "if" or nd.end is None or not fn.start < nd.start < fn.end or sc.in_functions(nd.start, inner):
                continue
            if not nd.branches or not nd.branches[0].cond:
                continue
            ca, cb = nd.branches[0].cond
            if not any(sc.is_(x, "ProductId", "name") for x in range(ca, cb)) or \
                    not any(sc.is_(x, "==", "op") for x in range(ca, cb)):
                continue
            if any(sc.containers(nd.start)[i][0].kind == "if" and sc.containers(nd.start)[i][0] is not nd
                   and any(sc.is_(x, "ProductId", "name") for br in sc.containers(nd.start)[i][0].branches if br.cond
                           for x in range(*br.cond)) for i in range(len(sc.containers(nd.start)))):
                continue        # an inner if of an outer ProductId chain
            els = [br for br in nd.branches if br.cond is None]
            fall = [rk for rk, w, _t in granted if rk > nd.end] if not els else \
                [rk for rk, w, _t in granted if els[0].body[0] <= rk < els[0].body[1]]
            if fall:
                findings.append(SX._finding(sc, "receipt-unknown-product-granted", nd.start, "the ProductId chain at line "
                                            "%d has %s, and a product id it does not name reaches the PurchaseGranted "
                                            "at line %d: Roblox is told an unknown product was delivered" % (
                                                sc.toks[nd.start].line, "no else" if not els else "an else that grants",
                                                sc.toks[fall[0]].line),
                                            "answer NotProcessedYet (and warn) for a ProductId the handler does not "
                                            "know"))
        for j in range(a, b):       # local h = handlers[receipt.ProductId] ... if not h then return Granted
            if sc.is_(j, "ProductId", "name") and sc.is_(j - 1, ".", "op"):
                owners = paren_owners(sc, j)
                s = j
                while s > a and not sc.is_(s, "=", "op") and sc.toks[s].line == sc.toks[j].line:
                    s -= 1
                if not sc.is_(s, "=", "op") or sc.t(s - 1) is None or sc.t(s - 1).kind != "name" or owners:
                    continue
                if not any(sc.is_(x, "[", "op") for x in range(s, j)):
                    continue
                var = sc.t(s - 1).text
                for nd in sc.nodes:
                    if nd.kind == "if" and nd.end is not None and fn.start < nd.start < fn.end:
                        for br in nd.branches:
                            if _cond_has(sc, br, var, negated=True) and any(
                                    br.body[0] <= rk < br.body[1] for rk, _w, _t in granted):
                                findings.append(SX._finding(sc, "receipt-unknown-product-granted", nd.start, "a "
                                                            "ProductId with no entry in the table (%s is nil) is "
                                                            "answered PurchaseGranted" % var, "answer NotProcessedYet "
                                                            "for a ProductId the table does not hold", member=var))
        # a yield before the grant with no re-check of the player
        for rk, _w, _t in granted:
            ys = [x for x in range(a, rk) if sc.toks[x].kind == "name" and sc.toks[x].text in YIELDS
                  and sc.is_(x + 1, "(", "op") and not sc.in_functions(x, inner)
                  and (sc.toks[x].text != "Wait" or sc.is_(x - 1, ":", "op"))]
            if not ys:
                continue
            y = ys[-1]
            after = {sc.toks[x].text for x in range(y + 1, rk)}
            if not after & {"Parent", "GetPlayerByUserId", "IsDescendantOf"}:
                findings.append(SX._finding(sc, "receipt-yield-unguarded", y, "the handler yields (%s, line %d) before "
                                            "PurchaseGranted at line %d and does not look at the player again: one who "
                                            "left during the wait is answered as granted" % (
                                                sc.toks[y].text, sc.toks[y].line, sc.toks[rk].line),
                                            "after the wait, look the player up again (GetPlayerByUserId, or "
                                            "player.Parent) and answer NotProcessedYet when they are gone",
                                            severity="warn"))
    return {"findings": findings, "handlers": handlers, "sold": sold[:100], "unreadable": bad, "cannotSee": [
        "static: a handler is followed into functions its script defines and calls by name (four calls deep); a grant, "
        "a save or a PurchaseId check inside another module is seen only by a call named save, persist, commit or flush",
        "a save library's own receipt handling (a session-locked profile) is not read; nothing is run - a test purchase "
        "in Studio is the run-time proof"]}


# ---------------------------------------------------------------- rbx_datastore_key_audit
KEY_LIMIT = 50              # Roblox's data store key and store name limit, in characters
USERID_MAX = 19             # an int64 UserId's digits at most
NAME_MAX = 20               # a Roblox username's characters at most


def _split_concat(sc, a, b):
    parts, d, s = [], 0, a
    for k in range(a, b):
        t = sc.toks[k]
        if t.kind == "op" and t.text in ("(", "[", "{"):
            d += 1
        elif t.kind == "op" and t.text in (")", "]", "}"):
            d -= 1
        elif d == 0 and t.kind == "op" and t.text == "..":
            parts.append((s, k))
            s = k + 1
    parts.append((s, b))
    return parts


PLAYER_NAME = re.compile(r"(?i)\b(?:local)?(?:player|plr|user|owner|client|who|target)\w*\s*\.\s*Name\b|\bDisplayName\b")


def _classify(text):
    if re.search(r"\bUserId\b", text):
        return {"kind": "userId", "text": text}
    if PLAYER_NAME.search(text):          # a player's name, not script.Name or a part's
        return {"kind": "name", "text": text}
    return {"kind": "unknown", "text": text}


def _fmt_parts(fmt, args):
    out, pos, i = [], 0, 0
    for m in re.finditer(r"%[-+ #0-9.]*[sdqfixXg]", fmt):
        if m.start() > pos:
            out.append({"kind": "literal", "text": fmt[pos:m.start()]})
        out.append(args[i] if i < len(args) else {"kind": "unknown", "text": m.group(0)})
        i += 1
        pos = m.end()
    if pos < len(fmt):
        out.append({"kind": "literal", "text": fmt[pos:]})
    return out


def key_parts(sc, a, b, depth=0):
    """The parts a key expression joins: [{kind: literal | number | userId | name | unknown, text}]."""
    a, b = sc.strip(a, b)
    if a >= b:
        return [{"kind": "unknown", "text": ""}]
    segs = _split_concat(sc, a, b)
    if len(segs) > 1:
        return [p for s in segs for p in key_parts(sc, s[0], s[1], depth)]
    t = sc.toks[a]
    if b - a == 1:
        if t.kind == "str" and t.q != "`":
            return [{"kind": "literal", "text": t.text}]
        if t.kind == "str":
            out, pos = [], 0
            for m in re.finditer(r"\{([^}]*)\}", t.text):
                if m.start() > pos:
                    out.append({"kind": "literal", "text": t.text[pos:m.start()]})
                out.append(_classify(m.group(1)))
                pos = m.end()
            if pos < len(t.text):
                out.append({"kind": "literal", "text": t.text[pos:]})
            return out or [{"kind": "literal", "text": ""}]
        if t.kind == "num":
            return [{"kind": "number", "text": t.text}]
        if t.kind == "name" and depth < 3:
            rhs = assigned_rhs(sc, t.text, a)
            if rhs:
                return key_parts(sc, rhs[0], rhs[1], depth + 1)
    if t.kind == "name" and t.text == "tostring" and sc.is_(a + 1, "(", "op") and sc.match_paren(a + 1) == b - 1:
        return key_parts(sc, a + 2, b - 1, depth)
    if sc.is_(a, "string", "name") and sc.is_(a + 1, ".", "op") and sc.is_(a + 2, "format", "name") \
            and sc.is_(a + 3, "(", "op"):
        args, _close = top_args(sc, a + 3)
        if args and args[0][1] - args[0][0] == 1 and sc.toks[args[0][0]].kind == "str":
            return _fmt_parts(sc.toks[args[0][0]].text, [p for s in args[1:] for p in key_parts(sc, s[0], s[1], depth)])
    return [_classify(sc.text(a, b))]


def _key_len(parts):
    """(characters the literals and numbers hold, the most the key can hold or None when a part is unknown)."""
    lit = sum(len(p["text"]) for p in parts if p["kind"] in ("literal", "number"))
    most = lit
    for p in parts:
        if p["kind"] == "userId":
            most += USERID_MAX
        elif p["kind"] == "name":
            most += NAME_MAX
        elif p["kind"] == "unknown":
            most = None
            break
    return lit, most


def _store_vars(sc, getters=("GetDataStore", "GetOrderedDataStore", "GetGlobalDataStore")):
    out = set()
    for k, t in enumerate(sc.toks):
        if t.kind == "name" and t.text in getters and sc.is_(k - 1, ":", "op"):
            s = k
            while s > 0 and not sc.is_(s, "=", "op") and sc.toks[s].line == t.line:
                s -= 1
            if sc.is_(s, "=", "op"):
                _x, lhs = sc.chain_back(s - 1)
                if lhs:
                    out.add(re.split(r"[.:]", lhs)[-1])
    return out


# a name in capitals (STORE_NAME, Config.STORE_NAME) is a constant by Luau convention: a fixed store name
CONSTANT = re.compile(r"^(?:[A-Za-z_]\w*\s*\.\s*)*[A-Z][A-Z0-9_]*$")


def _memoized(sc, k):
    """The statement holding token k reads `x = x or ...`: a getter that keeps what it got."""
    s = k
    while s > 0 and not sc.is_(s, "=", "op") and sc.toks[s].line == sc.toks[k].line:
        s -= 1
    if not sc.is_(s, "=", "op") or sc.t(s - 1) is None:
        return False
    return sc.is_(s + 1, sc.t(s - 1).text, "name") and sc.is_(s + 2, "or", "kw")


def datastore_key_audit(sources):
    scripts, bad = SX._scripts(sources)
    findings, keys, stores = [], [], []
    any_ds = False
    for _src, sc in scripts:
        names = {t.text for t in sc.toks if t.kind in ("name", "str")}
        uses_ds = bool(names & {"DataStoreService", "GetDataStore", "GetOrderedDataStore", "GetGlobalDataStore"})
        stores_ = _store_vars(sc)
        memory = _store_vars(sc, ("GetSortedMap", "GetHashMap", "GetQueue"))
        loops = [nd for nd in sc.nodes if nd.kind in ("loop", "repeat") and nd.end is not None]
        # store names and where the store is got
        for k, nm in method_calls(sc, ("GetDataStore", "GetOrderedDataStore")):
            any_ds = True
            args, _close = top_args(sc, k + 1)
            row = {"script": sc.path, "line": sc.toks[k].line, "method": nm}
            stores.append(row)
            if args:
                parts = key_parts(sc, *args[0])
                row["name"] = "".join(p["text"] if p["kind"] == "literal" else "{%s}" % p["text"] for p in parts)
                lit, most = _key_len(parts)
                fixed = all(p["kind"] == "literal" or CONSTANT.match(p["text"]) for p in parts)
                if fixed:
                    if lit > KEY_LIMIT:
                        findings.append(SX._finding(sc, "store-name-too-long", k, "the store name is %d characters; "
                                                    "Roblox refuses a name over %d" % (lit, KEY_LIMIT),
                                                    "shorten it", member=row["name"][:60]))
                else:
                    findings.append(SX._finding(sc, "store-name-dynamic", k, "the store name is built at run time (%s): "
                                                "each value is a separate store, so data written under one is not read "
                                                "under another, and stores cannot be listed or cleaned by name"
                                                % sc.text(*args[0])[:80], "name stores with constants; put the varying "
                                                "part (a player, a season) in the key, and a version in a constant",
                                                severity="warn"))
            if _memoized(sc, k):
                pass                    # ds = ds or DataStoreService:GetDataStore(...): got once, kept
            elif any(nd.start < k < nd.end for nd in loops):
                findings.append(SX._finding(sc, "getdatastore-in-loop", k, "%s inside a loop asks for the store on every "
                                            "turn" % nm, "get each store once at the top of the script and keep it in "
                                            "a local", severity="warn"))
            else:
                encl = [nd for nd in SX._funcs(sc) if nd.start < k <= nd.end and not (
                    sc.is_(nd.start - 1, "(", "op") and sc.t(nd.start - 2) is not None
                    and sc.t(nd.start - 2).text in ("pcall", "xpcall"))]
                if encl:
                    findings.append(SX._finding(sc, "getdatastore-per-call", k, "%s inside a function (%s) asks for the "
                                                "store each time the function runs" % (nm, encl[-1].name or "anonymous"),
                                                "get the store once at the top of the script and keep it in a local",
                                                severity="info"))
        # keys
        for k, nm in method_calls(sc, DS_KEYED):
            last, chain = receiver(sc, k)
            low = (chain or "").lower()
            if last in memory or "http" in low or "memory" in low:
                continue
            if not (last in stores_ or uses_ds or re.search(r"(?i)store|data|ds$", last or "")):
                continue
            args, _close = top_args(sc, k + 1)
            if not args:
                continue
            a0 = sc.toks[args[0][0]]
            if a0.kind == "str" and re.match(r"https?://", a0.text):
                continue
            any_ds = True
            parts = key_parts(sc, *args[0])
            lit, most = _key_len(parts)
            row = {"script": sc.path, "line": sc.toks[k].line, "method": nm, "store": chain,
                   "key": sc.text(*args[0])[:120], "parts": [p["kind"] for p in parts], "maxLength": most}
            keys.append(row)
            named = [p for p in parts if p["kind"] == "name"]
            if named:
                findings.append(SX._finding(sc, "key-from-name", k, "the key is built from %s: a player who renames (or "
                                            "changes display name) gets a new key and an empty save, and the old save "
                                            "is never read again" % named[0]["text"][:60], "build the key from "
                                            "player.UserId, which never changes (\"Player_\" .. player.UserId)",
                                            member=named[0]["text"][:60]))
            for x, y in zip(parts, parts[1:]):
                if x["kind"] != "literal" and y["kind"] != "literal" and not (x["kind"] == y["kind"] == "number"):
                    findings.append(SX._finding(sc, "key-no-separator", k, "the key joins %s and %s with nothing between "
                                                "them: 1 .. 23 and 12 .. 3 are the same key" % (x["text"][:40],
                                                                                              y["text"][:40]),
                                                "put a separator that neither part can hold between them (\"_\" or "
                                                "\":\")", severity="warn"))
                    break
            if lit > KEY_LIMIT:
                findings.append(SX._finding(sc, "key-too-long", k, "the key's fixed text alone is %d characters; Roblox "
                                            "refuses a key over %d" % (lit, KEY_LIMIT), "shorten the prefix"))
            elif most is not None and most > KEY_LIMIT:
                findings.append(SX._finding(sc, "key-too-long", k, "the key can reach %d characters (a UserId holds up "
                                            "to %d digits, a name up to %d); Roblox refuses a key over %d"
                                            % (most, USERID_MAX, NAME_MAX, KEY_LIMIT), "shorten the prefix",
                                            severity="warn"))
    if not any_ds:
        return {"findings": [], "keys": [], "stores": [], "unreadable": bad, "empty": True, "cannotSee": []}
    return {"findings": findings, "keys": keys[:500], "stores": stores[:300], "keyLimit": KEY_LIMIT, "unreadable": bad,
            "cannotSee": [
                "static: a key is followed through a local assigned in the same script (three steps); a key passed in "
                "as an argument is unknown and its length unbounded (maxLength null)",
                "a store a module hands out is recognised by a receiver named like a store (store, data, ds) or by a "
                "script that names DataStoreService"]}


# ---------------------------------------------------------------- rbx_teleport_audit
TP_YIELDING = ("TeleportAsync", "ReserveServer", "ReserveServerAsync", "TeleportToPrivateServer", "TeleportPartyAsync")
TP_LEGACY = ("Teleport", "TeleportToPlaceInstance", "TeleportToPrivateServer", "TeleportPartyAsync",
             "TeleportToSpawnByName")
TP_ALL = tuple(sorted(set(TP_YIELDING + TP_LEGACY)))
# where TeleportData sits among each legacy call's arguments (0-based); TeleportAsync takes it in TeleportOptions
TP_DATA_ARG = {"Teleport": 2, "TeleportToPlaceInstance": 3, "TeleportPartyAsync": 2, "TeleportToSpawnByName": 3,
               "TeleportToPrivateServer": 4}
TRUSTED_WORDS = re.compile(r"(?i)^(cash|coins?|money|gems?|gold|robux|currency|credits?|points|xp|exp|level|inventory|"
                           r"items?|owned\w*|pets?|stats|balance|bucks|diamonds?|tokens?)$")


def _table_keys(sc, a, b):
    """The names a table constructor at a..b (or the local it is bound to, and its .x = assignments) holds."""
    a, b = sc.strip(a, b)
    out = []
    if b - a == 1 and sc.toks[a].kind == "name":
        name = sc.toks[a].text
        rhs = assigned_rhs(sc, name, a)
        if rhs:
            out += _table_keys(sc, rhs[0], rhs[1])
        for k in range(0, a):
            if sc.is_(k, name, "name") and sc.is_(k + 1, ".", "op") and sc.t(k + 2) is not None \
                    and sc.is_(k + 3, "=", "op"):
                out.append(sc.t(k + 2).text)
        return out
    if sc.is_(a, "{", "op"):
        close = sc.match_paren(a)
        d = 0
        for k in range(a + 1, close):
            t = sc.toks[k]
            if t.kind == "op" and t.text in ("(", "[", "{"):
                d += 1
            elif t.kind == "op" and t.text in (")", "]", "}"):
                d -= 1
            elif d == 0 and t.kind == "name" and sc.is_(k + 1, "=", "op"):
                out.append(t.text)
            elif d == 1 and t.kind == "str" and sc.is_(k - 1, "[", "op") and sc.is_(k + 1, "]", "op"):
                out.append(t.text)
    return out


def teleport_audit(sources):
    scripts, bad = SX._scripts(sources)
    findings, calls = [], []
    init_failed = []
    for _src, sc in scripts:
        tvars = service_vars(sc, "TeleportService")
        for chain, k, fns in SX._connections(sc):
            if chain.replace(":", ".").rsplit(".", 1)[-1] == "TeleportInitFailed":
                init_failed.append((sc, k, fns))
        for k, nm in method_calls(sc, TP_ALL):
            last, chain = receiver(sc, k)
            if last not in tvars and "Teleport" not in (chain or ""):
                continue
            row = {"script": sc.path, "line": sc.toks[k].line, "method": nm, "pcall": in_pcall(sc, k)}
            calls.append((sc, k, nm, row))
        for k, t in enumerate(sc.toks):
            # pcall(TeleportService.TeleportAsync, TeleportService, ...)
            if t.kind == "name" and t.text in TP_YIELDING and sc.is_(k - 1, ".", "op") and not sc.is_(k + 1, "(", "op") \
                    and in_pcall(sc, k):
                calls.append((sc, k, t.text, {"script": sc.path, "line": t.line, "method": t.text, "pcall": True}))
    data_reads = []
    for src, sc in scripts:
        for k, t in enumerate(sc.toks):
            if t.kind == "name" and (t.text == "GetLocalPlayerTeleportData" or (
                    t.text == "TeleportData" and sc.is_(k - 1, ".", "op") and sc.toks[k - 2].text == ")"
                    and "GetJoinData" in sc.text(max(0, k - 8), k))):
                data_reads.append((src, sc, k))
    if not calls and not data_reads:
        return {"findings": [], "calls": [], "unreadable": bad, "empty": True, "cannotSee": []}
    retried = any(any(sc.toks[x].kind == "name" and sc.toks[x].text in TP_ALL for f in SA._reach(sc, fns)
                      for x in range(f.start, f.end or f.start)) for sc, _k, fns in init_failed)
    for sc, k, nm, row in calls:
        if nm in TP_YIELDING and not row["pcall"]:
            findings.append(SX._finding(sc, "teleport-no-pcall", k, "%s yields and raises on failure (a full server, "
                                        "a bad place id, a flood limit) and is not inside a pcall: the error ends the "
                                        "calling thread and the player is left where they were" % nm,
                                        "wrap it: local ok, err = pcall(TeleportService.%s, TeleportService, ...), "
                                        "and retry or tell the player on failure" % nm, member=nm))
        if nm in TP_LEGACY:
            findings.append(SX._finding(sc, "teleport-legacy", k, "%s is the legacy teleport family: it cannot "
                                        "carry TeleportOptions and does not fail through pcall the way "
                                        "TeleportAsync does" % nm, "use TeleportService:TeleportAsync(placeId, "
                                        "{player}, options) with TeleportOptions (ServerInstanceId, "
                                        "ReservedServerAccessCode, SetTeleportData)", member=nm, severity="warn"))
        # TeleportData that the destination should not trust
        data = None
        if nm in TP_DATA_ARG:
            args, _c = top_args(sc, k + 1)
            if len(args) > TP_DATA_ARG[nm]:
                data = args[TP_DATA_ARG[nm]]
        if data:
            bad_keys = [x for x in _table_keys(sc, *data) if TRUSTED_WORDS.match(x)]
            if bad_keys:
                findings.append(SX._finding(sc, "teleport-data-trusted", k, "the TeleportData sent holds %s: it travels "
                                            "through the player's client, so a player can change it before the "
                                            "destination reads it" % ", ".join(sorted(set(bad_keys))[:5]),
                                            "send only what is harmless if forged (a party id, a spawn name); load "
                                            "currency and owned items from the DataStore on the destination",
                                            member=",".join(sorted(set(bad_keys))[:5]), severity="warn"))
        row["legacy"] = nm in TP_LEGACY
    for _src, sc in scripts:
        for k, t in enumerate(sc.toks):
            if t.kind == "name" and t.text == "SetTeleportData" and sc.is_(k - 1, ":", "op") and sc.is_(k + 1, "(", "op"):
                args, _c = top_args(sc, k + 1)
                bad_keys = [x for x in _table_keys(sc, *args[0]) if TRUSTED_WORDS.match(x)] if args else []
                if bad_keys:
                    findings.append(SX._finding(sc, "teleport-data-trusted", k, "SetTeleportData is given %s: TeleportData "
                                                "travels through the player's client, so a player can change it "
                                                "before the destination reads it" % ", ".join(sorted(set(bad_keys))[:5]),
                                                "send only what is harmless if forged; load currency and owned items "
                                                "from the DataStore on the destination",
                                                member=",".join(sorted(set(bad_keys))[:5]), severity="warn"))
    for src, sc, k in data_reads:
        s = k
        while s > 0 and not sc.is_(s, "=", "op") and sc.toks[s].line == sc.toks[k].line:
            s -= 1
        var = sc.t(s - 1).text if sc.is_(s, "=", "op") and sc.t(s - 1) is not None and sc.t(s - 1).kind == "name" \
            else None
        used = []
        e = stmt_end(sc, k)
        if sc.is_(e, ".", "op") and sc.t(e + 1) is not None:
            used.append(sc.t(e + 1).text)
        if sc.is_(k + 1, ".", "op") and sc.t(k + 2) is not None:
            used.append(sc.t(k + 2).text)
        if var:
            for x in range(k, len(sc.toks)):
                if sc.is_(x, var, "name") and sc.is_(x + 1, ".", "op") and sc.t(x + 2) is not None:
                    used.append(sc.t(x + 2).text)
                elif sc.is_(x, var, "name") and sc.is_(x + 1, "[", "op") and sc.t(x + 2) is not None \
                        and sc.t(x + 2).kind == "str":
                    used.append(sc.t(x + 2).text)
        trusted = sorted({u for u in used if TRUSTED_WORDS.match(u)})
        if trusted:
            findings.append(SX._finding(sc, "teleport-data-read-trusted", k, "this place reads %s from the arriving "
                                        "player's TeleportData, which the player's client carries and can change"
                                        % ", ".join(trusted[:5]), "load currency and owned items from the DataStore "
                                        "here; use TeleportData only for what is harmless if forged",
                                        member=",".join(trusted[:5]), severity="warn"))
    if calls and not retried:
        sc, k, _nm, _row = calls[0]
        why = ("no script connects TeleportService.TeleportInitFailed: a teleport that fails after the call returned "
               "(the destination full or shut down) is never retried and the player is left waiting") if not init_failed \
            else ("TeleportInitFailed is connected (%s line %d) and its handler starts no teleport again: a failed "
                  "teleport is not retried" % (init_failed[0][0].path, init_failed[0][0].toks[init_failed[0][1]].line))
        findings.append(SX._finding(sc, "teleport-no-retry", k, why, "connect TeleportInitFailed on the server and "
                                    "retry a Flooded or Unavailable failure a few times with a wait, then tell the "
                                    "player", severity="warn"))
    return {"findings": findings, "calls": [r for _s, _k, _n, r in calls][:300], "initFailedHandlers": len(init_failed),
            "unreadable": bad, "cannotSee": [
                "static: a teleport made through a module's function is seen where the module calls TeleportService; "
                "a pcall around the caller of that function is not followed",
                "nothing is run: rbx_teleport_probe runs the game's teleport code in a play test and reports its "
                "failure path"]}


# ---------------------------------------------------------------- rbx_leaderstats_audit
# The classes the player list shows and the containers it reads, from Studio 0.748's own
# ExtraContent/scripts/CoreScripts/ServerCoreScripts/ServerLeaderstats.lua (isValidStat and the container test).
STAT_CLASSES = ("StringValue", "IntValue", "BoolValue", "NumberValue", "DoubleConstrainedValue", "IntConstrainedValue")
CONTAINER_CLASSES = ("Folder", "Configuration", "Model")       # and any ValueBase
STAT_MEMBERS = {"Value", "Parent", "Name", "Changed", "ChildAdded", "ChildRemoved", "ClassName"}


def _new_vars(sc):
    """{var: {class, name, parent, line, k}} for locals made with Instance.new or :Clone(), with their .Name and .Parent
    set later (a literal name, or None for a computed one) - by token order."""
    out = {}
    for k, t in enumerate(sc.toks):
        if t.kind == "name" and t.text == "new" and sc.is_(k - 1, ".", "op") and sc.is_(k - 2, "Instance", "name") \
                and sc.is_(k + 1, "(", "op"):
            args, _c = top_args(sc, k + 1)
            s = k - 2
            if sc.is_(s - 1, "=", "op") and sc.t(s - 2) is not None and sc.t(s - 2).kind == "name":
                cls = sc.toks[args[0][0]].text if args and sc.toks[args[0][0]].kind == "str" else None
                par = sc.text(*args[1]) if len(args) > 1 else None
                out[sc.t(s - 2).text] = {"class": cls, "name": False, "parent": par, "k": k}
        elif t.kind == "name" and t.text == "Clone" and sc.is_(k - 1, ":", "op") and sc.is_(k + 1, "(", "op"):
            s, _ch = sc.chain_back(k - 2)
            if s is not None and sc.is_(s - 1, "=", "op") and sc.t(s - 2) is not None and sc.t(s - 2).kind == "name":
                out[sc.t(s - 2).text] = {"class": None, "name": False, "parent": None, "k": k, "clone": True}
    for k, t in enumerate(sc.toks):
        if t.kind == "name" and t.text in out and sc.is_(k + 1, ".", "op") and sc.t(k + 2) is not None \
                and sc.is_(k + 3, "=", "op") and not sc.is_(k - 1, ".", "op"):
            v = out[t.text]
            if sc.t(k + 2).text == "Name":
                e = stmt_end(sc, k + 4)
                v["name"] = sc.toks[k + 4].text if e == k + 5 and sc.toks[k + 4].kind == "str" else None
                v["nameK"] = k
            elif sc.t(k + 2).text == "Parent":
                v["parent"] = sc.text(k + 4, stmt_end(sc, k + 4))
    return out


def _ls_vars(sc):
    """Locals bound to a lookup ending at leaderstats (player.leaderstats, :WaitForChild("leaderstats"))."""
    out = set()
    for k, t in enumerate(sc.toks):
        if sc.is_(k, "=", "op") and sc.t(k - 1) is not None and sc.t(k - 1).kind == "name":
            e = stmt_end(sc, k + 1)
            last = sc.toks[e - 1] if e - 1 > k else None
            if last is not None and (last.text == "leaderstats" or (
                    last.text == ")" and e - 2 > k and sc.toks[e - 2].text == "leaderstats"
                    and sc.toks[e - 2].kind == "str")):
                out.add(sc.t(k - 1).text)
    return out


def leaderstats_audit(sources, tree=None):
    scripts, bad = SX._scripts(sources)
    findings, made, makers = [], {}, []
    dynamic = False
    seen_any = False
    for src, sc in scripts:
        if any(t.text == "leaderstats" for t in sc.toks):
            seen_any = True
        side = SX.side_of(src)
        nv = _new_vars(sc)
        ls = [v for v, d in nv.items() if d.get("name") == "leaderstats"]
        for v in ls:
            d = nv[v]
            makers.append({"script": sc.path, "line": sc.toks[d["k"]].line, "class": d["class"], "side": side})
            if side == "client":
                findings.append(SX._finding(sc, "leaderstats-on-client", d.get("nameK", d["k"]), "leaderstats is made "
                                            "in a %s: only the player's own client has it, so no other player sees the "
                                            "stats and the server never reads or saves them" % src.get("className"),
                                            "make leaderstats on the server, in Players.PlayerAdded, in a Script"))
            if d["class"] and d["class"] not in CONTAINER_CLASSES and not d["class"].endswith("Value"):
                findings.append(SX._finding(sc, "leaderstats-wrong-class", d["k"], "leaderstats is a %s; the player "
                                            "list reads it only from a Folder, Configuration, Model or a value object"
                                            % d["class"], "make it with Instance.new(\"Folder\")", member=d["class"]))
        for v, d in nv.items():
            par = (d.get("parent") or "").strip()
            if not (par in ls or par.endswith("leaderstats") or par.endswith("\"leaderstats\" )")):
                continue
            if d.get("name") is None:
                dynamic = True
            elif d.get("name"):
                made.setdefault(d["name"], []).append({"script": sc.path, "line": sc.toks[d["k"]].line,
                                                       "class": d["class"]})
            if d["class"] and d["class"] not in STAT_CLASSES:
                findings.append(SX._finding(sc, "leaderstats-wrong-class", d["k"], "the stat %s is a %s: the player "
                                            "list shows only %s" % (d.get("name") or "(computed name)", d["class"],
                                                                    ", ".join(STAT_CLASSES)),
                                            "make it an IntValue or NumberValue (a StringValue for text)",
                                            member=d.get("name") or d["class"]))
    tree_made = {}
    for r in tree or []:
        p = r.get("path") or []
        if len(p) >= 2 and p[-2] == "leaderstats":
            seen_any = True
            tree_made.setdefault(p[-1], []).append(".".join(p))
            if r.get("className") not in STAT_CLASSES:
                findings.append({"script": ".".join(p), "kind": "leaderstats-wrong-class", "line": None,
                                 "why": "the stat %s in the place is a %s: the player list shows only %s" % (
                                     p[-1], r.get("className"), ", ".join(STAT_CLASSES)),
                                 "fix": "make it an IntValue or NumberValue", "member": p[-1]})
        elif p and p[-1] == "leaderstats":
            seen_any = True
    if not seen_any:
        return {"findings": [], "made": {}, "unreadable": bad, "empty": True, "cannotSee": []}
    # uses: values set on the client, and stat names no leaderstats makes
    for src, sc in scripts:
        side = SX.side_of(src)
        lsv = _ls_vars(sc) | {v for v, d in _new_vars(sc).items() if d.get("name") == "leaderstats"}
        stat_vars = {}
        for k, t in enumerate(sc.toks):
            used = None
            if t.kind == "name" and (t.text == "leaderstats" and sc.is_(k - 1, ".", "op") or t.text in lsv
                                     and not sc.is_(k - 1, ".", "op") and not sc.is_(k + 1, "=", "op")):
                if sc.is_(k + 1, ".", "op") and sc.t(k + 2) is not None and sc.t(k + 2).kind == "name" \
                        and sc.t(k + 2).text not in STAT_MEMBERS and sc.t(k + 2).text[0].isupper() \
                        and not sc.is_(k + 3, "(", "op"):
                    used = (sc.t(k + 2).text, k + 2)
                elif sc.is_(k + 1, ":", "op") and sc.t(k + 2) is not None \
                        and sc.t(k + 2).text in ("WaitForChild", "FindFirstChild") and sc.t(k + 4) is not None \
                        and sc.t(k + 4).kind == "str":
                    used = (sc.t(k + 4).text, sc.match_paren(k + 3))
            elif t.kind == "str" and t.text == "leaderstats" and sc.is_(k + 1, ")", "op") and sc.is_(k + 2, ":", "op") \
                    and sc.t(k + 3) is not None and sc.t(k + 3).text in ("WaitForChild", "FindFirstChild") \
                    and sc.t(k + 5) is not None and sc.t(k + 5).kind == "str":
                used = (sc.t(k + 5).text, sc.match_paren(k + 4))
            if not used:
                continue
            name, end = used
            # local cash = ...leaderstats.Cash -> cash is a stat
            s = k
            while s > 0 and not sc.is_(s, "=", "op") and sc.toks[s].line == t.line:
                s -= 1
            if sc.is_(s, "=", "op") and sc.t(s - 1) is not None and sc.t(s - 1).kind == "name" \
                    and stmt_end(sc, s + 1) == end + 1:
                stat_vars[sc.t(s - 1).text] = name
            if name not in made and name not in tree_made:
                findings.append(SX._finding(sc, "stat-not-made", k, "the script uses the stat %s and no leaderstats in "
                                            "the scripts%s makes one of that name%s" % (
                                                name, " or the place" if tree is not None else "",
                                                " (some stats are named at run time, so it may be one)" if dynamic
                                                else ""), "make it in the server's leaderstats, or fix the name "
                                            "(names are case-sensitive)", member=name,
                                            severity="warn" if dynamic else None))
            if side == "client" and sc.is_(end + 1, ".", "op") and sc.is_(end + 2, "Value", "name") \
                    and sc.t(end + 3) is not None and sc.t(end + 3).text in ("=", "+=", "-=", "*=", "/="):
                findings.append(SX._finding(sc, "leaderstats-set-on-client", end + 2, "a %s sets the stat %s: the "
                                            "change shows only on this client, the server's value is unchanged and "
                                            "the save never sees it" % (src.get("className"), name),
                                            "change it on the server (the client asks over a RemoteEvent the server "
                                            "checks)", member=name))
        if side == "client":
            for k, t in enumerate(sc.toks):
                if t.kind == "name" and t.text in stat_vars and sc.is_(k + 1, ".", "op") \
                        and sc.is_(k + 2, "Value", "name") and sc.t(k + 3) is not None \
                        and sc.t(k + 3).text in ("=", "+=", "-=", "*=", "/=") and not sc.is_(k - 1, ".", "op"):
                    findings.append(SX._finding(sc, "leaderstats-set-on-client", k + 2, "a %s sets the stat %s: the "
                                                "change shows only on this client, the server's value is unchanged and "
                                                "the save never sees it" % (src.get("className"), stat_vars[t.text]),
                                                "change it on the server (the client asks over a RemoteEvent the "
                                                "server checks)", member=stat_vars[t.text]))
    return {"findings": findings, "made": {k: v[:10] for k, v in sorted(made.items())},
            "inPlace": {k: v[:10] for k, v in sorted(tree_made.items())}, "makers": makers[:50],
            "computedNames": dynamic, "statClasses": list(STAT_CLASSES), "unreadable": bad, "cannotSee": [
                "static: a stat is made when a script names it (.Name = \"Cash\") under a leaderstats it makes, or the "
                "place holds it under an instance named leaderstats; names from a table loop are computed and turn "
                "stat-not-made into a warning",
                "the player list's classes are read from Studio 0.748's own ServerLeaderstats core script"]}


# ---------------------------------------------------------------- rbx_screen_flow_map
SCREEN_CLASSES = ("ScreenGui",)
PANEL_CLASSES = ("Frame", "ScrollingFrame", "CanvasGroup", "ImageLabel")
BUTTON_SIGNALS = ("Activated", "MouseButton1Click", "MouseButton1Down", "MouseButton1Up", "MouseButton2Click",
                  "TouchTap")
GUI_ROOTS = ("PlayerGui", "StarterGui")


def screens_of(rows):
    """[{path, className, shownAtStart}] of every ScreenGui under StarterGui and each panel that is its direct child."""
    by = {tuple(r["path"]): r for r in rows}
    out = []
    for r in rows:
        p = r["path"]
        if not p or p[0] != "StarterGui":
            continue
        if r["className"] in SCREEN_CLASSES:
            out.append({"path": list(p), "className": r["className"],
                        "shownAtStart": (r.get("props") or {}).get("Enabled")})
        elif r["className"] in PANEL_CLASSES and len(p) >= 3 and (by.get(tuple(p[:-1])) or {}).get("className") \
                in SCREEN_CLASSES:
            out.append({"path": list(p), "className": r["className"],
                        "shownAtStart": (r.get("props") or {}).get("Visible")})
    return out


def _chain_path(sc, src, a, b, binds):
    """The instance path tokens a..b name: [names] from the place root when known (script, script.Parent,
    PlayerGui/StarterGui, a local bound to one), or [None, names...] when the root is unknown; None if a..b is not a
    lookup chain."""
    if a >= b:
        return None
    t = sc.toks[a]
    if t.kind != "name":
        return None
    j = a + 1
    if t.text == "script":
        path = list(src["path"]) if isinstance(src.get("path"), list) else SX._path(src).split(".")
    elif t.text in binds:
        path = list(binds[t.text])
    elif t.text == "game" and sc.is_(a + 1, ":", "op") and sc.is_(a + 2, "GetService", "name") \
            and sc.t(a + 4) is not None and sc.t(a + 4).kind == "str":
        path = [sc.t(a + 4).text]
        j = sc.match_paren(a + 3) + 1
    else:
        path = [None, t.text]
    while j < b:
        if sc.is_(j, ".", "op") and sc.t(j + 1) is not None and sc.t(j + 1).kind == "name":
            nm = sc.t(j + 1).text
            if nm == "Parent":
                path = path[:-1] if len(path) > (2 if path[0] is None else 1) else path
            elif nm == "LocalPlayer":
                path = ["@player"]
            else:
                path.append(nm)
            j += 2
        elif sc.is_(j, ":", "op") and sc.t(j + 1) is not None and sc.t(j + 1).text in (
                "WaitForChild", "FindFirstChild") and sc.is_(j + 2, "(", "op") and sc.t(j + 3) is not None \
                and sc.t(j + 3).kind == "str":
            path.append(sc.t(j + 3).text)
            j = sc.match_paren(j + 2) + 1
        else:
            return None
    # PlayerGui is StarterGui's copy for the player
    for i, nm in enumerate(path):
        if nm == "PlayerGui":
            return ["StarterGui"] + path[i + 1:]
    if path[:1] == ["@player"]:
        return [None] + path[1:]
    return path


def _chain_start(sc, j):
    """The first token of the lookup chain that ends at token j."""
    k = j
    while k > 0:
        t = sc.toks[k]
        if t.kind == "op" and t.text == ")":
            d, i = 0, k
            while i > 0:
                if sc.is_(i, ")", "op"):
                    d += 1
                elif sc.is_(i, "(", "op"):
                    d -= 1
                    if d == 0:
                        break
                i -= 1
            k = i - 1       # the method name
            continue
        if t.kind == "name" and k > 0 and sc.toks[k - 1].kind == "op" and sc.toks[k - 1].text in (".", ":"):
            k -= 2
            continue
        return k
    return k


def _gui_binds(sc, src):
    binds = {}
    for k, t in enumerate(sc.toks):
        if sc.is_(k, "=", "op") and sc.t(k - 1) is not None and sc.t(k - 1).kind == "name" \
                and not sc.is_(k - 2, ".", "op") and not sc.is_(k - 2, ",", "op"):
            e = stmt_end(sc, k + 1)
            p = _chain_path(sc, src, k + 1, e, binds)
            if p is not None and p[0] is not None or (p is not None and len(p) > 2):
                binds[sc.t(k - 1).text] = p
            elif p is not None and p[0] is None and len(p) == 2 and p[1] in GUI_ROOTS:
                binds[sc.t(k - 1).text] = ["StarterGui"]
    return binds


def _match_screen(path, screens, by_name):
    if path is None:
        return None
    if path[0] is not None:
        for s in screens:
            if s["path"] == path:
                return s
        if path[0] == "StarterGui":
            return None
    cands = by_name.get(path[-1]) or []
    return cands[0] if len(cands) == 1 else None


def screen_flow_map(sources, rows):
    scripts, bad = SX._scripts(sources)
    screens = screens_of(rows or [])
    if not screens:
        return {"findings": [], "screens": [], "unreadable": bad, "empty": True,
                "emptyWhy": "no ScreenGui under StarterGui in the place: there is no screen to map", "cannotSee": []}
    by_name = {}
    for s in screens:
        by_name.setdefault(s["path"][-1], []).append(s)
        s.update(openedBy=[], closedBy=[], toggledBy=[], setBy=[])
    unresolved, presses = [], {}
    for src, sc in scripts:
        binds = _gui_binds(sc, src)
        # button handlers and the functions they reach
        handlers = []
        for chain, k, fns in SX._connections(sc):
            sig = chain.replace(":", ".").rsplit(".", 1)[-1] if chain else ""
            if not fns:
                continue
            obj = None
            if sc.is_(k - 1, ":", "op") and sc.t(k - 2) is not None and sc.t(k - 2).text == sig and sc.is_(k - 3, ".",
                                                                                                         "op"):
                st = _chain_start(sc, k - 4)
                obj = _chain_path(sc, src, st, k - 3, binds)
            who = (".".join(x for x in obj if x) if obj else chain.rsplit(".", 1)[0]) or "?"
            handlers.append((sig, who, SA._reach(sc, fns), sc.toks[k].line))
        for k, t in enumerate(sc.toks):
            if t.kind != "name" or t.text not in ("Visible", "Enabled") or not sc.is_(k - 1, ".", "op") \
                    or not sc.is_(k + 1, "=", "op"):
                continue
            st = _chain_start(sc, k - 2)
            path = _chain_path(sc, src, st, k - 1, binds)
            scr = _match_screen(path, screens, by_name)
            wanted = "Enabled" if scr and scr["className"] in SCREEN_CLASSES else "Visible"
            if scr is None or t.text != wanted:
                if path is not None and len(unresolved) < 200 and scr is None:
                    unresolved.append({"script": sc.path, "line": t.line, "target": ".".join(x or "?" for x in path)})
                continue
            e = stmt_end(sc, k + 2)
            rhs = [x.text for x in sc.toks[k + 2:e]]
            how = "open" if rhs == ["true"] else "close" if rhs == ["false"] else \
                "toggle" if rhs[:1] == ["not"] else "set"
            trig = None
            for sig, who, reach, hl in handlers:
                if any(f.start < k <= (f.end or 0) for f in reach):
                    trig = {"by": "button" if sig in BUTTON_SIGNALS else "signal", "button" if sig in BUTTON_SIGNALS
                            else "source": who, "signal": sig, "handlerLine": hl}
                    if sig in BUTTON_SIGNALS:
                        break
            fn = SX._innermost_fn(sc, k)
            site = dict({"script": sc.path, "line": t.line}, **(trig or {"by": "script", "function": (
                fn.name or "(anonymous)") if fn else "(top level)"}))
            scr[{"open": "openedBy", "close": "closedBy", "toggle": "toggledBy", "set": "setBy"}[how]].append(site)
            if trig and trig["by"] == "button" and how in ("open", "toggle"):
                presses.setdefault((sc.path, trig["button"], trig["handlerLine"]), []).append((scr, site))
    findings = []
    for s in screens:
        p = ".".join(s["path"])
        opened = s["openedBy"] or s["toggledBy"] or s["setBy"]
        closed = s["closedBy"] or s["toggledBy"] or s["setBy"]
        if s["shownAtStart"] is False and not opened:
            findings.append({"script": p, "kind": "screen-never-opened", "line": None, "severity": "warn",
                             "why": "%s %s starts hidden and no script sets its %s true: nothing in the scripts read "
                                    "opens it" % (s["className"], s["path"][-1], "Enabled" if s["className"] in
                                                  SCREEN_CLASSES else "Visible"),
                             "fix": "open it from the button or event meant to, or delete it if it is left over"})
        if s["shownAtStart"] is False and s["openedBy"] and not closed:
            findings.append({"script": p, "kind": "screen-never-closed", "line": None, "severity": "warn",
                             "why": "%s %s is opened (%s line %s) and nothing sets it back: once open it stays over "
                                    "the game" % (s["className"], s["path"][-1], s["openedBy"][0]["script"],
                                                  s["openedBy"][0]["line"]),
                             "fix": "give it a close button (or close it when the next screen opens)"})
    for (spath, button, hl), opened in presses.items():
        uniq = []
        for scr, site in opened:
            if scr not in uniq:
                uniq.append(scr)
        for i, x in enumerate(uniq):
            for y in uniq[i + 1:]:
                if x["path"][:len(y["path"])] == y["path"] or y["path"][:len(x["path"])] == x["path"]:
                    continue
                findings.append({"script": spath, "kind": "screens-opened-together", "line": hl, "severity": "warn",
                                 "button": button, "member": "%s+%s" % (".".join(x["path"]), ".".join(y["path"])),
                                 "why": "the %s handler opens both %s and %s: two screens shown at once, one over "
                                        "the other" % (button, ".".join(x["path"]), ".".join(y["path"])),
                                 "fix": "close the one this button replaces, or nest one inside the other"})
    out = []
    for s in screens:
        out.append({k: s[k] for k in ("path", "className", "shownAtStart", "openedBy", "closedBy", "toggledBy", "setBy")})
        out[-1]["path"] = ".".join(s["path"])
    return {"findings": findings, "screens": out, "unresolved": unresolved, "unreadable": bad, "cannotSee": [
        "static: a screen is matched by the path a script names (script.Parent, PlayerGui:WaitForChild(\"X\"), a local "
        "bound to one) or, when the root is unknown, by a name only one screen has; a screen reached through a table "
        "or a module's function is not",
        "a screen opened by a tween, a UIPageLayout or a module that sets Visible on its argument is not seen"]}


# ---------------------------------------------------------------- rbx_input_map
GAMEPAD_PREFIX = ("Button", "DPad", "Thumbstick")


def _input_kind(item):
    """'gamepad', 'touch', 'mouse' or 'keyboard' for an input name (KeyCode.X or UserInputType.X)."""
    typ, _s, name = item.partition(".")
    if typ == "KeyCode":
        return "gamepad" if name.startswith(GAMEPAD_PREFIX) else "keyboard"
    if name.startswith("Gamepad"):
        return "gamepad"
    if name == "Touch":
        return "touch"
    if name.startswith("Mouse"):
        return "mouse"
    if name == "Keyboard":
        return "keyboard"
    return "other"


def _enum_items(sc, a, b):
    """['KeyCode.E', 'UserInputType.Touch'] named as Enum.KeyCode.X / Enum.UserInputType.X in tokens a..b."""
    out = []
    for k in range(a, b):
        if sc.is_(k, "Enum", "name") and sc.is_(k + 1, ".", "op") and sc.t(k + 2) is not None \
                and sc.t(k + 2).text in ("KeyCode", "UserInputType") and sc.is_(k + 3, ".", "op") \
                and sc.t(k + 4) is not None and sc.t(k + 4).kind == "name":
            out.append("%s.%s" % (sc.t(k + 2).text, sc.t(k + 4).text))
    return out


def input_map(sources, bindings=None):
    """bindings: [{path, action, keyCode}] of the place's InputBinding instances, or None when the place was not read."""
    scripts, bad = SX._scripts(sources)
    actions = []
    for src, sc in scripts:
        for k, nm in method_calls(sc, ("BindAction", "BindActionAtPriority")):
            args, _c = top_args(sc, k + 1)
            if len(args) < 3:
                continue
            first = 4 if nm == "BindActionAtPriority" else 3
            name_parts = key_parts(sc, *args[0])
            name = "".join(p["text"] for p in name_parts) if all(p["kind"] == "literal" for p in name_parts) \
                else sc.text(*args[0])
            touch_arg = sc.text(*args[2])
            items = [x for s in args[first:] for x in _enum_items(sc, *s)]
            unread = [sc.text(*s) for s in args[first:] if not _enum_items(sc, *s)]
            actions.append({"action": name, "via": "ContextActionService:%s" % nm, "script": sc.path,
                            "line": sc.toks[k].line, "inputs": items, "unreadInputs": unread[:5],
                            "touchButton": touch_arg == "true", "_id": ("cas", name), "_sc": sc, "_k": k})
        uis = service_vars(sc, "UserInputService")
        for chain, k, fns in SX._connections(sc):
            parts = re.split(r"[.:]", chain) if chain else []
            if len(parts) < 2 or parts[-1] not in ("InputBegan", "InputEnded", "InputChanged") or parts[0] not in uis:
                continue
            for fn in fns:
                a, b = SX._body(sc, fn)
                groups = {}
                for x in range(a, b):
                    items = _enum_items(sc, x, x + 1)
                    if not items:
                        continue
                    br_line, key = None, None
                    for nd, br in sc.containers(x):
                        if nd.kind == "if":
                            for b2 in nd.branches:
                                if b2.cond and b2.cond[0] <= x < b2.cond[1]:
                                    key = (nd.start, b2.cond[0])
                                    br_line = sc.toks[b2.cond[0]].line
                    key = key or ("handler", fn.start)
                    g = groups.setdefault(key, {"line": br_line or sc.toks[fn.start].line, "inputs": [], "k": x})
                    g["inputs"] += items
                for key, g in sorted(groups.items(), key=lambda kv: kv[1]["line"]):
                    actions.append({"action": "%s line %d" % (parts[-1], g["line"]),
                                    "via": "UserInputService.%s" % parts[-1], "script": sc.path, "line": g["line"],
                                    "inputs": sorted(set(g["inputs"])), "touchButton": False, "_id": ("uis", sc.path),
                                    "_sc": sc, "_k": g["k"]})
    for b in bindings or []:
        actions.append({"action": b["action"], "via": "InputBinding", "script": b["path"], "line": None,
                        "inputs": ["KeyCode.%s" % b["keyCode"]] if b.get("keyCode") and b["keyCode"] != "Unknown"
                        else [], "touchButton": False, "_id": ("binding", b["action"])})
    merged = {}
    for a in actions:
        if a["via"] == "InputBinding":
            m = merged.get(a["_id"])
            if m:
                m["inputs"] = sorted(set(m["inputs"] + a["inputs"]))
                m["bindings"].append(a["script"])
                continue
            a["bindings"] = [a["script"]]
            a["script"] = a["action"]
            merged[a["_id"]] = a
    actions = [a for a in actions if a["via"] != "InputBinding"] + list(merged.values())
    if not actions:
        return {"findings": [], "actions": [], "unreadable": bad, "empty": True,
                "emptyWhy": "no BindAction, UserInputService input handler comparing a KeyCode or UserInputType, or "
                            "InputBinding was found: no input was mapped, which is not clean", "cannotSee": []}
    findings, by_input = [], {}
    for a in actions:
        kinds = {_input_kind(i) for i in a["inputs"]}
        a["gamepad"] = "gamepad" in kinds
        a["touch"] = "touch" in kinds or a["touchButton"]
        for i in a["inputs"]:
            if _input_kind(i) in ("keyboard", "gamepad"):
                by_input.setdefault(i, []).append(a)

        def put(kind, why, fix, sev):
            row = {"script": a["script"], "kind": kind, "line": a["line"], "action": a["action"], "why": why, "fix": fix,
                   "severity": sev, "member": a["action"]}
            if a.get("_sc") is not None and a["line"]:
                row["text"] = a["_sc"].line_text(a["line"])
            findings.append(row)
        if a["inputs"] and not a["gamepad"] and kinds & {"keyboard", "mouse"}:
            put("input-no-gamepad", "the action %s takes %s and no gamepad input: a controller player cannot do it"
                % (a["action"], ", ".join(a["inputs"][:4])), "bind a gamepad button too (Enum.KeyCode.ButtonX, "
                "ButtonY, DPad...), in the same BindAction or comparison", "warn")
        if a["inputs"] and not a["touch"] and a["via"] != "InputBinding" and kinds & {"keyboard", "gamepad", "mouse"}:
            put("input-no-touch", "the action %s has no touch route (no touch button, no UserInputType.Touch): a phone "
                "player cannot do it unless a GUI button does it" % a["action"], "pass true for BindAction's "
                "createTouchButton, or give it a GuiButton", "info")
    for i, acts in sorted(by_input.items()):
        ids = []
        for a in acts:
            if a["_id"] not in [x["_id"] for x in ids]:
                ids.append(a)
        if len(ids) > 1:
            names = ["%s (%s)" % (x["action"], x["script"]) for x in ids]
            for x in ids[1:]:
                findings.append({"script": x["script"], "kind": "input-bound-twice", "line": x["line"],
                                 "action": x["action"], "member": i, "severity": "warn",
                                 "why": "%s is bound by %d actions: %s - which one runs depends on bind order and "
                                        "priority" % (i, len(ids), "; ".join(names[:4])),
                                 "fix": "give each action its own input, or bind them under one ContextActionService "
                                        "action that decides"})
    out = [{k: v for k, v in a.items() if not k.startswith("_")} for a in actions]
    return {"findings": findings, "actions": out[:500], "inputs": {i: len(v) for i, v in sorted(by_input.items())},
            "bindingsRead": bindings is not None, "unreadable": bad, "cannotSee": [
                "static: an input is read where a script names Enum.KeyCode.X or Enum.UserInputType.X in BindAction's "
                "arguments or in an input handler's condition; inputs held in a table or a settings module are named "
                "in unreadInputs, not followed",
                "which action wins a shared input at run time (ContextActionService's stack and priorities, "
                "gameProcessedEvent) is not judged; rbx_controller_audit's play half reads the bound actions in a "
                "running client"]}
