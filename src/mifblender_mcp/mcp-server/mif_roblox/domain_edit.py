# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox Studio: edits across many scripts at once, dry run first, one undo step, every write read back.

    rbx_script_replace  find and replace (plain text or a Lua pattern) over every script under a root: a dry run lists
                        each line it would change; apply checks every new source compiles before the first write, keeps
                        a record of every script before and after (replace_log), then writes each changed script through
                        rbx_script_write with the sha256 its read answered; a failed write puts back what was written,
                        and revert=<id> undoes an apply - Studio's own undo does not reach script editor writes (RB3089)

The scripts are read by the plugin's script_scan op; the writes are rbx_script_write's, so the package, open-tab and
sha256 rules are that tool's. No plugin change. NEVER RAISE.
"""
import functools
import hashlib
import re
from typing import Any

from mif_roblox import values as V

__all__ = []

MAX_CHANGED = 500          # scripts one apply may write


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


# ---------------------------------------------------------------- Lua patterns, as Python regular expressions
LUA_CLASSES = {"a": "A-Za-z", "d": "0-9", "l": "a-z", "s": " \\t\\n\\r\\f\\v", "u": "A-Z", "w": "A-Za-z0-9",
               "x": "A-Fa-f0-9", "p": "!-/:-@\\[-`{-~", "c": "\\x00-\\x1f\\x7f"}


def lua_pattern(pat):
    """(compiled regex, None) for a Lua pattern, or (None, why). Classes %a %d %l %s %u %w %x %p %c and their
    upper-case complements, sets [...] with them, anchors, . and the quantifiers * + ? and - (lazy). %b and %f are not
    translated and are refused by name."""
    out, i, n = [], 0, len(pat)
    while i < n:
        c = pat[i]
        if c == "%":
            if i + 1 >= n:
                return None, "the pattern ends in a lone %"
            d = pat[i + 1]
            if d in "bf":
                return None, "%%%s is a Lua pattern item this tool does not translate; use plain text or a simpler pattern" % d
            if d.lower() in LUA_CLASSES:
                cls = LUA_CLASSES[d.lower()]
                out.append("[%s%s]" % ("^" if d.isupper() else "", cls))
            elif d.isdigit():
                out.append("\\" + d)
            else:
                out.append(re.escape(d))
            i += 2
        elif c == "[":
            j, body = i + 1, []
            if j < n and pat[j] == "^":
                body.append("^")
                j += 1
            first = True
            while j < n and (pat[j] != "]" or first):
                first = False
                if pat[j] == "%" and j + 1 < n:
                    d = pat[j + 1]
                    if d.lower() in LUA_CLASSES:
                        if d.isupper():
                            return None, "a complemented class (%%%s) inside a set is not translated" % d
                        body.append(LUA_CLASSES[d])
                    else:
                        body.append(re.escape(d))
                    j += 2
                    continue
                body.append({"\\": "\\\\", "]": "\\]", "[": "\\["}.get(pat[j], pat[j]))
                j += 1
            if j >= n:
                return None, "a [ set with no closing ]"
            out.append("[%s]" % "".join(body))
            i = j + 1
        elif c == "-":
            if not out:
                out.append("\\-")
            else:
                out.append("*?")
            i += 1
        elif c in "*+?":
            out.append(c)
            i += 1
        elif c == "^" and i == 0:
            out.append("^")
            i += 1
        elif c == "$" and i == n - 1:
            out.append(r"\Z")           # Lua's $ is the end of the subject
            i += 1
        elif c == ".":
            out.append(".")
            i += 1
        elif c in "()":
            out.append(c)
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    try:
        return re.compile("".join(out)), None        # no re.M: Lua's ^ and $ anchor the whole subject
    except re.error as exc:
        return None, "the pattern does not translate to a valid expression: %s" % exc


def lua_replacement(rep):
    """A Lua gsub replacement (%1..%9, %0 the whole match, %% a percent) as a Python re replacement, or (None, why)."""
    out, i = [], 0
    while i < len(rep):
        c = rep[i]
        if c == "%":
            if i + 1 >= len(rep):
                return None, "the replacement ends in a lone %"
            d = rep[i + 1]
            if d.isdigit():
                out.append("\\g<%s>" % d)
            elif d == "%":
                out.append("%")
            else:
                return None, "%%%s in a replacement: only %%0-%%9 and %%%% are meaningful" % d
            i += 2
        else:
            out.append("\\\\" if c == "\\" else c)
            i += 1
    return "".join(out), None


def plan(sources, find, replace, pattern=False, whole_word=False, limit_lines=400):
    """([changed {path, sha256, source, newSource, count, lines}], None) or (None, why): what a replace would write."""
    if pattern:
        rx, why = lua_pattern(find)
        if rx is None:
            return None, why
        rep, why = lua_replacement(replace)
        if rep is None:
            return None, why
    else:
        word = re.compile(r"[A-Za-z0-9_]")
        # the word rule holds on a side only where find itself starts or ends with a letter, digit or _
        lead = r"(?<![A-Za-z0-9_])" if whole_word and word.match(find[0]) else ""
        tail = r"(?![A-Za-z0-9_])" if whole_word and word.match(find[-1]) else ""
        rx = re.compile(lead + re.escape(find) + tail)
        rep = replace.replace("\\", "\\\\")
    changed = []
    for s in sources:
        src = s.get("source")
        if not isinstance(src, str):
            continue
        new, count = rx.subn(rep, src)
        if not count or new == src:
            continue
        old_lines, new_lines = src.split("\n"), new.split("\n")
        rows = []
        if len(old_lines) == len(new_lines):
            for i, (a, b) in enumerate(zip(old_lines, new_lines), 1):
                if a != b and len(rows) < limit_lines:
                    rows.append({"line": i, "was": a.strip()[:200], "now": b.strip()[:200]})
        else:
            rows.append({"line": None, "note": "the replacement changes the line count (%d to %d lines)"
                                               % (len(old_lines), len(new_lines))})
        changed.append({"path": list(s["path"]), "className": s.get("className"), "sha256": _sha(src),
                        "source": src, "newSource": new, "count": count, "lines": rows})
    return changed, None


def _log_dir():
    import os
    from mif_roblox import daemon as D
    d = os.path.join(D.home(), "replace_log")
    os.makedirs(d, exist_ok=True)
    return d


def _write_record(rec):
    """Write a replace's record (every script's source before and after) and read it back; -> path or raises."""
    import json
    import os
    path = os.path.join(_log_dir(), "%s.json" % rec["id"])
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
    with open(path, encoding="utf-8") as fh:
        back = json.load(fh)
    if [x["sha256After"] for x in back["scripts"]] != [x["sha256After"] for x in rec["scripts"]]:
        raise OSError("the replace record %s reads back different" % path)
    return path


def _read_record(rid):
    import json
    import os
    if not (isinstance(rid, str) and re.fullmatch(r"[0-9a-f]{16}", rid)):
        return None, "revert is the 16-hex id an apply answered (revertId)"
    path = os.path.join(_log_dir(), "%s.json" % rid)
    if not os.path.isfile(path):
        return None, "no replace record %s in %s" % (rid, _log_dir())
    with open(path, encoding="utf-8") as fh:
        return json.load(fh), None


def _restore(rows):
    """Write each row's before-source back where the script still holds what the replace wrote (expect_sha256 the
    after-sha); -> (restored, skipped)."""
    T = _T()
    restored, skipped = [], []
    for x in rows:
        w = T.rbx_script_write(x["path"], x["before"], expect_sha256=x["sha256After"])
        if w.get("ok"):
            restored.append({"path": V.join_path(x["path"]), "sha256": w.get("sha256")})
        else:
            skipped.append({"path": V.join_path(x["path"]), "why": w.get("refusedRule") or w.get("error"),
                            "sha256Now": w.get("sha256")})
    return restored, skipped


@_tool
def rbx_script_replace(find: str = None, replace: str = None, root: Any = "game", pattern: bool = False,
                       whole_word: bool = False, dry_run: bool = True, max_scripts: int = 5000,
                       revert: str = None) -> dict:
    "Roblox Studio: find and replace across every script under root (default the whole game) in the connected Studio, and revert it. find is plain text, or with pattern true a Lua pattern (classes %a %d %l %s %u %w %x %p %c and their complements, sets, anchors on the whole script, . * + ? and lazy -; %b and %f are refused by name) whose replace may use %0-%9 and %%; whole_word true (plain text only) matches find only where no letter, digit or _ touches it, on each side where find itself begins or ends with one. dry_run true (the default) writes nothing and answers changes: per script its path, className, sha256 as read, count of replacements and each changed line with was and now (a change of line count is said instead). dry_run false applies: every new source is first checked to compile (luau_syntax, the check rbx_script_write runs; one that fails refuses the whole apply unsent, naming the script and line), then a record of every script's source before and after is written to the bridge's replace_log folder and read back, then each script is written through rbx_script_write with expect_sha256 set to the sha256 this call's read answered - so a script edited in between is refused sha-mismatch and never overwritten - and read back by sha256. When a write fails, the scripts already written are put back (each only while it still holds what was written) and the answer names the one that failed (restored, skipped). STUDIO'S UNDO DOES NOT REACH THESE WRITES: a script editor write is not a ChangeHistory step on Studio 0.748 (measured: rbx_undo after it undid the step before), so the undo of an apply is revert: revert, the revertId an apply answered, writes each script's source from before the apply back while it still holds what the apply wrote, and lists any script changed since under skipped (find and replace are not needed then). One apply writes at most 500 scripts and max_scripts (1-20000, default 5000) caps how many are read; a cut-short read refuses an apply. written lists each script with sha256Before and sha256 read back. A run that reads no scripts fails; a find that matches nothing answers ok true with changes empty and matched 0. Writes need the panel's write mode (scratch mode allows Workspace.MifScratch only, as rbx_script_write)."
    import time
    T = _T()
    if revert is not None:
        if find is not None or replace is not None:
            return _no("revert takes only the revertId: find and replace are what the apply already did")
        rec, why = _read_record(revert)
        if rec is None:
            return _no(why)
        restored, skipped = _restore(rec["scripts"])
        return {"ok": not skipped, "ran": True, "revert": revert, "restored": restored, "skipped": skipped,
                **({"error": "%d script(s) changed since the apply and were left as they are: %s"
                             % (len(skipped), ", ".join(x["path"] for x in skipped[:8]))} if skipped else {})}
    if not isinstance(find, str) or not find:
        return _no("find is the text (or Lua pattern) to look for, a non-empty string")
    if not isinstance(replace, str):
        return _no("replace is a string (empty to delete what find matches)")
    for k, v in (("pattern", pattern), ("whole_word", whole_word), ("dry_run", dry_run)):
        if not isinstance(v, bool):
            return _no("%s is true or false" % k)
    if pattern and whole_word:
        return _no("whole_word is for plain text; with pattern true, write the word boundary into the pattern (%f is not "
                   "translated: use [^%w_] around it)")
    if not isinstance(max_scripts, int) or isinstance(max_scripts, bool) or not 1 <= max_scripts <= 20000:
        return _no("max_scripts is 1-20000")
    if pattern:
        rx, why = lua_pattern(find)
        if rx is None:
            return _no(why, refusedRule="pattern")
        _r, why = lua_replacement(replace)
        if why:
            return _no(why, refusedRule="pattern")
    parts = [] if root in ("game", None) else V.split_path(root)
    if parts is None:
        return T._target(root, "root")[1]
    scan = T._rbx("script_scan", root=parts)
    if not scan.get("ok"):
        return scan
    sources = [s for s in scan.get("sources") or [] if isinstance(s, dict) and isinstance(s.get("source"), str)]
    if not sources:
        return _no("no scripts were read under %s: nothing was searched, which is not a clean answer"
                   % (V.join_path(parts) or "game"), ran=True)
    truncated = bool(scan.get("truncated")) or len(sources) > max_scripts
    sources = sources[:max_scripts]
    changed, why = plan(sources, find, replace, pattern=pattern, whole_word=whole_word)
    if changed is None:
        return _no(why, refusedRule="pattern")
    out = {"ran": True, "dryRun": dry_run, "scanned": len(sources), "truncated": truncated,
           "matched": sum(c["count"] for c in changed), "scripts": len(changed),
           "changes": [{"path": V.join_path(c["path"]), "className": c["className"], "sha256": c["sha256"],
                        "count": c["count"], "lines": c["lines"]} for c in changed]}
    if dry_run or not changed:
        out["ok"] = True
        if truncated:
            out["note"] = ("the script read was cut short (truncated): scripts past it were not searched; narrow root "
                           "to reach them")
        return out
    if truncated:
        return dict(out, ok=False, refusedRule="truncated",
                    error="the script read was cut short, so an apply would change only part of the place: narrow root "
                          "and apply each part")
    if len(changed) > MAX_CHANGED:
        return dict(out, ok=False, refusedRule="budget",
                    error="%d scripts would change; one apply writes at most %d: narrow root" % (len(changed), MAX_CHANGED))
    from mif_roblox import luau_syntax
    for c in changed:
        bad = luau_syntax.refusal(V.join_path(c["path"]), c["newSource"])
        if bad:
            return dict(out, ok=False, ran=True, refusedRule="syntax", script=V.join_path(c["path"]),
                        line=bad.get("line"), message=bad.get("message"),
                        error="the replace would leave %s not compiling (line %s: %s); nothing was written"
                              % (V.join_path(c["path"]), bad.get("line"), bad.get("message")))
    rid = hashlib.sha256(("%s|%s|%s|%r" % (time.time(), find, replace, [c["sha256"] for c in changed]))
                         .encode("utf-8")).hexdigest()[:16]
    rec = {"id": rid, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "find": find, "replace": replace, "pattern": pattern,
           "scripts": [{"path": c["path"], "before": c["source"], "sha256Before": c["sha256"],
                        "after": c["newSource"], "sha256After": _sha(c["newSource"])} for c in changed]}
    try:
        record = _write_record(rec)
    except Exception as exc:  # noqa: BLE001 - no record, no apply: it is the only way back
        return dict(out, ok=False, error="the replace record could not be written (%s: %s), so nothing was written: "
                                         "without it the apply could not be reverted" % (type(exc).__name__, exc))
    written = []
    for c, row in zip(changed, rec["scripts"]):
        w = T.rbx_script_write(c["path"], c["newSource"], expect_sha256=c["sha256"])
        if not w.get("ok"):
            restored, skipped = _restore([r for r in rec["scripts"] if V.join_path(r["path"]) in
                                          {x["path"] for x in written}])
            return dict(out, ok=False, failedAt=V.join_path(c["path"]), write=w, written=written, restored=restored,
                        skipped=skipped, revertId=rid, record=record,
                        error="writing %s failed (%s); the %d script(s) written before it were %s"
                              % (V.join_path(c["path"]), w.get("refusedRule") or w.get("error"), len(written),
                                 "put back" if not skipped else "put back except %d changed since (skipped)"
                                 % len(skipped)))
        written.append({"path": V.join_path(c["path"]), "sha256Before": w.get("sha256Before"), "sha256": w.get("sha256"),
                        "verified": w.get("verified")})
    out.update(ok=all(x["verified"] for x in written), written=written, verified=all(x["verified"] for x in written),
               revertId=rid, record=record,
               undo="rbx_script_replace(revert=%r): Studio's undo does not reach script editor writes" % rid)
    return out
