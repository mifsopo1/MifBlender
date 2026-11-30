# Copyright 2026 Mifsopo. All Rights Reserved.
"""Every write MifBridge sends to UEFN, journaled with its before and after value, and reverted on request
(uefn_journal, uefn_revert; spec 1.5 wave 1 batch D, 2026-11-29).

WHERE THE DATA LIVES. One JSONL file, <state dir>/journal.jsonl (backend.state_dir(): %LOCALAPPDATA%/MifBridge/uefn),
owned by this module and written only here. One line per write, per mark, appended; nothing is rewritten in place, so a
crash costs at most the line being written (a line that does not parse is skipped and counted). Clearing renames the
file to journal-cleared-<stamp>.jsonl beside it; nothing is deleted.

WHO CALLS WHAT. Every write MifBridge sends passes one of three host choke points in backend.py, and each journals:
    Backend.call_catalog   uefn_call: a catalog write tool by full name           -> record_call()
    Backend.run            the typed writes (move, place, option, Verse setting, property, binding, delete, Verse
                           file, prefab)                                           -> record_typed()
    Backend.run_steps      the step ops (wire_devices, entity, components, prefab, ui_build, the Verse edits): the
                           transport is wrapped in JournalingCalls, which journals each write step
While one of them journals, the ops it runs underneath (its before-read, and over Epic's MCP the steps a typed op is made
of) are QUIET (a thread-local depth), so a write is journaled once, at the level the caller asked for.

THE BEFORE VALUE (the hot path: at most one extra read per write, none where nothing can be read back):
    a catalog write with a getter (34 of 456 in 43.10)  the getter, read before the write; revert = the same tool with
                                                         the getter's answer as its arguments, validated against the
                                                         tool's own schema (a value that does not validate makes the
                                                         entry not revertible, by the validator's message)
    INVERSE (a few writes on the target route)           SetClassicDeviceOption, SetDeviceProperty: the option row or
                                                         the Verse setting read before; Add/RemoveEventBinding: the
                                                         target's binding list (a write that changed nothing is not
                                                         revertible); AddTag/RemoveTag: HasTag; PlaceDevice,
                                                         AddToSceneFromAsset, CreateEntity, AddComponent: nothing to
                                                         read - the revert removes what the answer names, which needs
                                                         confirm
    TYPED (the listener's typed write ops)               the read the op itself is built on: the actor's transform, the
                                                         option row, the Verse setting, the property, the binding list
    everything else                                       journaled as not revertible, with the reason by name
The after value is the read-back the write already does (the listener's readback, the typed op's readback), or for a
step the tool's own answer - the step op reads its result back itself.

REVERT. Newest first, each an ordinary write through Backend.call_catalog or Backend.run, so the write mode, the confirm
rule and the catalog gate hold exactly as for any write, and the revert is journaled too (revertOf), so it can itself be
reverted. Before sending, the object is read and must still hold the entry's after value (changedSince, refused unless
force); after sending, the before value is read back (restored). A revert that removes something needs
confirm="revert". An entry journaled against another catalog build is refused (catalogMismatch). A batch holding an
entry that is not revertible is refused whole, by entry, before anything is sent.

What a revert does NOT restore: anything the journal did not record (a person's own edits in UEFN), a value a getter
answers as inherited (a material parameter's effective value is written back as an override), and anything outside
the level's state (a saved package, a Verse file - uefn_verse_edit keeps a backup and names the restore).
"""
import datetime
import json
import os
import threading
import time

from . import steps as S
from .listener import mifbridge_uefn_catalog as CAT

FILE_NAME = "journal.jsonl"
VALUE_LIMIT = 65536          # characters of JSON per journaled value; a longer one is kept as its size, not revertible
CLEAR_CONFIRM = "clear"
REVERT_CONFIRM = "revert"
# A refusal or a transport error before the line left the host: nothing reached UEFN, so nothing is journaled.
NOTHING_SENT = {"refused", "gate", "drift", "down", "not_installed", "port_taken", "bad_token", "too_large",
                "epic_mcp_off"}
# Writes that change no level state the journal could put back; journaled not at all, with the reason here.
NOT_JOURNALED = {
    S.VERSE + ".BuildAll": "BuildAll compiles the project's Verse; it changes no level state",
}
# Typed listener ops that are not editor writes at all (a PNG on disk; a game client started or stopped).
NOT_EDITOR_WRITES = {"capture", "session_start", "session_end", "session_join", "session_status", "ping", "log",
                     "describe_toolsets", "catalog_reload"}
ROUTE_WHY = {
    "target": "%s changes the object it names, and UEFN answers no before value of it that a write takes back (the "
              "listener reads that something changed, not a value to replay)",
    "result": "%s makes something new, and the journal holds no tool that removes what it makes",
    "asset": "%s acts on content paths; only their existence is read, not a state to put back (a Verse file is "
             "restored from uefn_verse_edit's backup)",
    "state": "%s's before is a read of its effect in its own family, not arguments the write takes back",
    "none": "UEFN offers nothing to read %s's state through",
}

_LOCAL = threading.local()


def quiet():
    return getattr(_LOCAL, "depth", 0) > 0


class _Quiet:
    def __enter__(self):
        _LOCAL.depth = getattr(_LOCAL, "depth", 0) + 1

    def __exit__(self, *exc):
        _LOCAL.depth -= 1


def _ctx():
    return getattr(_LOCAL, "ctx", None) or {}


class NotRevertible(Exception):
    pass


class ReadFailed(Exception):
    pass


# ---------------------------------------------------------------- the file
def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _keep(v):
    """A value as journaled: itself, or {"tooLarge": chars} past VALUE_LIMIT."""
    try:
        text = json.dumps(v, default=str)
    except (TypeError, ValueError):
        return {"unserializable": type(v).__name__}
    return v if len(text) <= VALUE_LIMIT else {"tooLarge": len(text)}


def _too_large(v):
    return isinstance(v, dict) and set(v) == {"tooLarge"}


class Journal:
    """The journal file: append, read, mark, clear. ids are 1, 2, 3 ... in file order, read from the last line."""
    _lock = threading.Lock()

    def __init__(self, folder):
        self.folder = folder
        self.path = os.path.join(folder, FILE_NAME)

    def _last_id(self):
        try:
            with open(self.path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 262144))
                tail = fh.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return 0
        for line in reversed(tail):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("id"), int):
                return row["id"]
        return 0

    def append(self, row):
        """Write one line; answers the id, or raises OSError (the caller reports it, the write's answer stands)."""
        with self._lock:
            os.makedirs(self.folder, exist_ok=True)
            row = dict(row, id=self._last_id() + 1, at=row.get("at") or _now())
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row, default=str, sort_keys=True) + "\n")
            return row["id"]

    def rows(self):
        """(rows, lines that did not parse)."""
        out, bad = [], 0
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        bad += 1
                        continue
                    if isinstance(row, dict) and isinstance(row.get("id"), int):
                        out.append(row)
                    else:
                        bad += 1
        except OSError:
            pass
        return out, bad

    def size(self):
        try:
            return os.path.getsize(self.path)
        except OSError:
            return 0


def reverted_by(rows):
    """{entry id: the id of the ok write that reverted it and is not itself reverted}. A revert that was reverted (a
    redo) puts its entry back in effect, so that entry counts as not reverted again."""
    by = {}
    for r in rows:
        if r.get("revertOf") and r.get("ok"):
            by.setdefault(r["revertOf"], []).append(r["id"])
    memo = {}

    def active(i, depth=0):
        if i in memo:
            return memo[i]
        memo[i] = None
        if depth < 200:
            memo[i] = next((x for x in reversed(by.get(i, [])) if active(x, depth + 1) is None), None)
        return memo[i]

    return {i: active(i) for i in list(by) if active(i) is not None}


def _write(journal, row):
    """Append a write entry; the reply's journal field. A file error never fails the write."""
    ctx = _ctx()
    if ctx.get("revertOf"):
        row["revertOf"] = ctx["revertOf"]
    if ctx.get("group"):
        row["group"] = ctx["group"]
    row["catalog"] = CAT.load().get("uefn")
    try:
        n = journal.append(row)
    except OSError as e:
        return {"journaled": None, "error": "the journal could not be written (%s); the write's answer stands" % e}
    out = {"journaled": n, "revertible": bool(row.get("revert"))}
    if not row.get("revert"):
        out["notRevertible"] = row.get("notRevertible")
    return out


# ---------------------------------------------------------------- reading through either level
class Readers:
    """read(full, args) -> a catalog read's value; op(op, args) -> a typed op's flattened answer. Each raises
    ReadFailed when the read did not answer."""

    def __init__(self, read=None, op=None):
        self._read, self._op = read, op

    def read(self, full, args):
        if self._read is None:
            raise ReadFailed("no catalog read on this transport")
        return self._read(full, args)

    def op(self, op, args):
        if self._op is None:
            raise ReadFailed("%s is a listener op, and this transport has none" % op)
        return self._op(op, args)


def backend_readers(backend):
    def read(full, args):
        with _Quiet():
            res = backend._run_raw("call", {"tool": full, "args": args})
        if not res.get("ok") or "value" not in res:
            raise ReadFailed("%s: %s" % (full, res.get("refused") or res.get("error") or "no value"))
        return res["value"]

    def op(name, args):
        with _Quiet():
            res = backend._run_raw(name, args)
        if not res.get("ok"):
            raise ReadFailed("%s: %s" % (name, res.get("refused") or res.get("error") or "not ok"))
        return res

    return Readers(read, op)


def transport_readers(T):
    def read(full, args):
        try:
            return T.read(full, args)
        except S.StepError as e:
            raise ReadFailed(str(e))

    def op(name, args):
        try:
            res = T.typed(name, args)
        except S.StepError as e:
            raise ReadFailed(str(e))
        if not res.get("ok", True):
            raise ReadFailed("%s: not ok" % name)
        return res

    return Readers(read, op if hasattr(T, "typed") else None)


def _gone(R, full, args):
    try:
        R.read(full, args)
        return False
    except ReadFailed:
        return True


# ---------------------------------------------------------------- catalog writes: before, revert, holds, restored
def _tools():
    return CAT.load()["tools"]


def _getter_parts(row, args):
    getter = row.get("getter")
    gschema = _tools()[getter]["inputSchema"]
    gargs = {k: v for k, v in args.items() if k in ((gschema or {}).get("properties") or {})}
    return getter, gschema, gargs


def _project(value, schema):
    """value cut to the keys schema declares (a getter answers more than its setter takes)."""
    props = (schema or {}).get("properties") if isinstance(schema, dict) else None
    if isinstance(value, dict) and isinstance(props, dict):
        return {k: _project(v, props[k]) for k, v in value.items() if k in props}
    return value


def revert_from_getter(row, args, before):
    """The write's arguments that put the getter's before answer back, validated against the write's schema; raises
    NotRevertible naming what could not be built."""
    _getter, gschema, gargs = _getter_parts(row, args)
    props = (row.get("inputSchema") or {}).get("properties") or {}
    out = dict(gargs)
    sent = {k: v for k, v in args.items() if k not in gargs}
    if not sent:
        raise NotRevertible("%s was sent only the arguments its getter takes; nothing to put back" % row["name"])
    for k, v in sent.items():
        if isinstance(before, dict):
            b = CAT._lookup(before, [k])
            if b is None and isinstance(v, dict) and set(v) & set(before):
                b = before                    # a wrapper the getter does not repeat (SetEntityTransform's transform)
        else:
            values = [x for x in sent if (props.get(x) or {}).get("type") != "boolean"]
            # FOUND 2026-11-29 (wave 3 batch K): a setter whose one value IS a boolean (SetStaticSwitchParameter's
            # value) took it for a flag and carried the sent value as the revert, so the revert put back nothing.
            b = before if len(values) == 1 or (not values and len(sent) == 1) else None
        if b is None and (props.get(k) or {}).get("type") == "boolean":
            out[k] = v                        # a flag that says how the values are read (bWorldSpace): carried as sent
            continue
        if b is None:
            raise NotRevertible("%s's answer before the write holds no %s" % (row.get("getter"), k))
        out[k] = _project(b, props.get(k))
    try:
        CAT.validate(json.loads(json.dumps(out)), row.get("inputSchema") or {}, "revert")
    except CAT.Invalid as e:
        raise NotRevertible("the before value does not make a valid %s call (%s)" % (row["name"], e))
    return out


def _binding_args(args):
    return (S.refpath(args.get("sourceDevicePath")), args.get("sourceEvent"), S.refpath(args.get("targetDevicePath")),
            args.get("targetFunction"))


def _listed(R, args):
    src, ev, tgt, fn = _binding_args(args)
    rows = R.read(S.DEVICES + ".ListEventBindings", {"devicePath": S.ref(tgt)}) or []
    return S.binding_listed(rows, src, ev, fn)


def _option_row(R, dev_ref, name):
    rows = R.read(S.DEVICES + ".ListClassicDeviceOptions", {"devicePath": dev_ref}) or []
    return next((o for o in rows if isinstance(o, dict) and name in (o.get("name"), o.get("displayName"))), None)


def _verse_value(R, dev_ref, name):
    got = S._json(R.read(S.DEVICES + ".GetDeviceProperties", {"device": dev_ref, "propertyNames": [name]}))
    if not isinstance(got, dict) or name not in got:
        raise ReadFailed("GetDeviceProperties answered no %s" % name)
    return got[name]


def _made_ref(answer, key=None):
    v = answer.get(key) if key and isinstance(answer, dict) else answer
    p = S.refpath(v)
    if not p:
        raise NotRevertible("its answer names nothing to remove (%s)" % json.dumps(answer, default=str)[:160])
    return p


def _removal(tool, key, answer_key=None, extra=None):
    """A write that makes something: reverted by the tool that removes it, from the answer's reference."""
    def revert(args, before, answer):
        p = _made_ref(answer, answer_key)
        out = {key: S.ref(p)}
        for k in extra or ():
            out[k] = args[k]
        return tool, out
    return revert


_OPT = S.DEVICES + ".SetClassicDeviceOption"
_PROP = S.DEVICES + ".SetDeviceProperty"
_ADDB = S.DEVICES + ".AddEventBinding"
_REMB = S.DEVICES + ".RemoveEventBinding"
_PLACE = S.DEVICES + ".PlaceDevice"
_ADDSCENE = S.LEVEL + ".AddToSceneFromAsset"
_REMOVE = S.LEVEL + ".RemoveFromScene"
_CREATE = S.ENTITY + ".CreateEntity"
_DELETE = S.ENTITY + ".DeleteEntity"
_ADDC = S.ENTITY + ".AddComponent"
_REMC = S.ENTITY + ".RemoveComponent"
_LABEL = S.ACTOR + ".GetLabel"


def _binding_before(want_listed):
    def before(R, args):
        listed = _listed(R, args)
        if listed == want_listed:
            raise NotRevertible("the binding was %s before the write, so it changed nothing to undo"
                                % ("already listed" if listed else "not listed"))
        return {"listed": listed}
    return before


def _component_listed(R, args):
    rows = R.read(S.ENTITY + ".GetComponents", {"entity": args["entity"]}) or []
    want = S.refpath(args.get("componentClass"))
    return any(isinstance(r, dict) and S.refpath(r.get("componentClass")) == want for r in rows)


def _option_before(R, a):
    row = _option_row(R, a["devicePath"], a["optionName"])
    if row is None:
        raise NotRevertible("option %s is not listed on the device before the write" % a["optionName"])
    return {"value": row.get("currentValue")}


def _component_before(R, a):
    if _component_listed(R, a):
        raise NotRevertible("the entity had that component class before the write, so the add changed nothing to undo")
    return {"listed": False}


_ADDTAG = S.ACTOR + ".AddTag"
_REMTAG = S.ACTOR + ".RemoveTag"


def _has_tag(R, a):
    return R.read(S.ACTOR + ".HasTag", {"actor": a["actor"], "tag": a["tag"]}) is True


def _tag_before(adds):
    """An actor tag write (uefn_gameplay_tags, uefn_snapshot restore; wave 2 batch F): HasTag read before. A write that
    finds the tag already as it would leave it changed nothing to undo."""
    def before(R, a):
        had = _has_tag(R, a)
        if had == adds:
            raise NotRevertible("the actor %s the tag before the write, so it changed nothing to undo"
                                % ("already had" if adds else "did not have"))
        return {"had": had}
    return before


# Each: before(R, args) -> value | raise NotRevertible/ReadFailed; revert(args, before, answer) -> (tool, args);
# holds(R, entry) -> list of what no longer holds (the change since); restored(R, entry) -> list of what is not back.
INVERSE = {
    _OPT: {
        "before": _option_before,
        "revert": lambda a, b, ans: (_OPT, dict(a, value=b["value"])),
        "holds": lambda R, e: [] if S._option_holds(_option_row(R, e["args"]["devicePath"], e["args"]["optionName"])
                                                    or {}, e["args"]["value"])
        else ["option %s no longer reads %r" % (e["args"]["optionName"], e["args"]["value"])],
        "restored": lambda R, e: [] if S._option_holds(_option_row(R, e["args"]["devicePath"], e["args"]["optionName"])
                                                       or {}, e["before"]["value"])
        else ["option %s does not read %r again" % (e["args"]["optionName"], e["before"]["value"])],
    },
    _PROP: {
        "before": lambda R, a: {"value": _verse_value(R, a["device"], a["propertyName"])},
        "revert": lambda a, b, ans: (_PROP, dict(a, value=json.dumps(b["value"]))),
        "holds": lambda R, e: [] if S.same_value(S._json(e["args"]["value"]),
                                                 _verse_value(R, e["args"]["device"], e["args"]["propertyName"]))
        else ["%s no longer reads the value sent" % e["args"]["propertyName"]],
        "restored": lambda R, e: [] if S.same_value(e["before"]["value"],
                                                    _verse_value(R, e["args"]["device"], e["args"]["propertyName"]))
        else ["%s does not read its before value again" % e["args"]["propertyName"]],
    },
    _ADDB: {"before": _binding_before(True), "revert": lambda a, b, ans: (_REMB, dict(a)),
            "holds": lambda R, e: [] if _listed(R, e["args"]) else ["the binding is no longer listed"],
            "restored": lambda R, e: [] if not _listed(R, e["args"]) else ["the binding is still listed"]},
    _REMB: {"before": _binding_before(False), "revert": lambda a, b, ans: (_ADDB, dict(a)),
            "holds": lambda R, e: [] if not _listed(R, e["args"]) else ["the binding is listed again"],
            "restored": lambda R, e: [] if _listed(R, e["args"]) else ["the binding is not listed again"]},
    _PLACE: {"before": None, "revert": _removal(_REMOVE, "actor"),
             "holds": lambda R, e: ["the placed actor is gone"] if _gone(R, _LABEL, {"actor": S.ref(
                 _made_ref(e["answer"]))}) else [],
             "restored": lambda R, e: [] if _gone(R, _LABEL, {"actor": S.ref(_made_ref(e["answer"]))})
             else ["the actor still answers"]},
    _CREATE: {"before": None, "revert": _removal(_DELETE, "entity", answer_key="entity"),
              "holds": lambda R, e: ["the entity is gone"] if _gone(R, S.ENTITY + ".GetEntityTransform", {
                  "entity": S.ref(_made_ref(e["answer"], "entity"))}) else [],
              "restored": lambda R, e: [] if _gone(R, S.ENTITY + ".GetEntityTransform", {
                  "entity": S.ref(_made_ref(e["answer"], "entity"))}) else ["the entity still answers"]},
    _ADDC: {"before": _component_before,
            "revert": lambda a, b, ans: (_REMC, {"entity": a["entity"], "componentClass": a["componentClass"]}),
            "holds": lambda R, e: [] if _component_listed(R, e["args"]) else ["the component is no longer listed"],
            "restored": lambda R, e: [] if not _component_listed(R, e["args"]) else ["the component is still listed"]},
}
INVERSE[_ADDSCENE] = INVERSE[_PLACE]
INVERSE[_ADDTAG] = {"before": _tag_before(True), "revert": lambda a, b, ans: (_REMTAG, dict(a)),
                    "holds": lambda R, e: [] if _has_tag(R, e["args"]) else ["the actor no longer has the tag"],
                    "restored": lambda R, e: [] if not _has_tag(R, e["args"]) else ["the actor still has the tag"]}
INVERSE[_REMTAG] = {"before": _tag_before(False), "revert": lambda a, b, ans: (_ADDTAG, dict(a)),
                    "holds": lambda R, e: [] if not _has_tag(R, e["args"]) else ["the actor has the tag again"],
                    "restored": lambda R, e: [] if _has_tag(R, e["args"]) else ["the actor does not have the tag again"]}


def _getter_holds(R, e):
    row = _tools()[e["tool"]]
    getter, gschema, gargs = _getter_parts(row, e["args"])
    compared, bad = CAT.compare_readback(e["args"], gschema, R.read(getter, gargs))
    return bad if compared else ["%s's answer holds nothing to compare with what was sent" % getter]


def _getter_restored(R, e):
    row = _tools()[e["tool"]]
    getter, gschema, gargs = _getter_parts(row, e["args"])
    compared, bad = CAT.compare_readback(e["revert"]["args"], gschema, R.read(getter, gargs))
    return bad if compared else ["%s's answer holds nothing to compare with the before value" % getter]


def plan_call(full, row):
    """('getter' | 'inverse' | None, why not revertible or None) for a catalog write, before anything is read."""
    if full in INVERSE:
        return "inverse", None
    if row.get("getter"):
        return "getter", None
    route = row.get("verify") or "none"
    return None, ROUTE_WHY.get(route, ROUTE_WHY["none"]) % row["name"]


def catalog_before(R, full, row, args):
    """(kind, before, notRevertible) read before a catalog write: one read at most."""
    kind, why = plan_call(full, row)
    if kind is None:
        return None, None, why
    try:
        if kind == "getter":
            getter, _gs, gargs = _getter_parts(row, args)
            return kind, R.read(getter, gargs), None
        spec = INVERSE[full]
        return kind, (spec["before"](R, args) if spec["before"] else None), None
    except NotRevertible as e:
        return kind, None, str(e)
    except (ReadFailed, KeyError, TypeError) as e:
        return kind, None, "the before value could not be read (%s)" % str(e)[:300]


def catalog_entry(full, row, args, kind, before, why, answer, after, ok, via, error=None):
    """The journal row for one catalog write, with its revert built now (so a not-revertible entry says why at once)."""
    entry = {"level": "call", "via": via, "tool": full, "args": _keep(args), "before": _keep(before),
             "after": _keep(after), "answer": _keep(answer), "ok": bool(ok), "error": error}
    revert = None
    if why is None and (_too_large(entry["args"]) or _too_large(entry["before"])
                        or (kind == "inverse" and _too_large(entry["answer"]))):
        why = "a value is over the journal's %d characters, so it is kept as its size only" % VALUE_LIMIT
    if why is None:
        try:
            if kind == "getter":
                revert = {"kind": "call", "tool": full, "args": revert_from_getter(row, args, before)}
            else:
                tool, rargs = INVERSE[full]["revert"](args, before, answer)
                revert = {"kind": "call", "tool": tool, "args": rargs}
            rrow = _tools().get(revert["tool"]) or {}
            revert["destructive"] = rrow.get("destructive") or CAT.destructive_reason(revert["tool"], rrow) or None
        except NotRevertible as e:
            why, revert = str(e), None
    entry.update(revert=revert, notRevertible=why if revert is None else None, check=kind if revert else None)
    return entry


# ---------------------------------------------------------------- typed writes (the listener's ops)
def _xf_now(R, path):
    return S.read_xform(R.op("actor", {"path": path}).get("xform"))


def _typed_option(R, a):
    rows = R.op("get_options", {"device": a["device"], "options": [a["option"]]}).get("options") or []
    return next((o for o in rows if isinstance(o, dict) and a["option"] in (o.get("name"), o.get("displayName"))),
                None)


def _typed_xf_before(R, a):
    x = _xf_now(R, a["path"])
    if x is None:
        raise ReadFailed("the actor's transform did not read whole")
    return x


def _typed_option_before(R, a):
    row = _typed_option(R, a)
    if row is None:
        raise NotRevertible("option %s is not listed on the device before the write" % a["option"])
    return {"value": row.get("currentValue")}


def _typed_verse(R, a):
    got = R.op("get_verse_properties", {"device": a["device"], "properties": [a["property"]]}).get("properties")
    if not isinstance(got, dict) or a["property"] not in got:
        raise ReadFailed("get_verse_properties answered no %s" % a["property"])
    return got[a["property"]]


def _typed_prop(R, a):
    name = a["property"]
    last = None
    for key in dict.fromkeys((name, name[:1].lower() + name[1:])):
        try:
            got = S._json(R.read(S.OBJECT + ".GetProperties", {"instance": S.ref(a["object"]), "properties": [key]}))
        except ReadFailed as e:
            last = e
            continue
        if isinstance(got, dict) and (key in got or name in got):
            return got.get(key, got.get(name))
    raise ReadFailed("GetProperties answered no %s (%s)" % (name, last or "not in its answer"))


def _typed_listed(R, a):
    rows = R.op("bindings", {"device": a["target"]}).get("bindings") or []
    return S.binding_listed(rows, a["source"], a["event"], a["function"])


def _typed_bind_before(R, a):
    listed = _typed_listed(R, a)
    if listed == (not a.get("remove", False)):
        raise NotRevertible("the binding was %s before the write, so it changed nothing to undo"
                            % ("already listed" if listed else "not listed"))
    return {"listed": listed}


def _actor_gone(R, path):
    try:
        R.op("actor", {"path": path})
        return False
    except ReadFailed:
        return True


def _xf_bad(want, R, path):
    now = R.op("actor", {"path": path}).get("xform")
    return S.compare_xform(want, now) if want else ["no transform to compare"]


def _placed_revert(a, b, res):
    if not res.get("path"):
        raise NotRevertible("the answer names no placed actor")
    return "delete_actor", {"path": res["path"]}


TYPED = {
    "set_xform": {
        "before": _typed_xf_before,
        "revert": lambda a, b, res: ("set_xform", {"path": a["path"], "xform": b}),
        "holds": lambda R, e: _xf_bad(S.read_xform(((e["after"] or {}).get("xform"))), R, e["args"]["path"]),
        "restored": lambda R, e: _xf_bad(e["before"], R, e["args"]["path"])},
    "set_option": {
        "before": _typed_option_before,
        "revert": lambda a, b, res: ("set_option", dict(a, value=b["value"])),
        "holds": lambda R, e: [] if S._option_holds(_typed_option(R, e["args"]) or {}, e["args"]["value"])
        else ["option %s no longer reads %r" % (e["args"]["option"], e["args"]["value"])],
        "restored": lambda R, e: [] if S._option_holds(_typed_option(R, e["args"]) or {}, e["before"]["value"])
        else ["option %s does not read %r again" % (e["args"]["option"], e["before"]["value"])]},
    "set_verse_property": {
        "before": lambda R, a: {"value": _typed_verse(R, a)},
        "revert": lambda a, b, res: ("set_verse_property", dict(a, value=b["value"])),
        "holds": lambda R, e: [] if S.same_value(e["args"]["value"], _typed_verse(R, e["args"]))
        else ["%s no longer reads the value sent" % e["args"]["property"]],
        "restored": lambda R, e: [] if S.same_value(e["before"]["value"], _typed_verse(R, e["args"]))
        else ["%s does not read its before value again" % e["args"]["property"]]},
    "set_property": {
        "before": lambda R, a: {"value": _typed_prop(R, a)},
        "revert": lambda a, b, res: ("set_property", dict(a, value=b["value"])),
        "holds": lambda R, e: [] if S.same_value(e["args"]["value"], _typed_prop(R, e["args"]))
        else ["%s no longer reads the value sent" % e["args"]["property"]],
        "restored": lambda R, e: [] if S.same_value(e["before"]["value"], _typed_prop(R, e["args"]))
        else ["%s does not read its before value again" % e["args"]["property"]]},
    "bind_event": {
        "before": _typed_bind_before,
        "revert": lambda a, b, res: ("bind_event", dict(a, remove=not a.get("remove", False))),
        "holds": lambda R, e: [] if _typed_listed(R, e["args"]) == (not e["args"].get("remove", False))
        else ["the binding changed since"],
        "restored": lambda R, e: [] if _typed_listed(R, e["args"]) == e["before"]["listed"]
        else ["the binding is not back as it was"]},
    "place_device": {"before": None, "revert": _placed_revert,
                     "holds": lambda R, e: ["the placed actor is gone"] if _actor_gone(R, e["answer"]["path"]) else [],
                     "restored": lambda R, e: [] if _actor_gone(R, e["answer"]["path"]) else ["the actor is still "
                                                                                              "in the level"]},
}
TYPED["place_mesh"] = TYPED["place_device"]
# Typed writes journaled as not revertible, by name.
TYPED_NOT_REVERTIBLE = {
    "delete_actor": "the removed actor's asset, options and bindings are not read before the delete, so it cannot be "
                    "placed back from the journal",
    "verse_build": "a Verse file write is restored from uefn_verse_edit's backup, not from the journal",
    "create_prefab": "the prefab asset it makes is removed with AssetToolset.Delete through uefn_call (confirm), not "
                     "replayed",
    "import_static": "an imported asset is removed with AssetToolset.Delete through uefn_call (confirm), not replayed",
    "import_skeletal": "an imported asset is removed with AssetToolset.Delete through uefn_call (confirm), not "
                       "replayed",
}


def journals_typed(op, args):
    if op in NOT_EDITOR_WRITES:
        return False
    if op == "verse_build" and args.get("content") is None:
        return False                        # a build only: NOT_JOURNALED's BuildAll reason
    return op in TYPED or op in TYPED_NOT_REVERTIBLE


def typed_destructive(op, args):
    """Why a typed revert op removes something (needs confirm), or None."""
    if op == "delete_actor":
        return "it removes the actor from the level"
    if op == "bind_event" and args.get("remove"):
        return "it removes the binding"
    return None


def typed_before(R, op, args):
    spec = TYPED.get(op)
    if spec is None:
        return None, TYPED_NOT_REVERTIBLE.get(op)
    if spec["before"] is None:
        return None, None
    try:
        return spec["before"](R, args), None
    except NotRevertible as e:
        return None, str(e)
    except (ReadFailed, KeyError, TypeError) as e:
        return None, "the before value could not be read (%s)" % str(e)[:300]


def typed_entry(op, args, before, why, res, via):
    ok = bool(res.get("ok")) and not res.get("mismatch")
    after = res.get("readback")
    entry = {"level": "op", "via": via, "tool": op, "args": _keep(args), "before": _keep(before), "after": _keep(after),
             "answer": _keep({k: res.get(k) for k in ("path", "label", "mismatch", "error", "kind") if k in res}),
             "ok": ok, "error": res.get("error") or (res.get("mismatch") or None)}
    if why is None and (_too_large(entry["args"]) or _too_large(entry["before"])):
        why = "a value is over the journal's %d characters, so it is kept as its size only" % VALUE_LIMIT
    revert = None
    if why is None:
        try:
            rop, rargs = TYPED[op]["revert"](args, before, res)
            revert = {"kind": "op", "op": rop, "args": rargs, "destructive": typed_destructive(rop, rargs)}
        except NotRevertible as e:
            why = str(e)
    entry.update(revert=revert, notRevertible=why if revert is None else None, check="typed" if revert else None)
    return entry


# ---------------------------------------------------------------- the three choke points
def record_call(backend, full, row, args, confirm, send):
    """Backend.call_catalog's write: read before (at most once), send, journal. Answers send()'s reply with a journal
    field. A write refused before it left the host is not journaled."""
    if quiet() or full in NOT_JOURNALED or row.get("mode") != "write":
        return send()
    R = backend_readers(backend)
    kind, before, why = catalog_before(R, full, row, args)
    with _Quiet():
        res = send()
    if res.get("refused") or res.get("kind") in NOTHING_SENT:
        return res
    ok = bool(res.get("ok")) and not res.get("refused")
    entry = catalog_entry(full, row, args, kind, before, why, res.get("value"), res.get("readback"), ok,
                          "uefn_call", error=res.get("error"))
    entry["verified"] = res.get("verified")
    out = dict(res)
    out["journal"] = _write(backend.journal(), entry)
    return out


def record_typed(backend, op, args, send):
    """Backend.run's typed write: read before through the op's own read, send, journal."""
    if quiet() or not journals_typed(op, args):
        return send()
    R = backend_readers(backend)
    before, why = typed_before(R, op, args)
    with _Quiet():
        res = send()
    if res.get("refused") or res.get("kind") in NOTHING_SENT:
        return res
    entry = typed_entry(op, args, before, why, res, "uefn_" + op)
    out = dict(res)
    out["journal"] = _write(backend.journal(), entry)
    return out


class JournalingCalls:
    """A step transport that journals each write step it passes on (Backend.run_steps). Everything else is the wrapped
    transport's own: T.name, T.calls, T.writes, T.verify, content_root, write_mode, ping."""

    def __init__(self, T, journal, via):
        self._T, self._journal, self._via = T, journal, via
        self.journaled = []
        if hasattr(T, "typed"):
            self.typed = self._typed

    def __getattr__(self, name):
        return getattr(self._T, name)

    def read(self, full, args):
        return self._T.read(full, args)

    def call(self, full, args, destroy=False):
        row = CAT.load()["tools"].get(full)
        if quiet() or row is None or row.get("mode") != "write" or full in NOT_JOURNALED:
            return self._T.call(full, args, destroy)
        R = transport_readers(self._T)
        kind, before, why = catalog_before(R, full, row, args)
        try:
            value = self._T.call(full, args, destroy)
        except S.StepError as e:
            if e.kind not in NOTHING_SENT:
                self._note(catalog_entry(full, row, args, kind, before, why, None, None, False, self._via,
                                         error=str(e)[:300]))
            raise
        self._note(catalog_entry(full, row, args, kind, before, why, value, None, True, self._via))
        return value

    def _typed(self, op, args):
        if quiet() or not journals_typed(op, args):
            return self._T.typed(op, args)
        R = transport_readers(self._T)
        before, why = typed_before(R, op, args)
        try:
            res = self._T.typed(op, args)
        except S.StepError as e:
            if e.kind not in NOTHING_SENT:
                self._note(typed_entry(op, args, before, why, {"ok": False, "error": str(e)[:300]}, self._via))
            raise
        self._note(typed_entry(op, args, before, why, res, self._via))
        return res

    def _note(self, entry):
        got = _write(self._journal, entry)
        self.journaled.append(got.get("journaled"))


_GROUPS = [0]


def steps_context(via):
    """Enter the context a run_steps call journals under: its entries share one group name (via and a counter), so
    uefn_journal list shows which writes one step op made. Answers the context it replaced, for end_steps_context."""
    saved = getattr(_LOCAL, "ctx", None)
    _GROUPS[0] += 1
    _LOCAL.ctx = dict(saved or {}, group="%s#%s.%d" % (via, time.strftime("%H%M%S"), _GROUPS[0]))
    return saved


def end_steps_context(saved):
    _LOCAL.ctx = saved


# ---------------------------------------------------------------- uefn_journal
def _summary(r, by):
    if r.get("mark"):
        return {"id": r["id"], "at": r.get("at"), "mark": r["mark"]}
    args = r.get("args") if isinstance(r.get("args"), dict) else {}
    target = next((S.refpath(v) or v for k, v in args.items() if k in (
        "path", "device", "object", "actor", "devicePath", "entity", "targetDevicePath", "component",
        "instance") and (isinstance(v, str) or S.refpath(v))), None)
    return {"id": r["id"], "at": r.get("at"), "via": r.get("via"), "tool": r.get("tool"), "target": target,
            "ok": r.get("ok"), "revertible": bool(r.get("revert")), "notRevertible": r.get("notRevertible"),
            "removes": bool((r.get("revert") or {}).get("destructive")) or None, "revertOf": r.get("revertOf"),
            "revertedBy": by.get(r["id"]), "group": r.get("group")}


def journal_action(journal, action, entry=0, name="", limit=50, confirm=""):
    """uefn_journal: list (newest first), show one entry whole, mark a point to revert back to, clear (confirm)."""
    if action == "mark":
        if not isinstance(name, str) or not name.strip():
            return {"ok": False, "refused": "mark needs a name (the point uefn_revert to_mark goes back to)"}
        rows, _bad = journal.rows()
        if any(r.get("mark") == name for r in rows):
            return {"ok": False, "refused": "a mark named %r is already in the journal; marks are names of one "
                                            "point - pick another" % name}
        try:
            n = journal.append({"mark": name})
        except OSError as e:
            return {"ok": False, "error": "the journal could not be written: %s" % e}
        return {"ok": True, "mark": name, "id": n, "file": journal.path}
    if action == "clear":
        if confirm != CLEAR_CONFIRM:
            return {"ok": False, "refused": "clear needs confirm=%r: every entry stops being revertible through "
                                            "uefn_revert. Nothing was changed" % CLEAR_CONFIRM}
        if not os.path.isfile(journal.path):
            return {"ok": True, "cleared": 0, "file": journal.path, "note": "there was no journal file"}
        rows, _bad = journal.rows()
        kept = os.path.join(journal.folder, "journal-cleared-%s.jsonl" % time.strftime("%Y%m%d-%H%M%S"))
        try:
            os.replace(journal.path, kept)
        except OSError as e:
            return {"ok": False, "error": "the journal could not be moved aside: %s" % e}
        return {"ok": True, "cleared": len(rows), "keptAs": kept, "file": journal.path}
    rows, bad = journal.rows()
    by = reverted_by(rows)
    if action == "show":
        r = next((x for x in rows if x["id"] == entry), None)
        if r is None:
            return {"ok": False, "refused": "no entry %s in the journal (%d entries)" % (entry, len(rows))}
        return {"ok": True, "entry": dict(r, revertedBy=by.get(r["id"])), "file": journal.path}
    if action != "list":
        return {"ok": False, "refused": "action must be list, show, mark or clear"}
    lim = max(1, min(int(limit or 50), 500))
    writes = [r for r in rows if not r.get("mark")]
    return {"ok": True, "file": journal.path, "bytes": journal.size(), "entries": len(writes),
            "marks": [r["mark"] for r in rows if r.get("mark")], "unreadableLines": bad or None,
            "revertible": sum(1 for r in writes if r.get("revert") and r["id"] not in by and not r.get("revertOf")),
            "rows": [_summary(r, by) for r in reversed(rows)][:lim]}


# ---------------------------------------------------------------- uefn_revert
def select(rows, entry=0, last=0, to_mark=""):
    """The entries to revert, newest first, or raise NotRevertible with why none can be chosen."""
    given = [x for x in (entry, last, to_mark) if x]
    if len(given) != 1:
        raise NotRevertible("give exactly one of entry (an id), last (how many) or to_mark (a mark's name)")
    by = reverted_by(rows)
    writes = [r for r in rows if not r.get("mark")]
    if entry:
        r = next((x for x in writes if x["id"] == entry), None)
        if r is None:
            raise NotRevertible("no write entry %s in the journal" % entry)
        if r["id"] in by:
            raise NotRevertible("entry %s was already reverted by entry %s" % (entry, by[r["id"]]))
        return [r]
    pool = [r for r in writes if r["id"] not in by and not r.get("revertOf")]
    if last:
        if isinstance(last, bool) or not isinstance(last, int) or not 1 <= last <= 200:
            raise NotRevertible("last must be 1-200")
        got = pool[-last:]
        if len(got) < last:
            raise NotRevertible("the journal holds %d write(s) not yet reverted, fewer than last=%d" % (len(got), last))
        return list(reversed(got))
    mark = next((r for r in rows if r.get("mark") == to_mark), None)
    if mark is None:
        raise NotRevertible("no mark %r in the journal (marks: %s)" % (to_mark, ", ".join(
            r["mark"] for r in rows if r.get("mark")) or "none"))
    got = [r for r in pool if r["id"] > mark["id"]]
    if not got:
        raise NotRevertible("nothing after mark %r is left to revert" % to_mark)
    return list(reversed(got))


def _spec(e):
    if e.get("level") == "op":
        return TYPED.get(e["tool"])
    if e.get("check") == "getter":
        return {"holds": _getter_holds, "restored": _getter_restored}
    return INVERSE.get(e.get("tool"))


def _judge(fn, R, e):
    try:
        return fn(R, e)
    except (ReadFailed, NotRevertible, KeyError, TypeError) as x:
        return ["could not be read (%s)" % str(x)[:200]]


def revert(backend, entry=0, last=0, to_mark="", confirm="", force=False):
    """uefn_revert: the chosen entries' before values replayed newest first, each through the ordinary write path,
    checked before (changedSince) and read back after (restored). Stops at the first that does not hold."""
    journal = backend.journal()
    rows, _bad = journal.rows()
    try:
        chosen = select(rows, entry=entry, last=last, to_mark=to_mark)
    except NotRevertible as e:
        return {"ok": False, "refused": str(e), "file": journal.path}
    stamp = CAT.load().get("uefn")
    blocked = {r["id"]: r.get("notRevertible") or "no revert recorded" for r in chosen if not r.get("revert")}
    if blocked:
        return {"ok": False, "refused": "entry %s cannot be reverted; nothing was sent" % ", ".join(
            "%s (%s)" % (k, v) for k, v in blocked.items()), "notRevertible": blocked}
    other = {r["id"]: r.get("catalog") for r in chosen if r.get("catalog") != stamp}
    if other:
        return {"ok": False, "kind": "catalogMismatch", "refused": "entry %s was journaled against catalog %s, and the "
                "catalog in use is %s: its tool shapes may differ. Nothing was sent" % (
                    ", ".join(map(str, other)), sorted(set(map(str, other.values()))), stamp)}
    removes = {r["id"]: r["revert"]["destructive"] for r in chosen if r["revert"].get("destructive")}
    if removes and confirm != REVERT_CONFIRM:
        return {"ok": False, "refused": "reverting %s removes something (%s): pass confirm=%r only when the person "
                "asked for exactly this. Nothing was sent" % (", ".join(map(str, removes)), "; ".join(
                    "%s: %s" % kv for kv in removes.items()), REVERT_CONFIRM), "removes": removes}
    R = backend_readers(backend)
    done, out = [], {"ok": True, "reverted": [], "unsent": [], "file": journal.path}
    for i, e in enumerate(chosen):
        spec = _spec(e) or {}
        # an entry whose write did not read back ok has no trustworthy after value to hold the object to
        changed = _judge(spec["holds"], R, e) if spec.get("holds") and e.get("ok") else []
        if changed and not force:
            out.update(ok=False, refused="entry %s changed since it was written (%s); nothing was sent for it. force "
                       "puts the before value back anyway" % (e["id"], "; ".join(changed)), changedSince=changed,
                       stoppedAt=e["id"], unsent=[x["id"] for x in chosen[i:]])
            break
        rv = e["revert"]
        _LOCAL.ctx = {"revertOf": e["id"]}
        try:
            if rv["kind"] == "call":
                short = rv["tool"].rsplit(".", 1)[-1]
                res = backend.call_catalog(rv["tool"], rv["args"], confirm=short if rv.get("destructive") else None)
            else:
                res = backend.run(rv["op"], rv["args"])
        finally:
            _LOCAL.ctx = None
        sent_ok = bool(res.get("ok")) and not res.get("refused") and not res.get("mismatch")
        back = _judge(spec["restored"], R, e) if spec.get("restored") else ["no read-back for this entry"]
        row = {"entry": e["id"], "sent": rv.get("tool") or rv.get("op"), "args": rv["args"], "ok": sent_ok and not back,
               "restored": not back, "notRestored": back or None, "changedSince": changed or None,
               "forced": bool(changed) or None, "journal": res.get("journal"),
               "answer": {k: res.get(k) for k in ("refused", "error", "kind", "mismatch", "verified") if
                          res.get(k) is not None} or None}
        out["reverted"].append(row)
        if not row["ok"]:
            out.update(ok=False, stoppedAt=e["id"], unsent=[x["id"] for x in chosen[i + 1:]])
            break
        done.append(e["id"])
    out["revertedIds"] = done
    return out
