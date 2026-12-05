# Copyright 2026 Mifsopo. All Rights Reserved.
"""The web backends' MCP side: call(), the one choke point, and each program's relay.

Standard library only, no import from server.py, so the suites load it alone.

NEVER RAISE AND NEVER HANG: every failure comes back as {"ok": False, ...} naming what to do, bounded by a deadline.
A WRITE IS NEVER SILENTLY REPEATED: every call carries a request id (_rid); a write that timed out keeps its id for
KEEP_SECONDS, so the identical write sent again carries the same id and the host replays its first answer.
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(HERE))

from mif_web import relay as R        # noqa: E402
from mif_roblox import daemon as _D   # noqa: E402 - PortInUse, listener_pid, process_image

BRIDGE_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "web-bridge"))
CALL_TIMEOUT = float(os.environ.get("MIF_WEB_TIMEOUT", "60"))
KEEP_SECONDS = 600.0
PROGRAMS = tuple(sorted(R.PROGRAMS))

_RELAYS = {}           # program -> WebRelay running in this process
_PORTS = {}            # program -> port of the relay this process uses (its own, or another process's)
_TIMED_OUT = {}        # (program, endpoint, body) -> (rid, when)
_LOCK = threading.Lock()


def table_path(program):
    return os.path.join(BRIDGE_DIR, program, "endpoints.json")


def load_table(program):
    """{name: row} from the program's endpoint table; {} when unreadable (and the tools then say so)."""
    try:
        with open(table_path(program), encoding="utf-8") as fh:
            rows = json.load(fh).get("endpoints")
        return rows if isinstance(rows, dict) else {}
    except (OSError, ValueError):
        return {}


TABLES = {p: load_table(p) for p in PROGRAMS}


def _http(method, port, path, body=None, timeout=10.0, token=None):
    """(status, parsed body or bytes). Raises OSError on a transport failure; the callers turn it into ok:false."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("X-Mif-Token", token or R.token())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw, ctype = resp.read(), resp.headers.get("Content-Type", "")
            code = resp.status
    except urllib.error.HTTPError as exc:
        raw, ctype, code = exc.read(), exc.headers.get("Content-Type", ""), exc.code
    if "json" in ctype:
        try:
            return code, json.loads(raw.decode("utf-8"))
        except ValueError:
            return code, {"ok": False, "error": "the relay answered JSON that does not parse"}
    return code, raw


def relay_port(program):
    """The port of a relay serving program: this process's own, started now when none is, or another process's relay
    already on the port (its /status read first: it must say web-relay and this program). ({"ok": True, "port", "own"})
    or ok:false naming whoever holds the port."""
    if program not in R.PROGRAMS:
        return {"ok": False, "error": "program is one of %s" % ", ".join(PROGRAMS)}
    with _LOCK:
        if program in _PORTS:
            return {"ok": True, "port": _PORTS[program], "own": program in _RELAYS}
        port = R.port_of(program)
        try:
            r = R.WebRelay(program, port=port).start()
            _RELAYS[program], _PORTS[program] = r, r.port
            return {"ok": True, "port": r.port, "own": True, "started": True}
        except _D.PortInUse as exc:
            holder = {"pid": exc.pid, "image": exc.image}
        except OSError as exc:
            return {"ok": False, "error": "cannot listen on 127.0.0.1:%d for the %s relay: %s" % (port, program, exc)}
    try:
        code, st = _http("GET", port, "/status", timeout=3.0)
    except OSError:
        code, st = 0, {}
    if code == 200 and isinstance(st, dict) and st.get("backend") == R.BACKEND and st.get("program") == program:
        with _LOCK:
            _PORTS[program] = port
        return {"ok": True, "port": port, "own": False, "relayPid": st.get("pid")}
    return {"ok": False, "portHeld": dict(holder, port=port),
            "error": "port %d (the %s relay's) is held by pid %s (%s), which is not a MifBridge %s relay; nothing was "
                     "started. Free the port%s" % (port, program, holder["pid"], holder["image"] or "image unknown", program,
                                                   ": the Figma host always dials 8604 (its manifest allows no other)"
                                                   if program == "figma" else
                                                   ", or set MIF_WEB_PORT_%s to another port in both this server and "
                                                   "the host" % program.upper())}


def status(program):
    """The relay's state and its host's: connected or not, page, version, mode, and the table's size."""
    rp = relay_port(program)
    if not rp.get("ok"):
        return rp
    try:
        code, st = _http("GET", rp["port"], "/status", timeout=5.0)
    except OSError as exc:
        return {"ok": False, "error": "the %s relay on port %d did not answer: %s" % (program, rp["port"], exc)}
    if code != 200 or not isinstance(st, dict):
        return {"ok": False, "error": "the %s relay answered %s" % (program, code)}
    host = st.get("host") or {}
    out = dict(st, ok=True, preview=True, ownRelay=rp["own"], endpoints=len(TABLES.get(program) or {}),
               editorState="ready" if host.get("connected") else "noPlugin")
    if not host.get("connected"):
        out["toConnect"] = R.PROGRAMS[program]["start"]
    note = R.port_note(program)
    if note:
        out["portNote"] = note
    return out


def _clean(params, row=None):
    """The params to send: None is absent, except for a required param of type any, where None is the JSON value null
    (2026-12-03 accuracy audit: registry_set value=None could never be sent)."""
    keep = {k for k, p in ((row or {}).get("params") or {}).items()
            if isinstance(p, dict) and p.get("type") == "any" and p.get("required")}
    return {k: v for k, v in (params or {}).items() if v is not None or k in keep}


def call(program, endpoint, _timeout=None, **params):
    """Send one endpoint call to the program's host through its relay and return the host's answer, with requestId.
    Never raises."""
    rows = TABLES.get(program) or {}
    builtin = endpoint in ("describe_endpoint", "self_audit", "request_status", "ping")
    if not builtin and endpoint not in rows:
        return {"ok": False, "ran": False, "error": "%s has no endpoint %r in %s" % (program, endpoint, table_path(program))}
    args = _clean(params, rows.get(endpoint))
    timeout = float(_timeout or CALL_TIMEOUT)
    write = rows.get(endpoint, {}).get("access") == "write"
    key = (program, endpoint, json.dumps(args, sort_keys=True, default=str))
    now = time.time()
    with _LOCK:
        for k in [k for k, (_r, t) in _TIMED_OUT.items() if now - t > KEEP_SECONDS]:
            del _TIMED_OUT[k]
        rid = _TIMED_OUT[key][0] if write and key in _TIMED_OUT else uuid.uuid4().hex
    rp = relay_port(program)
    if not rp.get("ok"):
        return dict(rp, ran=False)
    body = {"op": endpoint, "args": dict(args, _rid=rid), "timeout": timeout}
    try:
        code, out = _http("POST", rp["port"], "/call", body, timeout=timeout + 100.0)
    except OSError as exc:
        return {"ok": False, "outcomeUnknown": write, "error": "the %s relay on port %d did not answer: %s"
                % (program, rp["port"], exc)}
    if not isinstance(out, dict):
        return {"ok": False, "error": "the %s relay answered %s with no JSON" % (program, code)}
    if out.get("outcomeUnknown") and write:
        with _LOCK:
            _TIMED_OUT[key] = (rid, time.time())
        out["sameCallReplays"] = "send the identical call again to get the first answer, never a second run"
    out.setdefault("rid", rid)
    return out


def request_status(program, request_id):
    """The relay's record of a request id: queued, handing, dispatched, done (with its reply), late, orphaned, withdrawn
    or unknown."""
    rp = relay_port(program)
    if not rp.get("ok"):
        return rp
    try:
        code, out = _http("GET", rp["port"], "/request?id=%s" % urllib.request.quote(str(request_id)), timeout=5.0)
    except OSError as exc:
        return {"ok": False, "error": "the %s relay did not answer: %s" % (program, exc)}
    return out if isinstance(out, dict) else {"ok": False, "error": "answered %s" % code}


def fetch_blob(program, blob_id):
    """(bytes, None) or (None, error) for a blob a host sent (a screenshot, an export)."""
    rp = relay_port(program)
    if not rp.get("ok"):
        return None, rp.get("error")
    try:
        code, out = _http("GET", rp["port"], "/blob?id=%s" % urllib.request.quote(str(blob_id)), timeout=30.0)
    except OSError as exc:
        return None, "the %s relay did not answer: %s" % (program, exc)
    if code != 200 or isinstance(out, dict):
        return None, (out or {}).get("error") if isinstance(out, dict) else "answered %s" % code
    return out, None


def save_blob(program, reply, path, what="file"):
    """Fetch reply's blobId and write it to path; reply gains file and bytes, or ok:false."""
    if not reply.get("ok") or not reply.get("blobId"):
        return reply
    data, err = fetch_blob(program, reply["blobId"])
    if data is None:
        return dict(reply, ok=False, error="the %s was made and could not be fetched: %s" % (what, err))
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)
    except OSError as exc:
        return dict(reply, ok=False, error="could not write %s: %s" % (path, exc))
    ok = len(data) == reply.get("bytes", len(data))
    out = dict(reply, ok=ok, file=os.path.abspath(path), bytes=len(data))
    if not ok:     # failure is the presence of error: a good file carries no error key (2026-12-03 accuracy audit)
        out["error"] = "the file holds %d bytes, the host sent %s" % (len(data), reply.get("bytes"))
    return out


def default_out(program, name):
    d = os.path.join(R.home(program), "out")
    return os.path.join(d, "%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), name))


def stop_all():
    """Stop the relays this process started (the suites call this)."""
    with _LOCK:
        for r in _RELAYS.values():
            r.stop()
        _RELAYS.clear()
        _PORTS.clear()
