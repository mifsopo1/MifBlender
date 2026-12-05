# Copyright 2026 Mifsopo. All Rights Reserved.
"""The Houdini backend's MCP side: _houdini(), the one choke point, the instance registry, and the state a client reads.

the internal notes is the contract. Standard library plus mif_credentials (beside this package), no import from
server.py, so the suites can load it alone. The shape is mif_godot.backend's, with MifBlender's framed wire
in place of HTTP.

NEVER RAISE AND NEVER HANG: every failure comes back as {"ok": False, ...} naming what to do, bounded by a deadline.

A WRITE IS NEVER SILENTLY REPEATED. Every call carries a request id, and Houdini runs an id at most once. A call that
timed out keeps its id for 600 s, so the identical call sent again replays the first one's reply instead of running
twice.
"""
import ctypes
import json
import os
import re
import socket
import struct
import sys
import threading
import time
import uuid

try:
    import mif_credentials as _CRED        # beside this package, in tools/mcp-server
except ImportError:                         # pragma: no cover - only a stripped copy
    _CRED = None

PROTOCOL = 1
MINIMUM_HOUDINI = (19, 5)
# THE VERSIONS THE SUITES RAN. Empty until a suite runs in a Houdini: status says untestedHoudini on
# every version until then, which is the truth.
TESTED_HOUDINI = ()
ADDON_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "houdini-addon",
                                          "python", "mifhoudini"))
ENDPOINTS_FILE = os.path.join(ADDON_DIR, "endpoints.json")
SCRATCH_NODE = "/obj/_mif"
TOKEN = os.environ.get("MIF_BRIDGE_TOKEN")     # None when unset; a set value is sent as it is
CALL_TIMEOUT = float(os.environ.get("MIF_HOUDINI_TIMEOUT", "180"))
CONNECT_TIMEOUT = 5.0
STARTING_GRACE_S = 120.0
KEEP_SECONDS = 600.0
HEADER = struct.Struct(">I")
MAX_FRAME = 64 * 1024 * 1024
# Image names a Houdini process runs as, compared without case or extension.
HOUDINI_IMAGES = ("houdini", "houdinifx", "houdinicore", "happrentice", "hindie", "hython", "hescape")

_PIN = {"pid": int(os.environ["MIF_HOUDINI_PID"]) if (os.environ.get("MIF_HOUDINI_PID") or "").isdigit() else None}
_TIMED_OUT = {}             # (pid, endpoint, body) -> (request id, when)
_LOCK = threading.Lock()
# request id -> the instance it was sent to, so request_status can say instanceChanged when the id went to a Houdini
# that has since been replaced (the package keeps its records in memory; a restart forgets them)
_SENT = {}
SENT_KEEP = 2048
_IS_WIN = sys.platform == "win32"


def load_table(path=None):
    """The endpoint table: {name: row}. Raises nothing: an unreadable table is {}."""
    try:
        with open(path or ENDPOINTS_FILE, encoding="utf-8") as fh:
            rows = json.load(fh).get("endpoints")
        return rows if isinstance(rows, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


TABLE = load_table()


# ---------------------------------------------------------------------------------------------------------------------
# Processes. Ownership is a measurement: a pid in a registry row is a claim until the process table agrees.
# ---------------------------------------------------------------------------------------------------------------------
def _pid_int(pid):
    if isinstance(pid, bool) or not (isinstance(pid, int) or (isinstance(pid, str) and pid.isdigit())):
        return None
    return int(pid) if int(pid) > 0 else None


def pid_alive(pid):
    pid = _pid_int(pid)
    if pid is None:
        return False
    if _IS_WIN:
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        k.CloseHandle(h)
        return bool(ok) and code.value == 259    # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def pid_image(pid):
    if _CRED is None:
        return None
    try:
        return _CRED.process_image(_pid_int(pid))
    except Exception:  # noqa: BLE001 - an image that cannot be read is not a Houdini
        return None


def is_houdini_image(image):
    if not image:
        return False
    base = os.path.splitext(os.path.basename(str(image)))[0].lower()
    return base in HOUDINI_IMAGES or base.startswith(("houdini", "happrentice", "hindie", "hython"))


# Tests swap these for stand-ins, so the suite never depends on what runs on the machine.
PROCESS = {"alive": pid_alive, "image": pid_image}


def is_houdini_pid(pid):
    return PROCESS["alive"](pid) and is_houdini_image(PROCESS["image"](pid))


# ---------------------------------------------------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------------------------------------------------
def registry_dir():
    env = (os.environ.get("MIF_HOUDINI_REGISTRY") or "").strip()
    if env:
        return env
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return os.path.join(local, "MifBridge", "Houdini", "instances")
    return os.path.join(os.path.expanduser("~"), ".local", "share", "MifBridge", "Houdini", "instances")


def list_instances():
    """Every registry row whose pid is a live Houdini, newest first. A row whose pid died, or now belongs to something
    else, is left out: a row is a claim, the process table is the measurement."""
    rows = []
    d = registry_dir()
    try:
        names = os.listdir(d)
    except OSError:
        return rows
    for fn in names:
        if not fn.endswith(".json"):
            continue
        path = os.path.join(d, fn)
        try:
            with open(path, encoding="utf-8") as fh:
                row = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(row, dict) or _pid_int(row.get("pid")) is None or not isinstance(row.get("port"), int):
            continue
        if not is_houdini_pid(row["pid"]):
            continue
        try:
            row["_rowAge"] = max(0.0, time.time() - os.path.getmtime(path))
        except OSError:
            row["_rowAge"] = None
        rows.append(row)
    rows.sort(key=lambda r: r.get("startedAt") or 0, reverse=True)
    return rows


def _public(row):
    return {k: row.get(k) for k in ("pid", "port", "hip", "houdini", "mode", "version", "background")}


LIVE_TIMEOUT = 3.0


def live_public(row):
    """_public(row) with mode and hip as the Houdini answers them now (its status endpoint), not as the row wrote them
    at start: the shelf changes the mode and a save-as the .hip without rewriting the row. A Houdini that does not
    answer within LIVE_TIMEOUT gives live false, mode and hip None, and the row's start values under atStart."""
    out = _public(row)
    try:
        kind, data = _raw(row["port"], "status", {}, None, read_timeout=LIVE_TIMEOUT, expect_pid=row["pid"])
    except Exception as exc:  # noqa: BLE001 - never raises
        kind, data = "error", {"error": str(exc)}
    if kind == "reply" and isinstance(data, dict) and data.get("ok") and str(data.get("pid")) == str(row["pid"]):
        out.update(mode=data.get("mode"), hip=data.get("hip"), live=True)
        return out
    out.update(mode=None, hip=None, live=False, atStart={"mode": row.get("mode"), "hip": row.get("hip")},
               why=(data or {}).get("error") if kind == "reply" else kind)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The wire: MifBlender's frame (a 4-byte big-endian length, then UTF-8 JSON)
# ---------------------------------------------------------------------------------------------------------------------
def _tokens():
    if TOKEN is not None:
        return [TOKEN]
    if _CRED is None:
        return []
    toks, _source = _CRED.bridge_tokens()
    return [t for t in toks if t != getattr(_CRED, "LEGACY_TOKEN", "dev")]    # Houdini never took "dev"


def _token_source():
    if TOKEN is not None:
        return "MIF_BRIDGE_TOKEN in this client's environment"
    if _CRED is None:
        return "no token (mif_credentials is missing beside this server)"
    return "the token file %s" % _CRED.bridge_token_file()


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def _raw_once(port, endpoint, params, rid, read_timeout, connect_timeout, token):
    """One framed exchange. (kind, data): reply | empty | cut | refused | connect_timeout | read_timeout | bad_body."""
    req = {"endpoint": endpoint, "params": params or {}, "token": token}
    if rid:
        req["requestId"] = rid
    agent = os.environ.get("MIF_AGENT_TAG")
    if agent:
        req["agent"] = agent
    if read_timeout and read_timeout > 150:
        req["jobTimeout"] = read_timeout - 10       # Houdini's own wait ends before this client's read does
    body = json.dumps(req).encode("utf-8")
    sock = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(connect_timeout)
        try:
            sock.connect(("127.0.0.1", int(port)))
        except socket.timeout:
            return "connect_timeout", None
        except OSError:
            return "refused", None
        sock.settimeout(read_timeout)
        try:
            sock.sendall(HEADER.pack(len(body)) + body)
            head = _recv_exact(sock, HEADER.size)
            if head is None:
                return "empty", None
            (length,) = HEADER.unpack(head)
            if length <= 0 or length > MAX_FRAME:
                return "bad_body", {"length": length}
            data = _recv_exact(sock, length)
            if data is None:
                return "cut", None
        except socket.timeout:
            return "read_timeout", None
        except OSError:
            return "cut", None
        try:
            out = json.loads(data.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return "bad_body", {"body": data[:400].decode("utf-8", "replace")}
        if not isinstance(out, dict):
            return "bad_body", {"body": str(out)[:400]}
        return "reply", out
    finally:
        if sock is not None:
            try:      # SO_LINGER {1, 0}: no TIME_WAIT per call
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if _IS_WIN else "ii", 1, 0))
            except OSError:
                pass
            sock.close()


_TOKEN_OK = {}


def _raw(port, endpoint, params=None, rid=None, read_timeout=5.0, expect_pid=None):
    """_raw_once, sent only to a listener identified first: the port's owner must be expect_pid and
    run as this user, else nothing is sent and the kind is wrong_listener."""
    if _CRED is not None:
        try:
            holder = _CRED.listening_pid(int(port)) if expect_pid else None
        except Exception:  # noqa: BLE001 - an unreadable table is unverified, not a refusal
            holder = None
        if expect_pid and holder and str(holder) != str(expect_pid):
            return "wrong_listener", {"pid": holder, "expected": expect_pid}
        who = _CRED.listener_check(int(port))
        if not who.get("ok"):
            return "wrong_listener", {"pid": who.get("pid"), "reason": who.get("reason")}
    tokens = _tokens()
    if not tokens:
        return "no_token", None
    last = _TOKEN_OK.get(port)
    if last in tokens:
        tokens = [last] + [t for t in tokens if t != last]
    out = None
    for tok in tokens:
        out = _raw_once(port, endpoint, params, rid, read_timeout, CONNECT_TIMEOUT, tok)
        refused = out[0] == "reply" and out[1].get("refusedRule") == "token" and out[1].get("backend") == "houdini"
        if not refused:
            if out[0] == "reply":
                _TOKEN_OK[port] = tok
            return out
    return out


def _clean(data):
    data = dict(data)
    for k in ("backend", "protocol", "instance"):
        data.pop(k, None)
    return data


# ---------------------------------------------------------------------------------------------------------------------
# Which Houdini, and in what state
# ---------------------------------------------------------------------------------------------------------------------
_NO_INSTANCE = ("no Houdini with the MifHoudini package is listening (registry %s). Install tools/houdini-addon as a "
                "Houdini package and start Houdini, or run hython -c \"import mifhoudini; "
                "mifhoudini.serve_forever()\", then call again.")


def _resolve(pid=None):
    """{"ok": True, "row": row} for the one Houdini this call goes to, or a typed failure."""
    want = pid or _PIN["pid"]
    rows = list_instances()
    if want:
        rows = [r for r in rows if str(r.get("pid")) == str(want)]
        if not rows:
            return {"ok": False, "editorState": "noInstance", "retryable": True, "ran": False, "pid": want,
                    "error": "no Houdini with pid %s is listening (registry %s); hou_instances lists the live ones"
                             % (want, registry_dir())}
    if not rows:
        return {"ok": False, "editorState": "noInstance", "retryable": True, "ran": False,
                "error": _NO_INSTANCE % registry_dir()}
    if len(rows) > 1:
        return {"ok": False, "editorState": "selectInstance", "retryable": False, "ran": False,
                "instances": [_public(r) for r in rows],
                "error": "%d Houdinis are listening; hou_use(pid) picks one." % len(rows)}
    return {"ok": True, "row": rows[0]}


def state_of(pid=None):
    """Houdini's state as a client measures it: ready with its status, or a typed editorState."""
    where = _resolve(pid)
    if not where.get("ok"):
        return where
    row = where["row"]
    kind, data = _raw(row["port"], "status", {}, None, read_timeout=5.0, expect_pid=row["pid"])
    if kind == "reply" and data.get("ok"):
        if str(data.get("pid")) != str(row["pid"]) or str(data.get("instance")) != str(row["pid"]):
            return {"ok": False, "editorState": "wrongInstance", "retryable": False, "ran": False,
                    "expected": _public(row), "answered": {"pid": data.get("pid")},
                    "error": "port %s answered for another process; nothing was sent to it" % row["port"]}
        out = _clean(data)
        out["editorState"] = "ready"
        out["preview"] = True       # until every row of a dev test passes
        ver = tuple(out.get("houdiniVersion") or ())[:2]
        if ver and ver < MINIMUM_HOUDINI:
            out["ok"] = False
            out["refusedRule"] = "houdini-version"
            out["error"] = "Houdini %s is older than %d.%d, which the package needs" % (out.get("houdini"),
                                                                                      *MINIMUM_HOUDINI)
        elif out.get("houdini") and not any(str(out["houdini"]).startswith(t) for t in TESTED_HOUDINI):
            out["untestedHoudini"] = ("no suite has run on Houdini %s; calls work as the documented API says, "
                                      "unmeasured" % out.get("houdini"))
        return out
    return _failed_state(row, kind, data, None, None, False)


def _failed_state(row, kind, data, rid, endpoint, may_have_run):
    base = {"ok": False, "pid": row.get("pid"), "port": row.get("port"), "hip": row.get("hip")}
    if rid:
        base["requestId"] = rid
    if kind == "wrong_listener":
        return dict(base, editorState="wrongInstance", retryable=False, ran=False, holder=(data or {}).get("pid"),
                    error="the port %s is held by %s, not the registry's Houdini (pid %s); nothing was sent"
                          % (row.get("port"), (data or {}).get("reason") or "pid %s" % (data or {}).get("pid"),
                             row.get("pid")))
    if kind == "no_token":
        return dict(base, editorState="wrongInstance", refusedRule="token", retryable=False, ran=False,
                    error="no token to send: set MIF_BRIDGE_TOKEN, or start Houdini once so it writes %s"
                          % _token_source())
    if kind == "reply" and (data or {}).get("refusedRule") == "token":
        return dict(base, editorState="wrongInstance", refusedRule="token", retryable=False, ran=False,
                    error="Houdini refused this client's token (%s); set the same token on both sides"
                          % _token_source())
    if not PROCESS["alive"](row.get("pid")):
        return dict(base, editorState="down", retryable=False, outcomeUnknown=may_have_run or None,
                    ran=None if may_have_run else False, error="the Houdini (pid %s) is gone" % row.get("pid"))
    if kind in ("refused", "connect_timeout") and (row.get("_rowAge") or 0) < STARTING_GRACE_S:
        return dict(base, editorState="starting", retryable=True, ran=False,
                    error="Houdini is starting; call again in a moment")
    if may_have_run:
        return dict(base, editorState="stalled", retryable=False, outcomeUnknown=True, checkWith="hou_request_status",
                    error="Houdini did not answer %s in %g s (a cook, a render or a dialog holds its main thread). It "
                          "may have run: read the target before sending a changed call; the identical call within "
                          "%d s replays its first reply" % (endpoint, CALL_TIMEOUT, KEEP_SECONDS))
    return dict(base, editorState="stalled", retryable=True, ran=False,
                error="the Houdini (pid %s) is not answering on port %s (%s)" % (row.get("pid"), row.get("port"), kind))


# ---------------------------------------------------------------------------------------------------------------------
# The choke point
# ---------------------------------------------------------------------------------------------------------------------
def _check_params(endpoint, payload):
    """The table's own check, client side, so a guessed key is refused without a round trip (Houdini checks again)."""
    row = TABLE.get(endpoint)
    if row is None:
        return {"ok": False, "ran": False, "error": "no Houdini endpoint %s in %s" % (endpoint, ENDPOINTS_FILE)}
    accepted = row.get("params") or {}
    unknown = sorted(k for k in payload if k not in accepted)
    if unknown:
        return {"ok": False, "ran": False, "refusedRule": "params", "unknownParams": unknown,
                "acceptedParams": sorted(accepted), "error": "%s takes no %s; nothing ran" % (endpoint, ", ".join(unknown))}
    missing = sorted(k for k, spec in accepted.items() if spec.get("required") and payload.get(k) is None)
    if missing:
        return {"ok": False, "ran": False, "refusedRule": "params", "missingParams": missing,
                "error": "%s needs %s; nothing ran" % (endpoint, ", ".join(missing))}
    return None


def _instance_changed(out, rid, pid, started):
    """An unknown id this server sent to another Houdini: instanceChanged true and the instance it went to."""
    with _LOCK:
        sent = _SENT.get(rid)
    if out.get("state") != "unknown" or not sent:
        return
    changed = str(pid) != str(sent["pid"])
    try:     # the same float the package wrote to the registry; a second's slack covers a printing difference
        changed = changed or abs(float(started) - float(sent["startedAt"])) > 1.0
    except (TypeError, ValueError):
        pass
    out["instanceChanged"] = changed
    if changed:
        out["sentTo"] = sent
        out["note"] = ("the id went to a Houdini that has since restarted, whose records are gone: its outcome is "
                       "unknown, so read the target to see whether it landed")


def _houdini(endpoint, /, _timeout=None, _pid=None, **payload):
    """Call one endpoint on the pinned (or only) Houdini. Never raises. None means "not given" and is dropped."""
    payload = {k: v for k, v in payload.items() if v is not None}
    bad = _check_params(endpoint, payload)
    if bad:
        return bad
    where = _resolve(_pid)
    if not where.get("ok"):
        return where
    row = where["row"]
    write = (TABLE.get(endpoint) or {}).get("access") == "write"
    key = (row["pid"], endpoint, json.dumps(payload, sort_keys=True))
    now = time.time()
    with _LOCK:
        for k in [k for k, (_r, t) in _TIMED_OUT.items() if now - t > KEEP_SECONDS]:
            _TIMED_OUT.pop(k, None)
        held = _TIMED_OUT.get(key)
    rid = held[0] if held else "hou-" + uuid.uuid4().hex[:24]
    timeout = float(_timeout or CALL_TIMEOUT)
    with _LOCK:
        _SENT[rid] = {"pid": row["pid"], "startedAt": row.get("startedAt")}
        while len(_SENT) > SENT_KEEP:
            _SENT.pop(next(iter(_SENT)))
    kind, data = _raw(row["port"], endpoint, payload, rid, read_timeout=timeout, expect_pid=row["pid"])
    if kind == "reply":
        if data.get("refusedRule") == "token":
            return _failed_state(row, kind, data, rid, endpoint, False)
        if data.get("backend") != "houdini" or str(data.get("instance")) != str(row["pid"]):
            return {"ok": False, "editorState": "wrongInstance", "retryable": False, "outcomeUnknown": write or None,
                    "error": "the reply did not come from the registry's Houdini (pid %s)" % row["pid"]}
        with _LOCK:
            _TIMED_OUT.pop(key, None)
        out = _clean(data)
        if endpoint == "request_status":
            _instance_changed(out, payload.get("requestId"), data.get("instance"), data.get("instanceStartedAt"))
        if out.get("outcomeUnknown") and write:
            with _LOCK:
                _TIMED_OUT[key] = (rid, now)
            out.setdefault("requestId", rid)
        return out
    if kind in ("read_timeout", "cut", "empty") and write:
        with _LOCK:
            _TIMED_OUT[key] = (rid, now)
    return _failed_state(row, kind, data, rid, endpoint, write and kind in ("read_timeout", "cut", "empty"))


def use(pid):
    """Pin this MCP server to one Houdini by pid (hou_use); no pid unpins."""
    if not pid:
        _PIN["pid"] = None
        return {"ok": True, "pinned": None}
    rows = [r for r in list_instances() if str(r.get("pid")) == str(pid)]
    if not rows:
        return {"ok": False, "editorState": "noInstance", "error": "no listening Houdini has pid %s; nothing was pinned"
                % pid, "instances": [_public(r) for r in list_instances()]}
    _PIN["pid"] = int(rows[0]["pid"])
    return {"ok": True, "pinned": _PIN["pid"], "instance": _public(rows[0])}


SEND_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
