# Copyright 2026 Mifsopo. All Rights Reserved.
"""The loopback relay the web and JS hosts dial out to.

A Phaser page, a PlayCanvas tab, Figma's plugin iframe and a Cocos Creator extension each long-poll one relay, one relay
per program on its own port. The queue, the at-most-once dispatch, the hello/poll/reply protocol, request records, blobs
and the journal are mif_roblox.daemon.Daemon's, inherited here and not copied. What differs (section 3):

- an Origin header is allowed when it is on this program's list (a page IS the host here) and every other is refused 403
  before anything is read; an OPTIONS preflight from an allowed origin is answered with CORS and Private Network Access;
- the token is mandatory and never the Roblox default "dev": the origin "null" is shared by every sandboxed iframe;
- a second host is told apart by its hostKey (a page cannot read its own pid), and /plugin/bye ends a session at once;
- status names the program and the host's page or file.

    python tools/mcp-server/mif_web/relay.py phaser [--port 8601]      # alone
    WebRelay("phaser").start()                                          # as a thread (backend.py does this)

Standard library only, plus the Roblox daemon beside it. Never raises out of a request.
"""
import argparse
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
import uuid
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(HERE))

from mif_roblox import daemon as _D          # noqa: E402 - the proven queue this relay inherits

PROTOCOL = 1
BACKEND = "web-relay"
LOOPBACK_ORIGINS = ("http://localhost:*", "http://127.0.0.1:*")
# Each program: its default port and the origins its host sends.
PROGRAMS = {
    "phaser": {"port": 8601, "origins": LOOPBACK_ORIGINS, "title": "Phaser",
               "start": "run the project's dev server with the mifbridge Vite plugin (tools/web-bridge/phaser) and open the "
                        "game's page"},
    "playcanvas": {"port": 8602, "origins": ("https://playcanvas.com",) + LOOPBACK_ORIGINS, "title": "PlayCanvas",
                   "start": "open the project in the PlayCanvas Editor and run the MifBridge snippet in its console "
                            "(tools/web-bridge/README.md, section PlayCanvas), or open a page that runs the engine with "
                            "mifbridge-playcanvas.js"},
    "cocos": {"port": 8603, "origins": (), "title": "Cocos Creator",
              "start": "open the project in Cocos Creator 3.8 with the mifbridge extension enabled "
                       "(Extension > Extension Manager)"},
    "figma": {"port": 8604, "origins": ("null",), "title": "Figma",
              "start": "run Plugins > Development > MifBridge in the Figma desktop app, paste the token and press Connect"},
    # the Construct 3 editor page dials http://localhost:<port> (its CSP allows connect-src http://localhost:* only)
    "construct": {"port": 8643, "origins": ("https://editor.construct.net",), "title": "Construct 3",
                  "start": "install the MifBridge addon (tools/web-bridge/construct, Menu > View > Addon manager), place one "
                           "MifBridge object on a layout of the open project and paste the token when it asks; Chrome asks "
                           "once to let editor.construct.net reach this computer: allow it"},
}
# A page retries its hello every 2 s, so a call waits this long for an expected host, not the Roblox daemon's 90 s.
HOST_WAIT = float(os.environ.get("MIF_WEB_HOST_WAIT", "10"))
HOST_KEY = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")


def home(program=None):
    base = os.environ.get("MIF_WEB_HOME") or os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"),
                                                          "MifBridge", "Web")
    return os.path.join(base, program) if program else base


_TOKEN_LOCK = threading.Lock()


def token():
    """MIF_WEB_TOKEN, else the machine's token file, made on first use (32 random hex). Never "dev"."""
    env = os.environ.get("MIF_WEB_TOKEN")
    if env:
        return env
    path = os.path.join(home(), "token.txt")
    with _TOKEN_LOCK:
        try:
            with open(path, encoding="utf-8") as fh:
                got = fh.read().strip()
            if len(got) >= 16:
                return got
        except OSError:
            pass
        os.makedirs(os.path.dirname(path), exist_ok=True)
        got = secrets.token_hex(16)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(got)
        return got


# Figma's plugin can reach only the origin its manifest names (devAllowedDomains http://localhost:8604) and its ui.html
# dials that port, so its relay never moves: MIF_WEB_PORT_FIGMA is ignored, and figma_status says so when it is set
# (2026-12-03 accuracy audit: the relay honoured it and moved where the plugin never dials).
FIXED_PORT = {"figma"}


def port_of(program):
    env = os.environ.get("MIF_WEB_PORT_%s" % program.upper())
    if program in FIXED_PORT:
        return PROGRAMS[program]["port"]
    return int(env) if env and env.isdigit() else PROGRAMS[program]["port"]


def port_note(program):
    """The note status carries when an override is set that this program's host cannot follow, else None."""
    env = os.environ.get("MIF_WEB_PORT_%s" % program.upper())
    if program in FIXED_PORT and env:
        return ("MIF_WEB_PORT_%s=%s is ignored: the %s plugin dials only port %d (its manifest allows no other)"
                % (program.upper(), env, PROGRAMS[program]["title"], PROGRAMS[program]["port"]))
    return None


def origins_of(program):
    extra = [o.strip() for o in (os.environ.get("MIF_WEB_ORIGINS_%s" % program.upper()) or "").split(",") if o.strip()]
    return tuple(PROGRAMS[program]["origins"]) + tuple(extra)


def origin_allowed(origin, allowed):
    """True when origin matches an entry: exact, or scheme://host:* for that host on any port (or none)."""
    if origin is None:
        return False
    for a in allowed:
        if a == origin:
            return True
        if a.endswith(":*"):
            stem = a[:-2]
            if origin == stem or (origin.startswith(stem + ":") and origin[len(stem) + 1:].isdigit()):
                return True
    return False


class WebRelay(_D.Daemon):
    def __init__(self, program, port=None, token_value=None, hold=None, journal_dir=None, plugin_wait=None,
                 expect_up=None, origins=None):
        if program not in PROGRAMS:
            raise ValueError("program is one of %s, got %r" % (", ".join(sorted(PROGRAMS)), program))
        super().__init__(port=port_of(program) if port is None else port, hold=hold,
                         token_value=token() if token_value is None else token_value,
                         journal_dir=journal_dir or home(program),
                         plugin_wait=HOST_WAIT if plugin_wait is None else plugin_wait, expect_up=expect_up)
        self.program = program
        self.origins = tuple(origins) if origins is not None else origins_of(program)
        self._hello_lock = threading.Lock()

    def start(self):
        self.server = _D.bind_server(self.port, _WebHandler)
        self.server.mif = self
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, name="mif-web-relay-" + self.program, daemon=True)
        self.thread.start()
        self.journal({"ev": "relay-start", "program": self.program, "port": self.port, "pid": os.getpid(),
                      "protocol": PROTOCOL})
        return self

    # ---------------------------------------------------------------- state
    def connected(self):
        # a page has no pid of its own: connected means it polled within hold + GRACE, or runs a call now
        if self.last_seen is not None and time.monotonic() - self.last_seen <= self.hold + _D.GRACE:
            return True
        return self.busy() is not None

    def expected(self):
        now = time.monotonic()
        if self.session is None:
            return "daemonNew" if now - self.started_mono < self.expect_up else None
        if self.last_seen is not None and now - self.last_seen < self.expect_seen:
            return "pluginRecent"
        return None

    def status(self):
        s = self.session or {}
        with self.cond:
            queued = sum(1 for r in self.queue if r.state == "queued")
        conn = self.connected()
        return {"ok": True, "backend": BACKEND, "program": self.program, "protocol": PROTOCOL, "pid": os.getpid(),
                "port": self.port, "hold": self.hold, "upSeconds": round(time.time() - self.started, 1), "queued": queued,
                "origins": list(self.origins),
                "host": {"connected": conn, "expected": None if conn else self.expected(), "busy": self.busy(),
                         "lastSeenAgeMs": None if self.last_seen is None else int((time.monotonic() - self.last_seen) * 1000),
                         "sessionId": s.get("id"), "client": s.get("plugin"), "programVersion": s.get("programVersion"),
                         "page": s.get("page"), "hostKey": s.get("hostKey"), "mode": s.get("mode"),
                         "origin": s.get("origin")},
                "owner": {"pid": os.getpid(), "script": os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else None,
                          "standalone": STANDALONE}}

    # ---------------------------------------------------------------- host routes
    def hello(self, body):
        proto = body.get("protocol")
        if proto != PROTOCOL:
            older = "the host" if isinstance(proto, int) and proto < PROTOCOL else "this relay"
            return 200, {"ok": False, "refusedRule": "protocol", "protocol": PROTOCOL, "hostProtocol": proto,
                         "error": "protocol mismatch: the host speaks %r, this relay %d; %s is older - update it"
                                  % (proto, PROTOCOL, older)}
        if body.get("program") != self.program:
            return 200, {"ok": False, "refusedRule": "program",
                         "error": "this relay (port %d) serves %s, and the host says it is %r: point it at port %d"
                                  % (self.port, self.program, body.get("program"),
                                     PROGRAMS.get(body.get("program"), {}).get("port", 0))}
        key = body.get("hostKey")
        if not isinstance(key, str) or not HOST_KEY.match(key):
            return 200, {"ok": False, "error": "hello needs hostKey: 1-80 letters, digits, _ . : -"}
        with self._hello_lock, self.cond:
            old = self.session
            if old and old.get("hostKey") != key and self.connected():
                busy = self.busy()
                self.journal({"ev": "hello-refused", "holder": old.get("hostKey"), "from": key})
                return 200, {"ok": False, "refusedRule": "session-held", "holderPage": old.get("page"), "busy": busy,
                             "error": "this relay (port %d) is held by another %s host (%s), which is %s; this one was not "
                                      "let in. It is let in once that one closes or stops polling (%d s)"
                                      % (self.port, PROGRAMS[self.program]["title"], old.get("page"),
                                         "running %s" % busy["op"] if busy else "polling", int(self.hold + _D.GRACE))}
            self.session = {"id": uuid.uuid4().hex, "protocol": proto, "plugin": str(body.get("client"))[:80],
                            "programVersion": str(body.get("programVersion"))[:60], "page": str(body.get("page"))[:300],
                            "hostKey": key, "origin": body.get("_origin"),
                            "mode": body.get("mode") if body.get("mode") in _D.MODES else None, "since": time.time()}
            self.last_seen = time.monotonic()
            self.cond.notify_all()
            carried = {u["id"]: u["reply"] for u in (body.get("undelivered") or [])
                       if isinstance(u, dict) and isinstance(u.get("id"), str) and isinstance(u.get("reply"), dict)}
            recovered = 0
            for r in self.records.values():
                if r.id in carried and r.state in ("handing", "dispatched", "late", "orphaned"):
                    r.reply, r.state, r.done = dict(carried[r.id], deliveredOnHello=True), "done", time.monotonic()
                    r.event.set()
                    recovered += 1
                elif old and r.state in ("handing", "dispatched") and r.session == old["id"]:
                    r.state, r.done = "orphaned", time.monotonic()
                    r.event.set()
        self.journal({"ev": "hello", "session": self.session["id"], "page": self.session["page"],
                      "programVersion": self.session["programVersion"], "recovered": recovered})
        return 200, {"ok": True, "sessionId": self.session["id"], "protocol": PROTOCOL, "hold": self.hold,
                     "replyOnPoll": True, "port": self.port, "program": self.program}

    def bye(self, body):
        """The host is going (a page unloads, a plugin closes): its session ends now, so the next host is let in at once.
        Calls it held end outcomeUnknown, as a re-hello leaves them."""
        with self.cond:
            if not self._session_ok(body):
                return 200, {"ok": True, "ended": False}
            sid = self.session["id"]
            for r in self.records.values():
                if r.state in ("handing", "dispatched") and r.session == sid:
                    r.state, r.done = "orphaned", time.monotonic()
                    r.event.set()
            self.session, self.last_seen = None, None
            self.cond.notify_all()
        self.journal({"ev": "bye", "session": sid})
        return 200, {"ok": True, "ended": True}

    # ---------------------------------------------------------------- MCP route
    def call(self, body):
        if body.get("op") == "set_mode":
            return 200, {"ok": False, "ran": False, "refusedRule": "mode",
                         "error": "the write mode is the person's, set in the host; nothing over the bridge sets it"}
        code, out = super().call(body)
        title, tool = PROGRAMS[self.program]["title"], "%s_request_status" % self.program
        if out.get("editorState") == "noPlugin":
            held = (" It was held %.1f s for a host that was expected (%s) and none came." %
                    (out.get("waitedSeconds") or 0, out.get("pluginExpected")) if out.get("pluginExpected") else "")
            out["error"] = ("no %s host has polled this relay (port %d) in the last %d s. To start one: %s.%s"
                            % (title, self.port, int(self.hold + _D.GRACE), PROGRAMS[self.program]["start"], held))
        elif out.get("outcomeUnknown"):
            out["checkWith"] = "%s requestId=%s" % (tool, out.get("requestId"))
            out["error"] = ("the %s host took this call and did not answer (or went away): it may have run. Read the "
                            "target, or ask %s for the late reply, before sending anything else" % (title, tool))
        return code, out


class _WebHandler(_D._Handler):
    server_version = "MifBridgeWeb"

    def _cors(self):
        origin = self.headers.get("Origin")
        if origin is not None and origin_allowed(origin, self.server.mif.origins):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Mif-Token")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Max-Age", "600")

    def _send(self, code, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.send_header("X-Mif-Backend", BACKEND)
        self.send_header("X-Mif-Protocol", str(PROTOCOL))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _guard(self, need_token=True):
        origin = self.headers.get("Origin")
        if origin is not None and not origin_allowed(origin, self.server.mif.origins):
            return 403, {"ok": False, "refusedRule": "origin",
                         "error": "Origin %r is not one this %s relay serves: refused" % (origin[:120], self.server.mif.program)}
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if host not in _D.LOOPBACK_HOSTS:
            return 403, {"ok": False, "refusedRule": "host", "error": "Host %r is not loopback: refused" % host}
        if need_token:
            got = self.headers.get("X-Mif-Token") or ""
            if not hmac.compare_digest(got.encode("utf-8"), self.server.mif.token.encode("utf-8")):
                return 403, {"ok": False, "refusedRule": "token",
                             "error": "X-Mif-Token is missing or wrong: the host needs the token in "
                                      "%%LOCALAPPDATA%%/MifBridge/Web/token.txt (or MIF_WEB_TOKEN)"}
        return None

    def do_OPTIONS(self):
        refused = self._guard(need_token=False)
        if refused:
            return self._send(*refused)
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        return None

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/plugin/bye", "/plugin/hello"):
            return super().do_POST()
        refused = self._guard()
        if refused:
            return self._send(*refused)
        body, err = self._body()
        if err:
            return self._send(*err)
        body["_origin"] = self.headers.get("Origin")
        d = self.server.mif
        try:
            code, out = (d.bye if path == "/plugin/bye" else d.hello)(body)
        except Exception as exc:  # noqa: BLE001 - one bad request never takes the relay down
            code, out = 500, {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        return self._send(code, out)


STANDALONE = False


def main(argv):
    global STANDALONE
    STANDALONE = True
    ap = argparse.ArgumentParser()
    ap.add_argument("program", choices=sorted(PROGRAMS))
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--hold", type=float, default=None)
    a = ap.parse_args(argv)
    try:
        r = WebRelay(a.program, port=a.port, hold=a.hold).start()
    except OSError as exc:
        print("cannot listen: %s" % exc)
        return 1
    print("MifBridge %s relay: pid %d, 127.0.0.1:%d, protocol %d" % (a.program, os.getpid(), r.port, PROTOCOL))
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        r.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
