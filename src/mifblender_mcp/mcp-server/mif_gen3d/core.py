# Copyright 2026 Mifsopo. All Rights Reserved.
"""The parts every gen3d piece shares: the gates, the key files, redaction, the one network call, the home folder.

THE GATES. Three already exist for generative tools - MIF_GENERATIVE=off on this server, and an
Unreal project's or the open .blend's non-generative mode - and server.py hands its own check in as GEN_BLOCK, so the
cloud layer obeys exactly the switches the local bl_gen_* tools obey. On top, nothing is enabled until the person names
a provider in MIF_GEN3D_PROVIDERS. A refusal from either sends nothing.

THE KEY (4.2). Read from a file only - MIF_GEN3D_<NAME>_KEY_FILE, default %LOCALAPPDATA%/MifBridge/gen3d_<name>.key -
never a parameter, never an environment value (an MCP client's config file is where people paste their environment, and
then paste the config into an issue). It is never returned, logged, put in a url or an error: every text that leaves the
package passes redact(), which removes each key this process has read and any 16+ character piece of one.

THE NETWORK (3.2). REQUEST is the only call that leaves the machine; a suite replaces it with a fake that records what
would have been sent, the same seam as mif_roblox/opencloud.py's. Never raise: every failure is {"ok": False, ...}.
"""
import json
import os
import re
import urllib.error
import urllib.request
import uuid

HTTP_TIMEOUT = 120.0
_NAME = re.compile(r"^[a-z][a-z0-9_]{1,31}$")
_SEEN_KEYS = set()          # every key value this process read, so redact() can find it in any text
MIN_PIECE = 16              # a key piece this long anywhere in a text is redacted too

# server.py replaces this with its own _gen_block (None, or which switch holds generation off: server, unreal, blender).
# Standing alone (a suite), only this server's MIF_GENERATIVE is read.
_OFF_WORDS = ("0", "false", "no", "off", "non-generative")


def _env_block():
    raw = (os.environ.get("MIF_GENERATIVE", "") or os.environ.get("MIF_ALLOW_GENERATIVE", "")).strip().lower()
    return "server" if raw in _OFF_WORDS else None


GEN_BLOCK = _env_block
_OFF_WHERE = {
    "server": "for this MCP server (MIF_GENERATIVE=off)",
    "unreal": "for this Unreal project (its mode is non-generative)",
    "blender": "for the open Blender file (its mode is non-generative)",
}


def home():
    """<LOCALAPPDATA>/MifBridge/gen3d, or MIF_GEN3D_HOME (a suite points it at a scratch folder)."""
    return os.environ.get("MIF_GEN3D_HOME") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "MifBridge", "gen3d")


def enabled_providers():
    """The names MIF_GEN3D_PROVIDERS lists, lower case, in order, no repeats. Empty by default."""
    raw = os.environ.get("MIF_GEN3D_PROVIDERS", "") or ""
    out = []
    for part in raw.split(","):
        p = part.strip().lower()
        if p and p not in out:
            out.append(p)
    return out


def gate(tool, provider=None, known=()):
    """None when the call may go on, else the refusal. Checked before any parameter is read or anything is sent."""
    try:
        by = GEN_BLOCK()
    except Exception:  # noqa: BLE001 - a check that cannot answer holds generation off rather than letting it through
        by = "server"
    if by:
        return {"ok": False, "generativeAllowed": False, "generativeOffBy": by, "sent": False,
                "error": "%s is generative (it sends a prompt or image to a cloud 3D generation service) and generative "
                         "tools are off %s, so nothing was sent." % (tool, _OFF_WHERE.get(by, by))}
    if provider is None:
        return None
    enabled = enabled_providers()
    if not enabled:
        return {"ok": False, "sent": False, "enabled": [],
                "error": "%s: no cloud generation provider is enabled, so nothing was sent. The person enables one by "
                         "setting MIF_GEN3D_PROVIDERS (a comma list, e.g. %s) in this MCP server's config and putting "
                         "their own key in its key file (gen3d_status names the path)." % (tool, ",".join(known) or "name")}
    if not isinstance(provider, str) or provider.strip().lower() not in enabled:
        return {"ok": False, "sent": False, "enabled": enabled,
                "error": "%s: provider %r is not enabled here (MIF_GEN3D_PROVIDERS lists %s), so nothing was sent."
                         % (tool, provider, ", ".join(enabled))}
    if provider.strip().lower() not in known:
        return {"ok": False, "sent": False, "enabled": enabled,
                "error": "%s: MIF_GEN3D_PROVIDERS names %r, which no adapter here implements (known: %s)."
                         % (tool, provider, ", ".join(known))}
    return None


def key_file(name):
    env = "MIF_GEN3D_%s_KEY_FILE" % name.upper()
    raw = (os.environ.get(env) or "").strip()
    if raw:
        return os.path.abspath(os.path.expanduser(raw))
    return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "MifBridge", "gen3d_%s.key" % name)


def read_key(name, lines=1):
    """(values or None, why). values is a list of `lines` non-empty stripped lines. The values are never returned to a
    caller of a tool: only adapters see them, and they are remembered for redact()."""
    path = key_file(name)
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            rows = [r.strip() for r in fh.read().splitlines() if r.strip()]
    except FileNotFoundError:
        return None, "no key file at %s" % path
    except (OSError, UnicodeDecodeError) as exc:
        return None, "the key file at %s could not be read (%s)" % (path, type(exc).__name__)
    if len(rows) != lines:
        return None, "the key file at %s must hold %d non-empty line%s, it holds %d" % (
            path, lines, "" if lines == 1 else "s", len(rows))
    if any(len(r) < 8 or any(c.isspace() for c in r) for r in rows):
        return None, "the key file at %s holds a line too short or with spaces inside to be a key" % path
    _SEEN_KEYS.update(rows)
    return rows, None


def tier(name):
    """The plan the person says their key is on: free, paid, or unknown (MIF_GEN3D_<NAME>_TIER)."""
    raw = (os.environ.get("MIF_GEN3D_%s_TIER" % name.upper()) or "").strip().lower()
    return raw if raw in ("free", "paid") else "unknown"


def daily_limit(name):
    raw = (os.environ.get("MIF_GEN3D_%s_DAILY_CREDITS" % name.upper()) or "").strip()
    try:
        v = float(raw)
    except ValueError:
        return None
    return v if v > 0 else None


def redact(value):
    """value with every key this process read, and any MIN_PIECE-long piece of one, replaced. Strings, lists and dicts."""
    if isinstance(value, str):
        out = value
        for k in sorted(_SEEN_KEYS, key=len, reverse=True):
            if k in out:
                out = out.replace(k, "[key]")
            if len(k) > MIN_PIECE:
                for i in range(0, len(k) - MIN_PIECE + 1):
                    piece = k[i:i + MIN_PIECE]
                    if piece in out:
                        out = out.replace(piece, "[key]")
        return out
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact(v) for v in value)
    if isinstance(value, dict):
        return {redact(k) if isinstance(k, str) else k: redact(v) for k, v in value.items()}
    return value


def strip_query(url):
    """A result url without its query string: signed download urls carry their credential there."""
    return url.split("?", 1)[0] if isinstance(url, str) else url


def _urlopen(method, url, headers, body, timeout):
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in (exc.headers or {}).items()}, exc.read() or b""


# (method, url, headers dict, body bytes or None, timeout) -> (status, lower-cased headers dict, body bytes).
# It raises only when nothing came back (a connection that failed or dropped): call() turns that into sentUnknown.
REQUEST = _urlopen


class SendLost(Exception):
    """The request may have reached the service and no answer came back."""


def call(method, url, headers=None, body=None, timeout=HTTP_TIMEOUT):
    """(status, headers, body bytes). A request that raised before an answer is SendLost: the caller decides whether
    that is harmless (a read) or a maybe-made paid job."""
    try:
        return REQUEST(method, url, dict(headers or {}), body, timeout)
    except Exception as exc:  # noqa: BLE001 - any failure without an answer
        raise SendLost("%s: %s" % (type(exc).__name__, redact(str(exc))[:300])) from None


def json_body(raw):
    """A response body as JSON, or None."""
    try:
        return json.loads(raw.decode("utf-8")) if raw else None
    except (ValueError, UnicodeDecodeError):
        return None


def multipart(fields, files):
    """(body bytes, content type). fields: {name: str}; files: [(field, filename, content_type, bytes)]."""
    boundary = "mifgen3d" + uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                      % (boundary, name, value)).encode("utf-8"))
    for field, filename, ctype, data in files:
        parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"; filename=\"%s\"\r\nContent-Type: %s\r\n\r\n"
                      % (boundary, field, filename, ctype)).encode("utf-8") + data + b"\r\n")
    parts.append(("--%s--\r\n" % boundary).encode("utf-8"))
    return b"".join(parts), "multipart/form-data; boundary=%s" % boundary


IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def read_image(path, max_bytes):
    """(bytes, content type, error). Only a path the caller named; only the types every adapter here accepts."""
    if not isinstance(path, str) or not path.strip():
        return None, None, "an image is a path to a .png, .jpg or .webp file"
    p = os.path.abspath(os.path.expanduser(path.strip()))
    ctype = IMAGE_TYPES.get(os.path.splitext(p)[1].lower())
    if ctype is None:
        return None, None, "%s: an image must be .png, .jpg, .jpeg or .webp" % p
    try:
        size = os.path.getsize(p)
    except OSError:
        return None, None, "no such image: %s" % p
    if size == 0:
        return None, None, "%s is empty (0 bytes)" % p
    if size > max_bytes:
        return None, None, "%s is %d bytes; this provider takes at most %d" % (p, size, max_bytes)
    with open(p, "rb") as fh:
        return fh.read(), ctype, None


def valid_name(name):
    return isinstance(name, str) and bool(_NAME.match(name))
