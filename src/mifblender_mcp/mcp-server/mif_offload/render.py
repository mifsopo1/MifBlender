# Copyright 2026 Mifsopo. All Rights Reserved.
"""Render offload: each chunk of a saved Blender scene's frames renders on this machine or on a render seat the person
set up, chosen by measured free memory and the render lock, and every frame is checked before it is kept.

WHAT A SEAT IS. A machine the person set up and listed in their own seat config (render_seats.json, below): a host, an
SSH user and key, the Blender there (a path, or a path with {major} {minor} {patch} filled from this session's version),
and a work folder. It is reached with ssh and scp, with the person's key, from THIS process. The add-on's socket stays
on this machine: the add-on is asked only for ping and render_farm_job over its usual local socket, and nothing about
its token goes into a script, a command line or an environment that leaves here (ssh runs with every *TOKEN*,
*SECRET* and *PASSWORD* variable taken out of its environment).

THE DATA PATH, one call:
  1. ping (the session's Blender version and pid -> its program) and render_farm_job (the add-on's farm job: the saved
     .blend, the scene, the frame chunks and the external files a farm machine would miss) - refused here if the
     session is unsaved, dirty, has no camera, writes a movie, or misses a file on THIS machine (a missing file renders
     pink everywhere, so nothing is rendered).
  2. Every seat used is probed (ssh, its Blender's --version, free memory, jobs running): a seat that does not answer,
     has no Blender at its path, or runs another version REFUSES THE CALL - nothing is rendered or sent.
  3. PACK: a headless Blender of the session's own build opens the saved file, packs every external file
     (bpy.ops.file.pack_all) and saves a copy (save_as_mainfile copy=True; the original is not touched). What could
     not be packed (an image sequence, a movie clip, a cache, a linked library) is sent beside the copy and relinked
     there by its exact stored path (relink_plan, 2026-12-02); only a datablock inside a linked library, or one with
     no file found here, still keeps every chunk here - a byte copy without it would render pink.
  4. ROUTE each chunk (one worker per slot):
       here   - when this machine has min_local_free_gb free (measured: the OS's available memory) and the render lock
                is free. The lock is the machine-wide heavy-job slot every child render here takes (mif_childproc:
                the MCP server and the add-on share it), so a render here never runs beside another.
       seat   - otherwise, a seat with minFreeGB free (measured there) and fewer than maxJobs Blender processes running
                under its busyRoot (any lane's, counted live), plus this call's own jobs on their way there.
       wait   - neither: checked again every 5 s for lock_wait_seconds, then rendered here WITHOUT the lock, and said so.
     A seat job that fails at ANY step - the copy, the seat's own check of the copy (a file that does not resolve
     there), the render, the frame count, a frame's size, a blank frame, the copy back - is abandoned ONCE and the
     chunk renders here. Never retried there, so nothing loops; every step has a timeout, so nothing waits forever.
  5. CHECK every chunk's frames: as many as asked, each the scene's resolution x percentage, none blank (every pixel
     the same value). A seat's frames are fetched into a staging folder and moved into output_dir only once they pass.
  6. CLEAN UP: the seat's job folder is removed; each seat process is waited for by its pid and stopped by that pid
     on a timeout.
  DETACHED (detach=True, 2026-12-02): the same run on a thread, its job id returned at once; job_status reads it.

THE CONFIG (path: config, else MIF_RENDER_SEATS, else ~/.mifbridge/render_seats.json), written by the person:
  {"seats": [{"name": "seat1", "host": "192.0.2.10", "user": "render", "port": 22, "key": "~/.ssh/id_render",
              "blender": "C:/Blender/Blender {major}.{minor}/blender.exe", "workDir": "C:/render_work",
              "shell": "powershell", "maxJobs": 1, "minFreeGB": 3, "busyRoot": "C:/Blender"}],
   "localMinFreeGB": 12, "prefer": "local"}
  shell: "powershell" (a Windows seat: its OpenSSH login shell is Windows PowerShell) - the only one built so far; a
  seat naming another is refused by name. busyRoot (default workDir): a Blender running from under it counts as a job
  on that seat, whoever started it. prefer "remote" tries a seat before this machine.

UNITS. Memory in GB (10^9 bytes is not used: GB here is 2^30 bytes, as the OS reports it), times in seconds, sizes in
bytes. 12 GB (localMinFreeGB) and 3 GB (minFreeGB) are the bars the router this ports used in production, design
choices kept as defaults.
"""
import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import mif_childproc as _childproc       # noqa: E402 - the machine-wide render lock and child-process rules
import mif_write_roots as _write_roots   # noqa: E402 - where a tool may write

TAIL = "NOTHING was rendered or sent."
CONFIG_ENV = "MIF_RENDER_SEATS"
LOCAL_MIN_FREE_GB = 12.0
SEAT_MIN_FREE_GB = 3.0
MAX_SEAT_JOBS = 8
POLL_SECONDS = 5.0
ABANDON_WAIT_SECONDS = 300.0
SEAT_KEYS = ("name", "host", "user", "port", "key", "blender", "workDir", "shell", "maxJobs", "minFreeGB", "busyRoot")
CONFIG_KEYS = ("seats", "localMinFreeGB", "prefer")
SHELLS = ("powershell",)
ROUTES = ("auto", "local", "remote")
# A container format has one file for the whole range, so a chunk of it cannot be checked or joined: refused.
MOVIE_FORMATS = ("FFMPEG", "AVI_JPEG", "AVI_RAW")
# formats whose pixels this process reads (PIL); others are checked by count and bytes only, and the reply says so
PIXEL_FORMATS = ("PNG", "JPEG", "BMP", "TIFF", "TARGA", "TARGA_RAW", "WEBP")
SECRET_ENV = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD", re.I)

# Run INSIDE a headless Blender: pack (pack every external file, save a copy) or check (report only). The external
# file rule is ops_datablock._external_rows' - the one render_farm_job and manage_external_data read - repeated here
# because this runs in a factory-startup Blender with no add-on; test_render_offload_offline holds the kinds in step.
BLENDER_SCRIPT = r'''
import bpy, json, os, sys
argv = sys.argv[sys.argv.index("--") + 1:]
mode, out, scene_name = argv[0], argv[1], argv[2]
copy = argv[3] if len(argv) > 3 else ""
KINDS = (("IMAGE", "images"), ("SOUND", "sounds"), ("FONT", "fonts"), ("MOVIECLIP", "movieclips"),
         ("CACHE_FILE", "cache_files"), ("LIBRARY", "libraries"), ("VOLUME", "volumes"))
def rows():
    res = []
    for kind, attr in KINDS:
        for b in getattr(bpy.data, attr, []):
            path = getattr(b, "filepath", "")
            if kind == "IMAGE" and b.source in ("GENERATED", "VIEWER"):
                continue
            if kind == "FONT" and path == "<builtin>":
                continue
            if not path:
                continue
            packed = bool(getattr(b, "packed_file", None)) or bool(getattr(b, "packed_files", None))
            ab = os.path.abspath(bpy.path.abspath(path, library=getattr(b, "library", None)))
            source = getattr(b, "source", "") if kind in ("IMAGE", "MOVIECLIP") else ""
            if kind == "IMAGE" and b.source == "TILED":
                exists = any(os.path.isfile(ab.replace("<UDIM>", str(t.number))) for t in b.tiles)
            elif kind == "IMAGE" and b.source == "SEQUENCE":
                exists = os.path.isdir(os.path.dirname(ab))
            else:
                exists = os.path.exists(ab)
            res.append({"kind": kind, "name": b.name, "filepath": path, "packed": packed, "exists": exists,
                        "abspath": ab, "source": source, "linked": getattr(b, "library", None) is not None,
                        "sequence": source == "SEQUENCE" or bool(getattr(b, "is_sequence", False)),
                        "tiles": [t.number for t in b.tiles] if kind == "IMAGE" and b.source == "TILED" else []})
    return res
def files_of(x):
    """The files on disk an unpacked datablock reads: each UDIM tile, every frame of a sequence (the files in its folder
    named as its stored one with another frame number), else the one file."""
    ab = x["abspath"]
    if x["tiles"]:
        return [p for p in (ab.replace("<UDIM>", str(t)) for t in x["tiles"]) if os.path.isfile(p)]
    if x["sequence"]:
        import re
        d, base = os.path.split(ab)
        m = re.match(r"^(.*?)(\d+)(\D*)$", base)
        if m and os.path.isdir(d):
            pat = re.compile(re.escape(m.group(1)) + r"\d+" + re.escape(m.group(3)) + "$")
            return sorted(os.path.join(d, n) for n in os.listdir(d) if pat.match(n))
    return [ab] if os.path.isfile(ab) else []
rep = {"mode": mode, "version": bpy.app.version_string, "packErrors": []}
if mode == "pack":
    try:
        bpy.ops.file.pack_all()
    except Exception as e:
        rep["packErrors"].append(str(e)[:300])
if mode == "relink":
    # EACH DATABLOCK BY ITS EXACT STORED PATH: kind, name and the filepath string the copy was saved with must all match,
    # so two files that share a basename (two basecolor.png in two folders) never relink to one copy.
    plan = json.load(open(copy, encoding="utf-8"))
    attrs = dict(KINDS)
    done, failed = [], []
    for item in plan:
        coll = getattr(bpy.data, attrs.get(item["kind"], ""), None)
        b = coll.get(item["name"]) if coll is not None else None
        if b is None or getattr(b, "library", None) is not None or b.filepath != item["filepath"]:
            failed.append({"kind": item["kind"], "name": item["name"], "why": "not found with its stored path"})
            continue
        try:
            b.filepath = item["to"]
            if item["kind"] == "LIBRARY":
                b.reload()
            elif item["kind"] == "IMAGE":
                b.reload()
            done.append(item["name"])
        except Exception as e:
            failed.append({"kind": item["kind"], "name": item["name"], "why": str(e)[:200]})
    rep["relinked"], rep["relinkFailed"] = len(done), failed
    bpy.ops.wm.save_mainfile(filepath=bpy.data.filepath, compress=False)
sc = bpy.data.scenes.get(scene_name)
rep["sceneFound"] = sc is not None
if sc is not None:
    r = sc.render
    rep["render"] = {"x": r.resolution_x, "y": r.resolution_y, "percent": r.resolution_percentage,
                     "format": r.image_settings.file_format, "engine": r.engine,
                     "camera": sc.camera.name if sc.camera else None}
rep["external"] = rows()
rep["unpacked"] = [x for x in rep["external"] if not x["packed"]]
for x in rep["external"]:
    if mode == "pack" and not x["packed"] and not x["linked"] and x["exists"]:
        x["files"] = files_of(x)
if mode == "pack" and copy:
    bpy.ops.wm.save_as_mainfile(filepath=copy, copy=True, compress=False)
    rep["copy"] = copy
    rep["copyBytes"] = os.path.getsize(copy)
with open(out, "w", encoding="utf-8") as fh:
    json.dump(rep, fh)
sys.stdout.flush()
'''


class Refused(Exception):
    """A whole-call refusal: nothing was rendered or sent."""

    def __init__(self, message, **extra):
        super().__init__(message)
        self.extra = extra


class Abandon(Exception):
    """A seat job failed at one step: abandoned once, the chunk renders here."""


def _refuse(msg, **extra):
    raise Refused("%s %s" % (msg, TAIL), **extra)


def _gb(nbytes):
    return None if nbytes is None else round(nbytes / 1024 ** 3, 2)


def _finite_number(v, name, lo, hi, kind=float):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
        _refuse("%s is a number, not %r." % (name, v))
    if kind is int and int(v) != v:
        _refuse("%s is a whole number, not %r." % (name, v))
    if not lo <= v <= hi:
        _refuse("%s is %s-%s, not %r." % (name, lo, hi, v))
    return kind(v)


# ---------------------------------------------------------------------------------------------------------- the config

def config_path(path=None):
    return os.path.abspath(os.path.expanduser(path or os.environ.get(CONFIG_ENV)
                                              or os.path.join("~", ".mifbridge", "render_seats.json")))


def load_config(path=None, need_seats=True):
    """(config, path), every field checked; Refused on anything the person must fix."""
    p = config_path(path)
    if not os.path.isfile(p):
        if not need_seats:
            return {"seats": [], "localMinFreeGB": LOCAL_MIN_FREE_GB, "prefer": "local"}, p
        _refuse("no render seat is configured: the seat config %s does not exist. Write it (seats [{name, host, user, "
                "key, blender, workDir}]) or pass config." % p, configPath=p)
    try:
        with open(p, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError) as exc:
        _refuse("the seat config %s cannot be read as JSON: %s." % (p, exc), configPath=p)
    if not isinstance(raw, dict):
        _refuse("the seat config %s is an object {seats, localMinFreeGB, prefer}, not %s." % (p, type(raw).__name__))
    unknown = sorted(k for k in raw if k not in CONFIG_KEYS)
    if unknown:
        _refuse("the seat config %s has unknown key(s) %s; it takes %s." % (p, unknown, ", ".join(CONFIG_KEYS)))
    seats = raw.get("seats") or []
    if not isinstance(seats, list) or not all(isinstance(s, dict) for s in seats):
        _refuse("seats in %s is a list of seat objects." % p)
    out, names = [], set()
    for i, s in enumerate(seats):
        where = "seat %d in %s" % (i + 1, p)
        bad = sorted(k for k in s if k not in SEAT_KEYS)
        if bad:
            _refuse("%s has unknown key(s) %s; a seat takes %s." % (where, bad, ", ".join(SEAT_KEYS)))
        for k in ("name", "host", "user", "key", "blender", "workDir"):
            if not isinstance(s.get(k), str) or not s[k].strip() or any(ord(c) < 32 for c in s[k]):
                _refuse("%s needs %s, a non-empty string." % (where, k))
        if s["name"] in names:
            _refuse("two seats in %s are named %r." % (p, s["name"]))
        names.add(s["name"])
        shell = s.get("shell", "powershell")
        if shell not in SHELLS:
            _refuse("%s (%s) names shell %r; only %s seats are built so far." % (where, s["name"], shell,
                                                                                   ", ".join(SHELLS)))
        key = os.path.abspath(os.path.expanduser(s["key"]))
        if not os.path.isfile(key):
            _refuse("%s (%s): its SSH key %s is not a file on this machine." % (where, s["name"], key))
        seat = {"name": s["name"], "host": s["host"], "user": s["user"], "key": key, "blender": s["blender"],
                "workDir": s["workDir"].replace("\\", "/").rstrip("/"), "shell": shell}
        seat["port"] = _finite_number(s.get("port", 22), "%s port" % where, 1, 65535, int)
        seat["maxJobs"] = _finite_number(s.get("maxJobs", 1), "%s maxJobs" % where, 1, MAX_SEAT_JOBS, int)
        seat["minFreeGB"] = _finite_number(s.get("minFreeGB", SEAT_MIN_FREE_GB), "%s minFreeGB" % where, 0, 1e6)
        busy = s.get("busyRoot", seat["workDir"])
        if not isinstance(busy, str) or not busy.strip():
            _refuse("%s busyRoot is a folder path." % where)
        seat["busyRoot"] = busy.replace("\\", "/").rstrip("/")
        out.append(seat)
    if need_seats and not out:
        _refuse("the seat config %s lists no seats." % p, configPath=p)
    prefer = raw.get("prefer", "local")
    if prefer not in ("local", "remote"):
        _refuse("prefer in %s is local or remote, not %r." % (p, prefer))
    return {"seats": out, "prefer": prefer,
            "localMinFreeGB": _finite_number(raw.get("localMinFreeGB", LOCAL_MIN_FREE_GB), "localMinFreeGB", 0,
                                             1e6)}, p


def version_triplet(text):
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", str(text or ""))
    return tuple(int(x) for x in m.groups()) if m else None


def seat_blender(seat, version):
    """The seat's Blender program for this session's version: {major} {minor} {patch} filled in."""
    v = version_triplet(version) or (0, 0, 0)
    return seat["blender"].replace("{major}", str(v[0])).replace("{minor}", str(v[1])).replace("{patch}", str(v[2]))


# ---------------------------------------------------------------------------------------- reaching a seat (PowerShell)

def ps_literal(s):
    return "'" + str(s).replace("'", "''") + "'"


def win(path):
    return str(path).replace("/", "\\")


def ssh_env():
    """This process's environment with every secret-looking variable taken out: ssh may forward variables (SendEnv), and
    nothing of the add-on's token or any other secret goes to a seat."""
    return {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}


def _decode_clixml(raw):
    """PowerShell over a non-interactive session writes its errors as CLIXML: the text is in <S S="Error"> elements."""
    if "<Objs" in (raw or ""):
        import html
        raw = "".join(html.unescape(m) for m in re.findall(r'<S S="Error">(.*?)</S>', raw, re.S))
        raw = raw.replace("_x000D__x000A_", "\n")
    return "\n".join(ln for ln in (raw or "").splitlines() if ln.strip() and not ln.startswith("#< CLIXML"))


def _ps_body(script):
    # $ErrorActionPreference Stop: a cmdlet error ends the script with its text; the trailing exit 0 because
    # powershell -EncodedCommand exits 1 whenever the LAST statement set $? false (a Get-Process finding nothing).
    return "$ProgressPreference='SilentlyContinue'\n$ErrorActionPreference='Stop'\n" + script + "\nexit 0\n"


# The command line carries only this bootstrap; the script goes over stdin as ONE base64 line read with ReadLine. An
# -EncodedCommand of a few KB arrives truncated over OpenSSH on Windows, and ReadToEnd waits for an EOF that one of
# several concurrent sessions never saw (both measured on a Windows seat).
_BOOT = ("$ProgressPreference='SilentlyContinue'; $s = [Console]::In.ReadLine(); "
         "Invoke-Expression ([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($s.Trim())))")


def _encoded_boot():
    import base64
    return base64.b64encode(_BOOT.encode("utf-16-le")).decode("ascii")


def _stdin_line(script):
    import base64
    return base64.b64encode(_ps_body(script).encode("utf-8")).decode("ascii") + "\n"


class SshRunner:
    """One seat, reached with ssh/scp and the person's key. BatchMode: never a password prompt."""

    def __init__(self, seat):
        self.seat = seat
        self.target = "%s@%s" % (seat["user"], seat["host"])
        self.opts = ["-i", seat["key"], "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o",
                     "ServerAliveInterval=30", "-o", "LogLevel=ERROR"]

    def run_ps(self, script, timeout):
        try:
            r = subprocess.run(["ssh"] + self.opts + ["-p", str(self.seat["port"]), self.target,
                                                      "powershell -NoProfile -NonInteractive -EncodedCommand "
                                                      + _encoded_boot()],
                               input=_stdin_line(script), capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=timeout, env=ssh_env(),
                               **_childproc.hidden({}))
        except subprocess.TimeoutExpired:
            return 124, "", "ssh timed out after %ds" % timeout
        except OSError as exc:
            return 127, "", "ssh could not start: %s" % exc
        return r.returncode, r.stdout or "", _decode_clixml(r.stderr)

    def _scp(self, args, timeout):
        try:
            r = subprocess.run(["scp", "-q"] + self.opts + ["-P", str(self.seat["port"])] + args, capture_output=True,
                               text=True, timeout=timeout, env=ssh_env(), **_childproc.hidden({}))
        except subprocess.TimeoutExpired:
            raise Abandon("scp timed out after %ds" % timeout)
        except OSError as exc:
            raise Abandon("scp could not start: %s" % exc)
        if r.returncode != 0:
            raise Abandon("scp failed (rc %d): %s" % (r.returncode, (r.stderr or "").strip()[-300:]))

    def put(self, local, remote, timeout=900):
        self._scp([local, "%s:%s" % (self.target, remote)], timeout)

    def get_dir(self, remote_dir, local_parent, timeout=900):
        """remote_dir (a folder) copied into local_parent, keeping its name."""
        self._scp(["-r", "%s:%s" % (self.target, remote_dir), local_parent], timeout)


class LocalShellRunner:
    """The same PowerShell scripts run on THIS machine, and copies made as file copies: a seat whose host is this
    machine, for the tests that prove the scripts against real Blender builds without a second machine."""

    def __init__(self, seat):
        self.seat = seat

    def run_ps(self, script, timeout):
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", _encoded_boot()],
                               input=_stdin_line(script), capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=timeout, env=ssh_env(), **_childproc.hidden({}))
        except subprocess.TimeoutExpired:
            return 124, "", "timed out after %ds" % timeout
        return r.returncode, r.stdout or "", _decode_clixml(r.stderr)

    def put(self, local, remote, timeout=900):
        shutil.copyfile(local, remote)

    def get_dir(self, remote_dir, local_parent, timeout=900):
        shutil.copytree(remote_dir, os.path.join(local_parent, os.path.basename(remote_dir.rstrip("/\\"))))


def _lines(out, tag):
    return [ln.split("|", 1)[1].strip() for ln in (out or "").splitlines() if ln.startswith(tag + "|")]


class PsSeat:
    """A Windows seat driven by PowerShell scripts through a runner (SshRunner, or LocalShellRunner in tests)."""

    def __init__(self, seat, runner, run_id):
        self.seat, self.runner, self.run_id = seat, runner, run_id
        self.job = "%s/offload_%s" % (seat["workDir"], run_id)

    def probe(self, version):
        exe = seat_blender(self.seat, version)
        script = r"""
'HOST_OK|' + $env:COMPUTERNAME.Length
$exe = %(exe)s
$work = %(work)s
New-Item -ItemType Directory -Force $work | Out-Null
if (-not (Test-Path -LiteralPath $exe)) { 'NO_BLENDER|' + $exe } else {
  $tmp = Join-Path $work ('probe_' + [guid]::NewGuid().ToString('N'))
  New-Item -ItemType Directory -Force $tmp | Out-Null
  $sp = @{ FilePath = $exe; ArgumentList = @('--version'); RedirectStandardOutput = "$tmp\v.out"
           RedirectStandardError = "$tmp\v.err"; NoNewWindow = $true; PassThru = $true }
  $p = Start-Process @sp
  if (-not $p.WaitForExit(90000)) { Stop-Process -Id $p.Id -Force; 'VERSION|timed out' }
  else { 'VERSION|' + ((Get-Content "$tmp\v.out" | Where-Object { $_ -match 'Blender' } | Select-Object -First 1)) }
  Remove-Item -Recurse -Force $tmp
}
""" % {"exe": ps_literal(win(exe)), "work": ps_literal(win(self.seat["workDir"]))} + self._running_ps()
        t = time.time()
        rc, out, err = self.runner.run_ps(script, 180)
        res = {"seat": self.seat["name"], "blender": exe, "seconds": round(time.time() - t, 1)}
        if rc != 0 or not _lines(out, "HOST_OK"):
            res["error"] = "does not answer over SSH (rc %d): %s" % (rc, (err or out).strip()[-300:])
            return res
        if _lines(out, "NO_BLENDER"):
            res["error"] = "has no Blender at %s" % exe
            return res
        res["versionLine"] = (_lines(out, "VERSION") or [""])[0]
        res["version"] = ".".join(str(x) for x in (version_triplet(res["versionLine"]) or ())) or None
        self._read_load(out, res)
        return res

    def _running_ps(self):
        # every Blender running from under busyRoot is a job on this seat, whoever started it; MINE are this call's
        # AVAILABLE memory, standby pages counted (what the OS can hand a new process; mif_childproc reads the same here):
        # Win32_OperatingSystem.FreePhysicalMemory is the zeroed and free lists only, not the standby pages a new process
        # can be given (on an 8 GB seat, measured: free 2.70 GB, available 2.60 GB; the two drift apart as the cache
        # fills). Win32_PerfFormattedData_PerfOS_Memory is not localized; FreePhysicalMemory is the fallback.
        return r"""
$avail = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -ErrorAction SilentlyContinue).AvailableMBytes
if ($avail) { 'FREEKB|' + ([int64]$avail * 1024) } else { 'FREEKB|' + (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory }
$busy = %(busy)s
$mine = %(job)s
$all = @(Get-CimInstance Win32_Process -Filter "Name = 'blender.exe'" | Where-Object {
         $_.ExecutablePath -and $_.ExecutablePath.ToLower().StartsWith($busy.ToLower()) })
'RUNNING|' + $all.Count
'MINE|' + @($all | Where-Object { $_.CommandLine -and $_.CommandLine.ToLower().Contains($mine.ToLower()) }).Count
""" % {"busy": ps_literal(win(self.seat["busyRoot"])), "job": ps_literal(win(self.job))}

    @staticmethod
    def _read_load(out, res):
        try:
            res["freeGB"] = round(int((_lines(out, "FREEKB") or ["0"])[0]) / 1024 ** 2, 2)
            res["running"] = int((_lines(out, "RUNNING") or ["0"])[0])
            res["mine"] = int((_lines(out, "MINE") or ["0"])[0])
        except ValueError:
            res["error"] = "answered its load in a form not read: %s" % out[-200:]

    def load(self):
        rc, out, err = self.runner.run_ps(self._running_ps(), 60)
        res = {}
        if rc != 0:
            res["error"] = "load not read (rc %d): %s" % (rc, (err or out).strip()[-200:])
            return res
        self._read_load(out, res)
        return res

    def setup(self, copy, script_path, scene, version, relink=None):
        """Send the packed copy and the check script, then have the seat's Blender open the copy and report every
        external file: one that does not resolve there abandons the seat for this call. With relink, the files a pack
        could not carry go too (one zip, expanded under ext/), and the seat's Blender repoints each datablock at its
        own copy by its exact stored path and saves before it reports."""
        self._version = version
        rc, out, err = self.runner.run_ps("foreach ($d in 'tmp','cfg','scripts') { New-Item -ItemType Directory "
                                          "-Force (Join-Path %s $d) | Out-Null }" % ps_literal(win(self.job)), 60)
        if rc != 0:
            raise Abandon("the job folder was not made (rc %d): %s" % (rc, (err or out).strip()[-300:]))
        t = time.time()
        self.runner.put(copy, self.job + "/scene.blend")
        self.runner.put(script_path, self.job + "/offload_script.py")
        mode, extra, expand = "check", [], ""
        if relink:
            plan = [{"kind": x["kind"], "name": x["name"], "filepath": x["filepath"],
                     "to": win("%s/%s" % (self.job, x["rel"]))} for x in relink["items"]]
            local_map = os.path.join(os.path.dirname(relink["zip"]), "relink_%s.json"
                                     % re.sub(r"[^A-Za-z0-9_-]", "_", self.seat["name"]))
            with open(local_map, "w", encoding="utf-8") as fh:
                json.dump(plan, fh)
            self.runner.put(relink["zip"], self.job + "/ext.zip")
            self.runner.put(local_map, self.job + "/relink.json")
            mode, extra = "relink", [win(self.job) + "\\relink.json"]
            expand = r"""
Expand-Archive -LiteralPath "$job\ext.zip" -DestinationPath "$job\ext" -Force
Remove-Item -LiteralPath "$job\ext.zip"
"""
        sent = time.time() - t
        rc, out, err = self.runner.run_ps(self._env_ps() + expand + r"""
$rc = Invoke-Blender @(%(argv)s) 'check' 300000
'CHECK_EXIT|' + $rc
if (Test-Path "$job\check.json") { 'CHECK|' + [IO.File]::ReadAllText("$job\check.json") }
""" % {"argv": _ps_args(["-b", "--factory-startup", "-noaudio", win(self.job) + "\\scene.blend", "--python",
                           win(self.job) + "\\offload_script.py", "--", mode, win(self.job) + "\\check.json",
                           scene] + extra)}, 400)
        rows = _lines(out, "CHECK")
        if rc != 0 or not rows:
            raise Abandon("the seat's Blender did not check the copy (rc %d): %s" % (rc, (err or out).strip()[-300:]))
        try:
            rep = json.loads(rows[0])
        except ValueError:
            raise Abandon("the seat's check answered in a form not read: %s" % rows[0][:200])
        rep["sendSeconds"] = round(sent, 1)
        return rep

    def _env_ps(self):
        exe = seat_blender(self.seat, self._version)
        return r"""
$job = %(job)s
$exe = %(exe)s
$env:TEMP = "$job\tmp"; $env:TMP = "$job\tmp"
$env:BLENDER_USER_CONFIG = "$job\cfg"; $env:BLENDER_USER_SCRIPTS = "$job\scripts"
Remove-Item Env:MIF_BLENDER_TOKEN -ErrorAction SilentlyContinue
function Invoke-Blender($argv, $tag, $ms) {
  $sp = @{ FilePath = $exe; ArgumentList = $argv; RedirectStandardOutput = "$job\$tag.out"
           RedirectStandardError = "$job\$tag.err"; NoNewWindow = $true; PassThru = $true }
  $p = Start-Process @sp
  $null = $p.Handle
  [IO.File]::WriteAllText("$job\$tag.pid", [string]$p.Id)
  if (-not $p.WaitForExit($ms)) { Stop-Process -Id $p.Id -Force; return -1 }
  return $p.ExitCode
}
""" % {"job": ps_literal(win(self.job)), "exe": ps_literal(win(exe))}

    _version = None

    def render(self, chunk, scene, prefix, timeout):
        """Render one chunk there. Returns the remote output folder and its file rows [(name, bytes)]."""
        tag = "c%d" % chunk["index"]
        out_dir = "%s/out_%s" % (self.job, tag)
        argv = ["-b", "--factory-startup", "-noaudio", win(self.job) + "\\scene.blend", "-S", scene,
                "-o", "%s\\%s_#####" % (win(out_dir), prefix), "-s", str(chunk["frameStart"]),
                "-e", str(chunk["frameEnd"]), "-j", str(chunk["frameStep"]), "-a"]
        lit = _ps_args(argv)
        rc, out, err = self.runner.run_ps(self._env_ps() + r"""
New-Item -ItemType Directory -Force %(out)s | Out-Null
$t0 = Get-Date
$rc = Invoke-Blender @(%(argv)s) 'render_%(tag)s' %(ms)d
'RENDER_EXIT|' + $rc + '|' + [int]((Get-Date) - $t0).TotalSeconds
Get-ChildItem %(out)s -File | ForEach-Object { 'FRAME|' + $_.Name + '|' + $_.Length }
""" % {"out": ps_literal(win(out_dir)), "argv": lit, "tag": tag, "ms": int(timeout * 1000)}, timeout + 120)
        ex = _lines(out, "RENDER_EXIT")
        if rc != 0 or not ex:
            raise Abandon("the render session failed (rc %d): %s" % (rc, (err or out).strip()[-300:]))
        code = ex[0].split("|")[0]
        if code != "0":
            raise Abandon("the seat's Blender exited %s%s" % (code, " (timed out, stopped by its pid)"
                                                               if code == "-1" else ""))
        files = []
        for row in _lines(out, "FRAME"):
            name, _, size = row.rpartition("|")
            files.append((name, int(size) if size.isdigit() else 0))
        return out_dir, files

    def fetch(self, remote_dir, local_parent):
        self.runner.get_dir(remote_dir, local_parent)
        return os.path.join(local_parent, os.path.basename(remote_dir))

    def cleanup(self):
        rc, out, err = self.runner.run_ps("$j = %s\nif (Test-Path $j) { Remove-Item -Recurse -Force $j; 'REMOVED|1' }"
                                          % ps_literal(win(self.job)), 120)
        return rc == 0


def _win_arg(a):
    """One argument for Start-Process's -ArgumentList, which joins its items with spaces and quotes nothing."""
    return subprocess.list2cmdline([str(a)])


def _ps_args(argv):
    """A PowerShell array body of Windows-quoted arguments."""
    return ",".join(ps_literal(_win_arg(a)) for a in argv)


# --------------------------------------------------------------------------------------------- this machine's Blender

class LocalBlender:
    """The session's own Blender program, run headless here: the pack and the renders that stay here."""

    def __init__(self, exe):
        self.exe = exe

    def pack(self, blend, scene, copy, script_path, out_json, timeout=600):
        """Open the saved file headless; with copy, pack every external file and save that copy (the original is not
        written); without, only report its render settings and external files."""
        args = [self.exe, "-b", "--factory-startup", "-noaudio", blend, "--python", script_path, "--",
                "pack" if copy else "check", out_json, scene] + ([copy] if copy else [])
        try:
            r = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout,
                               stdin=subprocess.DEVNULL, **_childproc.hidden({}))
        except subprocess.TimeoutExpired:
            _refuse("packing the copy took longer than %ds." % timeout)
        try:
            with open(out_json, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            _refuse("packing the copy failed (rc %s): %s" % (r.returncode, (r.stderr or r.stdout)[-400:]))

    def render(self, blend, scene, chunk, out_pattern, timeout, locked):
        """(rc, seconds, note). With locked, the render holds the machine-wide heavy-job slot already taken (sid)."""
        args = [self.exe, "-b", "--factory-startup", "-noaudio", blend, "-S", scene, "-o", out_pattern,
                "-s", str(chunk["frameStart"]), "-e", str(chunk["frameEnd"]), "-j", str(chunk["frameStep"]), "-a"]
        t = time.time()
        try:
            proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE, text=True, errors="replace", **_childproc.hidden({}))
        except OSError as exc:
            return 127, 0.0, "could not start %s: %s" % (self.exe, exc)
        w = _childproc.watch(proc, locked)
        try:
            _out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _childproc.kill_tree(proc.pid)
            proc.communicate()
            return -1, time.time() - t, "timed out after %ds; stopped by its pid %d" % (timeout, proc.pid)
        w.done.wait(5)
        return proc.returncode, time.time() - t, (err or "")[-300:] if proc.returncode else ""


# --------------------------------------------------------------------------------------------- the frames, checked

def frame_files(folder, prefix, chunk):
    """{frame: path} of this chunk's frames in folder (prefix_00012.<ext>)."""
    want = set(range(chunk["frameStart"], chunk["frameEnd"] + 1, chunk["frameStep"]))
    got = {}
    try:
        names = os.listdir(folder)
    except OSError:
        return got
    pat = re.compile(r"^%s_(\d+)\.[A-Za-z0-9]+$" % re.escape(prefix))
    for n in names:
        m = pat.match(n)
        if m and int(m.group(1)) in want:
            got[int(m.group(1))] = os.path.join(folder, n)
    return got


# BLANK: fully transparent, or every channel within BLANK_SPREAD of one value. Not "every pixel equal": Blender dithers
# 8-bit output by default (render.dither_intensity 1.0), so an empty frame of one colour reads a spread of 1-2 levels.
BLANK_SPREAD = 3


def _blank(im):
    ext = im.getextrema()
    bands = ext if isinstance(ext[0], tuple) else (ext,)
    if "A" in im.getbands() and bands[im.getbands().index("A")][1] == 0:
        return True
    return all(hi - lo <= BLANK_SPREAD for lo, hi in bands)


def check_frames(folder, prefix, chunk, render):
    """{expected, found, bytes, size, pixelsChecked, blank [frames], wrongSize [frames], missing [frames], ok}."""
    want = list(range(chunk["frameStart"], chunk["frameEnd"] + 1, chunk["frameStep"]))
    got = frame_files(folder, prefix, chunk)
    size = [int(render["x"] * render["percent"] / 100), int(render["y"] * render["percent"] / 100)]
    res = {"expected": len(want), "found": len(got), "missing": [f for f in want if f not in got],
           "bytes": sum(os.path.getsize(p) for p in got.values()), "size": size, "blank": [], "wrongSize": [],
           "empty": [f for f, p in got.items() if os.path.getsize(p) == 0]}
    pixels = render.get("format") in PIXEL_FORMATS
    res["pixelsChecked"] = pixels
    if pixels:
        from PIL import Image
        for f, p in sorted(got.items()):
            try:
                with Image.open(p) as im:
                    im.load()
                    if list(im.size) != size:
                        res["wrongSize"].append(f)
                    if _blank(im):
                        res["blank"].append(f)
            except (OSError, ValueError, SyntaxError):
                res["wrongSize"].append(f)
    res["ok"] = not (res["missing"] or res["blank"] or res["wrongSize"] or res["empty"]) and len(want) > 0
    return res


def _why_bad(chk):
    parts = []
    if chk["missing"]:
        parts.append("%d of %d frames missing (%s)" % (len(chk["missing"]), chk["expected"], chk["missing"][:5]))
    if chk["blank"]:
        parts.append("blank frame(s) %s" % chk["blank"][:5])
    if chk["wrongSize"]:
        parts.append("frame(s) %s not %dx%d" % (chk["wrongSize"][:5], chk["size"][0], chk["size"][1]))
    if chk["empty"]:
        parts.append("empty file(s) %s" % chk["empty"][:5])
    return "; ".join(parts) or "no frames"


# --------------------------------------------------------------------------------------------- the call

# ------------------------------------------------------------------------------- the files a pack cannot carry, sent
# COPIED AND RELINKED BY EXACT PATH (2026-12-02). An image sequence, a movie clip, a cache or a linked library a build
# cannot pack used to close the seats for the whole call, so every chunk rendered here. Now each such file goes beside
# the copy under ext/<hash of its full local path>/<its own name> - the router this ports did the same, because two
# files both named basecolor.png otherwise relink to one - and the seat's Blender points each datablock, found by kind,
# name AND its exact stored path, at its own copy, saves, and reports how many it relinked; a count short of the plan
# abandons the seat (the chunks render here). Only datablocks of the file itself: one inside a linked library cannot be
# repointed from the copy, and still closes the seats.

def relink_plan(rep, work):
    """(plan or None, stuck rows). plan: {"items": [{kind, name, filepath, rel, count}], "zip", "files", "bytes"} with
    every file zipped as <hash>/<name>; stuck: unpacked rows that cannot be sent (linked, or no file found here)."""
    import hashlib
    import zipfile
    items, stuck, files = [], [], {}
    for x in rep.get("unpacked") or []:
        if x.get("linked"):
            stuck.append({"kind": x["kind"], "name": x["name"], "why": "inside a linked library"})
            continue
        got = [p for p in x.get("files") or [] if os.path.isfile(p)]
        if not got:
            stuck.append({"kind": x["kind"], "name": x["name"], "why": "no file of it found here"})
            continue
        h = hashlib.sha1(os.path.normcase(os.path.abspath(x["abspath"])).encode("utf-8")).hexdigest()[:12]
        for p in got:
            files["%s/%s" % (h, os.path.basename(p))] = p
        items.append({"kind": x["kind"], "name": x["name"], "filepath": x["filepath"],
                      "rel": "ext/%s/%s" % (h, os.path.basename(x["abspath"])), "count": len(got)})
    if not items or stuck:
        return None, stuck
    z = os.path.join(work, "ext.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for arc, p in sorted(files.items()):
            zf.write(p, arc)
    return {"items": items, "zip": z, "files": len(files), "bytes": sum(os.path.getsize(p) for p in files.values())}, []


def _local_exe(ping):
    try:
        import psutil
        return psutil.Process(int(ping.get("pid"))).exe()
    except Exception:  # noqa: BLE001 - any failure is the same answer: that Blender is not a process here
        return None


def _seat_objects(cfg, names, run_id, runner_for):
    seats = cfg["seats"]
    if names is not None:
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names) or not names:
            _refuse("seats is a list of seat names from the config.")
        known = {s["name"]: s for s in seats}
        unknown = [n for n in names if n not in known]
        if unknown:
            _refuse("no seat named %s in the seat config; it lists %s." % (unknown, sorted(known) or "none"))
        seats = [known[n] for n in dict.fromkeys(names)]
    return [PsSeat(s, runner_for(s), run_id) for s in seats]


def _need_ssh():
    missing = [p for p in ("ssh", "scp") if not shutil.which(p)]
    if missing:
        _refuse("%s %s not on this machine's PATH, so no seat can be reached." % (
            " and ".join(missing), "is" if len(missing) == 1 else "are"))


def _probe_all(seats, version):
    """Every seat probed, in parallel; Refused if any one is unusable, naming each."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(seats))) as pool:
        probes = list(pool.map(lambda s: s.probe(version), seats))
    bad = []
    want = version_triplet(version)
    for s, p in zip(seats, probes):
        if p.get("error"):
            bad.append("%s %s" % (s.seat["name"], p["error"]))
        elif version_triplet(p.get("version")) != want:
            p["error"] = "runs Blender %s, this session %s" % (p.get("version"), version)
            bad.append("%s %s - a render there would not be this session's" % (s.seat["name"], p["error"]))
    return probes, bad


def seats_report(blender, config=None, seats=None, runner_for=None):
    """bl_render_seats: the config read, each seat probed, and where a render would go now. Sends and renders nothing."""
    try:
        cfg, path = load_config(config)
        _need_ssh() if runner_for is None else None
        ping = blender("ping") or {}
        version = ping.get("blenderVersionString")
        if not ping.get("pong") or not version:
            _refuse("Blender did not answer ping: %s." % (ping.get("error") or ping))
        objs = _seat_objects(cfg, seats, "probe", runner_for or SshRunner)
        probes, bad = _probe_all(objs, version)
    except Refused as r:
        return {"ok": False, "error": str(r), **r.extra}
    free = _gb(_childproc.available_memory_bytes())
    held = _childproc.running()
    lock_free = len(held) < _childproc.max_jobs()
    rows = []
    for s, p in zip(objs, probes):
        row = {"name": s.seat["name"], "host": s.seat["host"], "blender": p.get("blender"),
               "version": p.get("version"),
               "versionMatches": (version_triplet(p["version"]) == version_triplet(version)) if p.get("version")
               else None,
               "freeGB": p.get("freeGB"), "minFreeGB": s.seat["minFreeGB"], "running": p.get("running"),
               "maxJobs": s.seat["maxJobs"], "probeSeconds": p.get("seconds"), "usable": not p.get("error")}
        if p.get("error"):
            row["error"] = p["error"]
        else:
            row["slotFree"] = p["running"] < s.seat["maxJobs"] and p["freeGB"] >= s.seat["minFreeGB"]
        rows.append(row)
    bar = cfg["localMinFreeGB"]
    if free is not None and free >= bar and lock_free:
        now = "here: %.1f GB free (bar %.1f) and the render lock is free" % (free, bar)
    elif any(r.get("slotFree") for r in rows):
        now = "a seat: %s" % next(r["name"] for r in rows if r.get("slotFree"))
    else:
        now = "nothing is free now: a render would wait for the lock, then render here without it"
    return {"ok": True, "configPath": path, "sessionVersion": version, "seats": rows, "usable": not bad,
            "problems": bad, "local": {"freeGB": free, "minFreeGB": bar, "lockFree": lock_free,
                                       "lockHeldBy": [{"kind": h.get("kind"), "label": h.get("label"),
                                                       "pid": h.get("pid") or h.get("owner")} for h in held]},
            "wouldRenderNow": now, "note": "a probe only: nothing was rendered or sent"}


def run(blender, scene=None, frame_start=None, frame_end=None, frame_step=None, chunk_size=None, output_dir=None,
        route=None, seats=None, config=None, min_local_free_gb=None, lock_wait_seconds=None,
        job_timeout_seconds=None, runner_for=None, local_blender=None, progress=None):
    """bl_render_offload. `blender` answers add-on ops by name (the MCP server's _blender); runner_for(seat) and
    local_blender(exe) are the seat runner and this machine's Blender, swapped only by tests. progress(event), when
    given, hears each phase and each chunk's state as it changes (a detached run's status reads it)."""
    t_call = time.time()
    try:
        return _run(blender, scene, frame_start, frame_end, frame_step, chunk_size, output_dir, route, seats, config,
                    min_local_free_gb, lock_wait_seconds, job_timeout_seconds, runner_for, local_blender, t_call,
                    progress)
    except Refused as r:
        return {"ok": False, "error": str(r), **r.extra}


def _run(blender, scene, frame_start, frame_end, frame_step, chunk_size, output_dir, route, seats, config,
         min_local_free_gb, lock_wait_seconds, job_timeout_seconds, runner_for, local_blender, t_call, progress=None):
    _tell = progress or (lambda ev: None)
    route = "auto" if route is None else route
    if route not in ROUTES:
        _refuse("route is one of %s, not %r." % (", ".join(ROUTES), route))
    lock_wait = _finite_number(lock_wait_seconds, "lock_wait_seconds", 0, 86400)
    lock_wait = 600.0 if lock_wait is None else lock_wait
    job_timeout = _finite_number(job_timeout_seconds, "job_timeout_seconds", 10, 86400)
    job_timeout = 1800.0 if job_timeout is None else job_timeout
    bar_arg = _finite_number(min_local_free_gb, "min_local_free_gb", 0, 1e6)
    for name, v in (("frame_start", frame_start), ("frame_end", frame_end)):
        _finite_number(v, name, -1048574, 1048574, int)
    _finite_number(frame_step, "frame_step", 1, 100000, int)
    _finite_number(chunk_size, "chunk_size", 1, 100000, int)
    if output_dir is not None and (not isinstance(output_dir, str) or not output_dir.strip()):
        _refuse("output_dir is a folder path, not %r." % (output_dir,))
    if scene is not None and not isinstance(scene, str):
        _refuse("scene is a scene name, not %r." % (scene,))
    cfg, cfg_path = load_config(config, need_seats=route != "local")
    bar = cfg["localMinFreeGB"] if bar_arg is None else bar_arg
    if route != "local":
        _seat_objects(cfg, seats, "check", lambda s: None)     # an unknown seat name is refused before Blender is asked
        if runner_for is None:
            _need_ssh()

    # 1. the session: version, program, the farm job (chunks and the external files a farm machine would miss)
    _tell({"phase": "reading the session"})
    ping = blender("ping") or {}
    version = ping.get("blenderVersionString")
    if not ping.get("pong") or not version:
        _refuse("Blender did not answer ping: %s." % (ping.get("error") or ping))
    exe = _local_exe(ping)
    if not exe or not os.path.isfile(exe):
        _refuse("the Blender answering (pid %s) is not a program on this machine, so nothing can render here." %
                ping.get("pid"))
    run_id = "%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6])
    work = os.path.join(tempfile.gettempdir(), "mif_render_offload", run_id)
    os.makedirs(work, exist_ok=True)
    try:
        return _run_in(blender, locals(), cfg, cfg_path, bar, route, lock_wait, job_timeout, version, exe, run_id,
                       work, runner_for, local_blender, t_call)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run_in(blender, a, cfg, cfg_path, bar, route, lock_wait, job_timeout, version, exe, run_id, work, runner_for,
            local_blender, t_call):
    job_json = os.path.join(work, "farm_job.json")
    fj = blender("render_farm_job", file=job_json, scene=a["scene"], frameStart=a["frame_start"],
                 frameEnd=a["frame_end"], frameStep=a["frame_step"], chunkSize=a["chunk_size"] or 10) or {}
    if not fj.get("ok", True) or fj.get("error"):
        _refuse("render_farm_job refused: %s" % str(fj.get("error") or fj).replace("NOTHING was written.", "").strip())
    if fj.get("unsavedChanges"):
        _refuse("the session has unsaved changes, and every chunk renders the saved file %s - save_file first."
                % fj.get("blendFile"))
    ext = fj.get("externalFiles") or {}
    if ext.get("missing"):
        _refuse("%d external file(s) are missing on this machine: %s - a render here or on a seat would draw them "
                "pink. Relink them (manage_external_data FIND_MISSING) or pack them first." % (
                    len(ext["missing"]), ", ".join(ext["missing"][:10])), missingHere=ext["missing"])
    fmt = (fj.get("output") or {}).get("format")
    if fmt in MOVIE_FORMATS:
        _refuse("the scene writes %s, one movie file for the whole range, which chunks cannot be checked in or joined "
                "into - set an image format (set_render_settings fileFormat PNG) and save." % fmt)
    chunks = [{"index": c["index"], "frameStart": c["frameStart"], "frameEnd": c["frameEnd"],
               "frameStep": fj.get("frameStep") or 1, "frames": c["frames"]} for c in (fj.get("chunks") or [])]
    if not chunks or len(chunks) != fj.get("chunkCount"):
        _refuse("render_farm_job listed %s of %s chunks (more than 50 are not listed): raise chunk_size." % (
            len(chunks), fj.get("chunkCount")))
    blend, scene = fj["blendFile"], fj["scene"]
    out_dir = os.path.abspath(a["output_dir"] or os.path.join(os.path.dirname(blend), "render_offload"))
    refused = _write_roots.check(out_dir, project=os.path.dirname(blend), scratch=[tempfile.gettempdir()])
    if refused:
        _refuse("output_dir %s is outside the folders a tool may write: %s" % (
            out_dir, refused.get("error", "").replace("Nothing was written.", "").strip()))
    prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", scene)[:40] or "frame"

    # 2. every seat probed before anything is made or sent
    seat_objs, probes = [], []
    tell = a.get("progress") or (lambda ev: None)
    tell({"phase": "probing the seats" if route != "local" else "checking the saved file",
          "chunks": [{"index": c["index"], "frames": [c["frameStart"], c["frameEnd"]], "state": "queued"}
                     for c in chunks]})
    if route != "local":
        seat_objs = _seat_objects(cfg, a["seats"], run_id, runner_for or SshRunner)
        probes, bad = _probe_all(seat_objs, version)
        if bad:
            _refuse("render seat(s) not usable: %s." % "; ".join(bad), seats=[{"name": s.seat["name"], **p}
                                                                              for s, p in zip(seat_objs, probes)])
        for s in seat_objs:
            s._version = version
    os.makedirs(out_dir, exist_ok=True)

    # 3. the pack: a copy with every external file inside it, made by this session's own Blender
    lb = (local_blender or LocalBlender)(exe)
    script = os.path.join(work, "offload_script.py")
    with open(script, "w", encoding="utf-8") as fh:
        fh.write(BLENDER_SCRIPT)
    copy = os.path.join(work, "scene_packed.blend")
    pack = {"copy": None, "bytes": 0, "unpackable": [], "seconds": 0.0}
    remote_ok, remote_closed, relink = bool(seat_objs), None, None
    if seat_objs:
        tell({"phase": "packing the copy"})
        t = time.time()
        rep = lb.pack(blend, scene, copy, script, os.path.join(work, "pack.json"))
        pack = {"bytes": rep.get("copyBytes") or 0, "seconds": round(time.time() - t, 1),
                "packed": sum(1 for x in rep.get("external") or [] if x.get("packed")),
                "unpackable": [{"kind": x["kind"], "name": x["name"], "filepath": x["filepath"]}
                               for x in rep.get("unpacked") or []], "packErrors": rep.get("packErrors") or [],
                "version": rep.get("version")}
        relink, stuck = relink_plan(rep, work)
        if not rep.get("copy") or not os.path.isfile(copy):
            remote_ok, remote_closed = False, "the packed copy was not written"
        elif stuck:
            remote_ok = False
            remote_closed = ("%d external file(s) cannot be packed into the copy or sent beside it (%s), so a seat would "
                             "miss them" % (len(pack["unpackable"]), ", ".join(
                                 "%s %s%s" % (x["kind"], x["name"], " (%s)" % x["why"] if x.get("why") else "")
                                 for x in (stuck + [u for u in pack["unpackable"]
                                                    if u["name"] not in {s["name"] for s in stuck}])[:5])))
            relink = None
        if relink:
            pack["relink"] = {"datablocks": len(relink["items"]), "files": relink["files"], "bytes": relink["bytes"],
                              "items": [{"kind": x["kind"], "name": x["name"], "filepath": x["filepath"],
                                         "files": x["count"]} for x in relink["items"]]}
        render = rep.get("render") or {}
    else:
        rep = lb.pack(blend, scene, "", script, os.path.join(work, "pack.json"))   # check mode: no copy
        render = rep.get("render") or {}
    if not render:
        _refuse("the scene %r was not found when the saved file was opened headless." % scene)

    r = Router(a, cfg, bar, route, lock_wait, job_timeout, seat_objs, probes, remote_ok, remote_closed, lb, blend,
               scene, copy, script, version, out_dir, prefix, render, work, relink)
    tell({"phase": "rendering"})
    jobs = r.run(chunks)
    cleaned = {s.seat["name"]: s.cleanup() for s in seat_objs if s.seat["name"] in r.touched}

    def count(pred):
        return sum(1 for j in jobs if pred(j))
    summary = {"chunks": len(jobs), "local": count(lambda j: j["route"] == "local"),
               "remote": count(lambda j: j["route"] == "remote"),
               "remoteDone": count(lambda j: j["route"] == "remote" and j["ranOn"] != "local"),
               "remoteAbandoned": count(lambda j: j.get("abandoned")),
               "localUnlocked": count(lambda j: j["route"] == "local-unlocked"),
               "framesOk": sum(j["output"]["found"] for j in jobs if j["output"]["ok"]),
               "framesExpected": sum(j["output"]["expected"] for j in jobs)}
    ok = all(j["output"]["ok"] for j in jobs)
    out = {"ok": ok, "scene": scene, "blendFile": blend, "blenderVersion": version, "outputDir": out_dir,
           "format": render.get("format"), "size": [int(render["x"] * render["percent"] / 100),
                                                    int(render["y"] * render["percent"] / 100)],
           "frames": sum(c["frames"] for c in chunks), "route": route, "configPath": cfg_path,
           "local": {"minFreeGB": bar, "freeGBAtStart": r.free_at_start}, "pack": pack,
           "remoteClosed": remote_closed,
           "seats": [{"name": s.seat["name"], "version": p.get("version"), "freeGB": p.get("freeGB"),
                      "runningAtStart": p.get("running"), "maxJobs": s.seat["maxJobs"],
                      "copyCheck": r.seat_state.get(s.seat["name"], {}).get("check"),
                      "jobFolderRemoved": cleaned.get(s.seat["name"])}
                     for s, p in zip(seat_objs, probes)],
           "jobs": jobs, "summary": summary, "bytesSent": r.bytes_sent,
           "bytesBack": sum(j["output"]["bytes"] for j in jobs if j["ranOn"] != "local"),
           "seconds": round(time.time() - t_call, 1)}
    if not ok:
        out["error"] = "%d chunk(s) failed their frame check: %s" % (
            sum(1 for j in jobs if not j["output"]["ok"]),
            "; ".join("chunk %d %s" % (j["index"], j.get("problem")) for j in jobs if not j["output"]["ok"])[:600])
    return out


class Router:
    """Routes and runs the chunks: one worker per render slot (the lock here, plus each seat's maxJobs)."""

    def __init__(self, a, cfg, bar, route, lock_wait, job_timeout, seats, probes, remote_ok, remote_closed, lb,
                 blend, scene, copy, script, version, out_dir, prefix, render, work, relink=None):
        self.relink = relink
        self.tell = a.get("progress") or (lambda ev: None)
        self.cfg, self.bar, self.route, self.lock_wait, self.job_timeout = cfg, bar, route, lock_wait, job_timeout
        self.seats, self.remote_ok, self.remote_closed, self.lb = seats, remote_ok, remote_closed, lb
        self.blend, self.scene, self.copy, self.script, self.version = blend, scene, copy, script, version
        self.out_dir, self.prefix, self.render, self.work = out_dir, prefix, render, work
        self.mx = threading.Lock()
        self.inflight = {s.seat["name"]: 0 for s in seats}
        self.seat_state = {s.seat["name"]: {} for s in seats}   # {setupLock, ready, check, reason}
        for s in seats:
            self.seat_state[s.seat["name"]]["setupLock"] = threading.Lock()
        self.touched = set()
        self.bytes_sent = 0
        self.free_at_start = _gb(_childproc.available_memory_bytes())

    def run(self, chunks):
        slots = 1 + sum(s.seat["maxJobs"] for s in self.seats) if self.remote_ok else 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(slots, len(chunks)))) as pool:
            jobs = list(pool.map(self.job, chunks))
        for s in self.seat_state.values():
            s.pop("setupLock", None)
        return jobs

    # -- here
    def try_local(self):
        free = _gb(_childproc.available_memory_bytes())
        if free is None or free < self.bar:
            return None, "this machine has %s GB free, under the %.1f GB bar" % (free, self.bar)
        sid, held = _childproc.acquire("render", "render offload chunk")
        if sid is None:
            names = ", ".join("%s (pid %s)" % (h.get("label") or h.get("kind"), h.get("pid") or h.get("owner"))
                              for h in held or []) or "another job"
            return None, "the render lock is held by %s" % names
        return sid, "this machine has %.1f GB free (bar %.1f) and the render lock was free" % (free, self.bar)

    def render_here(self, chunk, sid, why, rec):
        pattern = os.path.join(self.out_dir, "%s_#####" % self.prefix)
        for f, p in frame_files(self.out_dir, self.prefix, chunk).items():
            os.remove(p)                                # a leftover from an earlier run passes no check
        self.tell({"chunk": dict(self._public(rec), state="rendering", ranOn="local")})
        rc, secs, note = self.lb.render(self.blend, self.scene, chunk, pattern, self.job_timeout, sid)
        if sid:
            _childproc.release(sid)
        rec.update(ranOn="local", renderSeconds=round(secs, 1), rc=rc)
        if rc:
            rec["renderNote"] = note
        if not rec.get("why"):
            rec["why"] = why
        return check_frames(self.out_dir, self.prefix, chunk, self.render)

    # -- a seat
    def take_seat(self):
        """A seat with a free slot now, its slot counted as this call's; (seat, why) or (None, reason)."""
        if not self.remote_ok:
            return None, self.remote_closed or "no seat"
        reasons = []
        for s in self.seats:
            name = s.seat["name"]
            st = self.seat_state[name]
            if st.get("ready") is False:
                reasons.append("%s: %s" % (name, st.get("reason")))
                continue
            load = s.load()
            with self.mx:
                if load.get("error"):
                    reasons.append("%s: %s" % (name, load["error"]))
                    continue
                busy = load["running"] - load["mine"] + self.inflight[name]
                if busy >= s.seat["maxJobs"]:
                    reasons.append("%s: %d of %d jobs running" % (name, busy, s.seat["maxJobs"]))
                    continue
                if load["freeGB"] < s.seat["minFreeGB"]:
                    reasons.append("%s: %.1f GB free, under its %.1f GB bar" % (name, load["freeGB"],
                                                                               s.seat["minFreeGB"]))
                    continue
                self.inflight[name] += 1
                return s, "%s has %.1f GB free and %d of %d jobs running" % (name, load["freeGB"], busy,
                                                                             s.seat["maxJobs"])
        return None, "; ".join(reasons) or "no seat"

    def ensure_setup(self, s):
        st = self.seat_state[s.seat["name"]]
        with st["setupLock"]:
            if st.get("ready") is None:
                self.touched.add(s.seat["name"])
                try:
                    chk = s.setup(self.copy, self.script, self.scene, self.version, relink=self.relink)
                except Abandon as exc:
                    st.update(ready=False, reason=str(exc))
                    raise
                with self.mx:
                    self.bytes_sent += os.path.getsize(self.copy) + os.path.getsize(self.script) + (
                        os.path.getsize(self.relink["zip"]) if self.relink else 0)
                bad = [x for x in chk.get("external") or [] if not x.get("packed") and not x.get("exists")]
                st["check"] = {"externalFiles": len(chk.get("external") or []), "packed": sum(
                    1 for x in chk.get("external") or [] if x.get("packed")), "unresolved": [x["name"] for x in bad],
                    "version": chk.get("version"), "sendSeconds": chk.get("sendSeconds")}
                want = len(self.relink["items"]) if self.relink else 0
                if want:
                    st["check"].update(relinkExpected=want, relinked=chk.get("relinked"),
                                       relinkFailed=chk.get("relinkFailed") or [])
                if version_triplet(chk.get("version")) != version_triplet(self.version):
                    st.update(ready=False, reason="the copy opened in Blender %s there" % chk.get("version"))
                elif not chk.get("sceneFound"):
                    st.update(ready=False, reason="the copy has no scene %r there" % self.scene)
                elif want and (chk.get("relinked") != want or chk.get("relinkFailed")):
                    st.update(ready=False, reason="%s of %d file(s) sent beside the copy were relinked there (%s)" % (
                        chk.get("relinked"), want, "; ".join("%s %s: %s" % (f.get("kind"), f.get("name"), f.get("why"))
                                                            for f in (chk.get("relinkFailed") or [])[:3]) or "-"))
                elif bad:
                    st.update(ready=False, reason="%d external file(s) do not resolve there: %s" % (
                        len(bad), ", ".join(x["name"] for x in bad[:5])))
                else:
                    st["ready"] = True
            if not st["ready"]:
                raise Abandon(st["reason"])

    def render_there(self, s, chunk, rec):
        self.ensure_setup(s)
        t = time.time()
        self.tell({"chunk": dict(self._public(rec), state="rendering", ranOn=s.seat["name"])})
        remote_out, files = s.render(chunk, self.scene, self.prefix, self.job_timeout)
        rec["renderSeconds"] = round(time.time() - t, 1)
        if not files:
            raise Abandon("the seat's render wrote no files")
        stage = os.path.join(self.work, "in_c%d" % chunk["index"])
        os.makedirs(stage, exist_ok=True)
        t = time.time()
        got = s.fetch(remote_out, stage)
        rec["fetchSeconds"] = round(time.time() - t, 1)
        chk = check_frames(got, self.prefix, chunk, self.render)
        if not chk["ok"]:
            raise Abandon("the seat's frames failed the check: %s" % _why_bad(chk))
        for f, p in frame_files(self.out_dir, self.prefix, chunk).items():
            os.remove(p)
        for f, p in frame_files(got, self.prefix, chunk).items():
            shutil.move(p, os.path.join(self.out_dir, os.path.basename(p)))
        rec["ranOn"] = s.seat["name"]
        return check_frames(self.out_dir, self.prefix, chunk, self.render)

    def all_seats_failed(self):
        """Every seat already failed this call's copy (setup): nothing will ever be free there, so waiting is pointless."""
        return bool(self.seat_state) and all(st.get("ready") is False for st in self.seat_state.values())

    # -- one chunk, routed
    def job(self, chunk):
        rec = {"index": chunk["index"], "frames": [chunk["frameStart"], chunk["frameEnd"]], "route": None,
               "ranOn": None, "why": None, "abandoned": None}
        t0 = time.time()
        route = self.route
        deadline = t0 + self.lock_wait
        tried_remote = False
        prefer_remote = route == "auto" and self.cfg.get("prefer") == "remote"
        local_why = remote_why = None
        if self.seats and not self.remote_ok and route != "local":
            # the copy cannot carry everything: no chunk goes to a seat, and none waits for one
            tried_remote, prefer_remote, remote_why = True, False, self.remote_closed
            rec["remoteClosed"] = self.remote_closed
        while True:
            want_remote = route != "local" and not tried_remote
            if want_remote and prefer_remote:
                done = self._try_remote(chunk, rec, local_why)
                if done is not None:
                    return self._finish(rec, done, t0)
                tried_remote = bool(rec.get("abandoned"))
                remote_why = rec.pop("_remoteWhy", None)
            if route != "remote" or tried_remote:
                sid, local_why = self.try_local()
                if sid:
                    rec["route"] = rec["route"] or "local"
                    if remote_why and not rec.get("abandoned"):
                        local_why = "%s; no seat %s (%s)" % (
                            local_why, "could take it" if rec.get("remoteClosed") else "was free", remote_why)
                    return self._finish(rec, self.render_here(chunk, sid, local_why, rec), t0)
            else:
                local_why = "route remote"
            if route != "local" and not tried_remote and not prefer_remote:
                done = self._try_remote(chunk, rec, local_why)
                if done is not None:
                    return self._finish(rec, done, t0)
                tried_remote = bool(rec.get("abandoned")) or self.all_seats_failed()
                remote_why = rec.pop("_remoteWhy", None)
                if tried_remote:
                    deadline = min(deadline, time.time() + ABANDON_WAIT_SECONDS)
                    continue
            if time.time() >= deadline:
                rec["route"] = rec["route"] or "local-unlocked"
                why = "nothing was free for %ds (here: %s; seats: %s) - rendered here without the lock" % (
                    self.lock_wait, local_why, remote_why or ("none" if not self.seats else "-"))
                if rec.get("abandoned"):
                    why = "abandoned on %s, then %s" % (rec["abandoned"]["seat"], why)
                return self._finish(rec, self.render_here(chunk, None, why, rec), t0)
            time.sleep(POLL_SECONDS)

    def _try_remote(self, chunk, rec, local_why):
        s, why = self.take_seat()
        if s is None:
            rec["_remoteWhy"] = why
            return None
        rec["route"] = "remote"
        rec["why"] = "%s; %s" % (local_why or "seat preferred", why)
        try:
            return self.render_there(s, chunk, rec)
        except Abandon as exc:
            rec["abandoned"] = {"seat": s.seat["name"], "reason": str(exc)}
            rec["why"] += "; abandoned there (%s), rendered here" % exc
            return None
        finally:
            with self.mx:
                self.inflight[s.seat["name"]] -= 1

    def _finish(self, rec, chk, t0):
        rec["output"] = chk
        rec["seconds"] = round(time.time() - t0, 1)
        if not chk["ok"]:
            rec["problem"] = _why_bad(chk)
        self.tell({"chunk": dict(self._public(rec), state="done" if chk["ok"] else "failed",
                                 framesFound=chk["found"], framesExpected=chk["expected"])})
        return rec

    @staticmethod
    def _public(rec):
        """A chunk's record as a status shows it: no private keys."""
        return {k: v for k, v in rec.items() if not k.startswith("_") and k != "output"}


# ------------------------------------------------------------------------------------------------ a detached run
# A DETACHED RUN RETURNS A JOB ID AT ONCE (2026-12-02). A call ran until every chunk was done, so a long render held the
# MCP call for its whole length (render_animation returns a job instead). detach=True starts the same run on a thread of
# this process and answers with its job id; a status call (job_id) reads the phase, each chunk's state, route, where it
# ran and its frames found, and the whole reply once it ends. The state is kept in memory and written, after every
# change, to a JSON file under the temp folder, so a status asked of another process still answers - and a job whose
# owning process is gone without finishing reads "lost", never "running" forever.
JOB_ID = re.compile(r"^ro_\d{8}_\d{6}_[0-9a-f]{6}$")
_JOBS = {}
_JOBS_MX = threading.Lock()


def jobs_dir():
    return os.path.join(tempfile.gettempdir(), "mif_render_offload", "jobs")


def _save_job(st):
    d = jobs_dir()
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, "%s.json.tmp" % st["jobId"])
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh, default=str)
    os.replace(tmp, os.path.join(d, "%s.json" % st["jobId"]))


def _pid_alive(pid):
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except Exception:  # noqa: BLE001 - psutil missing or a bad pid: unknown, read as alive so nothing is called lost
        return True


def start_detached(blender, **kw):
    """Start run(blender, **kw) on a thread; {ok, jobId, detached, state, statusFile} at once."""
    job_id = "ro_%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6])
    st = {"jobId": job_id, "state": "running", "phase": "starting", "startedAt": time.time(), "pid": os.getpid(),
          "chunks": [], "result": None}
    with _JOBS_MX:
        _JOBS[job_id] = st
        _save_job(st)

    def progress(ev):
        with _JOBS_MX:
            if ev.get("phase"):
                st["phase"] = ev["phase"]
            if ev.get("chunks") is not None:
                st["chunks"] = ev["chunks"]
            c = ev.get("chunk")
            if c:
                rows = [x for x in st["chunks"] if x.get("index") == c.get("index")]
                if rows:
                    rows[0].update(c)
                else:
                    st["chunks"].append(c)
            _save_job(st)

    def _go():
        try:
            res = run(blender, progress=progress, **kw)
        except Exception as exc:  # noqa: BLE001 - a detached run must end in a state, never die silently
            res = {"ok": False, "error": "the detached run raised %s: %s" % (type(exc).__name__, exc)}
        with _JOBS_MX:
            st["result"] = res
            st["state"] = "done" if res.get("ok") else ("refused" if "NOTHING was rendered or sent" in str(
                res.get("error") or "") else "failed")
            st["phase"] = "finished"
            st["endedAt"] = time.time()
            for j in res.get("jobs") or []:
                rows = [x for x in st["chunks"] if x.get("index") == j.get("index")]
                row = rows[0] if rows else {}
                row.update({k: j.get(k) for k in ("index", "frames", "route", "ranOn", "why", "abandoned")},
                           state="done" if j["output"]["ok"] else "failed", framesFound=j["output"]["found"],
                           framesExpected=j["output"]["expected"])
                if not rows:
                    st["chunks"].append(row)
            _save_job(st)
    threading.Thread(target=_go, name="render-offload-" + job_id, daemon=True).start()
    return {"ok": True, "jobId": job_id, "detached": True, "state": "running",
            "statusFile": os.path.join(jobs_dir(), "%s.json" % job_id),
            "note": "rendering on a thread of this MCP server; bl_render_offload(job_id=%r) reads each chunk's route "
                    "and frames, and the whole reply once it ends" % job_id}


def job_status(job_id):
    """The detached run's state: {ok, jobId, state running|done|failed|refused|lost, phase, chunks, counts, result}."""
    if not isinstance(job_id, str) or not JOB_ID.match(job_id):
        return {"ok": False, "error": "job_id is the id a detached bl_render_offload returned (ro_YYYYMMDD_HHMMSS_xxxxxx), "
                                      "not %r." % (job_id,)}
    with _JOBS_MX:
        st = json.loads(json.dumps(_JOBS[job_id], default=str)) if job_id in _JOBS else None
    if st is None:
        try:
            with open(os.path.join(jobs_dir(), "%s.json" % job_id), encoding="utf-8") as fh:
                st = json.load(fh)
        except (OSError, ValueError):
            return {"ok": False, "error": "no detached render offload %s here (its status file is gone or unread)."
                                          % job_id}
        if st.get("state") == "running" and not _pid_alive(st.get("pid")):
            st["state"] = "lost"
            st["note"] = ("the process that ran it (pid %s) has ended without finishing it; frames already checked "
                          "into the output folder stay there" % st.get("pid"))
    counts = {}
    for c in st.get("chunks") or []:
        counts[c.get("state")] = counts.get(c.get("state"), 0) + 1
    out = {"ok": True, "jobId": job_id, "state": st["state"], "phase": st.get("phase"),
           "seconds": round((st.get("endedAt") or time.time()) - st["startedAt"], 1), "chunks": st.get("chunks") or [],
           "chunkStates": counts, "result": st.get("result")}
    if st.get("note"):
        out["note"] = st["note"]
    res = st.get("result") or {}
    if st["state"] in ("failed", "refused", "lost") and (res.get("error") or st.get("note")):
        out["warning"] = "the run %s: %s" % (st["state"], res.get("error") or st.get("note"))
    return out
