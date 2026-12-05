# Copyright 2026 Mifsopo. All Rights Reserved.
"""The gen3d_* MCP tools. Held back as the pack gen3d; server.py loads them like the Roblox
and Unity packs and hands in its generative check (core.GEN_BLOCK) and its Blender transport (BLENDER).

The flow: gen3d_status -> gen3d_estimate (free: the cost, and an estimate id bound to the exact request) ->
gen3d_submit (PAID: needs the estimate id and confirm true) -> gen3d_job (polls; sends a multi-stage job's next stage,
which the confirm already covered; downloads the result into the cache the moment it is ready, since result urls
expire) -> gen3d_import (into the open Blender, tagged generative with its licence) -> the cleanup and engine hand-offs
that already exist. gen3d_disclosure lists every generated asset for the store forms that ask.

NEVER RAISE: every tool answers a dict, and a refusal says sent false.
"""
import json
import os
import time
import uuid
from typing import Literal

from pydantic import ConfigDict, with_config
# typing_extensions, not typing: pydantic refuses typing.TypedDict on Python before 3.12 (server.py's own note)
from typing_extensions import TypedDict

from . import cache, core, ledger
from .providers import ADAPTERS
from .providers.base import Refused

BLENDER = None                 # server.py: its _blender(op, **params) transport
UNREAL = None                  # server.py: its _post(endpoint, **payload) transport, for gen3d_tag
SENDS = {}                     # server.py: the hand-off tools gen3d_to_engine composes, by name
# The hand-off tools by name, here and not in server.py: the MifBlender build prunes the Unreal tools, and a name
# written in server.py kept mif_send_to_unreal in the pruned server (FOUND 2026-11-29). server.py fills SENDS with the
# ones it has; a missing one is refused by name in gen3d_to_engine.
SEND_NAMES = ("mif_send_to_unreal", "bl_uefn_check", "uefn_import_from_blender", "bl_roblox_preflight")


# The request's shape, closed: pydantic would otherwise DROP a misspelt key before the call, and it would vanish
# instead of reaching the adapter's refusal. Every adapter's option is here; each adapter refuses the ones it lacks.
@with_config(ConfigDict(extra="forbid"))
class Gen3dOptions(TypedDict, total=False):
    ai_model: str               # meshy
    pose_mode: str              # meshy
    texture_prompt: str         # meshy
    images: list[str]           # meshy multi-image: 1 to 4 image paths
    input_task_id: str          # meshy remesh, tripo retopology: the finished task to work on
    model_url: str              # meshy remesh: a model by url instead of a task
    model: str                  # stability, hunyuan, fal (each adapter's own list)
    texture_resolution: str     # stability, sloyd
    foreground_ratio: float     # stability
    guidance_scale: float       # stability
    texture_quality: str        # tripo
    smart_low_poly: bool        # tripo
    negative_prompt: str        # tripo
    views: dict[str, str]       # tripo multiview: {front, left, back, right: image path}
    retopo_model: str           # tripo retopology
    smart_uv: bool              # tripo retopology
    image_url: str              # fal: an https image url (fal's TRELLIS page documents no local file)
    texture_size: int           # fal
    mesh_simplify: float        # fal
    ss_guidance_strength: float     # fal TRELLIS
    ss_sampling_steps: int          # fal TRELLIS
    slat_guidance_strength: float   # fal TRELLIS
    slat_sampling_steps: int        # fal TRELLIS
    enable_safety_checker: bool     # fal
    region: str                 # hunyuan: the Tencent Cloud region (required, no default is invented)
    generate_type: str          # hunyuan
    tier: str                   # rodin
    texture_mode: str           # rodin
    geometry_file_format: str   # rodin
    uhd_texture: bool           # rodin
    gen_style_id: str           # sloyd
    t_pose: bool                # sloyd


@with_config(ConfigDict(extra="forbid"))
class Gen3dRequest(TypedDict, total=False):
    # Every adapter's modes; each adapter refuses one it does not take, naming the ones it does (base.normalize).
    mode: Literal["text", "image", "multi-image", "remesh", "multiview", "retopology", "image-url"]
    prompt: str
    image: str
    faceTarget: int
    topology: Literal["triangle", "quad"]
    texture: bool
    pbr: bool
    seed: int
    options: Gen3dOptions
ESTIMATE_TTL = 600.0
_ESTIMATES = {}                # estimate id -> {provider, canon, image, imageSha, key, stages, credits, made}
TAG_KEY = "mifbridge_generated"


def _known():
    return sorted(ADAPTERS)


def _gate(tool, provider=None):
    return core.gate(tool, provider, _known()) if provider is not None else core.gate(tool)


def _usd(adapter, credits):
    return round(credits * adapter.usd_per_credit, 4) if adapter.usd_per_credit else None


def _safe(fn):
    """A tool body that raised answers ok false, redacted, instead of a traceback."""
    def wrapper(*a, **kw):
        try:
            return core.redact(fn(*a, **kw))
        except Exception as exc:  # noqa: BLE001 - never raise to the client
            return {"ok": False, "error": core.redact("%s: %s" % (type(exc).__name__, exc))[:600]}
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    wrapper.__wrapped__ = fn
    return wrapper


# --------------------------------------------------------------------------------------------------------------------
def gen3d_status(balance: bool = False) -> dict:
    """Cloud 3D generation: is it on, which providers are enabled, is each one's key file present (yes or no - a key
    is never shown), the plan the person declared for it and the licence and training terms that plan carries, the
    credits spent today against any daily limit, and the internal notes health. balance true also asks each enabled
    provider for its balance (a free read). Off by default: MIF_GEN3D_PROVIDERS names the providers to enable, each
    with its key in MIF_GEN3D_<NAME>_KEY_FILE (default %LOCALAPPDATA%/MifBridge/gen3d_<name>.key), its plan in
    MIF_GEN3D_<NAME>_TIER (free or paid) and an optional MIF_GEN3D_<NAME>_DAILY_CREDITS ceiling."""
    off = _gate("gen3d_status")
    enabled = core.enabled_providers()
    jobs, lerr = ledger.jobs()
    rows = []
    for name in _known():
        a = ADAPTERS[name]
        t = core.tier(name)
        key, why = core.read_key(name, a.key_lines)
        row = {"provider": name, "title": a.title, "enabled": name in enabled, "keyFile": core.key_file(name),
               "keyFound": key is not None, "tier": t, "licence": a.licence_for(t), "training": a.training,
               "modes": list(a.modes), "docs": a.docs, "readOn": a.read_on, "dailyLimit": core.daily_limit(name),
               "spentToday": ledger.spent_today(name, jobs), "resultExpiry": a.result_expiry}
        if key is None:
            row["keyProblem"] = why
        if balance and key is not None and name in enabled and off is None:
            try:
                row["balance"] = a.balance(key)
            except core.SendLost as exc:
                row["balance"] = {"error": str(exc)}
        rows.append(row)
    out = {"ok": True, "generativeAllowed": off is None, "enabled": enabled, "providers": rows,
           "ledger": ledger.path(), "ledgerProblem": lerr, "cache": os.path.join(core.home(), "cache")}
    if off is not None:
        out["generativeOff"] = off["error"]
    unknown = [j["job"] for j in jobs.values() if j.get("state") in ("unknown", "sending")]
    if unknown:
        out["maybeMade"] = unknown
    if not enabled:
        out["howToEnable"] = ("Set MIF_GEN3D_PROVIDERS in this MCP server's config (a comma list of %s), put the key "
                              "in the key file named above, then restart the server." % ", ".join(_known()))
    return out


def _prepare(provider, request):
    a = ADAPTERS[provider.strip().lower()]
    canon, image_path = a.normalize(request)
    img_sha = None
    if image_path is not None:
        data, _ctype, err = core.read_image(image_path, a.max_image_bytes)
        if err:
            raise Refused(err)
        img_sha = cache.sha256_bytes(data)
    key = cache.request_key(a.name, canon, [img_sha] if img_sha else [])
    return a, canon, image_path, img_sha, key


def gen3d_estimate(provider: str, request: Gen3dRequest) -> dict:
    """Free, and never sends the request: what a cloud generation would cost, before anything is paid. provider is an
    enabled provider's name; request is {mode: text or image, prompt, image (a .png/.jpg/.webp path), faceTarget,
    topology (triangle or quad), texture (default true), pbr (default false), seed, options: {that provider's own
    settings - gen3d_status lists them}}. Answers every paid stage and its credits, the money where the provider
    publishes a rate, the licence for the declared plan, and an estimateId valid 10 minutes that gen3d_submit needs.
    The same request already generated answers cached true with its files, and nothing needs paying; one in flight
    or of unknown outcome is named."""
    off = _gate("gen3d_estimate", provider)
    if off:
        return off
    try:
        a, canon, image_path, img_sha, key = _prepare(provider, request)
    except Refused as exc:
        return {"ok": False, "sent": False, "error": "gen3d_estimate: %s. Nothing was sent." % exc}
    stages = a.stages(canon)
    credits = sum(s["credits"] for s in stages)
    jobs, lerr = ledger.jobs()
    same = ledger.by_key(key, jobs)
    out = {"ok": True, "sent": False, "provider": a.name, "request": canon, "stages": stages, "credits": credits,
           "usd": _usd(a, credits), "usdBasis": a.usd_basis, "priceReadOn": a.read_on,
           "licence": a.licence_for(core.tier(a.name)), "training": a.training, "requestKey": key}
    if lerr:
        out["ledgerProblem"] = lerr
    m = cache.read_manifest(a.name, key)
    if m:
        out.update(cached=True, files=m.get("files"), job=m.get("job"),
                   note="This exact request was generated before and its files are in the cache; nothing needs "
                        "paying. gen3d_submit with regenerate true pays for a new one.")
    flight = [j["job"] for j in same if j.get("state") not in ledger.FINAL + ("unknown", "sending")]
    if flight:
        out["inFlight"] = flight
    unk = [j["job"] for j in same if j.get("state") in ("unknown", "sending")]
    if unk:
        out["maybeMade"] = unk
    lim = core.daily_limit(a.name)
    if lim is not None:
        out["dailyLimit"], out["spentToday"] = lim, ledger.spent_today(a.name, jobs)
    eid = "est_" + uuid.uuid4().hex[:16]
    _ESTIMATES[eid] = {"provider": a.name, "canon": canon, "imagePath": image_path, "imageSha": img_sha, "key": key,
                       "stages": stages, "credits": credits, "made": time.time()}
    out.update(estimateId=eid, expiresInSeconds=int(ESTIMATE_TTL),
               confirmWith="gen3d_submit(estimate_id=%r, confirm=true) - PAID: %s credits%s across %d stage%s"
                           % (eid, credits, " (about $%s)" % out["usd"] if out["usd"] is not None else "",
                              len(stages), "" if len(stages) == 1 else "s"))
    return out


def _refuse(msg, **kw):
    return dict({"ok": False, "sent": False, "error": msg + " Nothing was sent."}, **kw)


def gen3d_submit(estimate_id: str, confirm: bool = False, retry_unknown: bool = False,
                 regenerate: bool = False) -> dict:
    """PAID: send the cloud generation a gen3d_estimate described, on the person's own key. estimate_id is that
    estimate's id (valid 10 minutes, one use); confirm must be true, after the person has seen the estimate's cost.
    regenerate true pays for a request already in the cache; retry_unknown true sends a request whose earlier send
    has an unknown outcome - only after the person has checked the provider's own task list, since it may have run.
    A row is written to the internal notes before anything leaves. Answers the job id for gen3d_job (or, for a service that
    answers at once, the files)."""
    est = _ESTIMATES.get(estimate_id) if isinstance(estimate_id, str) else None
    provider = est["provider"] if est else None
    off = _gate("gen3d_submit", provider) if provider else _gate("gen3d_submit")
    if off:
        return off
    if est is None:
        return _refuse("gen3d_submit: estimate_id %r is not an estimate this server made (an estimate does not "
                       "survive a restart, and each is used once); call gen3d_estimate first." % (estimate_id,))
    if time.time() - est["made"] > ESTIMATE_TTL:
        _ESTIMATES.pop(estimate_id, None)
        return _refuse("gen3d_submit: the estimate is older than 10 minutes; call gen3d_estimate again so the person "
                       "sees a current cost.")
    if confirm is not True:
        return _refuse("gen3d_submit is a PAID call (%s credits). The person must have seen the estimate; call again "
                       "with confirm true." % est["credits"], estimate=est["stages"])
    a = ADAPTERS[provider]
    jobs, lerr = ledger.jobs()
    if lerr:
        return _refuse("gen3d_submit: the ledger cannot be read in full (%s). Its guards read every line, so no paid "
                       "call is sent until it is repaired." % lerr)
    same = ledger.by_key(est["key"], jobs)
    unk = [j["job"] for j in same if j.get("state") in ("unknown", "sending")]
    if unk and not retry_unknown:
        return _refuse("gen3d_submit: an earlier send of this exact request (%s) has an unknown outcome - it may have "
                       "run and charged. Check the provider's own task list; if it did not run, call again with "
                       "retry_unknown true." % ", ".join(unk), refusedRule="maybe-made", maybeMade=unk)
    flight = [j for j in same if j.get("state") not in ledger.FINAL + ("unknown", "sending")]
    if flight:
        return _refuse("gen3d_submit: this exact request is already in flight as %s; follow it with gen3d_job."
                       % flight[0]["job"], refusedRule="in-flight", job=flight[0]["job"])
    if not regenerate and cache.read_manifest(provider, est["key"]):
        return _refuse("gen3d_submit: this exact request is already in the cache; regenerate true pays for a new "
                       "one.", refusedRule="cached", cached=True)
    lim = core.daily_limit(provider)
    if lim is not None and ledger.spent_today(provider, jobs) + est["credits"] > lim:
        return _refuse("gen3d_submit: %s credits would pass today's ceiling of %s for %s (spent today: %s)."
                       % (est["credits"], lim, provider, ledger.spent_today(provider, jobs)), refusedRule="daily-limit")
    key, why = core.read_key(provider, a.key_lines)
    if key is None:
        return _refuse("gen3d_submit: %s. The person puts their own key there; it is never a parameter." % why)
    image = None
    if est["imagePath"]:
        data, ctype, err = core.read_image(est["imagePath"], a.max_image_bytes)
        if err or cache.sha256_bytes(data) != est["imageSha"]:
            return _refuse("gen3d_submit: the image changed or went since the estimate (%s); estimate again."
                           % (err or "its sha256 differs"))
        image = (data, ctype)
    _ESTIMATES.pop(estimate_id, None)
    job = ledger.new_job_id()
    t = core.tier(provider)
    ledger.append(job, "sending", provider=provider, key=est["key"], credits=est["credits"], stages=est["stages"],
                  request=est["canon"], imageSha256=est["imageSha"], tier=t, stageIndex=0, providerJobs=[])
    return _send_stage(a, job, est["canon"], 0, image, None, key, est["key"])


def _send_stage(a, job, canon, index, image, prior, key, req_key):
    try:
        res = a.submit(canon, index, image, prior, key)
    except Refused as exc:
        ledger.append(job, "failed", state="failed", charged=False, error=str(exc), stageIndex=index)
        return {"ok": False, "sent": True, "job": job, "state": "failed", "charged": False,
                "error": "%s refused stage %d: %s" % (a.title, index + 1, exc)}
    except core.SendLost as exc:
        ledger.append(job, "unknown", state="unknown", error=str(exc), stageIndex=index)
        return {"ok": False, "sent": "unknown", "job": job, "state": "unknown",
                "error": "No answer came from %s (%s): the job may have been created and charged. Check the "
                         "provider's own task list before sending it again (retry_unknown)." % (a.title, exc)}
    if "files" in res:                               # synchronous: the result is the answer
        rows = []
        for name, data in res["files"]:
            row, err = cache.write_file(a.name, req_key, name, data)
            if err:
                ledger.append(job, "failed", state="failed", charged=res.get("charged"), error=err)
                return {"ok": False, "sent": True, "job": job, "state": "failed", "error": err}
            rows.append(row)
        ledger.append(job, "state", state="succeeded", charged=res.get("charged"),
                      creditsCharged=res.get("creditsCharged"), stageIndex=index)
        return _finish(a, job, rows)
    jobs, _ = ledger.jobs()
    pj = list(jobs.get(job, {}).get("providerJobs") or []) + [res["providerJob"]]
    ledger.append(job, "submitted" if index == 0 else "stage", state="queued", stageIndex=index, providerJobs=pj)
    return {"ok": True, "sent": True, "job": job, "state": "queued", "stage": index + 1,
            "next": "gen3d_job(job=%r) until it is succeeded; it downloads the files when it is." % job}


def _finish(a, job, rows):
    jobs, _ = ledger.jobs()
    j = jobs[job]
    t = j.get("tier") or core.tier(a.name)
    manifest = {"generative": True, "deterministic": False, "provider": a.name, "title": a.title, "job": job,
                "providerJobs": j.get("providerJobs") or [], "request": j.get("request"),
                "imageSha256": j.get("imageSha256"), "created": j.get("created"), "finished": ledger.now_iso(),
                "creditsEstimated": j.get("credits"), "creditsCharged": j.get("creditsCharged"),
                "licence": a.licence_for(t), "training": a.training, "files": [
                    {k: r[k] for k in ("name", "bytes", "sha256")} for r in rows], "readOn": a.read_on}
    mp = cache.write_manifest(a.name, j["key"], manifest)
    ledger.append(job, "fetched", state="succeeded", manifest=mp, files=[r["name"] for r in rows])
    return {"ok": True, "job": job, "state": "succeeded", "files": rows, "manifest": mp, "licence": manifest["licence"],
            "next": "gen3d_import(job=%r) brings the model into the open Blender, tagged generative." % job}


def _download(a, job, files, req_key):
    rows = []
    if not any(f.get("kind") == "mesh" for f in files):
        return None, "the job succeeded but named no mesh file - nothing is cached"
    for f in files:
        try:
            status, _h, raw = core.call("GET", f["url"], {})          # the key never goes to a download host
        except core.SendLost as exc:
            return None, "downloading %s failed: %s" % (f["name"], exc)
        if status != 200:
            return None, ("downloading %s answered HTTP %s (from %s): result urls expire, so a job read late may "
                          "be gone" % (f["name"], status, core.strip_query(f["url"])))
        row, err = cache.write_file(a.name, req_key, f["name"], raw)
        if err:
            return None, err
        row["kind"] = f.get("kind")
        rows.append(row)
    return rows, None


def gen3d_job(job: str, wait_seconds: float = 0) -> dict:
    """A cloud generation's state, read from the provider (free): queued, running, succeeded, failed, canceled, or
    unknown (a send whose answer was lost). job is the id gen3d_submit answered. wait_seconds (0-600) keeps polling,
    3 to 30 seconds apart, until the job ends or the time is up. When a stage succeeds and the job has another (a
    preview, then its texture), that stage is sent - the confirm covered it. When the last stage succeeds the files
    are downloaded into the cache at once, with a manifest (provider, request, files and sha256, licence,
    generative true)."""
    off = _gate("gen3d_job")
    if off:
        return off
    jobs, lerr = ledger.jobs()
    j = jobs.get(job) if isinstance(job, str) else None
    if j is None:
        return {"ok": False, "error": "no job %r in the ledger (%s)%s" % (job, ledger.path(),
                                                                          "; " + lerr if lerr else "")}
    a = ADAPTERS.get(j.get("provider"))
    if a is None:
        return {"ok": False, "error": "job %s names provider %r, which no adapter here implements" % (job,
                                                                                                    j.get("provider"))}
    try:
        wait = max(0.0, min(600.0, float(wait_seconds or 0)))
    except (TypeError, ValueError):
        return {"ok": False, "error": "wait_seconds is a number of seconds, 0 to 600"}
    deadline, delay = time.time() + wait, 3.0
    while True:
        out = _job_once(a, job)
        if out.get("state") in ledger.FINAL + ("unknown",) or not out.get("ok", True) or time.time() >= deadline:
            return out
        time.sleep(min(delay, max(0.0, deadline - time.time())))
        delay = min(30.0, delay * 1.6)


def _job_once(a, job):
    jobs, _ = ledger.jobs()
    j = jobs[job]
    base = {"job": job, "provider": a.name}
    if j.get("fetched"):
        m = cache.read_manifest(a.name, j["key"])
        if m:
            return dict(base, ok=True, state="succeeded", files=m["files"],
                        manifest=cache.manifest_path(a.name, j["key"]), licence=m.get("licence"))
        return dict(base, ok=False, state="succeeded",
                    error="the job was fetched but its cached files are gone or changed; generating again is a new "
                          "paid request")
    if j.get("state") in ("unknown", "sending"):
        return dict(base, ok=False, state="unknown",
                    error="this job's send got no answer, so it may have run and charged. Check the provider's own "
                          "task list.")
    if j.get("state") in ("failed", "canceled"):
        return dict(base, ok=False, state=j["state"], error=j.get("error"), charged=j.get("charged"))
    key, why = core.read_key(a.name, a.key_lines)
    if key is None:
        return dict(base, ok=False, error="cannot read the job: %s" % why)
    pj = j.get("providerJobs") or []
    index = int(j.get("stageIndex") or 0)
    stages = j.get("stages") or []
    if not pj or index >= len(stages):
        return dict(base, ok=False, error="the ledger holds no provider job for this job's stage %d" % (index + 1))
    try:
        p = a.poll(stages[index]["stage"], pj[-1], key)
    except core.SendLost as exc:
        return dict(base, ok=False, error="reading the job failed: %s (nothing was sent that costs)" % exc)
    if p.get("readFailed"):
        return dict(base, ok=False, error=p.get("error"))
    state = p["state"]
    if state != j.get("state") or p.get("progress") != j.get("progress"):
        ledger.append(job, "state", state=state, providerState=p.get("providerState"), progress=p.get("progress"),
                      stageIndex=index, **{k: p[k] for k in ("charged", "creditsCharged", "error", "expiresAt")
                                           if k in p})
    if state in ("failed", "canceled"):
        return dict(base, ok=False, state=state, providerState=p.get("providerState"), error=p.get("error"),
                    charged=p.get("charged"), stage=index + 1)
    if state != "succeeded":
        return dict(base, ok=True, state=state, providerState=p.get("providerState"), progress=p.get("progress"),
                    stage=index + 1, stages=len(stages))
    if index + 1 < len(stages):
        return _send_stage(a, job, j.get("request"), index + 1, None, {"providerJob": pj[-1]}, key, j["key"])
    rows, err = _download(a, job, p.get("files") or [], j["key"])
    if err:
        return dict(base, ok=False, state="succeeded", error=err, fetched=False)
    return _finish(a, job, rows)


def gen3d_import(job: str, name: str = "") -> dict:
    """Bring a finished cloud generation's model into the open Blender (as bl_import_mesh does) and tag every object
    it made with the custom property mifbridge_generated: generative true, the provider, the job, the request key and
    the licence block - so the asset is known as generated wherever it goes next. job is a succeeded, fetched
    gen3d_job id; name (optional) renames a single imported object. Then make it game-ready with recipe_game_ready
    and send it on with the engine's own hand-off."""
    off = _gate("gen3d_import")
    if off:
        return off
    jobs, _ = ledger.jobs()
    j = jobs.get(job) if isinstance(job, str) else None
    if j is None or not j.get("fetched"):
        return {"ok": False, "error": "job %r is not a fetched generation; gen3d_job downloads it first" % (job,)}
    m = cache.read_manifest(j["provider"], j["key"])
    if not m:
        return {"ok": False, "error": "job %s's cached files are gone or changed" % job}
    mesh = next((f for f in m["files"] if f["name"].lower().endswith((".glb", ".gltf", ".fbx"))), None)
    if mesh is None:
        return {"ok": False, "error": "job %s has no .glb, .gltf or .fbx file to import" % job}
    if BLENDER is None:
        return {"ok": False, "error": "no Blender transport: gen3d_import runs from the MCP server"}
    path = os.path.join(cache.folder(j["provider"], j["key"]), mesh["name"])
    r = BLENDER("import_mesh", file=path)
    imported = [o.get("name") for o in (r.get("imported") or []) if isinstance(o, dict)] if isinstance(r, dict) else []
    if not isinstance(r, dict) or r.get("ok") is False or not imported:
        return {"ok": False, "error": "import_mesh did not import anything", "importMesh": r}
    if name:
        if len(imported) != 1:
            return {"ok": False, "error": "name renames one object; the import made %d" % len(imported),
                    "imported": imported}
        rr = BLENDER("rename_object", object=imported[0], to=name)     # ops_mesh.op_rename_object: `to`, answers `object`
        if not isinstance(rr, dict) or rr.get("ok") is False or not rr.get("object"):
            return {"ok": False, "error": "rename_object failed", "renameObject": rr, "imported": imported}
        imported = [rr["object"]]
    lic = m.get("licence") or {}
    tag = {"generative": True, "provider": m.get("provider"), "job": job, "requestKey": j["key"],
           "licence": {k: lic.get(k) for k in ("owner", "attribution", "tier", "url", "readOn")},
           "date": m.get("finished")}
    tagged, bad = [], []
    for obj in imported:
        rr = BLENDER("set_custom_property", object=obj, key=TAG_KEY, value=json.dumps(tag, sort_keys=True))
        (tagged if isinstance(rr, dict) and rr.get("ok") is not False else bad).append(obj)
    # EVERY IMPORT IS KEPT: a job brought into Blender twice became two sets of objects, and disclosure lists both
    ledger.append(job, "imported", importedAs=list(j.get("importedAs") or []) + imported,
                  tagged=list(j.get("tagged") or []) + tagged)
    out = {"ok": not bad, "job": job, "imported": imported, "tagged": tagged, "tag": tag, "file": path,
           "next": "recipe_game_ready on each object for its target, then the engine's own hand-off."}
    if bad:
        out["error"] = "the tag could not be set on %s" % ", ".join(bad)
    return out


def _tag_values(job, j, m):
    """The tag a generated asset carries in an engine: short strings, the same facts as Blender's mifbridge_generated."""
    lic = m.get("licence") or {}
    return {"generated": "true", "source": "%s job %s" % (m.get("provider"), job),
            "licence": "%s; owner %s; attribution %s; %s" % (lic.get("tier"), lic.get("owner"),
                                                             lic.get("attribution"), lic.get("url") or "no url")}


def gen3d_tag(job: str, engine: Literal["unreal", "unity", "roblox", "uefn"], target: str) -> dict:
    """Mark an asset in an engine as made from a cloud generation, so a store form's 'was this generated?' has a record
    in the project itself, through each engine's own read-back tool. job is a fetched gen3d_job id; engine and target:
    unreal - an asset path (asset_metadata sets MifBridge.Generated, MifBridge.GenSource and MifBridge.GenLicence;
    the asset is marked dirty, not saved); unity - an asset path (uy_asset_info reads its labels and
    uy_set_asset_labels writes them back with MifGenerated and MifGen_<provider> added, since that call replaces the
    whole set); roblox - an instance path (rbx_attributes sets MifGenerated, MifGenSource and MifGenLicence); uefn -
    the exported file (a <file>.mifgen.json manifest beside it, since UEFN loads no plugin). Each answer is the
    engine tool's own read-back, and gen3d_disclosure lists where each job was tagged."""
    off = _gate("gen3d_tag")
    if off:
        return off
    jobs, _ = ledger.jobs()
    j = jobs.get(job) if isinstance(job, str) else None
    if j is None or not j.get("fetched"):
        return {"ok": False, "error": "job %r is not a fetched generation; gen3d_job downloads it first" % (job,)}
    m = cache.read_manifest(j["provider"], j["key"])
    if not m:
        return {"ok": False, "error": "job %s's cached files are gone or changed" % job}
    if not isinstance(target, str) or not target.strip():
        return {"ok": False, "error": "target is the asset path, instance path or exported file to tag"}
    v = _tag_values(job, j, m)
    target = target.strip()
    if engine == "unreal":
        if UNREAL is None:
            return {"ok": False, "error": "no Unreal transport: gen3d_tag runs from the MCP server"}
        r = UNREAL("asset_metadata", paths=[target], set={"MifBridge.Generated": v["generated"],
                                                          "MifBridge.GenSource": v["source"],
                                                          "MifBridge.GenLicence": v["licence"]})
    elif engine == "unity":
        import unity_backend as _U                     # noqa: PLC0415 - beside server.py; loaded only for this call
        info = _U.uy_asset_info(path=target)
        if not isinstance(info, dict) or info.get("ok") is False or not isinstance(info.get("labels"), list):
            return {"ok": False, "error": "uy_asset_info could not read %s's labels" % target, "assetInfo": info}
        want = list(info["labels"]) + [x for x in ("MifGenerated", "MifGen_%s" % m.get("provider"))
                                       if x not in info["labels"]]
        r = _U.uy_set_asset_labels(path=target, labels=want)
    elif engine == "roblox":
        from mif_roblox import tools as _RT            # noqa: PLC0415 - the Roblox pack's own registry
        r = _RT.TOOLS["rbx_attributes"](target, set={"MifGenerated": True, "MifGenSource": v["source"],
                                                     "MifGenLicence": v["licence"]})
    elif engine == "uefn":
        if not os.path.isfile(target):
            return {"ok": False, "error": "uefn takes the exported file the tag sits beside; %s is not a file" % target}
        side = target + ".mifgen.json"
        with open(side, "w", encoding="utf-8") as fh:
            json.dump(core.redact(dict(m, tag=v)), fh, indent=2, sort_keys=True)
        with open(side, encoding="utf-8") as fh:
            back = json.load(fh)
        r = {"ok": back.get("tag") == v, "file": side, "readBack": back.get("tag")}
    else:
        return {"ok": False, "error": "engine is unreal, unity, roblox or uefn, got %r" % (engine,)}
    ok = isinstance(r, dict) and r.get("ok") is not False
    if ok:
        tags = list(j.get("taggedIn") or []) + [{"engine": engine, "target": target}]
        ledger.append(job, "tagged", taggedIn=tags)
    return {"ok": ok, "job": job, "engine": engine, "target": target, "tag": v, "engineAnswer": r}


def gen3d_to_engine(job: str, engine: Literal["unreal", "unity", "roblox", "uefn"], name: str = "",
                    destination: str = "", uefn_folder: str = "") -> dict:
    """One call from a finished cloud generation to an engine: gen3d_import into the open Blender (tagged generative),
    bl_recipe_game_ready with target set to the engine on every imported object (decimated to that engine's triangle
    budget before the unwrap), then the engine's own hand-off - unreal: mif_send_to_unreal (destination, the content
    folder, is passed when given); unity: mif_send_to_unity; uefn: bl_uefn_check writes <name>.fbx with LODs into the
    job's cache folder and uefn_import_from_blender imports it into uefn_folder, then the file is tagged; roblox:
    bl_roblox_preflight on each object, and it stops there, because an upload (rbx_asset_upload) is permanent and asks
    its own confirm. job is a fetched gen3d_job id; name names the imported object and the asset. It stops at the first
    step that fails and says which; every step's whole answer is in steps. Tag the engine asset with gen3d_tag and the
    path its hand-off answered."""
    off = _gate("gen3d_to_engine")
    if off:
        return off
    if engine not in ("unreal", "unity", "roblox", "uefn"):
        return {"ok": False, "error": "engine is unreal, unity, roblox or uefn, got %r" % (engine,)}
    if engine == "uefn" and not uefn_folder:
        return {"ok": False, "error": "uefn needs uefn_folder, the project folder to import into. Nothing was run."}
    if BLENDER is None:
        return {"ok": False, "error": "no Blender transport: gen3d_to_engine runs from the MCP server"}
    # A server without the hand-off tool (the MifBlender package carries no Unreal or UEFN send) refuses before any step.
    need = {"unreal": ("mif_send_to_unreal",), "roblox": ("bl_roblox_preflight",),
            "uefn": ("bl_uefn_check", "uefn_import_from_blender")}.get(engine, ())
    absent = [n for n in need if n not in SENDS]
    if absent:
        return {"ok": False, "error": "this server has no %s, so gen3d_to_engine cannot hand off to %s. Nothing was run."
                                      % (", ".join(absent), engine)}
    steps = []

    def stopped(step, answer):
        steps.append({"step": step, "ok": False, "answer": answer})
        return {"ok": False, "job": job, "engine": engine, "stoppedAt": step, "steps": steps,
                "error": "stopped at %s; the steps before it ran and are not undone" % step}

    imp = gen3d_import(job, name=name)
    if not imp.get("ok"):
        return stopped("gen3d_import", imp)
    steps.append({"step": "gen3d_import", "ok": True, "answer": imp})
    objs = imp["imported"]
    for obj in objs:
        r = BLENDER("recipe_game_ready", object=obj, target=engine)
        if not isinstance(r, dict) or r.get("ok") is False:
            return stopped("recipe_game_ready %s" % obj, r)
        steps.append({"step": "recipe_game_ready %s" % obj, "ok": True, "answer": r})
    asset = name or objs[0]
    if engine == "unreal":
        kw = {"objects": objs, "name": asset}
        if destination:
            kw["destination"] = destination
        r = SENDS["mif_send_to_unreal"](**kw)
        step = "mif_send_to_unreal"
    elif engine == "unity":
        import unity_backend as _U                     # noqa: PLC0415 - beside server.py
        r, step = _U.mif_send_to_unity(objects=objs, name=asset), "mif_send_to_unity"
    elif engine == "roblox":
        for obj in objs:
            r = SENDS["bl_roblox_preflight"](object=obj)
            if not isinstance(r, dict) or r.get("ok") is False:
                return stopped("bl_roblox_preflight %s" % obj, r)
            steps.append({"step": "bl_roblox_preflight %s" % obj, "ok": True, "answer": r})
        return {"ok": True, "job": job, "engine": engine, "objects": objs, "steps": steps,
                "next": "export with bl_export_mesh (profile roblox) and upload with rbx_asset_upload, which asks its "
                        "own confirm; then gen3d_tag(job, 'roblox', <the inserted instance path>)."}
    else:
        j = ledger.jobs()[0][job]
        out_file = os.path.join(cache.folder(j["provider"], j["key"]), "%s.fbx" % asset)
        chk = SENDS["bl_uefn_check"](objects=objs, file=out_file, generate_lods=True, overwrite=True)
        if not isinstance(chk, dict) or chk.get("ok") is False:
            return stopped("bl_uefn_check", chk)
        steps.append({"step": "bl_uefn_check", "ok": True, "answer": chk})
        r, step = SENDS["uefn_import_from_blender"](check=chk, folder=uefn_folder, name=asset), "uefn_import_from_blender"
        if isinstance(r, dict) and r.get("ok") is not False:
            steps.append({"step": step, "ok": True, "answer": r})
            tag = gen3d_tag(job, "uefn", out_file)
            return {"ok": tag.get("ok") is True, "job": job, "engine": engine, "objects": objs, "file": out_file,
                    "steps": steps + [{"step": "gen3d_tag", "ok": tag.get("ok"), "answer": tag}]}
    if not isinstance(r, dict) or r.get("ok") is False:
        return stopped(step, r)
    steps.append({"step": step, "ok": True, "answer": r})
    return {"ok": True, "job": job, "engine": engine, "objects": objs, "steps": steps,
            "next": "gen3d_tag(job, %r, <the asset path %s answered>) marks it generative in the project." % (engine,
                                                                                                          step)}


def gen3d_disclosure() -> dict:
    """Every cloud generation this machine fetched, for the store forms that ask what was generated: provider, the
    request (prompt; an image by its sha256), when, its files, the licence for the declared plan, and the Blender
    objects it was imported as. It says what was generated; how a store's question is answered is the person's call."""
    jobs, lerr = ledger.jobs()
    rows = []
    for j in sorted(jobs.values(), key=lambda x: x.get("created") or ""):
        if not j.get("fetched"):
            continue
        m = cache.read_manifest(j["provider"], j["key"]) or {}
        rows.append({"job": j["job"], "provider": j.get("provider"), "created": j.get("created"),
                     "prompt": (j.get("request") or {}).get("prompt"), "imageSha256": j.get("imageSha256"),
                     "files": [f["name"] for f in m.get("files") or []], "licence": m.get("licence"),
                     "importedAs": j.get("importedAs") or [], "taggedIn": j.get("taggedIn") or [],
                     "cachePresent": bool(m)})
    return {"ok": lerr is None, "generated": rows, "count": len(rows), "ledger": ledger.path(),
            **({"ledgerProblem": lerr} if lerr else {})}


_RAW = {"gen3d_status": gen3d_status, "gen3d_estimate": gen3d_estimate, "gen3d_submit": gen3d_submit,
        "gen3d_job": gen3d_job, "gen3d_import": gen3d_import, "gen3d_disclosure": gen3d_disclosure,
        "gen3d_tag": gen3d_tag, "gen3d_to_engine": gen3d_to_engine}
TOOLS = {n: _safe(f) for n, f in sorted(_RAW.items())}
for _n, _f in TOOLS.items():
    _f.__annotations__ = dict(_RAW[_n].__annotations__)
    try:
        import inspect as _inspect
        _f.__signature__ = _inspect.signature(_RAW[_n])
    except (TypeError, ValueError):
        pass

PACK = {
    "title": "Cloud 3D generation",
    "description": "Generate a model with a cloud 3D generation service on the person's own key, then make it "
                   "game-ready in Blender. Off unless MIF_GEN3D_PROVIDERS names a provider; every paid call needs an "
                   "estimate the person has seen and confirm true.",
    "backend": "gen3d",
    "tools": sorted(TOOLS),
    "rules": [
        {"rule": "Call gen3d_estimate and show the person its cost before gen3d_submit; never set confirm true on "
                 "your own.", "tools": ["gen3d_estimate", "gen3d_submit"]},
        {"rule": "A job whose state is unknown may have run and charged: ask the person to check the provider's task "
                 "list before any retry_unknown.", "tools": ["gen3d_job", "gen3d_submit"]},
        {"rule": "Tell the person a generated asset is generative and what its licence block says; gen3d_tag marks it "
                 "in the engine it lands in, and gen3d_disclosure lists them all.",
         "tools": ["gen3d_import", "gen3d_tag", "gen3d_disclosure"]},
    ],
}
