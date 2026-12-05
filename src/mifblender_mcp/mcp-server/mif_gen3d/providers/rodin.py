# Copyright 2026 Mifsopo. All Rights Reserved.
"""Rodin Gen-2.5 by Hyper3D (docs.hyper3d.ai/en/api-specification/rodin-gen2-5, /check-status, /download-results,
/get-started/quick-start and /legal/data-retention-policy, and hyper3d.ai/pricing, read 2026-12-02).

Base https://api.hyper3d.com/api/v2, `Authorization: Bearer <key>`.
  POST /rodin      multipart/form-data: `images` (a file, repeatable, 1 to 5) for image to 3D or `prompt` for text to 3D,
                   plus `tier` (always send it; omitted it falls back to the older "Regular" generation) and the options
                   below. HTTP 201 answers {"message", "uuid", "jobs": {"uuids": [...], "subscription_key"}, "consumed"}.
                   A 201 IS NOT ACCEPTANCE ON ITS OWN: the page counts it accepted only when `error` is absent or empty
                   and the top-level `uuid` is non-empty, so a 201 that carries an error is a failure here.
  POST /status     JSON {"subscription_key": jobs.subscription_key} - NEVER the uuid or an entry of jobs.uuids. HTTP 201
                   answers {"jobs": [{"uuid", "status"}]}, status Waiting | Generating | Done | Failed.
  POST /download   JSON {"task_uuid": the top-level uuid} - never the subscription key. HTTP 201 answers
                   {"list": [{"name", "url"}]}; call it only when every job is Done. Download urls can expire.
So a job needs BOTH ids, and the opaque provider job is their JSON. 400, 401 and 429 are the documented failures (429 with
a Retry-After header); the pages show no error object for them.

NOT OFFERED, because the pages leave them unsettled: `mesh_mode` and `quality` (only the values Raw and medium appear, in
examples, and no enum is listed - the full schema on the page was read and lists none), `quality_override` (its meaning is
given only inside the Fast-mode rule), `geometry_instruct_mode` (experimental), `addons` HighPack (needs high-resolution
export access). Several images (up to five) are not offered because the shared request carries one.

ACCESS (quick start and pricing pages, which disagree). The quick start says an API key needs Basic or Full API access:
Basic (included with Creator subscriptions) covers only the tiers Gen-2.5-Extreme-Low and Gen-2.5-Low; Full (Business and
Unlimited subscriptions) covers every tier. The pricing page lists "Full API access" under Business only. A Business plan
is the sure way in; describe() says so.

PRICE (credits, additive): base 0.5; tier Gen-2.5-Extreme-High +0.5; texture_mode extreme-high +2.0; nothing else adds.
"""
import json
import os

from .. import core
from .base import Provider, Refused, answer_error

BASE = "https://api.hyper3d.com/api/v2"
TIERS = ("Gen-2.5-Extreme-Low", "Gen-2.5-Low", "Gen-2.5-Medium", "Gen-2.5-High", "Gen-2.5-Extreme-High")
_MESH_EXT = (".glb", ".gltf", ".fbx", ".obj", ".usdz", ".stl")
_IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")


class Rodin(Provider):
    name = "rodin"
    title = "Rodin Gen-2.5 (Hyper3D)"
    docs = "https://docs.hyper3d.ai/en/api-specification/rodin-gen2-5"
    read_on = "2026-12-02"
    usd_per_credit = None
    usd_basis = ("The API pages state credits only. The pricing page gives one money figure, $1.5 for a directly bought "
                 "credit, and no rate for subscription credits or per API generation (https://hyper3d.ai/pricing, read "
                 "2026-12-02), so no dollar estimate is made.")
    modes = ("text", "image")
    max_image_bytes = 8 * 1024 * 1024
    options = {
        "tier": ("enum", TIERS, "the generation tier; Gen-2.5-Low (default) is within Basic API access, Medium and above "
                                "need Full access"),
        "texture_mode": ("enum", ("extreme-low", "low", "medium", "high", "extreme-high"),
                         "texture detail; the default follows the tier; extreme-high adds 2.0 credits"),
        "uhd_texture": ("bool", None, "4K base colour instead of 2K (8K with HighPack, which is not offered)"),
        "geometry_file_format": ("enum", ("glb", "fbx", "usdz"), "the mesh format; glb is the default here"),
    }
    licence = {
        "paid": {"owner": "not stated", "attribution": None,
                 "says": "Hyper3D's pricing page lists 'Unlimited export and any use' from the Creator plan up and says "
                         "paid plans include broader export and usage rights (hyper3d.ai/pricing, read 2026-12-02); "
                         "neither it nor the docs say who owns generated outputs, and the Terms of Service the docs link "
                         "to were not read. Unsettled: confirm in the terms before selling anything made here. Request "
                         "payloads and outputs are kept 7 days and are not used to train models (data retention policy).",
                 "url": "https://hyper3d.ai/pricing"},
    }
    training = ("Data retention policy (docs.hyper3d.ai/en/legal/data-retention-policy, read 2026-12-02): request "
                "payloads, including prompts and uploaded files, and generated output are kept 7 days and are not used "
                "to train models.")
    result_expiry = ("outputs are kept 7 days (data retention policy); a download url can expire sooner and the pages "
                     "give no period - fetch at once")

    def describe(self):
        d = Provider.describe(self)
        d["access"] = ("The API needs a paid Hyper3D plan: a Business plan (or Unlimited) gives Full API access to every "
                       "tier; Basic access, included with Creator subscriptions per the quick start, covers only "
                       "Gen-2.5-Extreme-Low and Gen-2.5-Low, and the pricing page lists API access under Business only "
                       "(docs.hyper3d.ai quick start and hyper3d.ai/pricing, read 2026-12-02). The Free plan has no API.")
        return d

    def finish(self, canon):
        opts = canon["options"]
        opts.setdefault("tier", "Gen-2.5-Low")
        opts.setdefault("geometry_file_format", "glb")
        if not canon["texture"] or canon["pbr"]:
            raise Refused("the Rodin pages give no switch for texture or PBR: leave texture true and pbr false")
        for key in ("faceTarget", "topology", "seed"):
            if key in canon:
                raise Refused("the Rodin pages document no %s for Gen-2.5; leave it out" % key)
        if canon["mode"] == "image" and "prompt" in canon:
            raise Refused("this adapter sends an image alone; a prompt beside an image is not offered")

    def stages(self, canon):
        opts = canon["options"]
        credits = 0.5
        parts = ["Gen-2.5 generation 0.5"]
        if opts["tier"] == "Gen-2.5-Extreme-High":
            credits += 0.5
            parts.append("Extreme-High tier +0.5")
        if opts.get("texture_mode") == "extreme-high":
            credits += 2.0
            parts.append("extreme-high texture +2.0")
        return [{"stage": "rodin", "credits": credits, "what": ", ".join(parts)}]

    def headers(self, key, json_body=True):
        h = {"Authorization": "Bearer %s" % key[0]}
        if json_body:
            h["Content-Type"] = "application/json"
        return h

    def fields(self, canon):
        """The multipart text fields, exactly as sent."""
        opts = canon["options"]
        out = {}
        if canon["mode"] == "text":
            out["prompt"] = canon["prompt"]
        out["tier"] = opts["tier"]
        out["geometry_file_format"] = opts["geometry_file_format"]
        if "texture_mode" in opts:
            out["texture_mode"] = opts["texture_mode"]
        if "uhd_texture" in opts:
            out["uhd_texture"] = "true" if opts["uhd_texture"] else "false"
        return out

    def submit(self, canon, stage_index, image, prior, key):
        files = []
        if canon["mode"] == "image":
            data, ctype = image
            files.append(("images", "image." + {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[ctype],
                          ctype, data))
        body, mp = core.multipart(self.fields(canon), files)
        status, _h, raw = core.call("POST", BASE + "/rodin", dict(self.headers(key, False), **{"Content-Type": mp}),
                                    body)
        doc = core.json_body(raw)
        if status != 201 or not isinstance(doc, dict):
            raise Refused(answer_error("Rodin", status, doc, raw))
        if doc.get("error"):
            raise Refused(core.redact("Rodin answered 201 with an error, which is a refusal: %s" % (doc["error"],)))
        jobs = doc.get("jobs") if isinstance(doc.get("jobs"), dict) else {}
        if not isinstance(doc.get("uuid"), str) or not doc["uuid"] or not isinstance(
                jobs.get("subscription_key"), str) or not jobs["subscription_key"]:
            raise Refused("Rodin answered 201 without the top-level uuid and jobs.subscription_key: %s"
                          % answer_error("Rodin", status, doc, raw))
        return {"providerJob": json.dumps({"uuid": doc["uuid"], "sub": jobs["subscription_key"]}, sort_keys=True)}

    def _read(self, path, payload, key):
        status, _h, raw = core.call("POST", BASE + path, self.headers(key), json.dumps(payload).encode("utf-8"))
        doc = core.json_body(raw)
        if status != 201 or not isinstance(doc, dict) or doc.get("error"):
            return None, answer_error("Rodin", status, doc, raw)
        return doc, None

    def poll(self, stage, provider_job, key):
        try:
            job = json.loads(provider_job)
            uuid, sub = job["uuid"], job["sub"]
        except (TypeError, ValueError, KeyError):
            return {"state": None, "error": "this Rodin job holds no uuid and subscription key", "readFailed": True}
        doc, err = self._read("/status", {"subscription_key": sub}, key)      # the subscription key, never the uuid
        if err:
            return {"state": None, "error": err, "readFailed": True}
        rows = [j for j in (doc.get("jobs") or []) if isinstance(j, dict)]
        words = [j.get("status") for j in rows]
        if not rows:
            return {"state": None, "error": "Rodin's status answered no jobs", "readFailed": True}
        unknown = [w for w in words if w not in ("Waiting", "Generating", "Done", "Failed")]
        if "Failed" in words:
            return {"providerState": "Failed", "state": "failed", "error": "Rodin reports a job Failed; it will not "
                                                                            "produce results"}
        if unknown:
            return {"providerState": str(unknown[0]), "state": "failed",
                    "error": "Rodin answered a status this adapter does not know: %r" % (unknown[0],)}
        if any(w != "Done" for w in words):
            run = any(w != "Waiting" for w in words)
            return {"providerState": "Generating" if run else "Waiting", "state": "running" if run else "queued"}
        dl, err = self._read("/download", {"task_uuid": uuid}, key)           # the uuid, never the subscription key
        if err:
            return {"state": None, "error": err, "readFailed": True}
        files, seen = [], set()
        for f in dl.get("list") or []:
            if not isinstance(f, dict) or not isinstance(f.get("url"), str) or not isinstance(f.get("name"), str):
                continue
            name = os.path.basename(f["name"].replace("\\", "/")) or "file"
            ext = os.path.splitext(name)[1].lower()
            if name in seen:
                name = "%d_%s" % (len(seen), name)
            seen.add(name)
            files.append({"name": name, "url": f["url"],
                          "kind": "mesh" if ext in _MESH_EXT else "texture" if ext in _IMAGE_EXT else "other"})
        return {"providerState": "Done", "state": "succeeded", "files": files}


PROVIDER = Rodin()
