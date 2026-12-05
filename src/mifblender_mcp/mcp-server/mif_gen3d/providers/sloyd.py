# Copyright 2026 Mifsopo. All Rights Reserved.
"""Sloyd (api-dashboard.sloyd.ai/documentation, read 2026-12-02).

The documentation site renders its pages in the browser, so a plain page fetch returns only the navigation. The text is
in each page's script chunk (the site's own static assets, e.g. /documentation/assets/endpoints_jobs.md.<hash>.js), and
that is what was read: getting-started, authentication, errors, pricing, endpoints/3d-generation and endpoints/jobs, plus
sloyd.ai/api/pricing and sloyd.ai/terms-of-use. Nothing below is from memory.

Base https://api.sloyd.ai/api. Authentication is the two headers x-client-id and x-client-secret on every request (the
key file holds those two lines, in that order: key_lines = 2).
  POST /jobs/text-to-3d      JSON {prompt (4096), genStyleId, topology auto|quads|triangles, targetFaceCount (0 = the
                             pipeline picks, max 500000), textureResolution 128|256|512|1k|2k|4k|auto|none (none is
                             geometry only), tPose, apiVersion}. Answers {"jobId"}.
  POST /jobs/image-to-3d     multipart: `file` (an image, 20 MB), targetFaceCount, textureResolution, topology. {"jobId"}.
  GET  /jobs/{jobId}         {"id", "status": pending | running | success | error (older jobs may show created, completed,
                             failed with the same meaning), "title", "prompt", "genParams", "fragments", "errorMessage"
                             (when status is error), "isSuccess", "createdAt"}.
  GET  /user/api-access/balance   {"balance": credits}.
There is no download call: a finished model is a public, unauthenticated GLB at
https://storage.googleapis.com/ai-services-quality/jobs/{jobId}.glb (the page's own pattern; it holds for every 3D
generation endpoint). How long that file lives is not stated. Errors are {"statusCode", "message"}; a 402 is
{"available", "error", "message", "required"} and the job is not started; 429 is more than 5 concurrent pending or running
jobs on one key (a temporary test-period limit). Credits are charged when a job starts and refunded automatically if it
fails (pricing page), so an error status reads charged false.

NOT OFFERED: multi-image-to-3d (the shared request carries one image; its price figures also do not add up on the pricing
page), the editing and skybox endpoints, and imageJobId reuse. The pages say nothing about a seed or PBR for text and image
jobs, so both are refused.
"""
import json

from .. import core
from .base import Provider, Refused, answer_error

BASE = "https://api.sloyd.ai/api"
GLB_URL = "https://storage.googleapis.com/ai-services-quality/jobs/%s.glb"
_STATUS = {"pending": "queued", "created": "queued", "running": "running", "success": "succeeded",
           "completed": "succeeded", "error": "failed", "failed": "failed"}
# sloyd.ai/api/pricing, read 2026-12-02: image to 3D base (geometry, no texture) 10; texturing +10; text input +5; quad
# topology +5 (default is triangles); polycount of 500K or above +10. 75 API credits = USD 1.
_RES = ("128", "256", "512", "1k", "2k", "4k", "auto")


class Sloyd(Provider):
    name = "sloyd"
    title = "Sloyd"
    key_lines = 2
    docs = "https://api-dashboard.sloyd.ai/documentation/"
    read_on = "2026-12-02"
    usd_per_credit = round(1 / 75, 6)
    usd_basis = ("75 API credits = USD 1; the smallest purchase is USD 12 for 900 credits "
                 "(https://www.sloyd.ai/api/pricing, read 2026-12-02). API credits are separate from Web App plans.")
    modes = ("text", "image")
    max_image_bytes = 20 * 1024 * 1024
    options = {
        "texture_resolution": ("enum", _RES, "texture size; auto (default) lets the service pick; texture false sends "
                                             "'none' (geometry only)"),
        "gen_style_id": ("str", None, "text mode: a built-in or custom generation style id (the service's default is "
                                      "'Auto')"),
        "t_pose": ("bool", None, "text mode: a character in a neutral T-pose"),
    }
    licence = {
        "paid": {"owner": "usage right, not ownership", "attribution": False,
                 "says": "Sloyd's Terms of Use (https://www.sloyd.ai/terms-of-use, read 2026-12-02, sections 1, 6, 7): "
                         "you get a usage right to a model, not ownership; commercial use in your own creations is "
                         "permitted; RESELLING OR REDISTRIBUTING THE MODELS IN A MARKETPLACE, ASSET STORE OR STOCK MEDIA "
                         "CLEARINGHOUSE NEEDS THE PRO SUBSCRIPTION; 3D printing is personal use only (commercial "
                         "printing needs a custom licence from support@sloyd.ai). The terms define a Model as one "
                         "exported from the web app and never address API output, so whether API output falls under "
                         "them is unconfirmed - ask Sloyd before selling anything made here.",
                 "url": "https://www.sloyd.ai/terms-of-use"},
    }
    licence["free"] = dict(licence["paid"])
    training = ("Not addressed in the Terms of Use (section 4 defers data handling to the privacy policy, which was not "
                "read).")
    result_expiry = "not stated: the GLB is a public url derived from the job id; fetch at once"

    def finish(self, canon):
        opts = canon["options"]
        if canon["mode"] == "text":
            if len(canon["prompt"]) > 4096:
                raise Refused("Sloyd takes a prompt of at most 4,096 characters, got %d" % len(canon["prompt"]))
        else:
            if "prompt" in canon:
                raise Refused("Sloyd's image-to-3d takes an image only, no prompt")
            if "gen_style_id" in opts or "t_pose" in opts:
                raise Refused("gen_style_id and t_pose are text-to-3d settings")
        if canon["pbr"]:
            raise Refused("the Sloyd pages document no PBR switch for text or image jobs; leave pbr false")
        if "seed" in canon:
            raise Refused("the Sloyd pages document no seed")
        if not canon["texture"] and "texture_resolution" in opts:
            raise Refused("texture false is geometry only (textureResolution none); drop texture_resolution")
        ft = canon.get("faceTarget")
        if ft is not None and not 0 <= ft <= 500000:
            raise Refused("Sloyd's targetFaceCount is 0 to 500,000, got %d" % ft)
        gs = opts.get("gen_style_id")
        if gs is not None and (not isinstance(gs, str) or not gs.strip()):
            raise Refused("option gen_style_id is a style id")

    def stages(self, canon):
        credits, parts = 10, ["geometry 10"]
        if canon["mode"] == "text":
            credits += 5
            parts.append("text input +5")
        if canon["texture"]:
            credits += 10
            parts.append("texturing +10")
        if canon.get("topology") == "quad":
            credits += 5
            parts.append("quad +5")
        if canon.get("faceTarget", 0) >= 500000:
            credits += 10
            parts.append("500K polycount +10")
        what = "%s to 3D: %s" % (canon["mode"], ", ".join(parts))
        if "topology" not in canon:
            what += " (topology left to the service: no quad surcharge assumed)"
        return [{"stage": "%s-to-3d" % canon["mode"], "credits": credits, "what": what}]

    def headers(self, key, json_body=True):
        h = {"x-client-id": key[0], "x-client-secret": key[1]}
        if json_body:
            h["Content-Type"] = "application/json"
        return h

    def _common(self, canon):
        f = {}
        if "faceTarget" in canon:
            f["targetFaceCount"] = canon["faceTarget"]
        f["textureResolution"] = canon["options"].get("texture_resolution", "auto") if canon["texture"] else "none"
        if "topology" in canon:
            f["topology"] = "quads" if canon["topology"] == "quad" else "triangles"
        return f

    def build(self, canon):
        """(path, fields) exactly as sent: JSON fields for text, multipart text fields for image."""
        f = self._common(canon)
        if canon["mode"] == "text":
            body = {"prompt": canon["prompt"]}
            body.update(f)
            if canon["options"].get("gen_style_id"):
                body["genStyleId"] = canon["options"]["gen_style_id"]
            if "t_pose" in canon["options"]:
                body["tPose"] = canon["options"]["t_pose"]
            return "/jobs/text-to-3d", body
        return "/jobs/image-to-3d", {k: str(v) for k, v in f.items()}

    def submit(self, canon, stage_index, image, prior, key):
        path, fields = self.build(canon)
        if canon["mode"] == "text":
            status, _h, raw = core.call("POST", BASE + path, self.headers(key), json.dumps(fields).encode("utf-8"))
        else:
            data, ctype = image
            ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[ctype]
            body, mp = core.multipart(fields, [("file", "image." + ext, ctype, data)])
            status, _h, raw = core.call("POST", BASE + path, dict(self.headers(key, False), **{"Content-Type": mp}),
                                        body)
        doc = core.json_body(raw)
        if status not in (200, 201, 202) or not isinstance(doc, dict) or not isinstance(doc.get("jobId"), str):
            raise Refused(answer_error("Sloyd", status, doc, raw))
        return {"providerJob": doc["jobId"]}

    def poll(self, stage, provider_job, key):
        status, _h, raw = core.call("GET", "%s/jobs/%s" % (BASE, provider_job), self.headers(key, False))
        doc = core.json_body(raw)
        if status != 200 or not isinstance(doc, dict):
            return {"state": None, "error": answer_error("Sloyd", status, doc, raw), "readFailed": True}
        word = doc.get("status")
        out = {"providerState": word, "state": _STATUS.get(word, "failed")}
        if word not in _STATUS:
            out["error"] = "Sloyd answered a status this adapter does not know: %r" % (word,)
        if out["state"] == "failed":
            if word in ("error", "failed"):
                out["charged"] = False      # pricing page: a failed job is refunded automatically
            if doc.get("errorMessage"):
                out["error"] = core.redact(str(doc["errorMessage"]))
            elif "error" not in out:
                out["error"] = "the job failed"
        if out["state"] == "succeeded":
            out["files"] = [{"name": "model.glb", "url": GLB_URL % provider_job, "kind": "mesh"}]
        return out

    def balance(self, key):
        status, _h, raw = core.call("GET", BASE + "/user/api-access/balance", self.headers(key, False))
        doc = core.json_body(raw)
        if status != 200 or not isinstance(doc, dict) or not isinstance(doc.get("balance"), (int, float)):
            return {"error": answer_error("Sloyd", status, doc, raw)}
        return {"credits": doc["balance"]}


PROVIDER = Sloyd()
