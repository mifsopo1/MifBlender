# Copyright 2026 Mifsopo. All Rights Reserved.
"""Meshy (docs.meshy.ai/en/api, read 2026-11-26; the request and response shapes below are copied from the examples on
its own pages, and tools/test_gen3d.py holds each body to them).

Create returns {"result": "<task id>"} (HTTP 200 or 202); GET of the task route returns the task object with status
PENDING | IN_PROGRESS | SUCCEEDED | FAILED | CANCELED, progress, model_urls {glb, fbx, ...}, texture_urls [{base_color,
metallic, normal, roughness, emission}], task_error {type, code?, message} and consumed_credits. Errors carry
{"message"}. Models are deleted three days after they finish and download urls are signed until expires_at.

TEXT IS TWO PAID STAGES when a texture is wanted: a preview (the mesh) and then a refine (the texture) that names the
preview's task id. The estimate sums both and the one confirm covers both.

MULTI-IMAGE and REMESH (docs.meshy.ai/en/api/multi-image-to-3d and /en/api/remesh, read 2026-12-02). Multi-image:
POST /openapi/v1/multi-image-to-3d takes image_urls (1 to 4 public urls or data URIs of the same subject; with meshy-7.1
the first is the front view) and the same ai_model, should_texture, enable_pbr, should_remesh, topology,
target_polycount, pose_mode and target_formats fields as image-to-3d; it answers {"result": id} and the task object is
read at GET /openapi/v1/multi-image-to-3d/:id. Remesh: POST /openapi/v1/remesh takes input_task_id (a SUCCEEDED task of
this account) or model_url, target_formats, topology (triangle | quad) and target_polycount (100 to 300000); it answers
{"result": id}, read at GET /openapi/v1/remesh/:id. Both report the same five statuses. A FAILED task shows
consumed_credits 0 because its credits are refunded (both pages).
The two new modes need inputs the shared request has no field for, so they travel in options: multi-image takes
options.images (a list of 1 to 4 image paths), remesh takes options.input_task_id or options.model_url. A path is read
and hashed when the request is normalised, so the cache key follows the pictures' bytes, and read again at submit: a
picture that changed since the estimate is refused. Not offered, because the pages' prices or limits are not read for
them: geometry_resolution, texture_model, texture_resolution above 2k, a local model file for remesh (the page takes a
data URI up to 100 MB; this adapter takes a url or a task id).
"""
import base64
import json
import os

from .. import cache, core
from .base import Provider, Refused, answer_error

BASE = "https://api.meshy.ai"
TEXT = "/openapi/v2/text-to-3d"
IMAGE = "/openapi/v1/image-to-3d"
BALANCE = "/openapi/v1/balance"
_STATUS = {"PENDING": "queued", "IN_PROGRESS": "running", "SUCCEEDED": "succeeded", "FAILED": "failed",
           "CANCELED": "canceled"}
# docs.meshy.ai/en/api/pricing, read 2026-11-26. Text preview (mesh): meshy-7.1 / meshy-6 20, meshy-6-lite 5; refine
# (texture, 2K/4K) 10. Image to 3D: mesh only 20 / 5 (meshy-6-lite); with a 2K texture 30 / 15.
_PREVIEW = {"meshy-6-lite": 5, "meshy-6": 20, "meshy-7.1": 20}
_REFINE = 10
_IMAGE = {"meshy-6-lite": (5, 15), "meshy-6": (20, 30), "meshy-7.1": (20, 30)}
# The same page, read 2026-12-02: Multi-Image to 3D is mesh only 20 / 20 / 5 and with 2K textures 30 / 30 / 15 for
# meshy-7.1 / meshy-6 / meshy-6-lite - the image-to-3d numbers, so one table serves both. Remesh is 5 for every model.
_REMESH = 5
MULTI = "/openapi/v1/multi-image-to-3d"
REMESH = "/openapi/v1/remesh"
MAX_VIEWS = 4


class Meshy(Provider):
    name = "meshy"
    title = "Meshy"
    docs = "https://docs.meshy.ai/en/api"
    usd_per_credit = None
    usd_basis = ("The API pages state credits, not dollars per credit; the plans page lists the Pro plan at $20 a "
                 "month for 1,000 credits (https://www.meshy.ai/pricing, read 2026-11-26). The Free plan has no API.")
    modes = ("text", "image", "multi-image", "remesh")
    max_image_bytes = 15 * 1024 * 1024        # 20 MB documented; base64 in a data URI grows it by a third
    options = {
        "ai_model": ("enum", tuple(_PREVIEW), "the mesh model; meshy-6-lite (default) is the cheapest"),
        "pose_mode": ("enum", ("a-pose", "t-pose"), "a character in an A or T pose"),
        "texture_prompt": ("str", None, "text mode with texture: what the texture should look like (800 characters)"),
        "images": ("paths", None, "mode multi-image: 1 to 4 image paths of the same subject (the first is the front "
                                  "view); .png, .jpg or .webp"),
        "input_task_id": ("str", None, "mode remesh: the id of a SUCCEEDED Meshy task of this account (a gen3d job's "
                                       "providerJobs lists it)"),
        "model_url": ("str", None, "mode remesh, instead of input_task_id: an https url of a .glb, .gltf, .obj, .fbx "
                                   "or .stl file (at most 400 MB); input_task_id wins when both are sent"),
    }
    licence = {
        "paid": {"owner": "you", "attribution": False,
                 "says": "Paid plans: the customer owns its Customer Output to the extent possible under law; Meshy "
                         "has a non-exclusive licence to provide the service (terms 3.2).",
                 "url": "https://www.meshy.ai/terms-of-use"},
        "free": {"owner": "Meshy", "attribution": True,
                 "says": "Free plan: Meshy owns the output and makes it available under CC BY 4.0, credit to Meshy "
                         "required (terms 3.2). The Free plan has no API access, so API output is paid-plan output.",
                 "url": "https://www.meshy.ai/terms-of-use"},
    }
    training = ("Terms 2.9: Meshy may use a non-Enterprise customer's content to train and improve its services unless "
                "an order says otherwise; the opt-out is by email to Meshy support. Terms 2.4: AI-generation metadata "
                "or watermarks Meshy adds must not be removed.")
    result_expiry = "models are deleted three days after the task finishes; download urls are signed until expires_at"

    def _read_views(self, canon):
        """[(bytes, content type)] for options.images, read now. Raises Refused on a path that cannot be used or a
        picture whose bytes differ from the ones the request was normalised against."""
        out = []
        for path in canon["options"]["images"]:
            data, ctype, err = core.read_image(path, self.max_image_bytes)
            if err:
                raise Refused(err)
            out.append((data, ctype))
        return out

    def _finish_multi(self, canon):
        opts = canon["options"]
        paths = opts.get("images")
        if not isinstance(paths, list) or not 1 <= len(paths) <= MAX_VIEWS or not all(
                isinstance(p, str) and p.strip() for p in paths):
            raise Refused("mode multi-image needs options.images, a list of 1 to %d image paths" % MAX_VIEWS)
        if canon.get("prompt") or {"input_task_id", "model_url", "texture_prompt"} & set(opts):
            raise Refused("mode multi-image takes images only: no prompt, input_task_id, model_url or texture_prompt")
        opts["images"] = [os.path.abspath(os.path.expanduser(p.strip())) for p in paths]
        canon["imageSha256s"] = [cache.sha256_bytes(d) for d, _c in self._read_views(canon)]

    def _finish_remesh(self, canon):
        opts = canon["options"]
        tid, url = opts.get("input_task_id"), opts.get("model_url")
        if bool(tid) == bool(url):
            raise Refused("mode remesh needs exactly one of options.input_task_id (a succeeded Meshy task) or "
                          "options.model_url")
        if tid is not None and (not isinstance(tid, str) or not tid.strip()):
            raise Refused("option input_task_id is a task id")
        if url is not None and (not isinstance(url, str) or not url.startswith("https://")):
            raise Refused("option model_url is an https url (a local file is not offered; use a url or a task id)")
        if canon.get("prompt") or canon["pbr"] or {"images", "ai_model", "pose_mode", "texture_prompt"} & set(opts):
            raise Refused("mode remesh takes a model and the topology settings only: no prompt, pbr, ai_model, "
                          "pose_mode, texture_prompt or images")
        ft = canon.get("faceTarget")
        if ft is not None and not 100 <= ft <= 300000:
            raise Refused("Meshy's target_polycount is 100 to 300,000, got %d" % ft)
        if "seed" in canon:
            raise Refused("Meshy's API documents no seed")

    def finish(self, canon):
        opts = canon["options"]
        if canon["mode"] == "remesh":
            return self._finish_remesh(canon)
        if canon["mode"] == "multi-image":
            self._finish_multi(canon)
        elif {"images", "input_task_id", "model_url"} & set(opts):
            raise Refused("options images, input_task_id and model_url belong to modes multi-image and remesh")
        opts.setdefault("ai_model", "meshy-6-lite")
        tp = opts.get("texture_prompt")
        if tp is not None:
            if not isinstance(tp, str) or not tp.strip() or len(tp) > 800:
                raise Refused("option texture_prompt is text of 1 to 800 characters")
            if canon["mode"] != "text" or not canon["texture"]:
                raise Refused("option texture_prompt is for mode text with texture true")
        if canon["mode"] == "text" and len(canon["prompt"]) > 800:
            raise Refused("Meshy takes a prompt of at most 800 characters, got %d" % len(canon["prompt"]))
        if "seed" in canon:
            raise Refused("Meshy's API documents no seed")
        ft = canon.get("faceTarget")
        if ft is not None and not 100 <= ft <= 300000:
            raise Refused("Meshy's target_polycount is 100 to 300,000, got %d" % ft)

    def stages(self, canon):
        if canon["mode"] == "remesh":
            return [{"stage": "remesh", "credits": _REMESH, "what": "remesh an existing model"}]
        model = canon["options"]["ai_model"]
        if canon["mode"] in ("image", "multi-image"):
            plain, textured = _IMAGE[model]
            stage = "image-to-3d" if canon["mode"] == "image" else "multi-image-to-3d"
            return [{"stage": stage, "credits": textured if canon["texture"] else plain,
                     "what": "%s with %s%s" % (stage.replace("-", " ").replace("3d", "3D"), model,
                                               ", 2K texture" if canon["texture"] else ", mesh only")}]
        out = [{"stage": "preview", "credits": _PREVIEW[model], "what": "text to 3D preview (mesh) with %s" % model}]
        if canon["texture"]:
            out.append({"stage": "refine", "credits": _REFINE, "what": "refine: texture the preview"})
        return out

    def headers(self, key):
        return {"Authorization": "Bearer %s" % key[0], "Content-Type": "application/json"}

    def _mesh_fields(self, canon, body):
        if "faceTarget" in canon or "topology" in canon:
            body["should_remesh"] = True
            if "faceTarget" in canon:
                body["target_polycount"] = canon["faceTarget"]
            if "topology" in canon:
                body["topology"] = canon["topology"]
        if "pose_mode" in canon["options"]:
            body["pose_mode"] = canon["options"]["pose_mode"]
        body["target_formats"] = ["glb"]

    def build(self, canon, stage_index, image, prior):
        """(path, body dict) for one stage - the request, exactly as sent (a suite compares it)."""
        st = self.stages(canon)[stage_index]["stage"]
        if st == "remesh":
            body = {"target_formats": ["glb"]}
            if canon["options"].get("input_task_id"):
                body["input_task_id"] = canon["options"]["input_task_id"]
            else:
                body["model_url"] = canon["options"]["model_url"]
            if "topology" in canon:
                body["topology"] = canon["topology"]
            if "faceTarget" in canon:
                body["target_polycount"] = canon["faceTarget"]
            return REMESH, body
        if st == "multi-image-to-3d":
            views = self._read_views(canon)
            if [cache.sha256_bytes(d) for d, _c in views] != canon["imageSha256s"]:
                raise Refused("an image changed since the estimate; estimate again")
            body = {"image_urls": ["data:%s;base64,%s" % (c, base64.b64encode(d).decode("ascii")) for d, c in views],
                    "ai_model": canon["options"]["ai_model"], "should_texture": canon["texture"],
                    "enable_pbr": canon["pbr"]}
            self._mesh_fields(canon, body)
            return MULTI, body
        if st == "preview":
            body = {"mode": "preview", "prompt": canon["prompt"], "ai_model": canon["options"]["ai_model"]}
            self._mesh_fields(canon, body)
            return TEXT, body
        if st == "refine":
            body = {"mode": "refine", "preview_task_id": (prior or {}).get("providerJob"), "enable_pbr": canon["pbr"]}
            if canon["options"].get("texture_prompt"):
                body["texture_prompt"] = canon["options"]["texture_prompt"]
            return TEXT, body
        data, ctype = image
        body = {"image_url": "data:%s;base64,%s" % (ctype, base64.b64encode(data).decode("ascii")),
                "ai_model": canon["options"]["ai_model"], "should_texture": canon["texture"],
                "enable_pbr": canon["pbr"]}
        self._mesh_fields(canon, body)
        return IMAGE, body

    def submit(self, canon, stage_index, image, prior, key):
        path, body = self.build(canon, stage_index, image, prior)
        status, _h, raw = core.call("POST", BASE + path, self.headers(key), json.dumps(body).encode("utf-8"))
        doc = core.json_body(raw)
        if status not in (200, 201, 202) or not isinstance(doc, dict) or not isinstance(doc.get("result"), str):
            raise Refused(answer_error("Meshy", status, doc, raw))
        return {"providerJob": doc["result"], "route": path}

    def poll(self, stage, provider_job, key):
        route = {"image-to-3d": IMAGE, "multi-image-to-3d": MULTI, "remesh": REMESH}.get(stage, TEXT)
        status, _h, raw = core.call("GET", "%s%s/%s" % (BASE, route, provider_job), self.headers(key))
        doc = core.json_body(raw)
        if status != 200 or not isinstance(doc, dict):
            return {"state": None, "error": answer_error("Meshy", status, doc, raw), "readFailed": True}
        word = doc.get("status")
        out = {"providerState": word, "state": _STATUS.get(word, "failed"), "progress": doc.get("progress")}
        if word not in _STATUS:
            out["error"] = "Meshy answered a status this adapter does not know: %r" % (word,)
        if isinstance(doc.get("consumed_credits"), (int, float)):
            out["creditsCharged"] = doc["consumed_credits"]
            out["charged"] = doc["consumed_credits"] > 0
        if doc.get("expires_at"):
            out["expiresAt"] = doc["expires_at"]
        err = doc.get("task_error")
        if isinstance(err, dict) and err.get("message"):
            out["error"] = core.redact("%s%s" % (err.get("message"), " (%s)" % err["code"] if err.get("code") else ""))
        if out["state"] == "succeeded":
            files = []
            glb = (doc.get("model_urls") or {}).get("glb")
            if isinstance(glb, str):
                files.append({"name": "model.glb", "url": glb, "kind": "mesh"})
            tex = doc.get("texture_urls") or []
            if isinstance(tex, list) and tex and isinstance(tex[0], dict):
                for map_name, url in sorted(tex[0].items()):
                    if isinstance(url, str):
                        files.append({"name": "%s.png" % map_name, "url": url, "kind": "texture"})
            if isinstance(doc.get("thumbnail_url"), str):
                files.append({"name": "preview.png", "url": doc["thumbnail_url"], "kind": "preview"})
            out["files"] = files
        return out

    def balance(self, key):
        status, _h, raw = core.call("GET", BASE + BALANCE, self.headers(key))
        doc = core.json_body(raw)
        if status != 200 or not isinstance(doc, dict) or not isinstance(doc.get("balance"), (int, float)):
            return {"error": answer_error("Meshy", status, doc, raw)}
        return {"credits": doc["balance"], "monthlyCredits": doc.get("monthly_credits"),
                "permanentCredits": doc.get("permanent_credits")}


PROVIDER = Meshy()
