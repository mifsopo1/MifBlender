# Copyright 2026 Mifsopo. All Rights Reserved.
"""Tripo v3 (developers.tripo3d.ai, read 2026-11-26; shapes copied from the examples on its own pages, and
a dev test holds each body to them). Multiview and retopology were added from developers.tripo3d.com
/en/the internal notes and /en/the internal notes, read 2026-12-02; the docs now name
openapi.tripo3d.com as the host (this adapter's BASE still names openapi.tripo3d.ai, which answered on the earlier
read: the first live recording settles which one a key works on).

Base https://openapi.tripo3d.ai/v3. Success bodies are wrapped {"code": 0, "data": {...}}; errors are NOT wrapped:
{code, status, message, suggestion?, request_id?}. Create returns data.task_id; GET /tasks/{id} returns data.status
queued | running | success | failed | cancelled (legacy banned and expired are terminal failures), progress, output
{model_url, ...} once it succeeded, error_code / error_message on a failure, credits_consumed. An image goes up first
through POST /files (multipart field `file`, JPEG or PNG) and the returned file_token is the image job's `input` string.

ITS DOCS SAY A CREATE WHOSE ANSWER WAS LOST MAY HAVE RUN: the internal notes maybe-made rule is for exactly this.

MULTIVIEW: POST /generation/multiview-to-model, `inputs` the view-key form - an array of single-key objects
{"front": <file_token>}, {"left": ...}, {"back": ...}, {"right": ...} (the server reorders them; front is required and at
least two views are needed; PNG, JPEG or WebP). Each view goes up through POST /files first, as a single image does.
RETOPOLOGY: POST /mesh/decimate, `input` the task_id of a text_to_model, image_to_model or multiview_to_model task, `model`
v3.0 | v2.0 (default) | v1.0, face_limit (v3.0 and v2.0: triangles 500 to 20,000, quads 500 to 10,000, adaptive when
omitted; v1.0: required, triangles up to 2,000,000, quads up to 150,000), quad, smart_uv (v3.0 only; any other version
answers 400 code 1004). Its task type is highpoly_to_lowpoly; v2.0 answers a GLB, or an FBX when quad is true.
Both new modes carry their inputs in options (views, input_task_id), as Meshy's do; see meshy.py for why.
Task query (developers.tripo3d.com/en/the internal notes): files are kept 7 full days (files_expire_at), failed and
cancelled tasks are not charged, status values beyond the five listed may appear and are not to be taken as success.
"""
import json
import os

from .. import cache, core
from .base import Provider, Refused, answer_error

BASE = "https://openapi.tripo3d.ai/v3"
MODEL = "v3.1-20260211"
_STATUS = {"queued": "queued", "running": "running", "success": "succeeded", "failed": "failed",
           "cancelled": "canceled", "banned": "failed", "expired": "failed"}
# developers.tripo3d.ai/pricing, read 2026-11-26: 1 credit = $0.01. Text 10 untextured / 20 with a standard texture;
# image 20 / 30; add-ons: HD texture +10, quad mesh +5, smart low-poly +10.
# Multiview to 3D is priced as image to 3D (developers.tripo3d.com/en/pricing, read 2026-12-02, in yuan at 1 credit =
# 0.07 yuan: 1.40 / 2.10 = 20 / 30). Retopology: v3.0 triangle 35, v3.0 quad 40, v2.0 30, v1.0 10 (the same page and
# developers.tripo3d.com/en/docs/mesh-decimate).
_BASE_CREDITS = {"text": (10, 20), "image": (20, 30), "multiview": (20, 30)}
_RETOPO_CREDITS = {"v3.0": (35, 40), "v2.0": (30, 30), "v1.0": (10, 10)}
VIEWS = ("front", "left", "back", "right")
_MESH_EXT = (".glb", ".gltf", ".fbx", ".obj", ".stl")


class Tripo(Provider):
    name = "tripo"
    title = "Tripo"
    docs = "https://developers.tripo3d.ai"
    usd_per_credit = 0.01
    usd_basis = "1 credit = $0.01 (https://developers.tripo3d.ai/pricing, read 2026-11-26)"
    modes = ("text", "image", "multiview", "retopology")
    max_image_bytes = 20 * 1024 * 1024
    options = {
        "texture_quality": ("enum", ("standard", "detailed"), "detailed is the HD texture (+10 credits)"),
        "smart_low_poly": ("bool", None, "a hand-made-style low-poly mesh (+10 credits); faceTarget then 500-20,000 "
                                         "triangles or 500-10,000 quads"),
        "negative_prompt": ("str", None, "text mode: what to avoid (255 characters)"),
        "views": ("views", None, "mode multiview: {front, left, back, right: image path}; front is required and at "
                                 "least two views are needed"),
        "input_task_id": ("str", None, "mode retopology: the task id of a succeeded Tripo text, image or multiview "
                                       "generation (a gen3d job's providerJobs lists it)"),
        "retopo_model": ("enum", ("v3.0", "v2.0", "v1.0"), "mode retopology: v2.0 (default, 30 credits), v3.0 "
                                                           "(35, quad 40) or v1.0 (10, basic decimation)"),
        "smart_uv": ("bool", None, "mode retopology with retopo_model v3.0 only: a UV unwrap, no extra credits"),
    }
    licence = {
        "paid": {"owner": "you", "attribution": False,
                 "says": "Paid users generally hold the rights to their inputs and outputs; Tripo has a non-exclusive "
                         "licence to provide the service and does not use them as training data (terms 5.2.2). "
                         "WHETHER OUTPUT MADE WITH AN API KEY COUNTS AS PAID-USER OUTPUT IS NOT SETTLED by Tripo's own "
                         "words (terms read 2026-12-02): they never say which of 5.2.1 or 5.2.2 an API user falls "
                         "under. Section 6.4 says API credits are intended primarily for business and professional "
                         "use; 3.2 allows lawful commercial or non-commercial use of Outputs, bars using them to "
                         "build a competing model, and gives no exclusivity. Ask business@tripo3d.com before relying "
                         "on the paid reading.",
                 "url": "https://developers.tripo3d.ai/en/terms"},
        "free": {"owner": "Tripo", "attribution": None,
                 "says": "Free users: Tripo retains all rights to inputs and outputs, including the right to use, "
                         "license and earn revenue from them (terms 5.2.1). The terms do not say whether API-key "
                         "output is free-user output either (see the paid block).",
                 "url": "https://developers.tripo3d.ai/en/terms"},
    }
    training = "Terms 5.2.2: paid users' inputs and outputs are not used as training data. Free users: not stated."
    result_expiry = ("generated files are kept 7 full days: files_expire_at is the creation date plus 8 days at 00:00Z "
                     "(Tripo task-query reference, read 2026-12-02); fetch at once")

    def _finish_retopology(self, canon):
        opts = canon["options"]
        tid = opts.get("input_task_id")
        if not isinstance(tid, str) or not tid.strip():
            raise Refused("mode retopology needs options.input_task_id, the id of a succeeded Tripo text, image or "
                          "multiview generation")
        if canon.get("prompt") or canon["pbr"] or {"views", "texture_quality", "smart_low_poly",
                                                   "negative_prompt"} & set(opts) or "seed" in canon:
            raise Refused("mode retopology takes a task, a face target, topology, retopo_model and smart_uv only")
        ver = opts.setdefault("retopo_model", "v2.0")
        if opts.get("smart_uv") and ver != "v3.0":
            raise Refused("smart_uv is a v3.0 setting (Tripo answers 400 code 1004 otherwise); set retopo_model v3.0")
        ft = canon.get("faceTarget")
        quad = canon.get("topology") == "quad"
        if ver == "v1.0":
            if ft is None:
                raise Refused("retopo_model v1.0 needs faceTarget (its face_limit is required)")
            hi = 150000 if quad else 2000000
            if not 1 <= ft <= hi:
                raise Refused("with v1.0, faceTarget is 1 to %d for %s, got %d" % (hi, "quads" if quad else
                                                                                  "triangles", ft))
        elif ft is not None:
            hi = 10000 if quad else 20000
            if not 500 <= ft <= hi:
                raise Refused("with %s, faceTarget is 500 to %d for %s, got %d" % (ver, hi, "quads" if quad else
                                                                                  "triangles", ft))

    def _finish_multiview(self, canon):
        opts = canon["options"]
        views = opts.get("views")
        if not isinstance(views, dict) or not views or set(views) - set(VIEWS) or not all(
                isinstance(v, str) and v.strip() for v in views.values()):
            raise Refused("mode multiview needs options.views, an object of %s -> image path" % list(VIEWS))
        if "front" not in views or len(views) < 2:
            raise Refused("multiview needs the front view and at least one more (two images at least)")
        if "input_task_id" in opts or "retopo_model" in opts or "smart_uv" in opts:
            raise Refused("options input_task_id, retopo_model and smart_uv belong to mode retopology")
        opts["views"] = {v: os.path.abspath(os.path.expanduser(views[v].strip())) for v in VIEWS if v in views}
        canon["imageSha256s"] = {v: cache.sha256_bytes(d) for v, (d, _c) in self._read_views(canon).items()}

    def _read_views(self, canon):
        """{view: (bytes, content type)} read now. Raises Refused on an unusable path or a type the upload refuses."""
        out = {}
        for view, path in canon["options"]["views"].items():
            data, ctype, err = core.read_image(path, self.max_image_bytes)
            if err:
                raise Refused(err)
            if ctype not in ("image/png", "image/jpeg", "image/webp"):
                raise Refused("%s: Tripo takes PNG, JPEG or WebP" % path)
            out[view] = (data, ctype)
        return out

    def finish(self, canon):
        opts = canon["options"]
        if canon["mode"] == "retopology":
            return self._finish_retopology(canon)
        if canon["mode"] == "multiview":
            self._finish_multiview(canon)
        elif {"views", "input_task_id", "retopo_model", "smart_uv"} & set(opts):
            raise Refused("options views, input_task_id, retopo_model and smart_uv belong to modes multiview and "
                          "retopology")
        if canon["mode"] == "text" and len(canon["prompt"]) > 1024:
            raise Refused("Tripo takes a prompt of at most 1,024 characters, got %d" % len(canon["prompt"]))
        np_ = opts.get("negative_prompt")
        if np_ is not None and (not isinstance(np_, str) or len(np_) > 255 or canon["mode"] != "text"):
            raise Refused("option negative_prompt is text of at most 255 characters, for mode text")
        if canon["mode"] != "text" and "prompt" in canon:
            raise Refused("Tripo's %s to model takes no prompt" % canon["mode"])
        if not canon["texture"] and "texture_quality" in opts:
            raise Refused("texture_quality needs texture true")
        ft = canon.get("faceTarget")
        quad = canon.get("topology") == "quad"
        if opts.get("smart_low_poly"):
            hi = 10000 if quad else 20000
            if ft is not None and not 500 <= ft <= hi:
                raise Refused("with smart_low_poly, faceTarget is 500 to %d, got %d" % (hi, ft))
        elif ft is not None and not 1 <= ft <= (150000 if quad else 1500000):
            raise Refused("faceTarget is at most %d for %s, got %d" % (150000 if quad else 1500000,
                                                                       "quads" if quad else "triangles", ft))
        canon["model"] = MODEL

    def stages(self, canon):
        if canon["mode"] == "retopology":
            tri, quad = _RETOPO_CREDITS[canon["options"]["retopo_model"]]
            q = canon.get("topology") == "quad"
            return [{"stage": "retopology", "credits": quad if q else tri,
                     "what": "retopology %s%s" % (canon["options"]["retopo_model"], ", quad" if q else "")}]
        plain, textured = _BASE_CREDITS[canon["mode"]]
        credits = textured if canon["texture"] else plain
        parts = ["%s to model, %s" % (canon["mode"], "textured" if canon["texture"] else "untextured")]
        if canon["options"].get("texture_quality") == "detailed":
            credits += 10
            parts.append("HD texture +10")
        if canon.get("topology") == "quad":
            credits += 5
            parts.append("quad +5")
        if canon["options"].get("smart_low_poly"):
            credits += 10
            parts.append("smart low-poly +10")
        return [{"stage": "%s-to-model" % canon["mode"], "credits": credits, "what": ", ".join(parts)}]

    def headers(self, key, json_body=True):
        h = {"Authorization": "Bearer %s" % key[0]}
        if json_body:
            h["Content-Type"] = "application/json"
        return h

    def build(self, canon, input_token=None):
        """(path, body) exactly as sent. input_token: the image's file_token, or {view: file_token} for multiview."""
        if canon["mode"] == "retopology":
            opts = canon["options"]
            body = {"input": opts["input_task_id"], "model": opts["retopo_model"]}
            if "faceTarget" in canon:
                body["face_limit"] = canon["faceTarget"]
            if canon.get("topology") == "quad":
                body["quad"] = True
            if opts.get("smart_uv"):
                body["smart_uv"] = True
            return "/mesh/decimate", body
        body = {"model": canon["model"], "texture": canon["texture"], "pbr": canon["pbr"]}
        if canon["mode"] == "text":
            path = "/generation/text-to-model"
            body["prompt"] = canon["prompt"]
            if canon["options"].get("negative_prompt"):
                body["negative_prompt"] = canon["options"]["negative_prompt"]
            if "seed" in canon:
                body["model_seed"] = canon["seed"]
        elif canon["mode"] == "multiview":
            path = "/generation/multiview-to-model"
            body["inputs"] = [{v: input_token[v]} for v in VIEWS if v in input_token]
            if "seed" in canon:
                body["model_seed"] = canon["seed"]
        else:
            path = "/generation/image-to-model"
            body["input"] = input_token
            if "seed" in canon:
                body["model_seed"] = canon["seed"]
        if "faceTarget" in canon:
            body["face_limit"] = canon["faceTarget"]
        if canon.get("topology") == "quad":
            body["quad"] = True
        if canon["options"].get("smart_low_poly"):
            body["smart_low_poly"] = True
        if "texture_quality" in canon["options"]:
            body["texture_quality"] = canon["options"]["texture_quality"]
        return path, body

    def _unwrap(self, status, raw):
        doc = core.json_body(raw)
        if status == 200 and isinstance(doc, dict) and doc.get("code") == 0 and isinstance(doc.get("data"), dict):
            return doc["data"], None
        return None, answer_error("Tripo", status, doc, raw)

    def upload(self, image, key):
        data, ctype = image
        if ctype not in ("image/png", "image/jpeg"):
            raise Refused("Tripo's file upload takes JPEG or PNG, not %s" % ctype)
        body, mp = core.multipart({}, [("file", "image." + ("png" if ctype == "image/png" else "jpg"), ctype, data)])
        status, _h, raw = core.call("POST", BASE + "/files", dict(self.headers(key, False), **{"Content-Type": mp}),
                                    body)
        data_, err = self._unwrap(status, raw)
        if err or not isinstance(data_.get("file_token"), str):
            raise Refused(err or "Tripo's upload answered no file_token")
        return data_["file_token"]

    def submit(self, canon, stage_index, image, prior, key):
        token = None
        if canon["mode"] == "image":
            token = self.upload(image, key)
        elif canon["mode"] == "multiview":
            views = self._read_views(canon)
            if {v: cache.sha256_bytes(d) for v, (d, _c) in views.items()} != canon["imageSha256s"]:
                raise Refused("an image changed since the estimate; estimate again")
            token = {v: self.upload(views[v], key) for v in VIEWS if v in views}
        path, body = self.build(canon, token)
        status, _h, raw = core.call("POST", BASE + path, self.headers(key), json.dumps(body).encode("utf-8"))
        data, err = self._unwrap(status, raw)
        if err or not isinstance(data.get("task_id"), str):
            raise Refused(err or "Tripo answered no task_id")
        return {"providerJob": data["task_id"]}

    def poll(self, stage, provider_job, key):
        status, _h, raw = core.call("GET", "%s/tasks/%s" % (BASE, provider_job), self.headers(key, False))
        data, err = self._unwrap(status, raw)
        if err:
            return {"state": None, "error": err, "readFailed": True}
        word = data.get("status")
        out = {"providerState": word, "state": _STATUS.get(word, "failed"), "progress": data.get("progress")}
        if word not in _STATUS:
            out["error"] = "Tripo answered a status this adapter does not know: %r" % (word,)
        if isinstance(data.get("credits_consumed"), (int, float)):
            out["creditsCharged"] = data["credits_consumed"]
            out["charged"] = data["credits_consumed"] > 0
        if data.get("error_message") or data.get("error_code") is not None:
            out["error"] = core.redact("%s (task error_code %s)" % (data.get("error_message") or "failed",
                                                                    data.get("error_code")))
        if out["state"] == "succeeded":
            o = data.get("output") or {}
            files = []
            if isinstance(o.get("model_url"), str):
                # quad meshes arrive as FBX (docs), so the extension comes from the url the service returned
                ext = os.path.splitext(o["model_url"].split("?")[0])[1].lower()
                files.append({"name": "model" + (ext if ext in _MESH_EXT else ".glb"), "url": o["model_url"],
                              "kind": "mesh"})
            if isinstance(o.get("rendered_image_url"), str):
                files.append({"name": "preview.png", "url": o["rendered_image_url"], "kind": "preview"})
            out["files"] = files
        return out

    def balance(self, key):
        status, _h, raw = core.call("GET", BASE + "/account/balance", self.headers(key, False))
        data, err = self._unwrap(status, raw)
        if err or not isinstance(data.get("balance"), (int, float)):
            return {"error": err or "Tripo answered no balance"}
        return {"credits": data["balance"], "frozen": data.get("frozen")}


PROVIDER = Tripo()
