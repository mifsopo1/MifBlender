# Copyright 2026 Mifsopo. All Rights Reserved.
"""Tripo v3 (developers.tripo3d.ai, read 2026-11-26; shapes copied from the examples on its own pages, and
a dev test holds each body to them).

Base https://openapi.tripo3d.ai/v3. Success bodies are wrapped {"code": 0, "data": {...}}; errors are NOT wrapped:
{code, status, message, suggestion?, request_id?}. Create returns data.task_id; GET /tasks/{id} returns data.status
queued | running | success | failed | cancelled (legacy banned and expired are terminal failures), progress, output
{model_url, ...} once it succeeded, error_code / error_message on a failure, credits_consumed. An image goes up first
through POST /files (multipart field `file`, JPEG or PNG) and the returned file_token is the image job's `input` string.

ITS DOCS SAY A CREATE WHOSE ANSWER WAS LOST MAY HAVE RUN: the internal notes maybe-made rule is for exactly this.
"""
import json

from .. import core
from .base import Provider, Refused, answer_error

BASE = "https://openapi.tripo3d.ai/v3"
MODEL = "v3.1-20260211"
_STATUS = {"queued": "queued", "running": "running", "success": "succeeded", "failed": "failed",
           "cancelled": "canceled", "banned": "failed", "expired": "failed"}
# developers.tripo3d.ai/pricing, read 2026-11-26: 1 credit = $0.01. Text 10 untextured / 20 with a standard texture;
# image 20 / 30; add-ons: HD texture +10, quad mesh +5, smart low-poly +10.
_BASE_CREDITS = {"text": (10, 20), "image": (20, 30)}


class Tripo(Provider):
    name = "tripo"
    title = "Tripo"
    docs = "https://developers.tripo3d.ai"
    usd_per_credit = 0.01
    usd_basis = "1 credit = $0.01 (https://developers.tripo3d.ai/pricing, read 2026-11-26)"
    modes = ("text", "image")
    max_image_bytes = 20 * 1024 * 1024
    options = {
        "texture_quality": ("enum", ("standard", "detailed"), "detailed is the HD texture (+10 credits)"),
        "smart_low_poly": ("bool", None, "a hand-made-style low-poly mesh (+10 credits); faceTarget then 500-20,000 "
                                         "triangles or 500-10,000 quads"),
        "negative_prompt": ("str", None, "text mode: what to avoid (255 characters)"),
    }
    licence = {
        "paid": {"owner": "you", "attribution": False,
                 "says": "Paid users generally hold the rights to their inputs and outputs; Tripo has a non-exclusive "
                         "licence to provide the service and does not use them as training data (terms 5.2.2). "
                         "Whether output made through the API counts as paid-user output is not stated - unconfirmed.",
                 "url": "https://developers.tripo3d.ai/en/terms"},
        "free": {"owner": "Tripo", "attribution": None,
                 "says": "Free users: Tripo retains all rights to inputs and outputs, including the right to use, "
                         "license and earn revenue from them (terms 5.2.1).",
                 "url": "https://developers.tripo3d.ai/en/terms"},
    }
    training = "Terms 5.2.2: paid users' inputs and outputs are not used as training data. Free users: not stated."
    result_expiry = "not stated in the docs; fetch at once"

    def finish(self, canon):
        opts = canon["options"]
        if canon["mode"] == "text" and len(canon["prompt"]) > 1024:
            raise Refused("Tripo takes a prompt of at most 1,024 characters, got %d" % len(canon["prompt"]))
        np_ = opts.get("negative_prompt")
        if np_ is not None and (not isinstance(np_, str) or len(np_) > 255 or canon["mode"] != "text"):
            raise Refused("option negative_prompt is text of at most 255 characters, for mode text")
        if canon["mode"] == "image" and "prompt" in canon:
            raise Refused("Tripo's image to model takes no prompt")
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
        """(path, body) exactly as sent."""
        body = {"model": canon["model"], "texture": canon["texture"], "pbr": canon["pbr"]}
        if canon["mode"] == "text":
            path = "/generation/text-to-model"
            body["prompt"] = canon["prompt"]
            if canon["options"].get("negative_prompt"):
                body["negative_prompt"] = canon["options"]["negative_prompt"]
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
        token = self.upload(image, key) if canon["mode"] == "image" else None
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
                files.append({"name": "model.glb", "url": o["model_url"], "kind": "mesh"})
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
