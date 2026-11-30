# Copyright 2026 Mifsopo. All Rights Reserved.
"""Stability AI 3D: Stable Fast 3D and Stable Point Aware 3D (docs.stability.ai/api-reference, read 2026-11-26; shapes
copied from its OpenAPI pages, and tools/test_gen3d.py holds each body to them).

SYNCHRONOUS. POST /v2beta/3d/stable-fast-3d (or /stable-point-aware-3d), multipart/form-data with `image` and the
options below, answers 200 with the GLB itself (content-type model/gltf-binary). There is no job to poll: the submit's
body is the result. Errors are JSON {id, name, errors[]}; 403 is content moderation (not charged); failures are not
charged. Balance: GET /v1/user/balance -> {"credits": n}.
"""
from .. import core
from .base import Provider, Refused, answer_error

BASE = "https://api.stability.ai"
ROUTES = {"stable-fast-3d": "/v2beta/3d/stable-fast-3d", "stable-point-aware-3d": "/v2beta/3d/stable-point-aware-3d"}
# docs.stability.ai/pricing, read 2026-11-26: 1 credit = $0.01; SF3D 10 credits, SPAR3D 4, per successful generation.
_CREDITS = {"stable-fast-3d": 10, "stable-point-aware-3d": 4}


class Stability(Provider):
    name = "stability"
    title = "Stability AI 3D"
    docs = "https://docs.stability.ai/api-reference"
    usd_per_credit = 0.01
    usd_basis = "1 credit = $0.01 (https://docs.stability.ai/pricing, read 2026-11-26)"
    modes = ("image",)
    synchronous = True
    max_image_bytes = int(9.5 * 1024 * 1024)   # the whole request must stay under 10 MiB
    options = {
        "model": ("enum", tuple(ROUTES), "stable-fast-3d (default) or stable-point-aware-3d"),
        "texture_resolution": ("enum", ("512", "1024", "2048"), "albedo and normal map size, default 1024"),
        "foreground_ratio": ("float", (0.1, 2.0), "padding around the object: 0.1-1 for SF3D, 1-2 for SPAR3D"),
        "guidance_scale": ("float", (1.0, 10.0), "SPAR3D only: point diffusion guidance, default 3"),
    }
    licence = {
        "paid": {"owner": "you", "attribution": False,
                 "says": "Stability assigns to you its right, title and interest, if any, in Outputs, subject to the "
                         "terms and applicable law; Outputs may not be used to train a competing model.",
                 "url": "https://stability.ai/terms-of-service"},
    }
    licence["free"] = dict(licence["paid"], says=licence["paid"]["says"] + " The same terms cover the free credits.")
    training = ("Stability may use content to improve its services; its opt-out stops the use of inputs and outputs "
                "for training (terms of service).")
    result_expiry = "none: the model is the response body"

    def finish(self, canon):
        opts = canon["options"]
        model = opts.setdefault("model", "stable-fast-3d")
        if not canon["texture"]:
            raise Refused("this service always textures its model (albedo and normal); texture false is not offered")
        if canon["pbr"]:
            raise Refused("this service returns albedo and normal maps only, not a full PBR set; leave pbr false")
        if "prompt" in canon:
            raise Refused("this service takes an image only, no prompt")
        fr = opts.get("foreground_ratio")
        lo, hi = (0.1, 1.0) if model == "stable-fast-3d" else (1.0, 2.0)
        if fr is not None and not lo <= fr <= hi:
            raise Refused("foreground_ratio for %s is %s to %s, got %r" % (model, lo, hi, fr))
        if model == "stable-fast-3d":
            if "guidance_scale" in opts or "seed" in canon:
                raise Refused("guidance_scale and seed are stable-point-aware-3d settings")
            ft = canon.get("faceTarget")
            if ft is not None and not 1 <= ft <= 20000:
                raise Refused("stable-fast-3d counts VERTICES (vertex_count, at most 20,000); faceTarget %d is out of "
                              "range" % ft)
        else:
            ft = canon.get("faceTarget")
            if ft is not None and not 100 <= ft <= 20000:
                raise Refused("stable-point-aware-3d's target_count is 100 to 20,000, got %d" % ft)
            if "seed" in canon and not 0 <= canon["seed"] <= 4294967294:
                raise Refused("seed is 0 to 4294967294")

    def stages(self, canon):
        m = canon["options"]["model"]
        return [{"stage": m, "credits": _CREDITS[m], "what": "%s from one image" % m}]

    def headers(self, key):
        return {"authorization": "Bearer %s" % key[0]}

    def fields(self, canon):
        """The multipart text fields, exactly as sent."""
        opts = canon["options"]
        out = {}
        if "texture_resolution" in opts:
            out["texture_resolution"] = opts["texture_resolution"]
        if "foreground_ratio" in opts:
            out["foreground_ratio"] = str(opts["foreground_ratio"])
        if "topology" in canon:
            out["remesh"] = canon["topology"]
        ft = canon.get("faceTarget")
        if opts["model"] == "stable-fast-3d":
            if ft is not None:
                out["vertex_count"] = str(ft)
        else:
            if ft is not None:
                out["target_type"] = "face"
                out["target_count"] = str(ft)
            if "guidance_scale" in opts:
                out["guidance_scale"] = str(opts["guidance_scale"])
            if "seed" in canon:
                out["seed"] = str(canon["seed"])
        return out

    def submit(self, canon, stage_index, image, prior, key):
        data, ctype = image
        ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[ctype]
        body, mp = core.multipart(self.fields(canon), [("image", "image." + ext, ctype, data)])
        headers = dict(self.headers(key), **{"Content-Type": mp})
        status, h, raw = core.call("POST", BASE + ROUTES[canon["options"]["model"]], headers, body)
        if status != 200 or not raw or "json" in (h.get("content-type") or ""):
            raise Refused(answer_error("Stability", status, core.json_body(raw), raw if status != 200 else b"(empty)"))
        return {"files": [("model.glb", raw)], "creditsCharged": _CREDITS[canon["options"]["model"]], "charged": True}

    def poll(self, stage, provider_job, key):
        return {"state": None, "error": "a synchronous service has no job to poll", "readFailed": True}

    def balance(self, key):
        status, _h, raw = core.call("GET", BASE + "/v1/user/balance", self.headers(key))
        doc = core.json_body(raw)
        if status != 200 or not isinstance(doc, dict) or not isinstance(doc.get("credits"), (int, float)):
            return {"error": answer_error("Stability", status, doc, raw)}
        return {"credits": doc["credits"]}


PROVIDER = Stability()
