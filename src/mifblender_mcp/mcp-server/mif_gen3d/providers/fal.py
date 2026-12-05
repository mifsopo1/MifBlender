# Copyright 2026 Mifsopo. All Rights Reserved.
"""fal.ai queue: one adapter and a table of hosted 3D models (fal.ai/docs/model-apis/model-endpoints/queue and
fal.ai/docs/api-reference/inference-api.md, read 2026-12-02; the model rows come from each model's own page, below).

THE QUEUE. POST https://queue.fal.run/{owner}/{app} with `Authorization: Key <key>` and the model's input as JSON answers
{request_id, response_url, status_url, cancel_url, queue_position}. The status url answers IN_QUEUE | IN_PROGRESS |
COMPLETED (HTTP 202 while queued or running, 200 when complete); a COMPLETED status carries `error` and `error_type` when
the request failed (a failed or cancelled request also reads COMPLETED). The response url answers the model's output, and
the queue keeps it one hour after completion (404 afterwards). The cancel url takes PUT: 200 OK (removed before it ran),
202 CANCELLATION_REQUESTED (running; it may still finish), 400 ALREADY_COMPLETED, 404 NOT_FOUND. Errors are {"detail": ...}
(pipeline errors add error_type; 422 is {"detail": [{loc, msg, type}]}).

THE URLS ARE USED AS RETURNED. The page says so, and says a tracking url built from the full endpoint path answers 405,
so this adapter never builds one after the submit: the four urls are stored in the job (the opaque provider job is their
JSON) and followed as stored. Because a key goes to whatever url is followed, a returned url that is not on
https://queue.fal.run/ is refused instead of followed.

A MODEL ENTERS THE TABLE ONLY WITH ITS PARAMETERS READ FROM ITS OWN PAGE AND ITS LICENCE READ FROM THE MODEL'S OWN
LICENCE. The service itself says (terms 4(c), 14) that it claims no rights in outputs and that hosted third-party models
may carry their own terms. A model not in MODELS is refused by name. Read 2026-12-02:
  fal-ai/trellis  fal.ai/models/fal-ai/trellis/api - image_url required, enable_safety_checker, seed,
                  ss_guidance_strength, ss_sampling_steps, slat_guidance_strength, slat_sampling_steps, mesh_simplify,
                  texture_size (512 | 1024 | 2048); output model_mesh {url, content_type, file_name, file_size};
                  "$0.02 per generation" (the model page). Licence: the upstream project's LICENSE
                  (github.com/microsoft/TRELLIS, MIT, Copyright Microsoft Corporation); the fal page adds only a
                  "Commercial use" tag.
NOT IN THE TABLE: fal-ai/hunyuan3d/v2 - its page states no price (only that a textured mesh costs three times a white
one) and no licence text, and the open weights carry territory terms this adapter has not read; add it when both are read.

INPUT IMAGE. TRELLIS takes image_url. fal's pages say a url works with every model and a data URI only with some; the
TRELLIS page does not say it takes one, so a local image file is NOT offered. Mode image-url takes options.image_url, an
https url the person already hosts; the cloud service fetches it.

MONEY. fal bills dollars, not credits, so for this adapter one "credit" is one US dollar (usd_per_credit 1.0). A refund
on failure is not stated on the pages read, so `charged` is never reported.
"""
import json

from .. import core
from .base import Provider, Refused, answer_error

QUEUE = "https://queue.fal.run/"
_FAL_STATUS = {"IN_QUEUE": "queued", "IN_PROGRESS": "running"}
_MESH_EXT = (".glb", ".gltf", ".fbx", ".obj", ".stl")

MODELS = {
    "fal-ai/trellis": {
        "page": "https://fal.ai/models/fal-ai/trellis/api",
        "image_field": "image_url",
        "seed": True,
        "usd": 0.02,
        "params": {
            "enable_safety_checker": ("bool", None, "the service's safety checker (default true)"),
            "ss_guidance_strength": ("float", None, "guidance for the sparse structure stage (default 7.5)"),
            "ss_sampling_steps": ("int", None, "sampling steps for the sparse structure stage (default 12)"),
            "slat_guidance_strength": ("float", None, "guidance for the structured latent stage (default 3)"),
            "slat_sampling_steps": ("int", None, "sampling steps for the structured latent stage (default 12)"),
            "mesh_simplify": ("float", None, "mesh simplification factor (default 0.95)"),
            "texture_size": ("enum", (512, 1024, 2048), "texture size in pixels (default 1024)"),
        },
        "licence": {"owner": "per the model's own licence", "attribution": None,
                    "says": "MIT License, Copyright (c) Microsoft Corporation (github.com/microsoft/TRELLIS/LICENSE, "
                            "read 2026-12-02): use, modify and sell permitted. fal's model page shows a 'Commercial "
                            "use' tag and no licence text of its own; fal's terms (4(c)) disclaim any claim on outputs "
                            "and (14) leave hosted models to their own terms.",
                    "url": "https://github.com/microsoft/TRELLIS/blob/main/LICENSE"},
    },
}
_PARAM_OPTIONS = {}
for _m in MODELS.values():
    for _k, _v in _m["params"].items():
        _PARAM_OPTIONS[_k] = _v


class Fal(Provider):
    name = "fal"
    title = "fal.ai (hosted 3D models)"
    docs = "https://fal.ai/docs/model-apis/model-endpoints/queue"
    read_on = "2026-12-02"
    usd_per_credit = 1.0
    usd_basis = ("fal bills dollars: one 'credit' here is one US dollar. TRELLIS is $0.02 per generation "
                 "(https://fal.ai/models/fal-ai/trellis, read 2026-12-02).")
    modes = ("image-url",)
    options = dict({
        "model": ("str", None, "a hosted model from the table (gen3d_status lists it): %s" % ", ".join(MODELS)),
        "image_url": ("str", None, "an https url of the input image; the service fetches it (a local file is not "
                                   "offered: see the module docstring)"),
    }, **_PARAM_OPTIONS)
    licence = {
        "paid": {"owner": "per the model's own licence", "attribution": None,
                 "says": "fal claims no rights in outputs and passes each hosted model's own terms through (terms 4(c) "
                         "and 14, read 2026-12-02); the licence is therefore the chosen model's. See describe()['models'].",
                 "url": "https://fal.ai/terms"},
    }
    licence["free"] = licence["paid"]
    training = ("fal's terms (6(a), 6(c), 7.1, read 2026-12-02): inputs are processed to provide the service; anonymised "
                "or aggregated usage data, which may derive from inputs, can improve its products and models; inputs and "
                "outputs are the customer's confidential information. Whether raw inputs or outputs are used for "
                "training is not stated. Each hosted model's own terms may add more.")
    result_expiry = ("the queue keeps a result one hour after the request completes (404 afterwards); how long the "
                     "generated file itself persists is not stated - fetch at once")

    def describe(self):
        d = Provider.describe(self)
        d["models"] = {m: {"page": row["page"], "usdPerGeneration": row["usd"], "licence": row["licence"],
                           "options": {k: {"kind": v[0], "allowed": (list(v[1]) if v[1] else None), "what": v[2]}
                                       for k, v in row["params"].items()}} for m, row in MODELS.items()}
        return d

    def licence_for(self, tier):
        return {"tier": tier, "provider": self.name, "readOn": self.read_on,
                "says": "The licence is the chosen model's own. " + " | ".join(
                    "%s: %s" % (m, row["licence"]["says"]) for m, row in sorted(MODELS.items())),
                "models": {m: row["licence"] for m, row in MODELS.items()}}

    def _row(self, canon):
        return MODELS[canon["options"]["model"]]

    def finish(self, canon):
        opts = canon["options"]
        model = opts.get("model")
        if model not in MODELS:
            raise Refused("model %r is not in this adapter's table (its pages and licence have not been read); the "
                          "table holds %s" % (model, ", ".join(sorted(MODELS))))
        row = MODELS[model]
        url = opts.get("image_url")
        if not isinstance(url, str) or not url.startswith("https://"):
            raise Refused("mode image-url needs options.image_url, an https url of the input image")
        bad = sorted(set(opts) - {"model", "image_url"} - set(row["params"]))
        if bad:
            raise Refused("%s has no option %s; its options are %s" % (model, bad, sorted(row["params"])))
        if "prompt" in canon or "faceTarget" in canon or "topology" in canon:
            raise Refused("%s takes an image and its own settings only: no prompt, faceTarget or topology (its "
                          "mesh_simplify is a factor, not a count)" % model)
        if not canon["texture"] or canon["pbr"]:
            raise Refused("%s's page offers a texture size and no switch for texture or PBR: leave texture true and "
                          "pbr false" % model)
        if "seed" in canon and not row["seed"]:
            raise Refused("%s documents no seed" % model)

    def stages(self, canon):
        row = self._row(canon)
        return [{"stage": canon["options"]["model"], "credits": row["usd"],
                 "what": "%s on fal's queue, $%s per generation" % (canon["options"]["model"], row["usd"])}]

    def headers(self, key):
        return {"Authorization": "Key %s" % key[0], "Content-Type": "application/json"}

    def build(self, canon, stage_index=0, image=None, prior=None):
        """(url, body) exactly as sent."""
        row = self._row(canon)
        body = {row["image_field"]: canon["options"]["image_url"]}
        if "seed" in canon:
            body["seed"] = canon["seed"]
        for k in row["params"]:
            if k in canon["options"]:
                body[k] = canon["options"][k]
        return QUEUE + canon["options"]["model"], body

    def submit(self, canon, stage_index, image, prior, key):
        url, body = self.build(canon)
        status, _h, raw = core.call("POST", url, self.headers(key), json.dumps(body).encode("utf-8"))
        doc = core.json_body(raw)
        if status not in (200, 201, 202) or not isinstance(doc, dict):
            raise Refused(answer_error("fal", status, doc, raw))
        urls = {k: doc.get(k) for k in ("status_url", "response_url", "cancel_url")}
        if not isinstance(doc.get("request_id"), str) or not all(
                isinstance(u, str) and u.startswith(QUEUE) for u in urls.values()):
            raise Refused("fal's submit answered without a request_id and three urls on %s: %s"
                          % (QUEUE, answer_error("fal", status, doc, raw)))
        return {"providerJob": json.dumps({"id": doc["request_id"], "status": urls["status_url"],
                                           "result": urls["response_url"], "cancel": urls["cancel_url"]},
                                          sort_keys=True)}

    @staticmethod
    def _job(provider_job):
        try:
            j = json.loads(provider_job)
            if isinstance(j, dict) and all(isinstance(j.get(k), str) and j[k].startswith(QUEUE)
                                           for k in ("status", "result", "cancel")):
                return j
        except (TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _mesh_name(f):
        """A file name for the mesh, from what the service said about it. No format is assumed: a name or a content
        type that does not say mesh is reported rather than guessed."""
        name = str(f.get("file_name") or "")
        ext = name[name.rfind("."):].lower() if "." in name else ""
        if ext in _MESH_EXT:
            return "model" + ext
        if str(f.get("content_type") or "").startswith("model/gltf"):
            return "model.glb"
        return None

    def poll(self, stage, provider_job, key):
        job = self._job(provider_job)
        if job is None:
            return {"state": None, "error": "this fal job holds no queue urls", "readFailed": True}
        status, _h, raw = core.call("GET", job["status"], self.headers(key))
        doc = core.json_body(raw)
        if status not in (200, 202) or not isinstance(doc, dict):
            return {"state": None, "error": answer_error("fal", status, doc, raw), "readFailed": True}
        word = doc.get("status")
        if word in _FAL_STATUS:
            out = {"providerState": word, "state": _FAL_STATUS[word]}
            if isinstance(doc.get("queue_position"), int):
                out["queuePosition"] = doc["queue_position"]
            return out
        if word != "COMPLETED":
            return {"providerState": word, "state": "failed",
                    "error": "fal answered a status this adapter does not know: %r" % (word,)}
        if doc.get("error") or doc.get("error_type"):
            return {"providerState": word, "state": "failed",
                    "error": core.redact("%s (%s)" % (doc.get("error") or "failed", doc.get("error_type") or "no type"))}
        rstatus, _h, rraw = core.call("GET", job["result"], self.headers(key))
        res = core.json_body(rraw)
        if rstatus != 200 or not isinstance(res, dict):
            return {"state": None, "readFailed": True,
                    "error": answer_error("fal", rstatus, res, rraw) + " (the queue keeps a result one hour)"}
        out = {"providerState": word, "state": "succeeded", "files": []}
        mesh = res.get("model_mesh")
        if isinstance(mesh, dict) and isinstance(mesh.get("url"), str):
            name = self._mesh_name(mesh)
            if name is None:
                return {"providerState": word, "state": "failed",
                        "error": "fal returned model_mesh as %r (%s): not a mesh format this adapter will assume"
                                 % (mesh.get("file_name"), mesh.get("content_type"))}
            out["files"].append({"name": name, "url": mesh["url"], "kind": "mesh"})
        return out

    def cancel(self, provider_job, key):
        """PUT the stored cancel url. {"state": canceled | running | succeeded | failed | None, ...}."""
        job = self._job(provider_job)
        if job is None:
            return {"state": None, "error": "this fal job holds no queue urls"}
        status, _h, raw = core.call("PUT", job["cancel"], self.headers(key))
        doc = core.json_body(raw)
        word = doc.get("status") if isinstance(doc, dict) else None
        if status == 200 and word == "OK":
            return {"state": "canceled", "note": "removed from the queue before it ran"}
        if status == 202 and word == "CANCELLATION_REQUESTED":
            return {"state": "running", "note": "already running: a cancel signal was sent, the request may still finish"}
        if status == 400 and word == "ALREADY_COMPLETED":
            return {"state": "completed", "note": "finished before the cancel arrived"}
        return {"state": None, "error": answer_error("fal", status, doc, raw)}

    def balance(self, key):
        return None


PROVIDER = Fal()
