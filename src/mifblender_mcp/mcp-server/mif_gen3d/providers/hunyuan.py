# Copyright 2026 Mifsopo. All Rights Reserved.
"""Tencent Cloud Hunyuan 3D, the international service (tencentcloud.com/document/product/1284, read 2026-12-02):
SubmitHunyuanTo3DProJob (/document/api/1284/75540), QueryHunyuanTo3DProJob (/75541), the data types (/75542), the error
codes (/75543), Making API Requests (/75533), Responses (/75537), the billing page (/product/1284/75281) and the API
terms (/product/301/78149). The signing scheme is Signature v3 (tencentcloud.com/document/api/377/30988).

Host hunyuan.intl.tencentcloudapi.com, POST /, JSON body, header X-TC-Action, X-TC-Version 2023-09-01, X-TC-Region,
X-TC-Timestamp and an Authorization header signed with TC3-HMAC-SHA256. Submit answers {"Response": {"JobId",
"RequestId"}}, the JobId valid 24 hours; Query answers {"Response": {"Status": WAIT | RUN | FAIL | DONE, "ErrorCode",
"ErrorMessage", "ResultFile3Ds": [{Type, Url, PreviewImageUrl}], "RequestId"}}, each Url valid 24 hours. A refused call
answers {"Response": {"Error": {"Code", "Message"}, "RequestId"}} (Responses page). The only timestamp error is
AuthFailure.SignatureExpire: the request's timestamp and Tencent's clock differ by more than five minutes, which is a
clock problem on this machine, not a bad key. Failed tasks are not charged (billing page).

THE KEY FILE HOLDS TWO LINES: SecretId, then SecretKey (key_lines = 2).

REGION IS REQUIRED and the Submit page points at a region list this adapter could not read for this service, so no
default is invented: options.region is the person's own value (the Making API Requests page names ap-guangzhou,
ap-shanghai, ap-beijing, ap-hongkong, ap-singapore, na-siliconvalley, eu-frankfurt and others as region ids for the
Hunyuan domains). The region travels in the job so a later poll sends the same one.

NOT OFFERED (read, but the shared request has no field for it): MultiViewImages and the Sketch generation type.
Image sides must be 128 to 5000 px and the encoded image under 8 MB (about 6 MB advised): the size is checked, the
pixels are not.
"""
import base64
import hashlib
import hmac
import json
import time

from .. import core
from .base import Provider, Refused, answer_error

HOST = "hunyuan.intl.tencentcloudapi.com"
SERVICE = "hunyuan"
VERSION = "2023-09-01"
CONTENT_TYPE = "application/json; charset=utf-8"
_STATUS = {"WAIT": "queued", "RUN": "running", "DONE": "succeeded", "FAIL": "failed"}
# billing page (tencentcloud.com/document/product/1284/75281), read 2026-12-02: Professional Normal 25 credits,
# LowPoly 30, Geometry 15; EnablePBR +10 and FaceCount +10 (each); model 3.0 or 3.1 adds nothing.
_BASE = {"Normal": 25, "LowPoly": 30, "Geometry": 15}
_MESH_EXT = (".glb", ".gltf", ".obj", ".fbx", ".stl", ".usdz")
_IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")
_now = time.time          # a suite replaces this so a signature can be checked against a fixed instant


def _hmac(key, msg):
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sign(secret_id, secret_key, service, host, timestamp, payload, content_type=CONTENT_TYPE):
    """The Authorization header value for one POST / request, by Signature v3 (TC3-HMAC-SHA256). payload is the exact
    request body text. Canonical request: POST, /, an empty query, the two signed headers content-type and host (lower
    case, in that order), then the SHA-256 of the body."""
    date = time.strftime("%Y-%m-%d", time.gmtime(timestamp))
    canonical = "POST\n/\n\ncontent-type:%s\nhost:%s\n\ncontent-type;host\n%s" % (
        content_type, host, hashlib.sha256(payload.encode("utf-8")).hexdigest())
    scope = "%s/%s/tc3_request" % (date, service)
    to_sign = "TC3-HMAC-SHA256\n%d\n%s\n%s" % (timestamp, scope, hashlib.sha256(canonical.encode("utf-8")).hexdigest())
    k = _hmac(("TC3" + secret_key).encode("utf-8"), date)
    k = _hmac(k, service)
    k = _hmac(k, "tc3_request")
    signature = hmac.new(k, to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    return "TC3-HMAC-SHA256 Credential=%s/%s, SignedHeaders=content-type;host, Signature=%s" % (
        secret_id, scope, signature)


class Hunyuan(Provider):
    name = "hunyuan"
    title = "Tencent Cloud Hunyuan 3D"
    key_lines = 2
    docs = "https://www.tencentcloud.com/document/product/1284"
    read_on = "2026-12-02"
    usd_per_credit = 0.02
    usd_basis = ("Postpaid is $0.02 per credit; prepaid packages are about $0.0135 to $0.015 per credit, and a new user "
                 "has a one-time 200-credit package (https://www.tencentcloud.com/document/product/1284/75281, read "
                 "2026-12-02). The estimate shows the postpaid ceiling.")
    modes = ("text", "image")
    max_image_bytes = 4 * 1024 * 1024       # base64 grows it by a third; the page advises about 6 MB encoded
    options = {
        "region": ("str", None, "REQUIRED: the Tencent Cloud region id the job runs in (for example ap-singapore); "
                                "no default is assumed"),
        "model": ("enum", ("3.0", "3.1"), "3.0 (default) or 3.1; 3.1 has no LowPoly"),
        "generate_type": ("enum", ("Normal", "LowPoly", "Geometry"),
                          "Normal (textured, 25 credits, default), LowPoly (intelligent polygon reduction, 30; "
                          "topology then sets PolygonType) or Geometry (untextured GLB, 15; needs texture false)"),
    }
    licence = {
        "paid": {"owner": "assigned 'if any'", "attribution": None,
                 "says": "HY 3D Global API Online Terms of Service (https://www.tencentcloud.com/document/product/301/"
                         "78149, read 2026-12-02; the wording is the reader's summary, check the sections yourself): "
                         "6.3(c) assigns to the customer Tencent's rights in the Output, if any, and Tencent keeps a "
                         "perpetual right to use the Content to provide and improve the services; 6.4 says outputs may "
                         "not be unique; 5.4(c) bars using the services or Output to develop competing AI models; 5.4(d) "
                         "reads as barring use for commercial purposes without Tencent's prior written consent - the "
                         "grant of commercial use is NOT clear, ask Tencent before selling anything made here. The "
                         "open-weights model's territory (EU, UK, South Korea) and user-count terms are NOT carried by "
                         "the cloud service's agreements as read: no territory list but sanctioned territories, and no "
                         "monthly-user threshold, appears in the API terms or the data-processing agreement; neither "
                         "refers to the open weights' community licence. Whether the cloud service releases a person "
                         "from those open-weight terms is unstated, so do not assume it.",
                 "url": "https://www.tencentcloud.com/document/product/301/78149"},
    }
    licence["free"] = dict(licence["paid"], says=licence["paid"]["says"] + " The one-time free package is billed "
                                                                          "under the same terms.")
    training = ("API terms 6.5(a) and 6.3(c): Tencent may use user data to provide the services and uses Content to "
                "improve them; whether inputs or outputs train models is not stated. The data-processing agreement keeps "
                "Service Generated Content up to 7 days after a task request.")
    result_expiry = "the JobId and each result Url are valid 24 hours (Submit and File3D pages); fetch at once"

    def finish(self, canon):
        opts = canon["options"]
        region = opts.get("region")
        if not isinstance(region, str) or not region.strip() or any(c.isspace() for c in region):
            raise Refused("options.region is required: the Tencent Cloud region id to run in (the service's Region "
                          "parameter has no default here)")
        opts["region"] = region.strip()
        model = opts.setdefault("model", "3.0")
        gt = opts.setdefault("generate_type", "Normal")
        if gt == "LowPoly" and model == "3.1":
            raise Refused("model 3.1 has no LowPoly generation type")
        if gt == "Geometry":
            if canon["texture"]:
                raise Refused("generate_type Geometry is the untextured model: set texture false")
            if canon["pbr"]:
                raise Refused("pbr has no effect on a Geometry model")
        elif not canon["texture"]:
            raise Refused("texture false is generate_type Geometry (an untextured GLB)")
        if "topology" in canon and gt != "LowPoly":
            raise Refused("topology is PolygonType, which the service applies only with generate_type LowPoly")
        if "seed" in canon:
            raise Refused("Hunyuan 3D's Submit documents no seed")
        ft = canon.get("faceTarget")
        if ft is not None and not 3000 <= ft <= 1500000:
            raise Refused("Hunyuan 3D's FaceCount is 3,000 to 1,500,000, got %d" % ft)
        if canon["mode"] == "text" and len(canon["prompt"]) > 1024:
            raise Refused("Hunyuan 3D takes a prompt of at most 1,024 characters, got %d" % len(canon["prompt"]))
        if canon["mode"] == "image" and "prompt" in canon:
            raise Refused("Hunyuan 3D's Prompt cannot be combined with an image")

    def stages(self, canon):
        opts = canon["options"]
        credits = _BASE[opts["generate_type"]]
        parts = ["%s, model %s" % (opts["generate_type"], opts["model"])]
        if canon["pbr"]:
            credits += 10
            parts.append("EnablePBR +10")
        if "faceTarget" in canon:
            credits += 10
            parts.append("FaceCount +10")
        return [{"stage": "submit", "credits": credits, "what": "Hunyuan 3D professional job: " + ", ".join(parts)}]

    def headers(self, key):
        return {}               # every request is signed on its own: see _post

    def build(self, canon, image=None):
        """The Submit body exactly as sent."""
        opts = canon["options"]
        body = {"Model": opts["model"], "GenerateType": opts["generate_type"]}
        if canon["mode"] == "text":
            body["Prompt"] = canon["prompt"]
        else:
            data, _ctype = image
            body["ImageBase64"] = base64.b64encode(data).decode("ascii")
        if canon["pbr"]:
            body["EnablePBR"] = True
        if "faceTarget" in canon:
            body["FaceCount"] = canon["faceTarget"]
        if "topology" in canon:
            body["PolygonType"] = "quadrilateral" if canon["topology"] == "quad" else "triangle"
        return body

    def _post(self, action, region, body, key):
        """(status, response document or None, raw). One signed POST."""
        payload = json.dumps(body, ensure_ascii=False)
        ts = int(_now())
        headers = {"Authorization": sign(key[0], key[1], SERVICE, HOST, ts, payload), "Content-Type": CONTENT_TYPE,
                   "Host": HOST, "X-TC-Action": action, "X-TC-Timestamp": str(ts), "X-TC-Version": VERSION,
                   "X-TC-Region": region}
        status, _h, raw = core.call("POST", "https://%s/" % HOST, headers, payload.encode("utf-8"))
        doc = core.json_body(raw)
        resp = doc.get("Response") if isinstance(doc, dict) else None
        return status, (resp if isinstance(resp, dict) else None), raw

    @staticmethod
    def _api_error(resp):
        """A readable sentence for Response.Error, or None. A clock error is named as one."""
        err = resp.get("Error") if isinstance(resp, dict) else None
        if not isinstance(err, dict):
            return None
        code, msg = str(err.get("Code") or ""), str(err.get("Message") or "")
        if code == "AuthFailure.SignatureExpire":
            return ("Tencent says this machine's clock and its own differ by more than five minutes "
                    "(AuthFailure.SignatureExpire): fix the system clock (sync it to standard time), then try again. "
                    "The key is not at fault.")
        return core.redact("Tencent answered %s: %s" % (code or "an error", msg))

    def submit(self, canon, stage_index, image, prior, key):
        status, resp, raw = self._post("SubmitHunyuanTo3DProJob", canon["options"]["region"], self.build(canon, image),
                                       key)
        err = self._api_error(resp)
        if err:
            raise Refused(err)
        if status != 200 or resp is None or not isinstance(resp.get("JobId"), str) or not resp["JobId"]:
            raise Refused(answer_error("Tencent", status, resp, raw))
        return {"providerJob": json.dumps({"id": resp["JobId"], "region": canon["options"]["region"]}, sort_keys=True)}

    def poll(self, stage, provider_job, key):
        try:
            job = json.loads(provider_job)
            job_id, region = job["id"], job["region"]
        except (TypeError, ValueError, KeyError):
            return {"state": None, "error": "this Hunyuan job holds no job id and region", "readFailed": True}
        status, resp, raw = self._post("QueryHunyuanTo3DProJob", region, {"JobId": job_id}, key)
        err = self._api_error(resp)
        if err:
            return {"state": None, "error": err, "readFailed": True}
        if status != 200 or resp is None:
            return {"state": None, "error": answer_error("Tencent", status, resp, raw), "readFailed": True}
        word = resp.get("Status")
        out = {"providerState": word, "state": _STATUS.get(word, "failed")}
        if word not in _STATUS:
            out["error"] = "Tencent answered a status this adapter does not know: %r" % (word,)
        if word == "FAIL":
            out["charged"] = False          # billing page: failed tasks do not deduct credits
            out["error"] = core.redact("%s (%s)" % (resp.get("ErrorMessage") or "the job failed",
                                                   resp.get("ErrorCode") or "no code"))
        if out["state"] == "succeeded":
            files, seen = [], set()
            for i, f in enumerate(resp.get("ResultFile3Ds") or []):
                if not isinstance(f, dict):
                    continue
                for field, kind in (("Url", None), ("PreviewImageUrl", "preview")):
                    url = f.get(field)
                    if not isinstance(url, str) or not url:
                        continue
                    base = url.split("?")[0].rstrip("/").rsplit("/", 1)[-1] or "file%d" % i
                    ext = base[base.rfind("."):].lower() if "." in base else ""
                    k = kind or ("mesh" if ext in _MESH_EXT else "texture" if ext in _IMAGE_EXT else "other")
                    name = base if base not in seen else "%d_%s" % (i, base)
                    seen.add(name)
                    files.append({"name": name, "url": url, "kind": k})
            out["files"] = files
        return out


PROVIDER = Hunyuan()
