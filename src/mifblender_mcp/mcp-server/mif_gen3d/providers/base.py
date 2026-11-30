# Copyright 2026 Mifsopo. All Rights Reserved.
"""The one provider interface. Every adapter is a Provider subclass; nothing outside an adapter knows a
service's urls, field names or status words.

A REQUEST is provider-neutral where it can be:
    mode        text | image
    prompt      text mode: what to make (image mode: optional, where the service takes it)
    image       image mode: a path to a .png, .jpg or .webp; read here, sent as the service documents, never as a path
    faceTarget  the face (or vertex, where the service counts vertices) count to ask the service for
    topology    triangle | quad
    texture     bool, default true: a textured model
    pbr         bool, default false: PBR maps beside the base colour
    seed        int, where the service takes one
    options     anything only this service has, checked against describe()["options"]; an unknown key is refused

normalize() applies the adapter's defaults, so the CANONICAL request names the model and every option - the cache key
is made from it, and the estimate is computed from it, so the two can never describe different jobs.

PRICES are the service's published table as read on READ_ON, with the url. estimate() is arithmetic on that table and
never a network call. Where a service reports what it charged, the internal notes records that too.
"""
from .. import core

STATES = ("queued", "running", "succeeded", "failed", "canceled")


class Refused(Exception):
    """A request this adapter will not build; the message says what to change. Nothing was sent."""


class Provider:
    name = ""                 # the MIF_GEN3D_PROVIDERS name
    title = ""
    key_lines = 1
    docs = ""                 # the API reference read
    read_on = "2026-11-26"
    usd_per_credit = None     # None where the service's own pages do not state it
    usd_basis = ""
    modes = ()
    max_image_bytes = 8 * 1024 * 1024
    synchronous = False       # the result is the submit's own response body
    options = {}              # option name -> (kind, allowed values or (lo, hi) or None, what it does)
    licence = {}              # "free" / "paid" -> block
    training = ""             # what the terms say about using inputs and outputs for training
    result_expiry = ""

    # ---- read-only -------------------------------------------------------------------------------------------------
    def describe(self):
        return {"name": self.name, "title": self.title, "modes": list(self.modes), "synchronous": self.synchronous,
                "options": {k: {"kind": v[0], "allowed": (list(v[1]) if isinstance(v[1], (tuple, list)) else v[1]),
                                "what": v[2]} for k, v in self.options.items()},
                "docs": self.docs, "readOn": self.read_on, "usdPerCredit": self.usd_per_credit,
                "usdBasis": self.usd_basis, "keyLines": self.key_lines, "maxImageBytes": self.max_image_bytes,
                "licence": self.licence, "training": self.training, "resultExpiry": self.result_expiry}

    def licence_for(self, tier):
        if tier in self.licence:
            return dict(self.licence[tier], tier=tier, provider=self.name, readOn=self.read_on)
        return {"tier": "unknown", "provider": self.name, "readOn": self.read_on,
                "says": "The key's plan was not declared (MIF_GEN3D_%s_TIER free or paid), and the terms differ by plan:"
                        " %s" % (self.name.upper(), " | ".join("%s: %s" % (t, b.get("says", "")) for t, b in
                                                               sorted(self.licence.items())))}

    # ---- the request -----------------------------------------------------------------------------------------------
    def normalize(self, request):
        """(canonical dict, image path or None). Raises Refused."""
        if not isinstance(request, dict):
            raise Refused("request is an object: {mode, prompt | image, faceTarget, topology, texture, pbr, seed, "
                          "options}")
        known = {"mode", "prompt", "image", "faceTarget", "topology", "texture", "pbr", "seed", "options"}
        extra = sorted(set(request) - known)
        if extra:
            raise Refused("request has key(s) %s; it takes %s (a service-only setting goes in options)"
                          % (extra, sorted(known)))
        mode = request.get("mode")
        if mode not in self.modes:
            raise Refused("%s takes mode %s, got %r" % (self.name, " or ".join(self.modes), mode))
        prompt = request.get("prompt")
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise Refused("prompt is non-empty text")
        image = request.get("image")
        if mode == "text":
            if not prompt:
                raise Refused("mode text needs a prompt")
            if image is not None:
                raise Refused("mode text takes no image (use mode image)")
        if mode == "image" and not isinstance(image, str):
            raise Refused("mode image needs image, a path to a .png, .jpg or .webp file")
        canon = {"mode": mode}
        if prompt:
            canon["prompt"] = prompt.strip()
        for key, kind in (("faceTarget", int), ("seed", int)):
            v = request.get(key)
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise Refused("%s is a whole number of 0 or more, got %r" % (key, v))
                canon[key] = v
        topo = request.get("topology")
        if topo is not None:
            if topo not in ("triangle", "quad"):
                raise Refused("topology is triangle or quad, got %r" % (topo,))
            canon["topology"] = topo
        for key, default in (("texture", True), ("pbr", False)):
            v = request.get(key, default)
            if not isinstance(v, bool):
                raise Refused("%s is true or false, got %r" % (key, v))
            canon[key] = v
        if canon["pbr"] and not canon["texture"]:
            raise Refused("pbr needs texture true")
        opts = request.get("options") or {}
        if not isinstance(opts, dict):
            raise Refused("options is an object of this service's own settings")
        bad = sorted(set(opts) - set(self.options))
        if bad:
            raise Refused("%s has no option %s; its options are %s" % (self.name, bad, sorted(self.options) or "none"))
        checked = {}
        for k, v in opts.items():
            kind, allowed, _ = self.options[k]
            if kind == "enum" and v not in allowed:
                raise Refused("option %s takes %s, got %r" % (k, list(allowed), v))
            if kind in ("int", "float"):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or (kind == "int" and not isinstance(v, int)):
                    raise Refused("option %s is a number, got %r" % (k, v))
                if allowed and not allowed[0] <= v <= allowed[1]:
                    raise Refused("option %s is %s to %s, got %r" % (k, allowed[0], allowed[1], v))
            if kind == "bool" and not isinstance(v, bool):
                raise Refused("option %s is true or false, got %r" % (k, v))
            checked[k] = v
        canon["options"] = checked
        self.finish(canon)
        return canon, (image if mode == "image" else None)

    def finish(self, canon):
        """Apply this adapter's defaults into canon and refuse what the service does not take. Raises Refused."""

    def stages(self, canon):
        """[{stage, credits, what}] - every paid call this request makes, in order."""
        raise NotImplementedError

    # ---- the paid call and the free reads ----------------------------------------------------------------------------
    def headers(self, key):
        raise NotImplementedError

    def submit(self, canon, stage_index, image, prior, key):
        """Send one stage. image: (bytes, content type) or None. prior: the previous stage's poll answer (or None).
        Returns {"providerJob"} or, for a synchronous service, {"files": [(name, bytes)]}; raises Refused on an answer
        that says it did not run (with charged false), and core.SendLost when no answer came."""
        raise NotImplementedError

    def poll(self, stage, provider_job, key):
        """{"state" in STATES, "providerState", "progress"?, "files": [{name, url, kind}]?, "error"?, "charged"?,
        "creditsCharged"?, "expiresAt"?}. Unknown status words are state failed with the word named."""
        raise NotImplementedError

    def balance(self, key):
        """{"credits": number, ...} or None when the service has no balance call."""
        return None


def answer_error(provider, status, body_json, raw):
    """A short, redacted description of a refused request."""
    detail = body_json if body_json is not None else (raw[:300].decode("utf-8", "replace") if raw else "")
    return core.redact("%s answered HTTP %s: %s" % (provider, status, str(detail)[:600]))
