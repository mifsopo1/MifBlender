# Copyright 2026 Mifsopo. All Rights Reserved.
"""The request key and the cache folder: never pay twice for the same ask.

The key is the sha256 of the canonical JSON of the provider, the adapter's request after its defaults are applied (so
the model and every option are in it), and the sha256 of each input image in place of its path. Most generations are
not deterministic even with a seed; the cache is about cost, not reproducibility, and the manifest says so.
"""
import hashlib
import json
import os

from . import core


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def request_key(provider, canonical_request, image_hashes):
    doc = {"provider": provider, "request": canonical_request, "images": list(image_hashes)}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def folder(provider, key):
    return os.path.join(core.home(), "cache", provider, key[:16])


def manifest_path(provider, key):
    return os.path.join(folder(provider, key), "manifest.json")


def read_manifest(provider, key):
    """The manifest when every file it lists is on disk with its recorded size and sha256, else None."""
    p = manifest_path(provider, key)
    try:
        with open(p, "r", encoding="utf-8") as fh:
            m = json.load(fh)
    except (OSError, ValueError):
        return None
    files = m.get("files") if isinstance(m, dict) else None
    if not isinstance(files, list) or not files:
        return None                       # an empty result set is never a cached success
    base = folder(provider, key)
    for f in files:
        fp = os.path.join(base, f.get("name") or "")
        if not os.path.isfile(fp) or os.path.getsize(fp) != f.get("bytes") or sha256_file(fp) != f.get("sha256"):
            return None
    return m


def write_file(provider, key, name, data):
    """Write one result file into the cache folder; (row, error). A 0-byte file is an error and is not written."""
    if not data:
        return None, "%s came back empty (0 bytes)" % name
    safe = os.path.basename(name).replace("..", "_")
    base = folder(provider, key)
    os.makedirs(base, exist_ok=True)
    fp = os.path.join(base, safe)
    with open(fp, "wb") as fh:
        fh.write(data)
    return {"name": safe, "path": fp, "bytes": len(data), "sha256": sha256_bytes(data)}, None


def write_manifest(provider, key, manifest):
    p = manifest_path(provider, key)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(core.redact(manifest), fh, indent=2, sort_keys=True)
    os.replace(tmp, p)
    return p
