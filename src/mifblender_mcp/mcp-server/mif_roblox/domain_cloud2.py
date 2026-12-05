# Copyright 2026 Mifsopo. All Rights Reserved.
"""Open Cloud reads with the person's own key: data store backups and shapes, ordered data stores, developer products,
and a generic GET by a cataloged route.

    rbx_datastore_backup    every key of one standard data store exported to a local folder, one JSON file per entry,
                            with a manifest of keys, files, sizes and sha256s, re-read and hashed after; refused over a
                            key cap before any value is read. Read only on Roblox's side.
    rbx_datastore_schema    the shapes a store's values hold: fields by path with presence and type variants, sizes
                            against the 4 MB value limit, outliers - from a live sample or offline from a backup folder
    rbx_ordered_datastore   ordered data stores (v2): list and get are free reads; set, increment and remove are built
                            behind rbx_game_pass's gates and read back
    rbx_developer_product   an experience's developer products: list and get are free reads; create (never on sale) and
                            update behind the same gates, read back
    rbx_cloud_call          one GET of a cataloged Open Cloud route (ROUTES), redacted; any other method is refused

THE KEY is read only through opencloud.py (read_key, _call, introspect, redact): it goes in the x-api-key header, never
a URL, a file or an answer, and every answer passes redact() before it leaves.

GATED WRITES (rbx_ordered_datastore set/increment/remove, rbx_developer_product create/update) copy rbx_game_pass: a
dry run by default (the exact request); sent only with confirm true and dry_run false, the MifBridge panel in full mode,
the key holding the write scope over the universe (domain_store.scope_check) and the universe on the person's
write-target list or in allow_ids (opencloud.write_target_check); sent once (tries=1), never retried; read back. An
ordered data store write is a live game's data, so it also needs allow_live_write true (decision 5, as
rbx_datastore_cloud). A create claims a marker file first, so a retry or a second caller never makes a second product.

Routes and fields read from Roblox's openapi (create.roblox.com/docs/cloud/openapi.json, read 2026-11-29) and measured
2026-11-29 with the person's key against the test experience only (universe 10778221621, RB3086's test universe):

  RB3200 the key's data store scopes (universe-datastores.control:list, universe-datastores.objects:list/read,
         universe.ordered-data-store.scope.entry:read) each cover ONE universe, not the test one. On the test universe
         GET /cloud/v2/universes/{u}/data-stores answered 403 {"errors": [{"code": 0, "message": "Resources not
         authorized."}]}; .../data-stores/{s}/entries and .../entries/{k} answered 403 {"code": 7, "message": "Resources
         not authorized."}; the ordered routes, v2 (/cloud/v2/universes/{u}/ordered-data-stores/{s}/scopes/{scope}/
         entries[/{k}]) and v1 (/ordered-data-stores/v1/...), answered 403 the same. So every data store read here
         answers the scope refusal on the test universe, with the Creator Hub step; the entry shapes are openapi's
         (DataStoreEntry {path, id, value, revisionId, createTime, revisionCreateTime, state, etag, users, attributes};
         OrderedDataStoreEntry {path, id, value: a number rounded to a whole one}), not yet measured live.
  RB3201 GET /developer-products/v2/universes/{u}/developer-products/creator answered 200 {"developerProducts": [],
         "nextPageToken": null} (no products yet). pageSize 400 answered 200; 401 and 1000 answered 400 InvalidPageSize
         "must be less than or equal to 400"; 0 answered 400 "must be greater than 0". .../developer-products/1/creator
         answered 404 {"errorCode": "NotFound", "errorMessage": "The developer product with ID: 1 was not found in
         universe ...", "field", "hint"}. openapi: POST .../developer-products is a multipart form (name required;
         description, isForSale, price, imageFile, isManagedPricingEnabled) answering DeveloperProductConfigV2 {productId,
         name, description, iconImageAssetId, universeId, isForSale, priceInformation {defaultPriceInRobux,
         enabledFeatures}, isImmutable, isManagedPricingEnabled, createdTimestamp, updatedTimestamp}; PATCH
         .../developer-products/{id} takes the same fields and answers 204; scopes developer-product:read and :write.
         The writes were not sent live (this lane sends no Open Cloud write).
  RB3202 GET /cloud/v2/universes/{u} answered 200 (path, displayName, visibility, devices, rootPlace...); GET
         /cloud/v2/universes/{u}/places/{p} 200 (displayName, serverSize, root...); GET /game-passes/v1/universes/{u}/
         game-passes/creator 200 {gamePasses, nextPageToken}. These, with the routes above, are rbx_cloud_call's catalog.
NEVER RAISE: every failure is {"ok": False, ...}.
"""
import datetime
import functools
import hashlib
import json
import os
import re
import shutil
import time
import urllib.parse

__all__ = []

VALUE_LIMIT = 4194304            # bytes: Roblox's documented 4 MB limit on one data store value
LIST_PAGE = 256                  # the v2 entries list's largest page (openapi: higher values are set to 256)
BACKUP_KEYS_MAX = 10000          # the largest max_keys a backup takes
EMPTY_PAGES = 10                 # empty pages with a token followed in a row before a listing is called cut
SCHEMA_PATHS = 300               # field paths a schema answers before it says truncated
ORDERED_PAGE = 100               # openapi: an ordered list's largest page
PRODUCT_PAGE = 400               # measured RB3201: 401 answers 400 InvalidPageSize
PRODUCT_PAGES = 10               # pages of 400 read before a list (or a create's name check) is called cut
CALL_BODY_MAX = 262144           # characters of a rbx_cloud_call answer before it is cut
SCOPE_ORDERED_READ = ("universe.ordered-data-store.scope.entry", "read")
SCOPE_ORDERED_WRITE = ("universe.ordered-data-store.scope.entry", "write")
SCOPE_PRODUCT_READ = ("developer-product", "read")
SCOPE_PRODUCT_WRITE = ("developer-product", "write")
SCOPE_DS_LIST = ("universe-datastores.objects", "list")
SCOPE_DS_READ = ("universe-datastores.objects", "read")
PRODUCTS = "/developer-products/v2/universes/%d/developer-products"
_NAME_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def _T():
    from mif_roblox import tools as T
    return T


def _OC():
    from mif_roblox import opencloud as OC
    return OC


def _tool(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise, never let the key out
            out = {"ok": False, "error": "%s failed inside the bridge: %s" % (fn.__name__, _OC().exc_text(exc))}
        _T()._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


def _pos_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _whole(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _name_ok(v, most=200):
    return isinstance(v, str) and 0 < len(v) <= most and v == v.strip()


def _q(s):
    return urllib.parse.quote(str(s), safe="")


def _message(body):
    """Roblox's error text from any of the shapes measured (RB3200, RB3201)."""
    if isinstance(body, dict):
        errs = body.get("errors")
        if isinstance(errs, list) and errs and isinstance(errs[0], dict):
            return str(errs[0].get("message"))
        for k in ("errorMessage", "message"):
            if body.get(k):
                return str(body[k])
    return json.dumps(body, default=str)[:200]


def _get(key, path, query=None, tries=3):
    """(status, body) of one GET with the key, the body redacted. query values None are left out."""
    OC = _OC()
    if query:
        q = urllib.parse.urlencode({k: v for k, v in query.items() if v is not None})
        if q:
            path += "?" + q
    st, out, _w = OC._call("GET", path, key, tries=tries)
    return st, OC.redact(out, key)


def scope_refusal(status, body, universe_id, scope, what):
    """The answer to a 401/403: refusedRule key-scope, the scope needed, whether the key holds it and covers this
    universe (from introspection), and the Creator Hub step. Nothing of the key is in it."""
    from mif_roblox import domain_cloud as C
    OC = _OC()
    name, op = scope
    holds, covers = None, None
    info = OC.introspect()
    if info.get("ok"):
        holds, covers = False, False
        for s in info.get("scopes") or []:
            if s.get("name") == name and op in (s.get("operations") or []):
                holds = True
                c = C._covers(s, universe_id)
                covers = covers or c is not False
    why = ("the key has no %s:%s" % (name, op) if holds is False else
           "the key's %s:%s does not cover universe %s" % (name, op, universe_id) if covers is False else
           "Roblox refused the key")
    return {"ok": False, "ran": True, "status": status, "refusedRule": "key-scope", "scope": "%s:%s" % (name, op),
            "keyHolds": holds, "coversUniverse": covers, "universeId": universe_id,
            "steps": [C.STEP % (name, op) + " (universe %s)" % universe_id],
            "error": "%s: %s answered %s (%s). Nothing was read" % (why, what, status, _message(body))}


def _failed(status, body, universe_id, scope, what):
    if status in (401, 403):
        return scope_refusal(status, body, universe_id, scope, what)
    return {"ok": False, "ran": True, "status": status, "error": "%s answered %s: %s" % (what, status, _message(body))}


def _gate(scope, universe_id, allow_ids, confirm, dry_run, out, what, live_data=None):
    """rbx_game_pass's gates in its order. -> (None, out with scope and writeTarget) to send, or (answer, None)."""
    from mif_roblox import domain_store as S
    OC = _OC()
    sc = S.scope_check(scope, universe_id)
    out["scope"] = sc
    tgate = OC.write_target_check(universe_id, False, allow_ids)
    if tgate is not None and "notAllowed" not in tgate:        # a malformed allow_ids: its own refusal
        return dict(out, **tgate), None
    out["writeTarget"] = "listed" if tgate is None else {k: tgate[k] for k in ("notAllowed", "targetsFile", "error")}
    if dry_run or not confirm:
        return dict(out, ok=bool(sc.get("ok")), ran=True, dryRun=True, sent=False,
                    note="nothing was sent: this is the exact request %s would send. It is sent with confirm true and "
                         "dry_run false%s, with the panel in full mode" % (
                             what, "" if live_data is None else " and allow_live_write true"),
                    **({} if sc.get("ok") else {"refusedRule": "key-scope", "error": sc.get("error"),
                                                 "steps": sc.get("steps")})), None
    if not sc.get("ok"):
        return dict(out, ok=False, ran=False, sent=False, refusedRule="key-scope", error=sc.get("error"),
                    steps=sc.get("steps")), None
    if live_data is not None and live_data is not True:
        return dict(out, ok=False, ran=False, sent=False, refusedRule="live-data",
                    error="a data store write reaches the live game's data: pass allow_live_write true for this call "
                          "(decision 5)"), None
    mode, _st = _T()._plugin_mode()
    if mode != "full":
        return dict(out, ok=False, ran=False, sent=False, refusedRule="full-mode", mode=mode,
                    error="%s changes the person's experience on Roblox; the MifBridge panel must be in full mode (it is "
                          "%s)" % (what, mode)), None
    if tgate is not None:
        return dict(out, **tgate), None
    return None, out


# ---------------------------------------------------------------- standard data stores: listing and reading entries
def _list_keys(key, universe_id, store, scope, cap):
    """(ids, None) or (None, failure): every key of a store, up to cap + 1 (one over says the cap was passed)."""
    from mif_roblox import domain_anim_data as AD
    path = AD._entry_path(universe_id, store, scope=scope)
    ids, token, empty = [], None, 0
    while True:
        st, body = _get(key, path, {"maxPageSize": LIST_PAGE, "pageToken": token})
        if st != 200 or not isinstance(body, dict):
            return None, _failed(st, body, universe_id, SCOPE_DS_LIST, "GET " + path)
        rows = body.get("dataStoreEntries") or []
        ids += [r["id"] for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)]
        token = body.get("nextPageToken")
        # Live 2026-11-21 (rbx_datastore_cloud): a first page can answer no entries and only a token
        empty = 0 if rows else empty + 1
        if not token or len(ids) > cap:
            return ids, None
        if empty >= EMPTY_PAGES:
            return None, {"ok": False, "ran": True, "status": st,
                          "error": "the key listing answered %d empty pages in a row with a token: it could not be read "
                                   "to its end, so nothing was backed up" % EMPTY_PAGES}


def _read_entry(key, universe_id, store, scope, k):
    """(status, the entry's fields) for one key."""
    from mif_roblox import domain_anim_data as AD
    st, body = _get(key, AD._entry_path(universe_id, store, k, scope))
    return st, body


def _size(value):
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8"))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


ENTRY_FIELDS = ("id", "value", "revisionId", "createTime", "revisionCreateTime", "state", "etag", "users", "attributes")


@_tool
def rbx_datastore_backup(universe_id: int, store: str, out_dir: str, scope: str = None, max_keys: int = 1000) -> dict:
    "Roblox Open Cloud: back up one standard data store to a local folder with the person's own key (read from their key file, never shown, never written). universe_id is the experience's universe id; store the data store's name; scope its scope (omitted: the default scope); out_dir an absolute folder that does not exist yet or is empty. Every key is listed first (GET /cloud/v2/universes/{u}/data-stores/{store}[/scopes/{scope}]/entries, every page of 256; empty pages with a token are followed), and when the store holds more than max_keys keys (1-10000, default 1000) it is refused (refusedRule cap) before any value is read and nothing is written. Then each entry is read (GET .../entries/{key}) and written as entries/<n>_<key>.json holding id, value, revisionId, createTime, revisionCreateTime, state, etag, users and attributes; manifest.json lists universeId, store, scope, exportedAt and each entry's key, file, bytes, valueBytes (compact JSON) and sha256. The folder is written as <out_dir>.partial and renamed only when complete. Read back: every file is read again, its sha256 compared with the manifest's and its value with what Roblox answered (verified). A key deleted between the listing and its read is in skipped. A key without the store's scope answers refusedRule key-scope with the scope, whether the key holds it and covers the universe, and the Creator Hub step. A store with no keys fails (nothing to back up). Read only on Roblox's side: nothing there is changed."
    OC = _OC()
    if not _pos_int(universe_id):
        return _no("universe_id is the experience's universe id, a positive whole number")
    if not _name_ok(store, 50):
        return _no("store is the data store's name (1-50 characters, no leading or trailing space)")
    if scope is not None and not _name_ok(scope, 50):
        return _no("scope is the data store scope's name (1-50 characters), or omitted for the default scope")
    if not (_whole(max_keys) and 1 <= max_keys <= BACKUP_KEYS_MAX):
        return _no("max_keys is 1-%d" % BACKUP_KEYS_MAX)
    if not isinstance(out_dir, str) or not out_dir.strip() or not os.path.isabs(out_dir):
        return _no("out_dir is an absolute folder path")
    out_dir = os.path.normpath(out_dir)
    if os.path.exists(out_dir) and (not os.path.isdir(out_dir) or os.listdir(out_dir)):
        return _no("out_dir %s already holds files: a backup is written to a new or empty folder, never over one"
                   % out_dir, refusedRule="exists")
    partial = out_dir + ".partial"
    if os.path.exists(partial):
        return _no("%s exists (an earlier backup that did not finish): remove it first" % partial, refusedRule="exists")
    key, err = OC.read_key()
    if err:
        return err
    ids, fail = _list_keys(key, universe_id, store, scope, max_keys)
    if fail:
        return fail
    if len(ids) > max_keys:
        return {"ok": False, "ran": True, "refusedRule": "cap", "keysListed": len(ids), "maxKeys": max_keys,
                "error": "store %r holds more than %d keys (the listing passed the cap): nothing was read or written; "
                         "raise max_keys (up to %d) to back it up" % (store, max_keys, BACKUP_KEYS_MAX)}
    if not ids:
        return {"ok": False, "ran": True, "count": 0, "store": store,
                "error": "store %r lists no keys in %s: there is nothing to back up (a wrong store name or scope reads "
                         "the same)" % (store, "scope %r" % scope if scope else "the default scope")}
    rows, skipped, read_values = [], [], {}
    try:
        os.makedirs(os.path.join(partial, "entries"))
        for n, k in enumerate(ids):
            st, body = _read_entry(key, universe_id, store, scope, k)
            if st == 404:
                skipped.append(k)
                continue
            if st != 200 or not isinstance(body, dict):
                shutil.rmtree(partial, ignore_errors=True)
                return dict(_failed(st, body, universe_id, SCOPE_DS_READ, "GET the entry %r" % k), partial=None,
                            readBefore=len(rows))
            rec = {f: body.get(f) for f in ENTRY_FIELDS}
            rec["id"] = k
            data = (json.dumps(rec, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n").encode("utf-8")
            rel = "entries/%05d_%s.json" % (n, _NAME_SAFE.sub("_", k)[:60])
            with open(os.path.join(partial, rel), "wb") as f:
                f.write(data)
            read_values[k] = rec.get("value")
            rows.append({"key": k, "file": rel, "bytes": len(data), "valueBytes": _size(rec.get("value")),
                         "sha256": _sha(data), "revisionId": rec.get("revisionId")})
        manifest = {"tool": "rbx_datastore_backup", "format": 1, "universeId": universe_id, "store": store,
                    "scope": scope, "exportedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "count": len(rows), "skipped": skipped, "entries": rows}
        with open(os.path.join(partial, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=1)
        if os.path.isdir(out_dir):
            os.rmdir(out_dir)          # empty (checked above): the finished folder takes its place
        os.replace(partial, out_dir)
    except OSError as exc:
        shutil.rmtree(partial, ignore_errors=True)
        return {"ok": False, "ran": True, "error": "the backup could not be written: %s" % OC.exc_text(exc, key)}
    bad = []
    for r in rows:
        try:
            with open(os.path.join(out_dir, r["file"]), "rb") as f:
                data = f.read()
            same = _sha(data) == r["sha256"] and json.loads(data.decode("utf-8")).get("value") == read_values[r["key"]]
        except (OSError, ValueError):
            same = False
        if not same:
            bad.append(r["key"])
    if not rows:
        return {"ok": False, "ran": True, "folder": out_dir, "skipped": skipped,
                "error": "every listed key was gone when read: nothing was backed up"}
    big = max(rows, key=lambda r: r["valueBytes"])
    ans = {"ok": not bad, "ran": True, "verified": not bad, "folder": out_dir,
           "manifest": os.path.join(out_dir, "manifest.json"), "universeId": universe_id, "store": store, "scope": scope,
           "count": len(rows), "skipped": skipped, "totalBytes": sum(r["bytes"] for r in rows),
           "largest": {"key": big["key"], "valueBytes": big["valueBytes"],
                       "shareOfLimit": round(big["valueBytes"] / float(VALUE_LIMIT), 4)}}
    if bad:
        ans["error"] = "%d files did not read back with the manifest's sha256 and value: %s" % (len(bad), bad[:10])
    return ans


# ---------------------------------------------------------------- shapes of values
def _kind(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def _walk(v, path, seen, fields):
    """Record each path's kind once per entry (seen), collapsing arrays to [] and id-keyed maps to {id}."""
    k = _kind(v)
    f = fields.setdefault(path, {"present": 0, "types": {}, "maxLength": None})
    if path not in seen:
        seen.add(path)
        f["present"] += 1
    f["types"][k] = f["types"].get(k, 0) + 1
    if k in ("string", "array"):
        f["maxLength"] = max(f["maxLength"] or 0, len(v))
    if k == "array":
        for x in v:
            _walk(x, path + "[]", seen, fields)
    elif k == "object":
        idmap = len(v) > 0 and all(isinstance(x, str) and x.isdigit() for x in v)
        if idmap:
            f["idKeyed"] = True
        for name, x in v.items():
            _walk(x, "%s.{id}" % path if idmap else "%s.%s" % (path, name), seen, fields)


def shapes(entries):
    """{fields, sizes, outliers} over [(key, value)]. Names keys and shapes only, never a value."""
    fields, sizes, top = {}, [], {}
    for k, v in entries:
        seen = set()
        _walk(v, "$", seen, fields)
        sizes.append((k, _size(v)))
        top.setdefault(_kind(v), []).append(k)
    n = len(entries)
    rows = []
    for p in sorted(fields):
        f = fields[p]
        row = {"path": p, "present": f["present"], "share": round(f["present"] / float(n), 3), "types": f["types"]}
        if len([t for t in f["types"] if t != "null"]) > 1:
            row["variant"] = True
        if "null" in f["types"]:
            row["nullable"] = True
        if f["maxLength"] is not None:
            row["maxLength"] = f["maxLength"]
        if f.get("idKeyed"):
            row["idKeyed"] = True
        rows.append(row)
    vals = sorted(s for _k, s in sizes)
    med = vals[len(vals) // 2]
    p95 = vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))]
    largest = sorted(sizes, key=lambda x: -x[1])[:5]
    big = [{"key": k, "bytes": s, "shareOfLimit": round(s / float(VALUE_LIMIT), 4),
            "why": "over half the 4 MB limit" if s > VALUE_LIMIT / 2 else "over 4x the median size"}
           for k, s in sizes if s > VALUE_LIMIT / 2 or (n >= 4 and s > 4 * max(med, 1))]
    # shape outliers: a value whose top-level kind is not the common one, or that lacks a field 90% of values hold
    common = max(top, key=lambda t: len(top[t]))
    odd = [{"key": k, "why": "its value is %s where %d of %d are %s" % (t, len(top[common]), n, common)}
           for t, ks in top.items() if t != common for k in ks]
    objs = len(top.get("object", []))
    usual = [r["path"] for r in rows if r["path"].count(".") == 1 and "[]" not in r["path"] and "{id}" not in r["path"]
             and objs and 0.9 <= r["present"] / float(objs) < 1]
    if usual and objs >= 5:
        for k, v in entries:
            if isinstance(v, dict):
                miss = [p for p in usual if p[2:] not in v]
                if miss:
                    odd.append({"key": k, "why": "lacks %s, which at least 90%% of the values hold" % ", ".join(miss)})
    return {"fields": rows, "variants": [r["path"] for r in rows if r.get("variant")],
            "optional": [r["path"] for r in rows if r["share"] < 1 and r["path"].count(".") == 1],
            "sizes": {"min": vals[0], "median": med, "p95": p95, "max": vals[-1], "limitBytes": VALUE_LIMIT,
                      "maxShareOfLimit": round(vals[-1] / float(VALUE_LIMIT), 4),
                      "largest": [{"key": k, "bytes": s} for k, s in largest]},
            "sizeOutliers": big, "shapeOutliers": odd[:50], "topLevel": {t: len(ks) for t, ks in top.items()}}


def _from_backup(folder):
    """([(key, value)], manifest, None) or (None, None, failure): a backup folder, every file's sha256 checked."""
    mpath = os.path.join(folder, "manifest.json")
    try:
        with open(mpath, "r", encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError) as exc:
        return None, None, _no("backup %s has no readable manifest.json (%s): it is a folder rbx_datastore_backup wrote"
                               % (folder, getattr(exc, "strerror", None) or exc))
    if not isinstance(man, dict) or man.get("tool") != "rbx_datastore_backup" or not isinstance(man.get("entries"), list):
        return None, None, _no("%s is not an rbx_datastore_backup manifest" % mpath)
    out, bad = [], []
    root = os.path.realpath(folder)
    for r in man["entries"]:
        rel = r.get("file") if isinstance(r, dict) else None
        p = os.path.realpath(os.path.join(folder, rel)) if isinstance(rel, str) else None
        if not p or not p.startswith(root + os.sep):
            bad.append(str(rel))
            continue
        try:
            with open(p, "rb") as f:
                data = f.read()
            rec = json.loads(data.decode("utf-8"))
        except (OSError, ValueError):
            bad.append(rel)
            continue
        if _sha(data) != r.get("sha256") or not isinstance(rec, dict):
            bad.append(rel)
            continue
        out.append((str(r.get("key")), rec.get("value")))
    if bad:
        return None, None, {"ok": False, "ran": True, "badFiles": bad[:20],
                            "error": "%d backup files are missing, unreadable or do not match the manifest's sha256: the "
                                     "backup was changed after it was written" % len(bad)}
    return out, man, None


@_tool
def rbx_datastore_schema(universe_id: int = None, store: str = None, scope: str = None, sample: int = 100,
                         backup: str = None) -> dict:
    "Roblox: the shapes a data store's values hold, inferred across its keys - for planning a save-format change or a migration. Live: universe_id and store (scope optional, as rbx_datastore_backup) read the first sample keys (1-1000, default 100) of the store's listing with the person's own key (never shown) and each one's value. Offline: backup, the folder rbx_datastore_backup wrote; its manifest's sha256 of every file is checked first and a changed file fails. Give one of the two. Answers fields (every path in the values: $ the value, $.name a field, $.list[] an array's items, $.map.{id} the values of a table keyed by numbers such as user ids; each with present, share of the values holding it, types counted - null, boolean, integer, number, string, array, object - variant when more than one non-null type, nullable, maxLength of strings and arrays, idKeyed), variants and optional (top-level fields not in every value), sizes (min, median, p95, max of each value as compact JSON bytes against Roblox's 4 MB value limit, limitBytes 4194304, maxShareOfLimit and the five largest keys), sizeOutliers (over half the limit, or over 4x the median), shapeOutliers (a value of another top-level type, or one lacking a field at least 90% hold) and topLevel. Names keys and shapes only: no value is in the answer. More than 300 paths are cut (truncated). Nothing sampled fails. A key without the store's scope answers refusedRule key-scope with the Creator Hub step. A read: nothing is changed."
    OC = _OC()
    if (backup is None) == (universe_id is None and store is None):
        return _no("give universe_id and store (a live sample) or backup (an rbx_datastore_backup folder), one of them")
    if not (_whole(sample) and 1 <= sample <= 1000):
        return _no("sample is 1-1000")
    if backup is not None:
        if not isinstance(backup, str) or not os.path.isdir(backup):
            return _no("backup is the folder rbx_datastore_backup wrote")
        entries, man, fail = _from_backup(backup)
        if fail:
            return fail
        src = {"backup": backup, "universeId": man.get("universeId"), "store": man.get("store"),
               "scope": man.get("scope"), "exportedAt": man.get("exportedAt")}
    else:
        if not _pos_int(universe_id):
            return _no("universe_id is the experience's universe id, a positive whole number")
        if not _name_ok(store, 50):
            return _no("store is the data store's name (1-50 characters)")
        if scope is not None and not _name_ok(scope, 50):
            return _no("scope is the data store scope's name, or omitted for the default scope")
        key, err = OC.read_key()
        if err:
            return err
        ids, fail = _list_keys(key, universe_id, store, scope, sample)
        if fail:
            return fail
        entries = []
        for k in ids[:sample]:
            st, body = _read_entry(key, universe_id, store, scope, k)
            if st == 404:
                continue
            if st != 200 or not isinstance(body, dict):
                return _failed(st, body, universe_id, SCOPE_DS_READ, "GET the entry %r" % k)
            entries.append((k, body.get("value")))
        src = {"universeId": universe_id, "store": store, "scope": scope, "listedMore": len(ids) > sample}
    if not entries:
        return dict(src, ok=False, ran=True, sampled=0,
                    error="no value was read (the store lists no keys, or the backup holds none): a schema of nothing "
                          "is not a clean schema")
    sh = shapes(entries)
    truncated = len(sh["fields"]) > SCHEMA_PATHS
    if truncated:
        sh["fields"] = sh["fields"][:SCHEMA_PATHS]
    return dict(src, ok=True, ran=True, sampled=len(entries), truncated=truncated, **sh)


# ---------------------------------------------------------------- ordered data stores
def _ordered_path(universe_id, store, scope, key=None):
    p = "/cloud/v2/universes/%d/ordered-data-stores/%s/scopes/%s/entries" % (universe_id, _q(store), _q(scope))
    return p + ("/%s" % _q(key) if key is not None else "")


def _entry_view(e):
    return {"id": e.get("id"), "value": e.get("value")} if isinstance(e, dict) else None


@_tool
def rbx_ordered_datastore(action: str, universe_id: int, store: str, scope: str = "global", key: str = None,
                          value: int = None, amount: int = None, descending: bool = True, min_value: int = None,
                          max_value: int = None, page_size: int = 50, page_token: str = None, confirm: bool = False,
                          dry_run: bool = True, allow_live_write: bool = False, allow_ids: list = None) -> dict:
    "Roblox Open Cloud: an experience's ordered data stores (the sorted stores leaderboards use) with the person's own key (never shown), Open Cloud v2: /cloud/v2/universes/{u}/ordered-data-stores/{store}/scopes/{scope}/entries[/{key}]. universe_id the experience; store the ordered store's name; scope its scope (default global); key the entry. Reads, free: action list - one page of entries sorted by value (descending true, the default, is highest first), min_value and max_value whole numbers bounding the values (Roblox's filter entry >= a && entry <= b), page_size 1-100 (default 50) and page_token from a previous page's nextPageToken; answers entries [{id, value}], count and nextPageToken (an empty page answers ok true, count 0, with a note). get: one key's {id, value}; a missing key answers notFound. Writes: set (value, a whole number; PATCH with allowMissing, so a missing key is made), increment (amount, a whole number; POST :increment, the entry read first, a missing one is 0) and remove (DELETE). A write is a dry run by default (the exact request, and the entry's value before); it is sent only with confirm true, dry_run false, allow_live_write true (a live game's data, decision 5), the MifBridge panel in full mode, the key holding universe.ordered-data-store.scope.entry:write over the universe, and the universe on the person's write-target list (roblox_write_targets.json) or in allow_ids (refusedRule write-target). It is sent once, never retried. Read back: set reads value, increment reads exactly before + amount (and the answer's value when it carries one), remove reads notFound; an increment that got no answer or a 5xx says landed yes, no or unknown (outcomeUnknown) from a read. A key without the scope answers refusedRule key-scope with the scope, whether the key holds it and covers the universe, and the Creator Hub step."
    OC = _OC()
    reads, writes = ("list", "get"), ("set", "increment", "remove")
    if action not in reads + writes:
        return _no("action is list, get, set, increment or remove")
    if not _pos_int(universe_id):
        return _no("universe_id is the experience's universe id, a positive whole number")
    if not _name_ok(store, 50) or not _name_ok(scope, 50):
        return _no("store and scope are names of 1-50 characters (scope default global)")
    if action != "list" and not _name_ok(key, 50):
        return _no("%s needs key, the entry's name (1-50 characters)" % action)
    if action == "set" and not _whole(value):
        return _no("set needs value, a whole number (an ordered store holds whole numbers)")
    if action == "increment" and not (_whole(amount) and amount != 0):
        return _no("increment needs amount, a whole number other than 0")
    if action == "list":
        if not (_whole(page_size) and 1 <= page_size <= ORDERED_PAGE):
            return _no("page_size is 1-%d" % ORDERED_PAGE)
        for n, v in (("min_value", min_value), ("max_value", max_value)):
            if v is not None and not _whole(v):
                return _no("%s is a whole number, or omitted" % n)
        if min_value is not None and max_value is not None and min_value > max_value:
            return _no("min_value is above max_value: no entry could match")
        if not isinstance(descending, bool) or (page_token is not None and not isinstance(page_token, str)):
            return _no("descending is true or false; page_token is the text a previous page answered")
    if not isinstance(confirm, bool) or not isinstance(dry_run, bool) or not isinstance(allow_live_write, bool):
        return _no("confirm, dry_run and allow_live_write are true or false")
    k, err = OC.read_key()
    if err:
        return err
    base = {"universeId": universe_id, "store": store, "scope": scope}
    if action == "list":
        flt = " && ".join(x for x in ("entry >= %d" % min_value if min_value is not None else None,
                                      "entry <= %d" % max_value if max_value is not None else None) if x)
        path = _ordered_path(universe_id, store, scope)
        st, body = _get(k, path, {"maxPageSize": page_size, "pageToken": page_token,
                                  "orderBy": "value desc" if descending else "value", "filter": flt or None})
        if st != 200 or not isinstance(body, dict):
            return dict(base, **_failed(st, body, universe_id, SCOPE_ORDERED_READ, "GET " + path))
        rows = [_entry_view(e) for e in body.get("orderedDataStoreEntries") or [] if isinstance(e, dict)]
        ans = dict(base, ok=True, ran=True, entries=rows, count=len(rows), nextPageToken=body.get("nextPageToken"),
                   order="descending" if descending else "ascending")
        if flt:
            ans["filter"] = flt
        if not rows:
            ans["note"] = "the page read and holds no entries%s" % (" in that range" if flt else
                                                                   " (a new or wrongly named store reads the same)")
        return ans
    path = _ordered_path(universe_id, store, scope, key)
    bst, before = _get(k, path)
    if action == "get":
        if bst == 404:
            return dict(base, ok=False, ran=True, notFound=True, key=key, status=404,
                        error="no entry %r in ordered store %r (scope %r)" % (key, store, scope))
        if bst != 200 or not isinstance(before, dict):
            return dict(base, **_failed(bst, before, universe_id, SCOPE_ORDERED_READ, "GET " + path))
        return dict(base, ok=True, ran=True, verified=True, entry=_entry_view(before))
    was = (before.get("value") if bst == 200 and isinstance(before, dict) else 0 if bst == 404 else None)
    if action == "set":
        req = {"method": "PATCH", "path": path + "?allowMissing=true", "body": {"value": value}}
    elif action == "increment":
        req = {"method": "POST", "path": path + ":increment", "body": {"amount": amount}}
    else:
        req = {"method": "DELETE", "path": path}
    out = dict(base, key=key, action=action, request=req, before={"status": bst, "value": was})
    stop, out = _gate(SCOPE_ORDERED_WRITE, universe_id, allow_ids, confirm, dry_run, out,
                      "this ordered data store %s" % action, live_data=allow_live_write)
    if stop is not None:
        return stop
    if action == "increment" and not isinstance(was, (int, float)):
        return dict(out, ok=False, ran=False, sent=False,
                    error="the entry's value before the increment did not read (%s: %s), so the increment could not be "
                          "proven: nothing was sent" % (bst, _message(before)))
    body = json.dumps(req["body"]).encode("utf-8") if "body" in req else None
    st, ans, _w = OC._call(req["method"], req["path"], k, body, "application/json" if body else None, timeout=60, tries=1)
    ans = OC.redact(ans, k)
    out.update(ran=True, sent=True, status=st, answer=ans)
    gst, got = _get(k, path)
    now = got.get("value") if gst == 200 and isinstance(got, dict) else None
    out["readBack"] = {"status": gst, "value": now}
    from mif_roblox import domain_anim_data as AD
    if action == "increment":
        want = was + amount
        if OC.outcome_unknown(st):
            landed = ("unknown" if now is None else "yes" if AD._loose_same(want, now)
                      else "no" if AD._loose_same(was, now) else "unknown")
            return dict(out, ok=False, outcomeUnknown=landed == "unknown", landed=landed, expected=want,
                        error="the increment answered %s and was sent once, not again; the entry reads %r against %r "
                              "before (%r after one increment): %s" % (
                                  st or "nothing", now, was, want, {"yes": "it landed once", "no": "it did not land",
                                                                   "unknown": "read it before sending again"}[landed]))
        answered = ans.get("value") if isinstance(ans, dict) else None
        good = (200 <= st < 300 and now is not None and AD._loose_same(want, now)
                and (answered is None or AD._loose_same(want, answered)))
        out["expected"] = want
    elif action == "set":
        good = 200 <= st < 300 and now is not None and AD._loose_same(value, now)
    else:
        good = 200 <= st < 300 and gst == 404
    if not 200 <= st < 300:
        return dict(_failed(st, ans, universe_id, SCOPE_ORDERED_WRITE, "%s %s" % (req["method"], req["path"])),
                    **{k2: v for k2, v in out.items() if k2 not in ("ok", "status", "error", "sent")}, sent=True)
    out.update(ok=good, verified=good)
    if not good:
        out["error"] = "the entry read back %s (status %s) after the %s" % (now, gst, action)
    return out


# ---------------------------------------------------------------- developer products
def _product_view(p):
    if not isinstance(p, dict):
        return None
    pi = p.get("priceInformation") if isinstance(p.get("priceInformation"), dict) else {}
    return {"productId": p.get("productId"), "name": p.get("name"), "description": p.get("description"),
            "isForSale": p.get("isForSale"), "price": pi.get("defaultPriceInRobux"),
            "iconImageAssetId": p.get("iconImageAssetId"), "isImmutable": p.get("isImmutable"),
            "isManagedPricingEnabled": p.get("isManagedPricingEnabled"), "created": p.get("createdTimestamp"),
            "updated": p.get("updatedTimestamp")}


def _all_products(key, universe_id):
    """(products, None) or (None, failure): every page of GET .../developer-products/creator."""
    path = (PRODUCTS % universe_id) + "/creator"
    out, token = [], None
    for _ in range(PRODUCT_PAGES):
        st, body = _get(key, path, {"pageSize": PRODUCT_PAGE, "pageToken": token})
        if st != 200 or not isinstance(body, dict) or not isinstance(body.get("developerProducts", []), list):
            return None, _failed(st, body, universe_id, SCOPE_PRODUCT_READ, "GET " + path)
        out += [p for p in body.get("developerProducts") or [] if isinstance(p, dict)]
        token = body.get("nextPageToken")
        if not token:
            return out, None
    return None, {"ok": False, "ran": True, "error": "more than %d pages of developer products: the list could not be "
                                                     "read to its end" % PRODUCT_PAGES}


def _product_get(key, universe_id, pid):
    path = (PRODUCTS % universe_id) + "/%d/creator" % pid
    st, body = _get(key, path)
    if st == 404:
        return {"ok": False, "ran": True, "notFound": True, "status": 404, "productId": pid,
                "error": "no developer product %d in universe %d: %s" % (pid, universe_id, _message(body))}
    if st != 200 or not isinstance(body, dict):
        return _failed(st, body, universe_id, SCOPE_PRODUCT_READ, "GET " + path)
    return {"ok": True, "ran": True, "verified": True, "universeId": universe_id, "product": _product_view(body)}


def _marker(universe_id, name):
    """The file a create claims before its POST (O_CREAT|O_EXCL), as rbx_game_pass's."""
    from mif_roblox import daemon as D
    d = os.path.join(D.home(), "developer_product_creates")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "%d_%s.json" % (universe_id, hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]))


@_tool
def rbx_developer_product(action: str, universe_id: int, product_id: int = None, name: str = None,
                          description: str = None, price: int = None, is_for_sale: bool = None, confirm: bool = False,
                          dry_run: bool = True, allow_ids: list = None) -> dict:
    "Roblox Open Cloud: an experience's developer products (the things a game sells again and again through MarketplaceService:PromptProductPurchase) with the person's own key (never shown), Roblox's Developer Products API (BETA). universe_id the experience. action list (free): every product (GET /developer-products/v2/universes/{u}/developer-products/creator, pages of 400) with productId, name, description, isForSale, price (priceInformation.defaultPriceInRobux), iconImageAssetId, isImmutable, isManagedPricingEnabled, created and updated; no products answers ok true, count 0, with a note. get (free): product_id's product; an unknown id answers notFound. create: one product named name (1-50 characters; description up to 1000, price optional, whole Robux above 0) that is NEVER on sale - isForSale false, no image - so no player can buy it until the person, or an update, puts it on sale; is_for_sale true on a create is refused. update: product_id's name, description, price and/or is_for_sale, only those given (PATCH .../developer-products/{id}, 204); the product is read before and after and ok needs every field given to read back equal (verified). A product on sale is bought by real players with real Robux, so update has the same gates as create. A create or an update is a dry run by default (the exact form it would send); it is sent only with confirm true and dry_run false, the MifBridge panel in full mode, the key holding developer-product:write over the universe, and the universe on the person's write-target list (roblox_write_targets.json) or in allow_ids (refusedRule write-target). A create is refused exists when a product of that name is listed; before its POST it claims a marker file for (universe, name), so a retry or a second caller never makes a second product (refusedRule already-sent); a definite refusal (a 4xx other than 408) removes the marker. Each is sent once, never retried. Read back: the new id's product by get - its name, price and isForSale false. A key without the scope answers refusedRule key-scope with the Creator Hub step."
    OC = _OC()
    if action not in ("list", "get", "create", "update"):
        return _no("action is list, get, create or update")
    if not _pos_int(universe_id):
        return _no("universe_id is the experience's universe id, a positive whole number")
    if action in ("get", "update") and not _pos_int(product_id):
        return _no("%s needs product_id, a positive whole number" % action)
    if name is not None and not (isinstance(name, str) and name.strip() and len(name) <= 50):
        return _no("name is 1-50 characters")
    if description is not None and not (isinstance(description, str) and len(description) <= 1000):
        return _no("description is text, up to 1000 characters")
    if price is not None and not _pos_int(price):
        return _no("price is a whole number of Robux above 0")
    if is_for_sale is not None and not isinstance(is_for_sale, bool):
        return _no("is_for_sale is true or false")
    if action == "create":
        if name is None:
            return _no("create needs name")
        if is_for_sale:
            return _no("a create makes a product that is not on sale; put it on sale afterwards with action update "
                       "is_for_sale true (gated the same way)", refusedRule="on-sale")
    if action == "update" and all(v is None for v in (name, description, price, is_for_sale)):
        return _no("update needs at least one of name, description, price, is_for_sale")
    if not isinstance(confirm, bool) or not isinstance(dry_run, bool):
        return _no("confirm and dry_run are true or false")
    key, err = OC.read_key()
    if err:
        return err
    if action == "get":
        return _product_get(key, universe_id, product_id)
    if action == "update":
        return _product_update(key, universe_id, product_id, name, description, price, is_for_sale, confirm, dry_run,
                               allow_ids)
    products, fail = _all_products(key, universe_id)
    if fail:
        return fail
    if action == "list":
        ans = {"ok": True, "ran": True, "verified": True, "universeId": universe_id, "count": len(products),
               "products": [_product_view(p) for p in products],
               "onSale": sum(1 for p in products if p.get("isForSale"))}
        if not products:
            ans["note"] = "universe %d has no developer products (the list read and is empty)" % universe_id
        return ans
    from mif_roblox import domain_store as S
    same = [p for p in products if p.get("name") == name]
    if same:
        return {"ok": False, "ran": True, "sent": False, "refusedRule": "exists", "product": _product_view(same[0]),
                "error": "universe %d already has a developer product named %r (id %s): nothing was sent" % (
                    universe_id, name, same[0].get("productId"))}
    fields = {"name": name, "isForSale": "false"}
    if description is not None:
        fields["description"] = description
    if price is not None:
        fields["price"] = str(price)
    marker = _marker(universe_id, name)
    out = {"universeId": universe_id, "request": {"method": "POST", "path": PRODUCTS % universe_id,
                                                  "contentType": "multipart/form-data", "fields": fields}}
    if os.path.exists(marker):
        return dict(out, ok=False, ran=False, sent=False, refusedRule="already-sent", marker=marker,
                    error="a create of %r on universe %d was already sent from this machine and no product of that "
                          "name is listed now: it may still be landing or it failed. Nothing was sent again; list the "
                          "products, and remove the marker only once you know" % (name, universe_id))
    stop, out = _gate(SCOPE_PRODUCT_WRITE, universe_id, allow_ids, confirm, dry_run, out, "this create")
    if stop is not None:
        return stop
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return dict(out, ok=False, ran=False, sent=False, refusedRule="already-sent", marker=marker,
                    error="another create of this name claimed the marker first: nothing was sent")
    os.write(fd, json.dumps({"universeId": universe_id, "name": name, "at": time.time()}).encode("utf-8"))
    os.close(fd)
    body, ctype = S._form(fields)
    st, ans, _w = OC._call("POST", PRODUCTS % universe_id, key, body, ctype, timeout=60, tries=1)
    ans = OC.redact(ans, key)
    out.update(ran=True, sent=True, status=st, answer=ans, marker=marker)
    pid = ans.get("productId") if isinstance(ans, dict) else None
    if st != 200 or not _pos_int(pid):
        unknown = not isinstance(st, int) or st in (0, 408) or st >= 500
        if isinstance(st, int) and 400 <= st < 500 and st != 408:
            try:
                os.remove(marker)
                out["markerRemoved"] = True
            except OSError as exc:
                out.update(markerRemoved=False, markerError=exc.strerror or str(exc))
        res = dict(out, ok=False, outcomeUnknown=unknown,
                   error="POST %s answered %s: %s. %s" % (
                       PRODUCTS % universe_id, st, _message(ans),
                       "Nothing was made; fix what it names and create again" if out.get("markerRemoved") else
                       "It is not sent again: list the products"))
        if st in (401, 403):
            res.update(refusedRule="key-scope", steps=scope_refusal(st, ans, universe_id, SCOPE_PRODUCT_WRITE,
                                                                    "the create")["steps"])
        return res
    back = _product_get(key, universe_id, pid)
    p = back.get("product") or {}
    good = (back.get("ok") is True and p.get("name") == name and p.get("isForSale") is False
            and (price is None or p.get("price") == price))
    out.update(ok=good, verified=good, productId=pid, readBack=p)
    if not good:
        out["error"] = "the new product %s read back %s (expected name %r, price %s, isForSale false)" % (
            pid, p or back.get("error"), name, price)
    return out


def _product_update(key, universe_id, pid, name, description, price, is_for_sale, confirm, dry_run, allow_ids):
    from mif_roblox import domain_store as S
    OC = _OC()
    before = _product_get(key, universe_id, pid)
    if not before.get("ok"):
        return dict(before, sent=False, error="the product could not be read before the change: %s" % before.get("error"))
    was = before["product"]
    want = {k: v for k, v in (("name", name), ("description", description), ("price", price),
                              ("isForSale", is_for_sale)) if v is not None}
    fields = {k: ("true" if v else "false") if isinstance(v, bool) else str(v) for k, v in want.items()}
    path = (PRODUCTS % universe_id) + "/%d" % pid
    out = {"universeId": universe_id, "productId": pid, "before": {k: was.get(k) for k in want},
           "request": {"method": "PATCH", "path": path, "contentType": "multipart/form-data", "fields": fields}}
    if was.get("isImmutable"):
        return dict(out, ok=False, ran=True, sent=False, refusedRule="immutable",
                    error="product %d reads isImmutable true (made as a commerce product): Roblox does not let it be "
                          "changed" % pid)
    stop, out = _gate(SCOPE_PRODUCT_WRITE, universe_id, allow_ids, confirm, dry_run, out, "this update")
    if stop is not None:
        return stop
    body, ctype = S._form(fields)
    st, ans, _w = OC._call("PATCH", path, key, body, ctype, timeout=60, tries=1)
    ans = OC.redact(ans, key)
    out.update(ran=True, sent=True, status=st, answer=ans)
    back = _product_get(key, universe_id, pid)
    p = back.get("product") or {}
    got = {k: p.get(k) for k in want}
    good = back.get("ok") is True and got == want
    out["readBack"] = got
    if st not in (200, 204):
        unknown = not isinstance(st, int) or st in (0, 408) or st >= 500
        res = dict(out, ok=False, outcomeUnknown=unknown and not good, landed=good,
                   error="PATCH %s answered %s: %s; read back %s" % (path, st, _message(ans), got))
        if st in (401, 403):
            res.update(refusedRule="key-scope", steps=scope_refusal(st, ans, universe_id, SCOPE_PRODUCT_WRITE,
                                                                    "the update")["steps"])
        return res
    out.update(ok=good, verified=good)
    if not good:
        out["error"] = "the product read back %s after the PATCH (expected %s)" % (got, want)
    return out


# ---------------------------------------------------------------- a generic GET by cataloged route
# name: (path template, {path parameter: int or str}, allowed query names, scope or None, what it reads). Only routes
# measured on the test universe (RB3200-RB3202). Secrets are left out on purpose: opencloud.secret_names reads their
# names only, and a generic GET would answer more.
ROUTES = {
    "universe": ("/cloud/v2/universes/{universe_id}", {"universe_id": int}, (), None,
                 "an experience's settings (displayName, visibility, devices, rootPlace)"),
    "place": ("/cloud/v2/universes/{universe_id}/places/{place_id}", {"universe_id": int, "place_id": int}, (), None,
              "a place's settings (displayName, description, serverSize, root)"),
    "data_stores": ("/cloud/v2/universes/{universe_id}/data-stores", {"universe_id": int},
                    ("maxPageSize", "pageToken", "filter", "showDeleted"), ("universe-datastores.control", "list"),
                    "the experience's standard data stores"),
    "data_store_entries": ("/cloud/v2/universes/{universe_id}/data-stores/{data_store}/entries",
                           {"universe_id": int, "data_store": str}, ("maxPageSize", "pageToken", "filter", "showDeleted"),
                           ("universe-datastores.objects", "list"), "one store's keys"),
    "data_store_entry": ("/cloud/v2/universes/{universe_id}/data-stores/{data_store}/entries/{entry}",
                         {"universe_id": int, "data_store": str, "entry": str}, (),
                         ("universe-datastores.objects", "read"), "one entry and its value"),
    "ordered_entries": ("/cloud/v2/universes/{universe_id}/ordered-data-stores/{ordered_store}/scopes/{scope}/entries",
                        {"universe_id": int, "ordered_store": str, "scope": str},
                        ("maxPageSize", "pageToken", "orderBy", "filter"), SCOPE_ORDERED_READ,
                        "one ordered store's entries, sorted"),
    "ordered_entry": ("/cloud/v2/universes/{universe_id}/ordered-data-stores/{ordered_store}/scopes/{scope}/entries/"
                      "{entry}", {"universe_id": int, "ordered_store": str, "scope": str, "entry": str}, (),
                      SCOPE_ORDERED_READ, "one ordered entry"),
    "developer_products": ("/developer-products/v2/universes/{universe_id}/developer-products/creator",
                           {"universe_id": int}, ("pageSize", "pageToken", "isForSale"), SCOPE_PRODUCT_READ,
                           "the experience's developer products"),
    "developer_product": ("/developer-products/v2/universes/{universe_id}/developer-products/{product_id}/creator",
                          {"universe_id": int, "product_id": int}, (), SCOPE_PRODUCT_READ, "one developer product"),
    "game_passes": ("/game-passes/v1/universes/{universe_id}/game-passes/creator", {"universe_id": int},
                    ("pageSize", "pageToken"), ("game-pass", "read"), "the experience's game passes"),
    "game_pass": ("/game-passes/v1/universes/{universe_id}/game-passes/{game_pass_id}/creator",
                  {"universe_id": int, "game_pass_id": int}, (), ("game-pass", "read"), "one game pass"),
}


@_tool
def rbx_cloud_call(route: str, params: dict = None, query: dict = None, method: str = "GET") -> dict:
    "Roblox Open Cloud: one GET of a cataloged Open Cloud route with the person's own key (never shown, never in a URL) - the reads no typed tool answers, without hand-written requests. route is one of universe, place, data_stores, data_store_entries, data_store_entry, ordered_entries, ordered_entry, developer_products, developer_product, game_passes, game_pass (route list answers the catalog: each route's path template, its parameters, the query names it takes and the scope it needs); params the route's path parameters by name ({universe_id: 123, data_store: 'Coins'}; ids are positive whole numbers, names text, each URL-encoded); query the route's own query names only (such as maxPageSize, pageToken, filter, orderBy, pageSize, isForSale), each a string, number or true/false. method is GET; any other method is refused before anything is sent (refusedRule read-only): writes go through the typed, gated tools. Secrets are not in the catalog. A parameter or query value holding the key's text is refused without echoing it. Answers status, the path sent and body (redacted; over 262,144 characters it is cut and truncated is true). 404 answers notFound; 401 or 403 answers refusedRule key-scope with the route's scope, whether the key holds it and covers the universe, and the Creator Hub step. A read: nothing is changed."
    OC = _OC()
    if not isinstance(method, str) or method.upper() != "GET":
        return _no("rbx_cloud_call sends GET only; %r is refused: writes go through the typed tools, which are gated "
                   "and read back" % (method,), refusedRule="read-only")
    if route == "list":
        return {"ok": True, "ran": False, "routes": {n: {"path": r[0], "params": {p: t.__name__ for p, t in r[1].items()},
                                                         "query": list(r[2]),
                                                         "scope": "%s:%s" % r[3] if r[3] else None, "reads": r[4]}
                                                     for n, r in ROUTES.items()}}
    if route not in ROUTES:
        return _no("route is one of %s (or list for the catalog)" % ", ".join(sorted(ROUTES)))
    tmpl, ptypes, qnames, scope, what = ROUTES[route]
    params = params or {}
    query = query or {}
    if not isinstance(params, dict) or not isinstance(query, dict):
        return _no("params and query are objects of name: value")
    extra = sorted(set(params) - set(ptypes))
    missing = sorted(set(ptypes) - set(params))
    if extra or missing:
        return _no("route %s takes params %s%s%s" % (route, ", ".join(ptypes), "; missing %s" % ", ".join(missing)
                                                     if missing else "", "; not taken: %s" % ", ".join(extra)
                                                     if extra else ""))
    for p, t in ptypes.items():
        v = params[p]
        if (t is int and not _pos_int(v)) or (t is str and not _name_ok(v, 200)):
            return _no("params.%s is %s" % (p, "a positive whole number" if t is int else "a name of 1-200 characters"))
    bad_q = sorted(set(query) - set(qnames))
    if bad_q:
        return _no("route %s takes query %s; not taken: %s" % (route, ", ".join(qnames) or "nothing", ", ".join(bad_q)))
    for n, v in query.items():
        if not (isinstance(v, (str, int, bool)) and (not isinstance(v, str) or len(v) <= 1000)):
            return _no("query.%s is a string, a number or true/false" % n)
    key, err = OC.read_key()
    if err:
        return err
    if any(key in str(v) for v in list(params.values()) + list(query.values())):
        return _no("a parameter or query value holds the key's text: refused, and nothing was sent (the key goes in "
                   "the header only)", refusedRule="key-in-request")
    path = tmpl
    for p, t in ptypes.items():
        path = path.replace("{%s}" % p, str(params[p]) if t is int else _q(params[p]))
    q = {n: ("true" if v else "false") if isinstance(v, bool) else v for n, v in query.items()}
    st, body = _get(key, path, q)
    sent = path + ("?" + urllib.parse.urlencode(q) if q else "")
    uid = params.get("universe_id")
    if st == 404:
        return {"ok": False, "ran": True, "notFound": True, "status": 404, "route": route, "path": sent,
                "body": body, "error": "%s answered 404: %s" % (route, _message(body))}
    if st in (401, 403):
        if scope is None:
            return {"ok": False, "ran": True, "status": st, "route": route, "path": sent, "refusedRule": "key-scope",
                    "error": "%s answered %s: %s" % (route, st, _message(body))}
        return dict(scope_refusal(st, body, uid, scope, "GET " + sent), route=route, path=sent)
    text = json.dumps(body, ensure_ascii=False, default=str)
    ans = {"ok": st == 200, "ran": True, "status": st, "route": route, "path": sent, "reads": what}
    if len(text) > CALL_BODY_MAX:
        ans.update(truncated=True, bodyText=text[:CALL_BODY_MAX])
    else:
        ans.update(truncated=False, body=body)
    if st != 200:
        ans["error"] = "%s answered %s: %s" % (route, st, _message(body))
    return OC.redact(ans, key)
