# Copyright 2026 Mifsopo. All Rights Reserved.
"""The Creator Store and Roblox's public web reads: search, asset details, inventories, ownership, experience facts.

    rbx_asset_search      the Creator Store searched by keyword and asset type, with creator, verified-only and free,
                          paid or USD price filters applied by Roblox and checked again on every row (toolbox API v2)
    rbx_asset_details     1-100 assets' public details: name, creator, type, created/updated, price, votes, favourites,
                          and for a model whether it holds scripts (toolbox item details; a non-store id falls back to
                          the public economy details, its scripts unknown)
    rbx_inventory_list    a user's public inventory of one asset type, paged; a private inventory answers private
    rbx_ownership_check   does a user own each of a list of assets, game passes, badges or bundles (is-owned)
    rbx_experience_info   an experience's public facts by universe or place id: visits, playing, favourites, votes...

All public reads through domain_anim_data._public: an Accept header only, no key and no cookie. Nothing is bought,
listed, inserted or uploaded, and no Studio is needed. Routes and limits measured live 2026-11-29 (RB3160-RB3166):

  RB3160 apis.roblox.com GET /toolbox-service/v2/assets:search?searchCategoryType=&query=&maxPageSize=&pageToken=
         answers whole rows (asset, creator with verified, creatorStoreProduct price, voting), so one call per page.
         searchCategoryType takes Model, Decal, Audio, MeshPart, Plugin, Video and FontFamily; Animation, Image, Mesh
         and Package answer 400 "The value 'X' is not valid.". maxPageSize above 50 still answers 50 rows. userId and
         groupId filter by creator (rows all user/<id> or group/<id>); minPriceCents / maxPriceCents filter by USD price
         (maxPriceCents=0 every row free, minPriceCents=1 every row paid, 100-300 rows at 2.99).
  RB3161 includeOnlyVerifiedCreators defaults to true: the same 50 rows with and without true; with false, a rare
         keyword's rows had 34 of 50 from unverified creators, with true none. The v1 route
         (/toolbox-service/v1/marketplace/{type}) ignores the price parameters and answers ids only.
  RB3162 GET /toolbox-service/v1/items/details?assetIds= answers hasScripts and scriptCount (models: Roblox's Sword 47433
         hasScripts true, scriptCount 2) with instanceCounts; 100 ids a call answered 200. An id the store does not list
         is left out, and a call whose every id is unlisted answers 404 (a hat, 1193534). economy.roblox.com GET
         /v2/assets/{id}/details reads those (name, type, creator, price in Robux), 404 for an unknown id.
         catalog.roblox.com GET /v1/favorites/assets/{id}/count answers a bare number, 400 for an unknown id.
  RB3163 inventory.roblox.com GET /v2/users/{u}/inventory/{assetTypeId}?limit=&sortOrder=&cursor= answers a visible
         inventory (builderman, 156); Roblox's own account (1) is private: 403 code 3 "Insufficient permission." and
         /v1/users/1/can-view-inventory {"canView": false}. Asset type ids 1 (Image), 4 (Mesh), 21 (Badge), 34
         (GamePass) and 73 (FontFamily) answer 400 "Invalid asset type Id.". A group inventory has no public route:
         /v2/groups/7/inventory/10 and /v1/groups/7/assets answer 404, itemconfiguration's creations 403 "Invalid
         authentication data provided" - declined.
  RB3164 inventory.roblox.com GET /v1/users/{u}/items/{Asset|GamePass|Badge|Bundle}/{id}/is-owned answers a bare true or
         false (156 owns asset 1193534: true; Sword 47433: false); a private inventory answers 403 code 11 "You don't
         have permissions to view the specified user's inventory."; an id that does not exist answers false (badge 1).
         badges.roblox.com's per-user lists need a cookie (401 "Authentication token is missing") - not used.
  RB3165 games.roblox.com GET /v1/games?universeIds= takes 1-50 ids (51 answers 400 "Too many universe IDs were
         requested.") and leaves an unknown id out; /v1/games/votes?universeIds= takes 1-100. apis.roblox.com GET
         /universes/v1/places/{p}/universe answers {"universeId": null} for an unknown place.
         games.roblox.com /v1/games/multiget-place-details needs a cookie (401) - not used.
  RB3166 the inventory API rate-limits fast (can-view-inventory answered 429 after about a dozen calls in a minute):
         a 429 is waited out twice (RETRY_WAIT seconds), then answered rateLimited.
NEVER RAISE.
"""
import functools
import time
import urllib.parse
from typing import Any

__all__ = []

SEARCH = "https://apis.roblox.com/toolbox-service/v2/assets:search"
DETAILS = "https://apis.roblox.com/toolbox-service/v1/items/details"
ECONOMY = "https://economy.roblox.com/v2/assets/%d/details"
FAVORITES = "https://catalog.roblox.com/v1/favorites/assets/%d/count"
INVENTORY = "https://inventory.roblox.com/v2/users/%d/inventory/%d"
CAN_VIEW = "https://inventory.roblox.com/v1/users/%d/can-view-inventory"
IS_OWNED = "https://inventory.roblox.com/v1/users/%d/items/%s/%d/is-owned"
GAMES = "https://games.roblox.com/v1/games"
VOTES = "https://games.roblox.com/v1/games/votes"
PLACE_UNIVERSE = "https://apis.roblox.com/universes/v1/places/%d/universe"

SEARCH_TYPES = ("Model", "Decal", "Audio", "MeshPart", "Plugin", "Video", "FontFamily")    # RB3160
SEARCH_PAGE = 50            # rows a search page answers at most (RB3160)
SEARCH_PAGES = 10
OWN_KINDS = {"asset": "Asset", "game_pass": "GamePass", "badge": "Badge", "bundle": "Bundle"}
RETRY_WAIT = 3.0            # seconds before a 429 is asked again (RB3166); a suite sets 0
RETRIES = 2
FAVORITES_MAX = 25          # favourite counts read one call each, for at most this many ids
ECONOMY_MAX = 25            # non-store ids read one call each from the economy details

# Asset type names by id: domain_looks' table (the content kinds an audit meets) and the avatar and other kinds an
# inventory holds (Roblox's AssetType enum).
_MORE_TYPES = {17: "Head", 18: "Face", 19: "Gear", 21: "Badge", 27: "Torso", 28: "RightArm", 29: "LeftArm",
               30: "LeftLeg", 31: "RightLeg", 32: "Package", 34: "GamePass", 41: "HairAccessory", 42: "FaceAccessory",
               43: "NeckAccessory", 44: "ShoulderAccessory", 45: "FrontAccessory", 46: "BackAccessory",
               47: "WaistAccessory", 48: "ClimbAnimation", 49: "DeathAnimation", 50: "FallAnimation",
               51: "IdleAnimation", 52: "JumpAnimation", 53: "RunAnimation", 54: "SwimAnimation", 55: "WalkAnimation",
               56: "PoseAnimation", 61: "EmoteAnimation", 64: "TShirtAccessory", 65: "ShirtAccessory",
               66: "PantsAccessory", 67: "JacketAccessory", 68: "SweaterAccessory", 69: "ShortsAccessory",
               70: "LeftShoeAccessory", 71: "RightShoeAccessory", 72: "DressSkirtAccessory", 73: "FontFamily",
               76: "EyebrowAccessory", 77: "EyelashAccessory", 78: "MoodAnimation", 79: "DynamicHead"}
NO_INVENTORY = (1, 4, 21, 34, 73)     # asset types the inventory route answers 400 for (RB3163)


def _T():
    from mif_roblox import tools as T
    return T


def _type_names():
    from mif_roblox import domain_looks as DL
    return {**DL.ASSET_TYPES, **_MORE_TYPES}


def _tool(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        _T()._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


def _get(url):
    """One public GET (no key, no cookie), a 429 waited out RETRIES times: (status, json or None, error or None)."""
    from mif_roblox import domain_anim_data as AD
    for i in range(RETRIES + 1):
        st, out, err = AD._public("GET", url)
        if st != 429 or i == RETRIES:
            return st, out, err
        time.sleep(RETRY_WAIT)
    return st, out, err


def _limited(st, err, **kw):
    """A failed read's answer, rateLimited when Roblox answered 429."""
    out = dict({"ok": False, "ran": True, "status": st, "error": err}, **kw)
    if st == 429:
        out.update(rateLimited=True, error="Roblox answered 429 (rate limited) after %d tries: wait a minute and ask "
                                           "again" % (RETRIES + 1))
    return out


def _pos_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _ids(v, name, cap):
    from mif_roblox import domain_cloud as C
    return C._ids(v, name, cap)


def _user(user):
    """A user name or id -> (user id, name or None, error or None)."""
    from mif_roblox import domain_anim_data as AD
    return AD._creator_id(user)


def _usd(product):
    """A creatorStoreProduct or fiatProduct's purchasePrice in USD, or None when it gives none."""
    q = ((product or {}).get("purchasePrice") or {}).get("quantity")
    if not isinstance(q, dict) or not isinstance(q.get("significand"), int) or not isinstance(q.get("exponent"), int):
        return None
    return round(q["significand"] * 10.0 ** q["exponent"], 2)


def _votes(v):
    v = v if isinstance(v, dict) else {}
    if not v.get("showVotes", True) and not v.get("voteCount"):
        return None
    return {"up": v.get("upVotes"), "down": v.get("downVotes"), "upPercent": v.get("upVotePercent")}


def _scripts(type_id, asset):
    """(hasScripts, scriptCount, scriptsKnown): a model's from the read; another type holds none it says; unknown when
    the read is silent."""
    counts = asset.get("instanceCounts") or (asset.get("modelTechnicalDetails") or {}).get("instanceCounts") or {}
    has = asset.get("hasScripts")
    n = asset.get("scriptCount", counts.get("script"))
    if type_id in (10, 32, 38) and isinstance(has, bool):        # Model, Package, Plugin
        return has, (n if isinstance(n, int) else (0 if has is False else None)), "read"
    if type_id in (10, 32, 38):
        return None, None, "unknown: the read did not say"
    return None, None, "not a model"


def _search_row(r, names):
    a, c = r.get("asset") or {}, r.get("creator") or {}
    tid = a.get("assetTypeId")
    has, n, known = _scripts(tid, a)
    price = _usd(r.get("creatorStoreProduct"))
    who = str(c.get("creator") or "")
    row = {"id": a.get("id"), "name": a.get("name"), "assetType": names.get(tid, tid),
           "creator": {"id": c.get("userId") or c.get("groupId"), "name": c.get("name"),
                       "type": "group" if who.startswith("group/") else "user", "verified": c.get("verified")},
           "priceUsd": price, "free": None if price is None else price == 0, "votes": _votes(r.get("voting")),
           "hasScripts": has, "scriptCount": n, "scriptsKnown": known,
           "created": a.get("createTime"), "updated": a.get("updateTime"),
           "description": (a.get("description") or "")[:200]}
    for k in ("durationSeconds", "audioType", "artist", "title"):
        if k in a:
            row[k] = a[k]
    if a.get("categoryPath"):
        row["category"] = a["categoryPath"]
    return row


@_tool
def rbx_asset_search(keyword: str = None, asset_type: str = "Model", creator: Any = None, creator_type: str = "user",
                     verified_only: bool = True, free: bool = None, min_price_usd: float = None,
                     max_price_usd: float = None, limit: int = 30) -> dict:
    "Roblox: search the Creator Store - what Studio's Toolbox searches - through Roblox's public toolbox API (no key, no cookie; read only: nothing is bought, inserted or listed). keyword is the words to search (may be omitted when creator is given: that creator's store assets); asset_type is Model (default), Decal, Audio, MeshPart, Plugin, Video or FontFamily (the kinds the search takes; animations, images and meshes it refuses). creator is a user name or id, or with creator_type group a group id; verified_only (default true, as the Toolbox does) keeps verified creators only, false lets every creator in; free true keeps free assets, false paid ones; min_price_usd and max_price_usd keep a USD price range (the store sells in dollars). Every filter is applied by Roblox and checked again on each row: a row that is not the creator's, not verified when asked, or outside the price is dropped and counted under dropped. limit 1-200 rows (pages of 50, at most 10). Each row: id, name, assetType, creator (id, name, user or group, verified), priceUsd and free, votes (up, down, upPercent), hasScripts and scriptCount for a model or plugin (scriptsKnown says read, unknown or not a model), created, updated, description (cut at 200), category, and for audio durationSeconds, audioType, artist and title. Sound effects with a load check in Studio are rbx_sound_search. Nothing found fails: an empty answer is not a search that found nothing to worry about."
    if keyword is not None and (not isinstance(keyword, str) or not keyword.strip()):
        return _no("keyword is the words to search, or omitted with a creator")
    if keyword is None and creator is None:
        return _no("give keyword (words to search), creator (a creator's store assets), or both")
    if asset_type not in SEARCH_TYPES:
        return _no("asset_type is one of %s (the kinds Roblox's store search takes)" % ", ".join(SEARCH_TYPES))
    if creator_type not in ("user", "group"):
        return _no("creator_type is user or group")
    if not isinstance(verified_only, bool) or (free is not None and not isinstance(free, bool)):
        return _no("verified_only is true or false; free is true, false or omitted")
    for name, v in (("min_price_usd", min_price_usd), ("max_price_usd", max_price_usd)):
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
            return _no("%s is a price in US dollars, 0 or more" % name)
    if free is not None and (min_price_usd is not None or max_price_usd is not None):
        return _no("free and a price range both choose by price: pass one")
    if min_price_usd is not None and max_price_usd is not None and min_price_usd > max_price_usd:
        return _no("min_price_usd is above max_price_usd")
    if not (isinstance(limit, int) and not isinstance(limit, bool) and 1 <= limit <= 200):
        return _no("limit is a whole number 1-200")
    q = {"searchCategoryType": asset_type, "maxPageSize": min(SEARCH_PAGE, limit),
         "includeOnlyVerifiedCreators": "true" if verified_only else "false"}
    if keyword is not None:
        q["query"] = keyword.strip()
    out = {"route": "public toolbox API, no key or cookie (apis.roblox.com/toolbox-service/v2/assets:search)",
           "readOnly": True, "assetType": asset_type, "keyword": keyword.strip() if keyword else None,
           "verifiedOnly": verified_only}
    cid = None
    if creator is not None:
        if creator_type == "group":
            if not _pos_int(creator):
                return _no("a group creator is its numeric group id")
            cid, cname = creator, None
            q["groupId"] = cid
        else:
            cid, cname, err = _user(creator)
            if err:
                return _no(err)
            q["userId"] = cid
        out["creator"] = {"id": cid, "name": cname or (creator if isinstance(creator, str) else None), "type": creator_type}
    lo = 0 if free is False else min_price_usd
    hi = 0 if free is True else max_price_usd
    if free is False:
        q["minPriceCents"] = 1
    elif lo is not None:
        q["minPriceCents"] = int(round(lo * 100))
    if hi is not None:
        q["maxPriceCents"] = int(round(hi * 100))
    names = _type_names()
    rows, seen, token, total, pages = [], set(), None, None, 0
    dropped = {"notCreator": 0, "unverified": 0, "price": 0}
    while len(rows) < limit and pages < SEARCH_PAGES:
        url = SEARCH + "?" + urllib.parse.urlencode(dict(q, **({"pageToken": token} if token else {})))
        st, page, err = _get(url)
        pages += 1
        if err:
            return _limited(st, "the store search failed: %s" % err, **out)
        page = page if isinstance(page, dict) else {}
        total = page.get("totalResults") if total is None else total
        got = [r for r in page.get("creatorStoreAssets") or [] if isinstance(r, dict)]
        for r in got:
            row = _search_row(r, names)
            if not _pos_int(row["id"]) or row["id"] in seen:
                continue
            seen.add(row["id"])
            if cid is not None and (row["creator"]["id"] != cid or row["creator"]["type"] != creator_type):
                dropped["notCreator"] += 1
                continue
            if verified_only and row["creator"]["verified"] is not True:
                dropped["unverified"] += 1
                continue
            p = row["priceUsd"]
            if (free is False and not (p is not None and p > 0)) or (
                    lo is not None and not (p is not None and p >= lo - 1e-9)) or (
                    hi is not None and not (p is not None and p <= hi + 1e-9)):
                dropped["price"] += 1
                continue
            rows.append(row)
        token = page.get("nextPageToken")
        if not token or not got:
            break
    rows = rows[:limit]
    if cid is not None and not out["creator"]["name"] and rows:
        out["creator"]["name"] = rows[0]["creator"]["name"]
    out.update(count=len(rows), assets=rows, pages=pages, totalResults=total,
               dropped={k: v for k, v in dropped.items() if v})
    if not rows:
        return dict(out, ok=False, ran=True, error="no %s matched%s: nothing found is not an answer to build on - try other "
                                                    "words, another type or fewer filters"
                                                    % (asset_type, " %r" % keyword.strip() if keyword else ""))
    return dict(out, ok=True, ran=True)


def _detail_row(d, names):
    a, c = d.get("asset") or {}, d.get("creator") or {}
    fiat = d.get("fiatProduct") or {}
    tid = a.get("typeId")
    has, n, known = _scripts(tid, a)
    price = _usd(fiat)
    tech = a.get("modelTechnicalDetails") or {}
    row = {"id": a.get("id"), "name": a.get("name"), "assetType": names.get(tid, tid), "assetTypeId": tid,
           "source": "creator store",
           "creator": {"id": c.get("id"), "name": c.get("name"), "type": {1: "user", 2: "group"}.get(c.get("type"),
                                                                                                    c.get("type")),
                       "verified": c.get("isVerifiedCreator")},
           "created": a.get("createdUtc"), "updated": a.get("updatedUtc"),
           "free": fiat.get("isFree") if isinstance(fiat.get("isFree"), bool) else (None if price is None else price == 0),
           "priceUsd": price, "published": fiat.get("published"), "purchasable": fiat.get("purchasable"),
           "votes": _votes(d.get("voting")), "hasScripts": has, "scriptCount": n, "scriptsKnown": known,
           "description": (a.get("description") or "")[:300], "endorsed": a.get("isEndorsed")}
    if tech.get("instanceCounts"):
        row["instanceCounts"] = tech["instanceCounts"]
    if (tech.get("objectMeshSummary") or {}).get("triangles") is not None:
        row["triangles"] = tech["objectMeshSummary"]["triangles"]
    if a.get("categoryPath"):
        row["category"] = a["categoryPath"]
    if tid == 3 and a.get("duration") is not None:
        row["durationSeconds"] = a.get("duration")
    return row


def _economy_row(i, rec, names):
    c = rec.get("Creator") or {}
    tid = rec.get("AssetTypeId")
    _h, _n, known = _scripts(tid, {})
    return {"id": i, "name": rec.get("Name"), "assetType": names.get(tid, tid), "assetTypeId": tid,
            "source": "economy (not listed on the Creator Store)",
            "creator": {"id": c.get("CreatorTargetId") or c.get("Id"), "name": c.get("Name"),
                        "type": str(c.get("CreatorType") or "").lower() or None, "verified": c.get("HasVerifiedBadge")},
            "created": rec.get("Created"), "updated": rec.get("Updated"), "priceInRobux": rec.get("PriceInRobux"),
            "isForSale": rec.get("IsForSale"), "isLimited": rec.get("IsLimited") or rec.get("IsLimitedUnique"),
            "isPublicDomain": rec.get("IsPublicDomain"), "hasScripts": None, "scriptCount": None,
            "scriptsKnown": known if known == "not a model" else "unknown: the economy details do not say",
            "votes": None, "description": (rec.get("Description") or "")[:300]}


@_tool
def rbx_asset_details(asset_ids: list, favorites: bool = True) -> dict:
    "Roblox: one or more assets' public details - before anyone decides to use them - from Roblox's public reads (no key, no cookie; nothing is bought or inserted): the Creator Store's item details (apis.roblox.com toolbox-service, 50 ids a call), and for an id the store does not list, the economy details (economy.roblox.com, up to 25 such ids). asset_ids is 1-100 asset ids. Each row: id, name, assetType and assetTypeId, source (creator store, or economy for an asset not listed there), creator (id, name, user or group, verified), created, updated, free and priceUsd with published and purchasable for a store asset (priceInRobux, isForSale and isLimited for an economy one), votes (up, down, upPercent), and for a model, package or plugin hasScripts and scriptCount with instanceCounts and triangles - scriptsKnown says read, unknown (the read did not say: never taken as none) or not a model; description cut at 300. favorites true (default) adds each id's favourite count (catalog.roblox.com, one call each, the first 25 ids). notFound lists ids neither read knows. ok false when no id was found or a read failed (its status named; rateLimited after a 429 waited out twice). A read: nothing is changed."
    ids, why = _ids(asset_ids, "asset_ids", 100)
    if ids is None:
        return _no(why)
    if not isinstance(favorites, bool):
        return _no("favorites is true or false")
    names = _type_names()
    rows = {}
    for k in range(0, len(ids), 50):
        chunk = ids[k:k + 50]
        st, out, err = _get("%s?assetIds=%s" % (DETAILS, ",".join(str(x) for x in chunk)))
        if st == 404:            # every id of the call is unlisted (RB3162)
            continue
        if err:
            return _limited(st, "the store details read failed: %s" % err, assets=list(rows.values()))
        for d in (out or {}).get("data") or [] if isinstance(out, dict) else []:
            row = _detail_row(d, names) if isinstance(d, dict) else None
            if row and _pos_int(row["id"]):
                rows[row["id"]] = row
    rest = [i for i in ids if i not in rows]
    not_found, skipped = [], rest[ECONOMY_MAX:]
    for i in rest[:ECONOMY_MAX]:
        st, rec, err = _get(ECONOMY % i)
        if st in (400, 404):
            not_found.append(i)
            continue
        if err:
            return _limited(st, "the economy details read of %d failed: %s" % (i, err), assets=list(rows.values()))
        rows[i] = _economy_row(i, rec if isinstance(rec, dict) else {}, names)
    fav_note = None
    if favorites:
        for i in [x for x in ids if x in rows][:FAVORITES_MAX]:
            st, n, err = _get(FAVORITES % i)
            rows[i]["favorites"] = n if st == 200 and isinstance(n, int) and not isinstance(n, bool) else None
            if err and st == 429:
                fav_note = "favourite counts stopped at a 429 (rate limited); the rest are null"
                break
    found = [rows[i] for i in ids if i in rows]
    ans = {"ok": bool(found), "ran": True, "count": len(found), "assets": found, "notFound": not_found,
           "withScripts": [r["id"] for r in found if r.get("hasScripts") is True],
           "scriptsUnknown": [r["id"] for r in found if str(r.get("scriptsKnown", "")).startswith("unknown")]}
    if skipped:
        ans["notRead"] = skipped
        ans["note"] = "more than %d ids are not on the Creator Store; the rest are in notRead" % ECONOMY_MAX
    if fav_note:
        ans["favoritesNote"] = fav_note
    if not found:
        ans["error"] = "no asset was found for %s" % ", ".join(str(x) for x in not_found[:20])
    return ans


def _inventory_type(asset_type):
    names = _type_names()
    if _pos_int(asset_type):
        return asset_type, names.get(asset_type, str(asset_type))
    if isinstance(asset_type, str):
        hit = next((i for i, n in names.items() if n.lower() == asset_type.strip().lower()), None)
        if hit is not None:
            return hit, names[hit]
    return None, None


@_tool
def rbx_inventory_list(user: Any, asset_type: Any = "Model", limit: int = 100, sort_order: str = "Desc") -> dict:
    "Roblox: a user's inventory of one asset type, from Roblox's public inventory API (no key, no cookie: inventory.roblox.com GET /v2/users/{id}/inventory/{assetTypeId}, pages of 100 by cursor) - only while the user lets others see it. user is a user name or id; asset_type is a type name (Model, Decal, Audio, Plugin, MeshPart, Animation, Place, Hat, Shirt, Pants, Face, Gear, HairAccessory... as Roblox's AssetType names them) or its number; limit 1-1000 rows; sort_order Desc (newest first, default) or Asc. Each row: assetId, name, created, updated, and for a collectible its serialNumber and collectibleItemId. A private inventory answers ok false, private true with Roblox's own words (and canView from can-view-inventory) - never an empty list; an empty visible inventory answers ok true, count 0 with a note. Image, Mesh, Badge, GamePass and FontFamily are not listed by type (Roblox answers 400): a badge or pass is rbx_ownership_check. A group's inventory has no public route (measured: Roblox answers 404 or asks for a sign-in), so a group's public store assets are rbx_asset_search with creator_type group. truncated when more rows were there. A read: nothing is changed."
    tid, tname = _inventory_type(asset_type)
    if tid is None:
        return _no("asset_type is an asset type name such as Model, Decal, Hat or Shirt, or its number")
    if tid in NO_INVENTORY:
        return _no("Roblox does not list %s by type in an inventory (it answers 400)%s" % (
            tname, ": ask rbx_ownership_check whether the user owns one" if tid in (21, 34) else ""))
    if not (isinstance(limit, int) and not isinstance(limit, bool) and 1 <= limit <= 1000):
        return _no("limit is a whole number 1-1000")
    if sort_order not in ("Desc", "Asc"):
        return _no("sort_order is Desc (newest first) or Asc")
    uid, uname, err = _user(user)
    if err:
        return _no(err)
    out = {"user": {"id": uid, "name": uname or (user if isinstance(user, str) and not user.strip().isdigit() else None)},
           "assetType": tname, "assetTypeId": tid, "route": "public inventory API, no key or cookie"}
    rows, cursor, truncated = [], None, False
    while True:
        q = {"limit": 100, "sortOrder": sort_order}
        if cursor:
            q["cursor"] = cursor
        st, page, err = _get((INVENTORY % (uid, tid)) + "?" + urllib.parse.urlencode(q))
        if st == 403 and not rows:
            msg = "; ".join(str(e.get("message")) for e in (page or {}).get("errors") or [] if isinstance(e, dict)) \
                if isinstance(page, dict) else ""
            cst, cv, _e = _get(CAN_VIEW % uid)
            return dict(out, ok=False, ran=True, private=True, status=403, roblox=msg or None,
                        canView=(cv or {}).get("canView") if cst == 200 and isinstance(cv, dict) else None,
                        error="user %d's inventory is private (Roblox answered 403%s): it cannot be listed without "
                              "their sign-in" % (uid, ": " + msg if msg else ""))
        if st in (400, 404) and not rows:
            return dict(out, ok=False, ran=True, status=st, notFound=st == 404,
                        error="the inventory read answered %s: %s" % (st, err))
        if err:
            return _limited(st, "the inventory read failed: %s" % err, **dict(out, items=rows))
        page = page if isinstance(page, dict) else {}
        for r in page.get("data") or []:
            if not isinstance(r, dict):
                continue
            row = {"assetId": r.get("assetId"), "name": r.get("assetName", r.get("name")), "created": r.get("created"),
                   "updated": r.get("updated")}
            if r.get("serialNumber") is not None or r.get("collectibleItemId"):
                row.update(serialNumber=r.get("serialNumber"), collectibleItemId=r.get("collectibleItemId"))
            rows.append(row)
        cursor = page.get("nextPageCursor")
        if len(rows) >= limit:
            truncated = bool(cursor) or len(rows) > limit
            break
        if not cursor or not page.get("data"):
            break
    rows = rows[:limit]
    ans = dict(out, ok=True, ran=True, private=False, count=len(rows), items=rows, truncated=truncated)
    if not rows:
        ans["note"] = "user %d's inventory is visible and holds no %s" % (uid, tname)
    return ans


@_tool
def rbx_ownership_check(user: Any, items: list) -> dict:
    "Roblox: does a user own each of these assets, game passes, badges or bundles - a pass-grant test's ground truth - from Roblox's public inventory API (no key, no cookie: inventory.roblox.com GET /v1/users/{id}/items/{Asset|GamePass|Badge|Bundle}/{id}/is-owned), only while the user lets others see their inventory. user is a user name or id; items is a list of 1-50 {kind: asset, game_pass, badge or bundle, id}. Each row: kind, id, owned (true or false as Roblox answers, or null) and, when null, why. A private inventory makes every row unknown: ok false, private true, never read as not owned. Roblox answers false for an id that does not exist too, so a false is only as good as the id (rbx_badge_info and rbx_product_info read ids). owned and notOwned list the ids by kind. ok false when any row is unknown (private, rate limited after two waits, or a failed read). A read: nothing is changed or granted."
    if not isinstance(items, list) or not 1 <= len(items) <= 50:
        return _no("items is a list of 1-50 {kind, id}")
    for i, it in enumerate(items):
        if not isinstance(it, dict) or set(it) - {"kind", "id"} or it.get("kind") not in OWN_KINDS or not _pos_int(it.get("id")):
            return _no("items[%d] is {kind: asset, game_pass, badge or bundle, id: a positive id}" % i)
    uid, uname, err = _user(user)
    if err:
        return _no(err)
    rows, private = [], False
    for it in items:
        row = {"kind": it["kind"], "id": it["id"], "owned": None}
        if private:
            row["why"] = "the inventory is private"
            rows.append(row)
            continue
        st, val, err = _get(IS_OWNED % (uid, OWN_KINDS[it["kind"]], it["id"]))
        if st == 200 and isinstance(val, bool):
            row["owned"] = val
        elif st == 403:
            private = True
            row["why"] = "the inventory is private"
        elif st == 429:
            row.update(why="rate limited (429) after %d tries" % (RETRIES + 1), status=429)
        else:
            row.update(why="the read answered %s: %s" % (st, err or "not true or false"), status=st)
        rows.append(row)
    unknown = [r for r in rows if r["owned"] is None]
    ans = {"ok": not unknown, "ran": True, "user": {"id": uid, "name": uname}, "items": rows, "private": private,
           "owned": [{"kind": r["kind"], "id": r["id"]} for r in rows if r["owned"] is True],
           "notOwned": [{"kind": r["kind"], "id": r["id"]} for r in rows if r["owned"] is False],
           "unknown": len(unknown)}
    if private:
        ans["error"] = "user %d's inventory is private: ownership cannot be read without their sign-in" % uid
    elif unknown:
        ans["error"] = "%d of %d rows were not answered: %s" % (len(unknown), len(rows), unknown[0].get("why"))
    if any(r["owned"] is False for r in rows):
        ans["note"] = "Roblox answers false for an id that does not exist as well as for one not owned"
    return ans


def _game_row(g, votes):
    c = g.get("creator") or {}
    v = votes.get(g.get("id")) or {}
    up, down = v.get("upVotes"), v.get("downVotes")
    ratio = round(100.0 * up / (up + down), 1) if isinstance(up, int) and isinstance(down, int) and up + down else None
    return {"universeId": g.get("id"), "rootPlaceId": g.get("rootPlaceId"), "name": g.get("name"),
            "description": (g.get("description") or "")[:300],
            "creator": {"id": c.get("id"), "name": c.get("name"), "type": str(c.get("type") or "").lower() or None,
                        "verified": c.get("hasVerifiedBadge")},
            "visits": g.get("visits"), "playing": g.get("playing"), "favorites": g.get("favoritedCount"),
            "upVotes": up, "downVotes": down, "likePercent": ratio, "maxPlayers": g.get("maxPlayers"),
            "created": g.get("created"), "updated": g.get("updated"), "genre": g.get("genre"),
            "genreL1": g.get("genre_l1"), "genreL2": g.get("genre_l2"), "price": g.get("price"),
            "copyingAllowed": g.get("copyingAllowed"), "privateServers": g.get("createVipServersAllowed"),
            "avatarType": g.get("universeAvatarType"), "studioAccessToApis": g.get("studioAccessToApisAllowed"),
            "url": ("https://www.roblox.com" + g["canonicalUrlPath"]) if g.get("canonicalUrlPath") else None}


@_tool
def rbx_experience_info(universe_ids: list = None, place_ids: list = None) -> dict:
    "Roblox: experiences' public facts - what their game pages show - from Roblox's public games API (no key, no cookie: games.roblox.com GET /v1/games, 50 ids a call, and /v1/games/votes; a place's universe from apis.roblox.com GET /universes/v1/places/{id}/universe). universe_ids is 1-100 universe ids, place_ids 1-50 place ids (each looked up to its universe); give either or both. Each row: universeId, rootPlaceId, name, description (cut at 300), creator (id, name, user or group, verified), visits, playing (players in it now), favorites, upVotes, downVotes, likePercent, maxPlayers, created, updated, genre with genreL1 and genreL2, price (paid access, null when free), copyingAllowed, privateServers, avatarType, studioAccessToApis and url; a place id's row also has placeId. notFound lists ids Roblox does not know. The settings Open Cloud holds (devices, voice, private server price) are rbx_universe_settings with the person's key; this needs none. ok false when nothing was found or a read failed (rateLimited after a 429 waited out twice). A read: nothing is changed."
    if universe_ids is None and place_ids is None:
        return _no("give universe_ids (experience ids) or place_ids (place ids), or both")
    us, ps = [], []
    if universe_ids is not None:
        us, why = _ids(universe_ids, "universe_ids", 100)
        if us is None:
            return _no(why)
    if place_ids is not None:
        ps, why = _ids(place_ids, "place_ids", 50)
        if ps is None:
            return _no(why)
    not_found, by_place = [], {}
    for p in ps:
        st, out, err = _get(PLACE_UNIVERSE % p)
        if st in (400, 404) or (st == 200 and not _pos_int((out or {}).get("universeId") if isinstance(out, dict) else None)):
            not_found.append({"placeId": p})
            continue
        if err:
            return _limited(st, "the place %d universe lookup failed: %s" % (p, err))
        by_place[p] = out["universeId"]
    want = list(dict.fromkeys(us + list(by_place.values())))
    games, votes = {}, {}
    for k in range(0, len(want), 50):
        chunk = ",".join(str(x) for x in want[k:k + 50])
        st, out, err = _get("%s?universeIds=%s" % (GAMES, chunk))
        if err:
            return _limited(st, "the games read failed: %s" % err)
        for g in (out or {}).get("data") or [] if isinstance(out, dict) else []:
            if isinstance(g, dict) and _pos_int(g.get("id")):
                games[g["id"]] = g
    found = [u for u in want if u in games]
    vote_note = None
    for k in range(0, len(found), 100):
        st, out, err = _get("%s?universeIds=%s" % (VOTES, ",".join(str(x) for x in found[k:k + 100])))
        if err:
            vote_note = "votes were not read: %s" % (err if st != 429 else "rate limited (429)")
            break
        for v in (out or {}).get("data") or [] if isinstance(out, dict) else []:
            if isinstance(v, dict):
                votes[v.get("id")] = v
    rows = []
    for u in us:
        if u in games:
            rows.append(_game_row(games[u], votes))
        else:
            not_found.append({"universeId": u})
    for p, u in by_place.items():
        if u in games:
            rows.append(dict(_game_row(games[u], votes), placeId=p))
        else:
            not_found.append({"placeId": p, "universeId": u})
    ans = {"ok": bool(rows), "ran": True, "count": len(rows), "experiences": rows, "notFound": not_found}
    if vote_note:
        ans["votesNote"] = vote_note
    if not rows:
        ans["error"] = "no experience was found for %s" % not_found[:10]
    return ans
