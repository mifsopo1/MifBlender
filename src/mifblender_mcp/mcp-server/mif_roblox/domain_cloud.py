# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox on the web: what the person's Open Cloud key may do, and public reads of users, groups, badges and thumbnails.

    rbx_cloud_key_check  the key's own introspection (opencloud.introspect: the key goes in a JSON body, never a URL, and
                         never comes back): enabled, expiry, scopes, the experiences they cover, and which of MifBridge's
                         Open Cloud tools each scope opens or leaves blocked, with the Creator Hub step
    rbx_user_lookup      users by name or id (users.roblox.com), with an avatar headshot on request
    rbx_group_info       a group's facts and roles with their ranks (groups.roblox.com), for rank-gated code
    rbx_badge_info       an experience's badges with award counts, or badges by id (badges.roblox.com)
    rbx_thumbnails       thumbnail state and URL of assets, experience icons, user headshots or places
                         (thumbnails.roblox.com)

The four lookups are public reads: no key and no cookie is sent (domain_anim_data._public). Routes and fields measured
2026-11-29 (RB3090); the badge list takes limit 10, 25, 50 or 100 only (a 7 answered 400). Nothing here writes.
NEVER RAISE.
"""
import functools
import urllib.parse

__all__ = []

USERS = "https://users.roblox.com/v1/users/%d"
USERS_BY_NAME = "https://users.roblox.com/v1/usernames/users"
GROUP = "https://groups.roblox.com/v1/groups/%d"
GROUP_ROLES = "https://groups.roblox.com/v1/groups/%d/roles"
UNIVERSE_BADGES = "https://badges.roblox.com/v1/universes/%d/badges"
BADGE = "https://badges.roblox.com/v1/badges/%d"
THUMBS = {"asset": ("https://thumbnails.roblox.com/v1/assets", "assetIds", "420x420"),
          "game_icon": ("https://thumbnails.roblox.com/v1/games/icons", "universeIds", "512x512"),
          "user_headshot": ("https://thumbnails.roblox.com/v1/users/avatar-headshot", "userIds", "150x150"),
          "place_icon": ("https://thumbnails.roblox.com/v1/places/gameicons", "placeIds", "512x512")}
BADGE_PAGES = 10            # pages of 100 badges read before the list is called cut

# MifBridge's Open Cloud tools and the scopes each needs, from their own code and docstrings (2026-11-29). reads are
# what the tool's reads need; writes what its writes add. Scope names as introspection answers them (RB3090).
NEEDS = {
    "rbx_place_publish": {"writes": [("universe-places", "write")], "reads": [("universe.secret", "read")],
                          "note": "the preflight's secretsPresent check reads the experience's secret names"},
    "rbx_universe_settings": {"writes": [("universe", "write"), ("universe.place", "write")], "reads": []},
    "rbx_cloud_luau": {"writes": [("universe.place.luau-execution-session", "write")],
                       "reads": [("universe.place.luau-execution-session", "read")]},
    "rbx_datastore_cloud": {"reads": [("universe-datastores.control", "list"), ("universe-datastores.objects", "list"),
                                      ("universe-datastores.objects", "read")],
                            "writes": [("universe-datastores.objects", "create"), ("universe-datastores.objects", "update"),
                                       ("universe-datastores.objects", "delete")]},
    "rbx_game_pass": {"reads": [("game-pass", "read")], "writes": [("game-pass", "write")]},
    "rbx_asset_upload": {"reads": [("asset", "read")], "writes": [("asset", "write")]},
    "rbx_asset_upload_batch": {"reads": [("asset", "read")], "writes": [("asset", "write")]},
    "rbx_audio_upload": {"reads": [("asset", "read")], "writes": [("asset", "write")]},
    "rbx_anim_upload": {"reads": [("asset", "read")], "writes": [("asset", "write")]},
    "rbx_store_list": {"reads": [], "writes": [("creator-store-product", "write")]},
}
STEP = ("Creator Hub > Open Cloud > API Keys > this key > Access Permissions: add %s with %s for the experience, then "
        "Save")


def _T():
    from mif_roblox import tools as T
    return T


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


def _public(method, url, body=None):
    from mif_roblox import domain_anim_data as AD
    return AD._public(method, url, body)


def _ids(v, name, cap=100):
    """A list of positive whole numbers, or (None, why)."""
    if isinstance(v, int) and not isinstance(v, bool):
        v = [v]
    if not isinstance(v, list) or not v or len(v) > cap or not all(
            isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in v):
        return None, "%s is a positive id or a list of 1-%d of them" % (name, cap)
    return list(dict.fromkeys(v)), None


def _covers(scope, universe_id):
    """Does a scope's resources cover universe_id? True, False, or None when it names no universes (user or group
    resources, or none)."""
    res = scope.get("resources") or {}
    ids = res.get("universeIds")
    if ids is None and res.get("universeDatastores") is not None:
        ids = [str(x.get("universeId") if isinstance(x, dict) else x) for x in res.get("universeDatastores") or []]
    if ids is None:
        return None
    ids = [str(x) for x in ids]
    return "*" in ids or (universe_id is not None and str(universe_id) in ids)


@_tool
def rbx_cloud_key_check(universe_id: int = None) -> dict:
    "Roblox Open Cloud: what the person's own key may do, read from Roblox's key introspection (POST /api-keys/v1/introspect with the key in the JSON body - never a URL, never in the answer). Answers enabled, expired, expirationTimeUtc and daysLeft (null when the key never expires), scopes (each name, its operations and how many universes, users, groups or data stores it covers, or that it covers every one), universes (the experience ids the scopes name), and tools: for each of MifBridge's Open Cloud tools (rbx_place_publish, rbx_universe_settings, rbx_cloud_luau, rbx_datastore_cloud, rbx_game_pass, rbx_asset_upload, rbx_asset_upload_batch, rbx_audio_upload, rbx_anim_upload, rbx_store_list) whether its reads and its writes are open, with the missing scope names and the Creator Hub step to add each. With universe_id, a scope only counts when it covers that experience (or every one); without it, any universe counts. ok false when the key is missing, disabled or expired, or the introspection fails (its status named). The key's own text is never read back, logged or answered. A read: nothing is changed."
    import datetime
    from mif_roblox import opencloud as OC
    if universe_id is not None and (not isinstance(universe_id, int) or isinstance(universe_id, bool) or universe_id <= 0):
        return _no("universe_id is an experience's universe id (a positive whole number), or omitted")
    info = OC.introspect()
    if not info.get("ok"):
        return dict({k: v for k, v in info.items() if k in ("ok", "ran", "status", "error", "refusedRule", "steps")},
                    ok=False)
    days = None
    exp = info.get("expirationTimeUtc")
    if exp:
        try:
            when = datetime.datetime.fromisoformat(str(exp).replace("Z", "+00:00"))
            days = round((when - datetime.datetime.now(datetime.timezone.utc)).total_seconds() / 86400.0, 1)
        except ValueError:
            days = None
    scopes, universes = [], set()
    for s in info.get("scopes") or []:
        res = s.get("resources") or {}
        cover = {}
        for k, v in res.items():
            if isinstance(v, list):
                flat = [str(x.get("universeId") if isinstance(x, dict) else x) for x in v]
                cover[k] = "every one" if "*" in flat else len(flat)
                if k in ("universeIds", "universeDatastores"):
                    universes |= {x for x in flat if x != "*"}
        scopes.append({"name": s.get("name"), "operations": list(s.get("operations") or []), "covers": cover})

    def holds(name, op):
        for s in info.get("scopes") or []:
            if s.get("name") == name and op in (s.get("operations") or []):
                c = _covers(s, universe_id)
                return c is not False if universe_id is not None else True
        return False
    tools = {}
    for tool, need in NEEDS.items():
        row = {}
        for side in ("reads", "writes"):
            miss = ["%s:%s" % (n, o) for n, o in need.get(side) or [] if not holds(n, o)]
            row[side] = "open" if not miss else "blocked"
            if miss:
                row.setdefault("missing", []).extend(miss)
        if row.get("missing"):
            row["steps"] = [STEP % tuple(m.split(":")) for m in row["missing"]]
        if need.get("note"):
            row["note"] = need["note"]
        tools[tool] = row
    out = {"ok": bool(info.get("enabled")) and not info.get("expired"), "ran": True, "enabled": info.get("enabled"),
           "expired": info.get("expired"), "expirationTimeUtc": exp, "daysLeft": days, "scopes": scopes,
           "universes": sorted(universes, key=lambda x: int(x) if x.isdigit() else 0),
           "authorizedUserId": info.get("authorizedUserId"), "tools": tools,
           "open": sorted(t for t, r in tools.items() if r["reads"] == "open" and r["writes"] == "open"),
           "blocked": sorted(t for t, r in tools.items() if r.get("missing"))}
    if universe_id is not None:
        out["universeId"] = universe_id
    if not out["ok"]:
        out["error"] = "the key is %s" % ("expired" if info.get("expired") else "disabled")
    if days is not None and 0 <= days < 14:
        out["note"] = "the key expires in %.1f days: renew it in Creator Hub > Open Cloud > API Keys" % days
    return out


@_tool
def rbx_user_lookup(names: list = None, ids: list = None, headshot: bool = False) -> dict:
    "Roblox: users by name or by id, from Roblox's public users API (no key, no cookie: users.roblox.com POST /v1/usernames/users for names, GET /v1/users/{id} for ids). names is a list of 1-100 user names (matched as Roblox matches them, case-insensitive), ids a list of 1-100 user ids; give either or both. Each row: id, name, displayName, hasVerifiedBadge, and for an id also created, isBanned and description (cut at 300 characters). headshot true adds each user's avatar headshot (thumbnails.roblox.com, 150x150 PNG): its state (Completed, Pending, Blocked...) and imageUrl. notFound lists the names and ids Roblox did not answer for. ok false when nothing at all was found or a request failed (its status named). A read: nothing is changed."
    if names is None and ids is None:
        return _no("give names (a list of user names) or ids (a list of user ids)")
    if names is not None and (not isinstance(names, list) or not names or len(names) > 100
                              or not all(isinstance(n, str) and n.strip() for n in names)):
        return _no("names is a list of 1-100 user names")
    if ids is not None:
        ids, why = _ids(ids, "ids")
        if ids is None:
            return _no(why)
    if not isinstance(headshot, bool):
        return _no("headshot is true or false")
    rows, not_found = {}, []
    if names:
        st, out, err = _public("POST", USERS_BY_NAME, {"usernames": [n.strip() for n in names], "excludeBannedUsers": False})
        if err:
            return {"ok": False, "ran": True, "status": st, "error": err}
        got = {str(u.get("requestedUsername", "")).lower(): u for u in (out or {}).get("data") or [] if isinstance(u, dict)}
        for n in names:
            u = got.get(n.strip().lower())
            if u is None:
                not_found.append(n)
            else:
                rows[u["id"]] = {k: u.get(k) for k in ("id", "name", "displayName", "hasVerifiedBadge")}
    for i in ids or []:
        st, out, err = _public("GET", USERS % i)
        if st == 404:
            not_found.append(i)
            continue
        if err:
            return {"ok": False, "ran": True, "status": st, "error": err, "users": list(rows.values())}
        rows[i] = {k: out.get(k) for k in ("id", "name", "displayName", "hasVerifiedBadge", "created", "isBanned")}
        rows[i]["description"] = (out.get("description") or "")[:300]
    if headshot and rows:
        th = _thumbs("user_headshot", sorted(rows), None)
        if th.get("ok") is False and not th.get("thumbnails"):
            return dict(th, users=list(rows.values()))
        for t in th.get("thumbnails") or []:
            if t.get("id") in rows:
                rows[t["id"]]["headshot"] = {"state": t.get("state"), "imageUrl": t.get("imageUrl")}
    ans = {"ok": bool(rows), "ran": True, "users": list(rows.values()), "count": len(rows), "notFound": not_found}
    if not rows:
        ans["error"] = "no user was found for %s" % ", ".join(str(x) for x in not_found)
    return ans


@_tool
def rbx_group_info(group_id: int, roles: bool = True) -> dict:
    "Roblox: a group's public facts and its roles, from Roblox's public groups API (no key, no cookie: groups.roblox.com GET /v1/groups/{id} and /v1/groups/{id}/roles) - the numbers a rank-gated door, a group-only area or a group-owned game's code compares against. group_id is the group's id. Answers id, name, description (cut at 500 characters), owner (userId, username, displayName; null when the group has none), memberCount, publicEntryAllowed, hasVerifiedBadge, and with roles true (the default) roles ordered by rank, each with id, name, rank (0-255, what Player:GetRankInGroup answers) and memberCount. A group that does not exist answers ok false notFound. A read: nothing is changed."
    if not isinstance(group_id, int) or isinstance(group_id, bool) or group_id <= 0:
        return _no("group_id is a group's id, a positive whole number")
    if not isinstance(roles, bool):
        return _no("roles is true or false")
    st, out, err = _public("GET", GROUP % group_id)
    if st in (400, 404):
        return {"ok": False, "ran": True, "notFound": True, "status": st, "error": "no group %d: %s" % (group_id, err)}
    if err:
        return {"ok": False, "ran": True, "status": st, "error": err}
    owner = out.get("owner")
    ans = {"ok": True, "ran": True, "id": out.get("id"), "name": out.get("name"),
           "description": (out.get("description") or "")[:500],
           "owner": {k: owner.get(k) for k in ("userId", "username", "displayName")} if isinstance(owner, dict) else None,
           "memberCount": out.get("memberCount"), "publicEntryAllowed": out.get("publicEntryAllowed"),
           "hasVerifiedBadge": out.get("hasVerifiedBadge")}
    if roles:
        st, rr, err = _public("GET", GROUP_ROLES % group_id)
        if err:
            return dict(ans, ok=False, status=st, error="the group was read but its roles were not: %s" % err)
        ans["roles"] = sorted(({k: r.get(k) for k in ("id", "name", "rank", "memberCount")}
                               for r in (rr or {}).get("roles") or [] if isinstance(r, dict)),
                              key=lambda r: (r.get("rank") or 0, r.get("id") or 0))
    return ans


def _badge_row(b):
    s = b.get("statistics") if isinstance(b.get("statistics"), dict) else {}
    au = b.get("awardingUniverse") if isinstance(b.get("awardingUniverse"), dict) else {}
    return {"id": b.get("id"), "name": b.get("name"), "description": (b.get("description") or "")[:300],
            "enabled": b.get("enabled"), "iconImageId": b.get("iconImageId"), "created": b.get("created"),
            "awardedCount": s.get("awardedCount"), "pastDayAwardedCount": s.get("pastDayAwardedCount"),
            "winRatePercentage": s.get("winRatePercentage"), "universeId": au.get("id")}


@_tool
def rbx_badge_info(universe_id: int = None, badge_ids: list = None) -> dict:
    "Roblox: badges and how often each is awarded, from Roblox's public badges API (no key, no cookie: badges.roblox.com GET /v1/universes/{id}/badges, every page of 100, and GET /v1/badges/{id}). universe_id lists every badge of that experience; badge_ids (1-100 ids) reads those badges; give one. Each row: id, name, description (cut at 300 characters), enabled, iconImageId, created, awardedCount, pastDayAwardedCount, winRatePercentage (Roblox's share of players who earned it) and universeId (the experience that awards it). A badge is made by the person in Creator Hub; this only reads them (the badge ids a game's code awards can be checked against this list: a disabled badge or one from another experience is the usual fault). An experience with no badges answers ok true with count 0 and a note; an id Roblox does not know is in notFound. More than 1,000 badges: truncated. A read: nothing is changed."
    if (universe_id is None) == (badge_ids is None):
        return _no("give universe_id (every badge of that experience) or badge_ids (those badges), one of them")
    rows, not_found, truncated = [], [], False
    if universe_id is not None:
        if not isinstance(universe_id, int) or isinstance(universe_id, bool) or universe_id <= 0:
            return _no("universe_id is an experience's universe id, a positive whole number")
        cursor = None
        for _page in range(BADGE_PAGES):
            url = (UNIVERSE_BADGES % universe_id) + "?limit=100&sortOrder=Asc" + (
                "&cursor=%s" % urllib.parse.quote(str(cursor), safe="") if cursor else "")
            st, out, err = _public("GET", url)
            if st in (400, 404) and not rows:
                return {"ok": False, "ran": True, "notFound": True, "status": st,
                        "error": "no experience %d answered: %s" % (universe_id, err)}
            if err:
                return {"ok": False, "ran": True, "status": st, "error": err, "badges": rows}
            rows += [_badge_row(b) for b in (out or {}).get("data") or [] if isinstance(b, dict)]
            cursor = (out or {}).get("nextPageCursor")
            if not cursor:
                break
        else:
            truncated = True
    else:
        ids, why = _ids(badge_ids, "badge_ids")
        if ids is None:
            return _no(why)
        for i in ids:
            st, out, err = _public("GET", BADGE % i)
            if st in (400, 404):
                not_found.append(i)
                continue
            if err:
                return {"ok": False, "ran": True, "status": st, "error": err, "badges": rows}
            rows.append(_badge_row(out))
    ans = {"ok": bool(rows) or universe_id is not None, "ran": True, "badges": rows, "count": len(rows),
           "enabled": sum(1 for r in rows if r.get("enabled")), "notFound": not_found, "truncated": truncated}
    if universe_id is not None:
        ans["universeId"] = universe_id
        if not rows:
            ans["note"] = "experience %d has no badges" % universe_id
    elif not rows:
        ans["error"] = "no badge was found for %s" % ", ".join(str(x) for x in not_found)
    return ans


def _thumbs(kind, ids, size):
    url, param, default = THUMBS[kind]
    size = size or default
    q = "%s?%s=%s&size=%s&format=Png&isCircular=false" % (url, param, ",".join(str(i) for i in ids),
                                                          urllib.parse.quote(size, safe=""))
    st, out, err = _public("GET", q)
    if err:
        return {"ok": False, "ran": True, "status": st, "error": err}
    rows = [{"id": t.get("targetId"), "state": t.get("state"), "imageUrl": t.get("imageUrl"), "version": t.get("version")}
            for t in (out or {}).get("data") or [] if isinstance(t, dict)]
    return {"ok": True, "thumbnails": rows, "size": size}


@_tool
def rbx_thumbnails(kind: str, ids: list, size: str = None) -> dict:
    "Roblox: the thumbnail Roblox serves for assets, experiences, users or places - its state and URL - from Roblox's public thumbnails API (no key, no cookie: thumbnails.roblox.com). kind is asset (GET /v1/assets, assetIds, default size 420x420), game_icon (GET /v1/games/icons, universeIds, 512x512), user_headshot (GET /v1/users/avatar-headshot, userIds, 150x150) or place_icon (GET /v1/places/gameicons, placeIds, 512x512); ids is 1-100 ids of that kind; size is one Roblox offers for it, such as 150x150, 420x420 or 512x512 (a size Roblox does not take is answered with its status). Each row: id, state (Completed, Pending, Blocked for moderation, Error, InReview...), imageUrl (null until Completed) and version. completed counts the Completed rows; notCompleted lists the rest by id and state - an uploaded icon still Pending or Blocked is what a store-art check looks for. ok false when the request fails or no row comes back. PNG, not circular. A read: nothing is changed."
    if kind not in THUMBS:
        return _no("kind is asset, game_icon, user_headshot or place_icon")
    ids, why = _ids(ids, "ids")
    if ids is None:
        return _no(why)
    if size is not None and (not isinstance(size, str) or not __import__("re").fullmatch(r"\d{2,4}x\d{2,4}", size)):
        return _no("size is WIDTHxHEIGHT such as 150x150 or 420x420, or omitted for the kind's default")
    r = _thumbs(kind, ids, size)
    if r.get("ok") is False:
        return r
    rows = r["thumbnails"]
    done = [t for t in rows if t.get("state") == "Completed"]
    ans = {"ok": bool(rows), "ran": True, "kind": kind, "size": r["size"], "thumbnails": rows, "count": len(rows),
           "completed": len(done), "notCompleted": [{"id": t["id"], "state": t["state"]} for t in rows
                                                    if t.get("state") != "Completed"],
           "missing": [i for i in ids if i not in {t.get("id") for t in rows}]}
    if not rows:
        ans["error"] = "Roblox answered no thumbnail for %s" % ids
    return ans
