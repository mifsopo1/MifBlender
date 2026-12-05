# Copyright 2026 Mifsopo. All Rights Reserved.
"""Looks: materials, meshes, textures, assets, audio, effects, lighting and camera paths.

Six place-wide reads and three writers over the generic plugin ops (query, read_many, get_props, call, create, the
screenshot op and the camera through rbx_screenshot), nothing new in the plugin:
- rbx_material_audit, rbx_mesh_inventory, rbx_mesh_settings_audit, rbx_texture_budget, rbx_place_assets and
  rbx_audio_audit read the place under its own services (domain_audit.PLACE_SERVICES; Studio's own services are not
  the place, RB3088) or under one root: the plugin's query by class (IsA), paged, then one read_many per 200 items;
- rbx_vfx_preset makes a named effect out of ParticleEmitters, a Beam and a PointLight in one undo group, read back;
- rbx_lighting_audit captures the place at set cameras through rbx_screenshot and reads the luminance histogram of
  each frame;
- rbx_cutscene writes a camera path as a LocalScript under StarterPlayerScripts and previews it as stills.

Reads are read only. An audit that finds nothing of its kind fails: nothing read is not clean.
NEVER RAISE: every failure is {"ok": False, ...}.
"""
import base64
import functools
import hashlib
import math
import re
from typing import Any

from mif_roblox import domain_geo as G  # noqa: E402 - tools.py imports this module after domain_geo
from mif_roblox import domain_level as DL  # noqa: E402
from mif_roblox import tools as T  # noqa: E402
from mif_roblox import values as V  # noqa: E402
from mif_roblox.domain_audit import PLACE_SERVICES  # noqa: E402

__all__ = []

MAX_INSTANCES = 20000       # instances of one class read by an audit
SAMPLES = 20                # paths listed per finding kind
DEFAULT_GREY = (163, 162, 165)   # a new Part's Color (BrickColor Medium stone grey), 0-255
SMALL = 4.0                 # studs: a part whose largest axis is under this is small (fidelity findings)
LOUD = 2.0                  # Sound.Volume above this amplifies past twice the clip's level
FAR = 10000.0               # studs: a RollOffMaxDistance past this is heard across a whole map
MAX_FETCH = 500             # ids whose fetch status is read
MAX_INFO = 100              # Marketplace records read for rbx_place_assets
NORMAL_PATCH = 128          # pixels square read from a normal map's centre for the convention check
CURL_RATIO = 1.5            # one convention's curl at least this times the other's decides it
ASSET_ID = re.compile(r"(?:rbxassetid://|roblox\.com/asset/?\?id=|[?&]id=)(\d+)", re.I)


def _tool(fn):
    """Export fn, never raise, and post its verdict to the panel's journal as tools._reports does."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        T._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _r(x, n=4):
    return G._r(x, n)


def asset_id(text):
    """The asset number an id text names (rbxassetid://N, ...asset/?id=N), or None - an rbxasset:// file Studio ships
    with is not an asset."""
    m = ASSET_ID.search(text) if isinstance(text, str) else None
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- reading the place
def _roots(root):
    """([root parts], whole) - the place's own services for 'game', else the one root."""
    if root in (None, "game"):
        return [[s] for s in PLACE_SERVICES], True
    p = V.split_path(root)
    return ([p] if p else None), False


def collect(root, classes, cap=MAX_INSTANCES):
    """Every instance of classes (IsA) under root: ([{path, reach, className}], truncated, None) or (None, None,
    failure). A service the place does not have holds nothing; a root that does not resolve fails."""
    roots, whole = _roots(root)
    if roots is None:
        return None, None, _no("root is 'game' or a path from game ('Workspace.Map')", refusedRule="type")
    if not whole:
        r = T._rbx("resolve", target=roots[0])
        if not r.get("ok"):
            return None, None, r
    rows, seen, truncated = [], set(), False
    for rp in roots:
        for cls in classes:
            ms, total, err = DL._query_all(rp, cap, class_name=cls)
            if err:
                if whole and err.get("refusedRule") in ("not-found", "missing"):
                    continue
                return None, None, err
            if isinstance(total, int) and total > len(ms):
                truncated = True
            for m in ms:
                reach = DL._reach(m)
                key = tuple(reach)
                if key in seen or m.get("className") == "Terrain":
                    continue
                seen.add(key)
                rows.append({"path": V.join_path([str(x) for x in reach]), "reach": reach,
                             "className": m.get("className")})
    return rows, truncated, None


def read(rows, props_of):
    """Read each row's props (props_of(className) -> [names], kept to the members its class has) by read_many; each row
    gains values {name: decoded}. -> (unread [{path, error}], None) or (None, failure)."""
    cat, err = T._catalog()
    if err:
        return None, err
    items = []
    for r in rows:
        want = [p for p in props_of(r["className"]) if cat.find_member(r["className"], p)[1] is not None]
        r["values"] = {}
        items.append({"target": list(r["reach"]), "props": want})
    if not items:
        return [], None
    got, route = G._many(items)
    if got is None:
        return None, route
    unread = []
    for r, g in zip(rows, got):
        if g.get("error") is not None:
            unread.append({"path": r["path"], "error": g.get("error")})
            continue
        vals = {}
        for k, v in (g.get("values") or {}).items():
            try:
                vals[k] = V.decode(v) if isinstance(v, dict) else v
            except Exception:  # noqa: BLE001 - an undecodable value is unread, not a crash
                vals[k] = None
        r["values"] = vals
    return unread, None


def _parent(path):
    p = V.split_path(path)
    return V.join_path(p[:-1]) if p and len(p) > 1 else None


def _largest(v):
    return max(v.get("x") or 0, v.get("y") or 0, v.get("z") or 0) if isinstance(v, dict) else None


def _rgb255(c):
    return tuple(int(round(255 * (c.get(k) or 0))) for k in "rgb") if isinstance(c, dict) else None


def _finding(findings, kind, severity, path, why, fix, **extra):
    """Group findings by kind: count, the first SAMPLES paths, why and fix said once."""
    f = findings.setdefault(kind, {"kind": kind, "severity": severity, "count": 0, "paths": [], "why": why, "fix": fix})
    f["count"] += 1
    if len(f["paths"]) < SAMPLES:
        f["paths"].append(dict({"path": path}, **extra) if extra else path)


def _verdict(out, findings, read_count, what, unread=None, truncated=False):
    """ok false for a 'fail' finding, for nothing read, for unread instances; warn and info rows are listed."""
    rows = sorted(findings.values(), key=lambda f: ({"fail": 0, "warn": 1, "info": 2}[f["severity"]], f["kind"]))
    out["findings"] = rows
    out["counts"] = {s: sum(f["count"] for f in rows if f["severity"] == s) for s in ("fail", "warn", "info")}
    problems = []
    if not read_count:
        problems.append("no %s under %s: nothing read is not clean" % (what, out.get("root")))
    hard = [f for f in rows if f["severity"] == "fail"]
    if hard:
        problems.append("; ".join("%s: %d" % (f["kind"], f["count"]) for f in hard))
    if unread:
        out["unread"] = unread[:SAMPLES]
        problems.append("%d instance(s) did not read (first: %s: %s)" % (len(unread), unread[0]["path"], unread[0]["error"]))
    if truncated:
        out["truncated"] = True
        problems.append("more than %d of a class under the root: not every instance was read" % MAX_INSTANCES)
    out["ok"] = not problems
    if problems:
        out["error"] = "; ".join(problems)
    return out


def _fetch_status(ids):
    """{id: ContentProvider:GetAssetFetchStatus of rbxassetid://id} for up to MAX_FETCH ids (Success, Failure,
    Loading, TimedOut, or None: never asked for in this Studio). An id past the cap is not read."""
    out = {}
    for i in list(ids)[:MAX_FETCH]:
        r = T.rbx_call("ContentProvider", "GetAssetFetchStatus", ["rbxassetid://%d" % i])
        out[i] = r.get("value") if r.get("ok") else {"error": r.get("error")}
    return out


# ---------------------------------------------------------------- rbx_material_audit
SA_MAPS = ("ColorMap", "NormalMap", "RoughnessMap", "MetalnessMap")
VARIANT_PROPS = ["Name", "BaseMaterial", "StudsPerTile"] + list(SA_MAPS)


@_tool
def rbx_material_audit(root: Any = "game") -> dict:
    "Roblox Studio: how the place's parts are surfaced, under root ('game' reads the place's own services; or a path). Every BasePart's Material, MaterialVariant and Color (Terrain left out), every MaterialVariant in MaterialService and under root (Name, BaseMaterial, StudsPerTile, the four maps) and every SurfaceAppearance, with MaterialService:GetBaseMaterialOverride for each material in use. Answers byMaterial (part counts), defaultPlastic (parts other than MeshParts, whose look is their texture, on Plastic with no variant and no override - GetBaseMaterialOverride answers the material's own name when there is none - and how many of those still have a new Part's grey), the variants with the parts that use each, and findings grouped by kind with count and paths: missing-variant (fail: a part names a MaterialVariant no variant of its material has, so Studio draws the plain material), duplicate-variant-name (fail: two variants with one name on one base material, so which one draws is not defined), variant-base-mismatch (warn: the name exists only on another base material), default-plastic (info, warn when half the parts or more), unused-variant (info: no part uses it and it is no override) and duplicate-variant-maps (info: two variants with the same base, maps and tile size). ok false on a fail finding or when no part is found. Read only."
    parts, truncated, err = collect(root, ["BasePart"])
    if err:
        return err
    # a variant acts from MaterialService wherever its parts are, so it is read there for any root (and under root)
    variants, vt, err = collect("MaterialService", ["MaterialVariant"])
    if err:
        return err
    if root not in (None, "game"):
        more, vt2, err = collect(root, ["MaterialVariant"])
        if err:
            return err
        variants += [v for v in more if v["path"] not in {x["path"] for x in variants}]
        vt = vt or vt2
    sas, st, err = collect(root, ["SurfaceAppearance"])
    if err:
        return err
    unread = []
    for rows, props in ((parts, ["Material", "MaterialVariant", "Color"]), (variants, VARIANT_PROPS), (sas, list(SA_MAPS))):
        u, err = read(rows, lambda _c, p=props: p)
        if err:
            return err
        unread += u
    out = {"root": "game" if root in (None, "game") else V.join_path(V.split_path(root)), "parts": len(parts)}
    findings = {}
    by_mat, plastic, grey = {}, [], 0
    for p in parts:
        m = p["values"].get("Material")
        by_mat[m] = by_mat.get(m, 0) + 1
    overrides = {}
    for m in sorted(x for x in by_mat if isinstance(x, str)):
        r = T.rbx_call("MaterialService", "GetBaseMaterialOverride", [m])
        v = r.get("value") if r.get("ok") else None
        overrides[m] = v if isinstance(v, str) and v and v != m else ""   # no override answers the material's own name
    vnames = {}
    for v in variants:
        vals = v["values"]
        vnames.setdefault((vals.get("Name"), vals.get("BaseMaterial")), []).append(v)
    used = {}
    for p in parts:
        vals = p["values"]
        m, var = vals.get("Material"), vals.get("MaterialVariant") or ""
        if var:
            if (var, m) in vnames:
                used[(var, m)] = used.get((var, m), 0) + 1
            elif any(n == var for n, _b in vnames):
                _finding(findings, "variant-base-mismatch", "warn", p["path"],
                         "the part names a MaterialVariant that exists only on another base material, so the plain "
                         "material draws", "set the part's Material to the variant's BaseMaterial, or the variant's "
                         "BaseMaterial to the part's", material=m, variant=var)
            else:
                _finding(findings, "missing-variant", "fail", p["path"],
                         "the part names a MaterialVariant that no variant in MaterialService has, so Studio draws "
                         "the plain material", "make the variant (rbx_material_variant) or clear the part's "
                         "MaterialVariant", material=m, variant=var)
        elif m == "Plastic" and not overrides.get("Plastic") and p["className"] != "MeshPart":
            plastic.append(p["path"])
            if _rgb255(vals.get("Color")) == DEFAULT_GREY:
                grey += 1
    share = len(plastic) / len(parts) if parts else 0.0
    for path in plastic:
        _finding(findings, "default-plastic", "warn" if share >= 0.5 else "info", path,
                 "Plastic with no MaterialVariant and no override: the look a new part starts with",
                 "give it a material or a MaterialVariant that says what it is made of")
    out["byMaterial"] = dict(sorted(by_mat.items(), key=lambda kv: -kv[1]))
    out["defaultPlastic"] = {"count": len(plastic), "share": round(share, 4), "defaultGrey": grey}
    out["overrides"] = {k: v for k, v in overrides.items() if v}
    vrows, maps_seen = [], {}
    for (name, base), vs in sorted(vnames.items(), key=lambda kv: str(kv[0])):
        if len(vs) > 1:
            for v in vs:
                _finding(findings, "duplicate-variant-name", "fail", v["path"],
                         "two MaterialVariants share one name on one base material: which one a part draws is not "
                         "defined", "rename one, or remove the copy", variant=name, base=base)
        for v in vs:
            vals = v["values"]
            n_used = used.get((name, base), 0)
            is_override = overrides.get(base) == name
            vrows.append({"path": v["path"], "name": name, "base": base, "studsPerTile": vals.get("StudsPerTile"),
                          "maps": {k: vals.get(k) for k in SA_MAPS if vals.get(k)}, "parts": n_used,
                          "override": is_override})
            if not n_used and not is_override:
                _finding(findings, "unused-variant", "info", v["path"], "no part uses it and it is no base override",
                         "remove it, or apply it", variant=name, base=base)
            key = (base, vals.get("StudsPerTile"), tuple(vals.get(k) or "" for k in SA_MAPS))
            if any(key[2]):
                maps_seen.setdefault(key, []).append(v["path"])
    for paths in maps_seen.values():
        if len(paths) > 1:
            for path in paths[1:]:
                _finding(findings, "duplicate-variant-maps", "info", path,
                         "another variant has the same base material, maps and tile size", "use the one variant",
                         same=paths[0])
    out["variants"] = vrows
    sa_sets = {}
    for s in sas:
        # no SurfaceAppearance off a MeshPart is checked: Studio refuses that parent ("SurfaceAppearance can only be
        # parented to MeshParts", measured 2026-11-29 on 0.748)
        sa_sets.setdefault(tuple(s["values"].get(k) or "" for k in SA_MAPS), []).append(s["path"])
    out["surfaceAppearances"] = {"count": len(sas), "mapSets": len(sa_sets),
                                 "sharedSets": [{"maps": dict(zip(SA_MAPS, k)), "count": len(v), "first": v[0]}
                                                for k, v in sa_sets.items() if len(v) > 1][:SAMPLES]}
    return _verdict(out, findings, len(parts), "BasePart", unread, truncated or vt or st)


# ---------------------------------------------------------------- meshes
MESH_PROPS = ["MeshId", "TextureID", "Size", "MeshSize", "DoubleSided", "RenderFidelity", "CollisionFidelity",
              "Anchored", "CanCollide", "CanQuery", "CanTouch", "Transparency", "AssemblyRootPart"]


def triangles(content):
    """{triangles, vertices} of a mesh by AssetService:CreateEditableMeshAsync (rbx_mesh_inspect's route, its two
    counts only), the EditableMesh released after; or {error}. A mesh this account may not open says so."""
    em = T.rbx_call("AssetService", "CreateEditableMeshAsync", [content], timeout=120)
    ev = em.get("value")
    h = ev.get("handle") if isinstance(ev, dict) else None
    if not h:
        return {"error": em.get("error") or "CreateEditableMeshAsync returned %r" % (ev,)}
    try:
        out = {}
        for key, method in (("triangles", "GetFaces"), ("vertices", "GetVertices")):
            r = T.rbx_call({"handle": h}, method)
            out[key] = T._count(r.get("value")) if r.get("ok") else None
            if not r.get("ok"):
                out["error"] = r.get("error")
        return out
    finally:
        T.rbx_release_handle(h)       # the EditableMesh is outside the place: releasing destroys only it


def _mesh_rows(root):
    meshes, truncated, err = collect(root, ["MeshPart"])
    if err:
        return None, None, None, err
    unread, err = read(meshes, lambda _c: MESH_PROPS)
    if err:
        return None, None, None, err
    return meshes, unread, truncated, None


@_tool
def rbx_mesh_inventory(root: Any = "game", triangles_of: int = 50) -> dict:
    "Roblox Studio: the memory-budget view of the place's meshes under root ('game' reads the place's own services; or a path). Every MeshPart's MeshId, TextureID, Size, MeshSize and DoubleSided, and the SurfaceAppearance under it, grouped by mesh: instances, distinct sizes and the smallest and largest scale against MeshSize, texture sets (TextureID with the SurfaceAppearance maps) and, for the triangles_of meshes with the most instances (0-200, default 50), the triangle and vertex counts read through AssetService:CreateEditableMeshAsync (released after; a mesh this account may not open says so). Totals: MeshParts, unique meshes and texture sets, triangles of the unique meshes and triangles placed (each mesh's count times its instances, doubled for DoubleSided), with the meshes whose count was not read. SpecialMesh file meshes are counted beside them. A root with no MeshPart fails. Read only."
    if not isinstance(triangles_of, int) or isinstance(triangles_of, bool) or not 0 <= triangles_of <= 200:
        return _no("triangles_of is 0-200 meshes")
    meshes, unread, truncated, err = _mesh_rows(root)
    if err:
        return err
    sas, st, err = collect(root, ["SurfaceAppearance"])
    if err:
        return err
    u2, err = read(sas, lambda _c: list(SA_MAPS))
    if err:
        return err
    specials, _sp, err = collect(root, ["SpecialMesh"])
    if err:
        return err
    u3, err = read(specials, lambda _c: ["MeshId", "MeshType"])
    if err:
        return err
    sa_of = {_parent(s["path"]): tuple(s["values"].get(k) or "" for k in SA_MAPS) for s in sas}
    groups = {}
    for m in meshes:
        vals = m["values"]
        mid = vals.get("MeshId") or ""
        g = groups.setdefault(mid, {"meshId": mid, "assetId": asset_id(mid), "instances": 0, "sizes": set(),
                                    "scales": [], "textureSets": set(), "doubleSided": 0, "first": m["path"]})
        g["instances"] += 1
        size, msize = vals.get("Size"), vals.get("MeshSize")
        if isinstance(size, dict):
            g["sizes"].add(tuple(round(size.get(k) or 0, 3) for k in "xyz"))
            if isinstance(msize, dict) and all(msize.get(k) for k in "xyz"):
                g["scales"].append(max(size[k] / msize[k] for k in "xyz"))
        g["textureSets"].add((vals.get("TextureID") or "",) + sa_of.get(m["path"], ("",) * 4))
        g["doubleSided"] += bool(vals.get("DoubleSided"))
    order = sorted(groups.values(), key=lambda g: -g["instances"])
    unread_tris = []
    for i, g in enumerate(order):
        if not g["meshId"]:
            g["error"] = "no MeshId"
        elif i < triangles_of:
            g.update(triangles(g["meshId"]))
        if g.get("triangles") is None:
            unread_tris.append(g["meshId"] or g["first"])
    rows, tex_sets, uniq, placed = [], set(), 0, 0
    for g in order:
        tex_sets |= g["textureSets"]
        t = g.get("triangles")
        if isinstance(t, int):
            uniq += t
            placed += t * (g["instances"] + g["doubleSided"])
        rows.append({"meshId": g["meshId"], "instances": g["instances"], "first": g["first"],
                     "distinctSizes": len(g["sizes"]),
                     "scale": [_r(min(g["scales"]), 3), _r(max(g["scales"]), 3)] if g["scales"] else None,
                     "textureSets": len(g["textureSets"]), "doubleSided": g["doubleSided"],
                     "triangles": t, "vertices": g.get("vertices"),
                     "trianglesPlaced": t * (g["instances"] + g["doubleSided"]) if isinstance(t, int) else None,
                     **({"error": g["error"]} if g.get("error") else {})})
    out = {"root": "game" if root in (None, "game") else V.join_path(V.split_path(root)), "meshParts": len(meshes),
           "uniqueMeshes": len(groups), "uniqueTextureSets": len(tex_sets), "trianglesUnique": uniq,
           "trianglesPlaced": placed, "trianglesNotRead": len(unread_tris), "meshes": rows,
           "specialMeshes": {"count": len(specials), "fileMeshes": len({s["values"].get("MeshId") for s in specials
                                                                        if s["values"].get("MeshId")})}}
    if unread_tris:
        out["trianglesNotReadFor"] = unread_tris[:SAMPLES]
    problems = []
    if not meshes:
        problems.append("no MeshPart under %s: nothing read is not clean" % out["root"])
    bad = unread + u2 + u3
    if bad:
        out["unread"] = bad[:SAMPLES]
        problems.append("%d instance(s) did not read (first: %s: %s)" % (len(bad), bad[0]["path"], bad[0]["error"]))
    if truncated or st:
        out["truncated"] = True
        problems.append("more than %d of a class under the root: not every instance was read" % MAX_INSTANCES)
    out["ok"] = not problems
    if problems:
        out["error"] = "; ".join(problems)
    return out


@_tool
def rbx_mesh_settings_audit(root: Any = "game") -> dict:
    "Roblox Studio: each MeshPart's settings under root ('game' reads the place's own services; or a path) against what they cost: RenderFidelity, CollisionFidelity, DoubleSided, Anchored, CanCollide, CanQuery, CanTouch, Transparency, Size and AssemblyRootPart. Findings grouped by kind with count and paths (the largest axis under 4 studs is small): collision-geometry-unused (warn: a CollisionFidelity other than Box while CanCollide, CanQuery and CanTouch are all false - the geometry is built and never used; Box), precise-collision-small (warn: PreciseConvexDecomposition on a small part; Hull or Box), invisible-collider-precise (warn: Transparency 1 with PreciseConvexDecomposition; a Box or a plain part), render-precise-small (info: RenderFidelity Precise on a small part; Automatic), double-sided (info: DoubleSided draws every triangle twice; keep it for thin open meshes only) and unanchored-root (info: not anchored and the root of its own assembly, so physics moves it; anchor scenery). Also byFidelity, the counts of each RenderFidelity and CollisionFidelity. Warn and info only, so ok stays true with findings listed; a root with no MeshPart, or a MeshPart that did not read, fails. Read only."
    meshes, unread, truncated, err = _mesh_rows(root)
    if err:
        return err
    findings, render, coll = {}, {}, {}
    for m in meshes:
        v, path = m["values"], m["path"]
        rf, cf = v.get("RenderFidelity"), v.get("CollisionFidelity")
        render[rf] = render.get(rf, 0) + 1
        coll[cf] = coll.get(cf, 0) + 1
        big = _largest(v.get("Size"))
        small = big is not None and big < SMALL
        if cf not in (None, "Box") and v.get("CanCollide") is False and v.get("CanQuery") is False \
                and v.get("CanTouch") is False:
            _finding(findings, "collision-geometry-unused", "warn", path,
                     "CollisionFidelity %s is built while CanCollide, CanQuery and CanTouch are all false" % cf,
                     "set CollisionFidelity Box", collisionFidelity=cf)
        elif cf == "PreciseConvexDecomposition" and small:
            _finding(findings, "precise-collision-small", "warn", path,
                     "PreciseConvexDecomposition on a part %.2f studs at its largest" % big,
                     "set CollisionFidelity Hull or Box", largest=_r(big, 3))
        elif cf == "PreciseConvexDecomposition" and v.get("Transparency") == 1:
            _finding(findings, "invisible-collider-precise", "warn", path,
                     "an invisible part with precise collision: a hidden collider rarely needs the mesh's shape",
                     "set CollisionFidelity Box, or use a plain part as the collider")
        if rf == "Precise" and small:
            _finding(findings, "render-precise-small", "info", path,
                     "RenderFidelity Precise keeps full detail at every distance on a part %.2f studs at its largest"
                     % big, "set RenderFidelity Automatic", largest=_r(big, 3))
        if v.get("DoubleSided"):
            _finding(findings, "double-sided", "info", path, "DoubleSided draws every triangle twice",
                     "turn it off unless the mesh is thin and open (leaves, cloth, cards)")
        if v.get("Anchored") is False and v.get("AssemblyRootPart") == path:
            _finding(findings, "unanchored-root", "info", path,
                     "not anchored and the root of its own assembly: physics simulates it",
                     "anchor it if it is scenery")
    out = {"root": "game" if root in (None, "game") else V.join_path(V.split_path(root)), "meshParts": len(meshes),
           "byFidelity": {"render": render, "collision": coll}}
    return _verdict(out, findings, len(meshes), "MeshPart", unread, truncated)


# ---------------------------------------------------------------- rbx_texture_budget
# Where an image id sits: class -> [(property, map kind)]. Every name is checked against the catalog by the offline suite.
IMAGE_PROPS = {
    "MeshPart": [("TextureID", "color")],
    "SurfaceAppearance": [("ColorMap", "color"), ("NormalMap", "normal"), ("RoughnessMap", "roughness"),
                          ("MetalnessMap", "metalness")],
    "MaterialVariant": [("ColorMap", "color"), ("NormalMap", "normal"), ("RoughnessMap", "roughness"),
                        ("MetalnessMap", "metalness")],
    "SpecialMesh": [("TextureId", "color")],
    "Decal": [("Texture", "decal")],                   # Texture IsA Decal
    "ParticleEmitter": [("Texture", "vfx")], "Beam": [("Texture", "vfx")], "Trail": [("Texture", "vfx")],
    "ImageLabel": [("Image", "ui")], "ImageButton": [("Image", "ui"), ("HoverImage", "ui"), ("PressedImage", "ui")],
    "Sky": [("SkyboxBk", "sky"), ("SkyboxDn", "sky"), ("SkyboxFt", "sky"), ("SkyboxLf", "sky"), ("SkyboxRt", "sky"),
            ("SkyboxUp", "sky"), ("SunTextureId", "sky"), ("MoonTextureId", "sky")],
}


def _image_uses(root, classes):
    """[{id, uri, map, path, prop, className, base?}] for every asset image id under root, plus unread and truncated."""
    rows, truncated, err = collect(root, list(classes))
    if err:
        return None, None, None, err
    cat = T._catalog()[0]

    def props(c):
        return [p for k, pl in classes.items() if cat.is_a(c, k) for p, _m in pl] + (
            ["BaseMaterial"] if c == "MaterialVariant" else [])
    unread, err = read(rows, props)
    if err:
        return None, None, None, err
    uses = []
    for r in rows:
        for k, pl in classes.items():
            if not cat.is_a(r["className"], k):
                continue
            for p, kind in pl:
                uri = r["values"].get(p)
                n = asset_id(uri)
                if n:
                    uses.append({"id": n, "uri": uri, "map": kind, "path": r["path"], "prop": p,
                                 "className": r["className"], "base": r["values"].get("BaseMaterial")})
    return uses, unread, truncated, None


def _pixels(b64, w, h):
    raw = base64.b64decode(b64)
    if len(raw) < w * h * 4:
        raise ValueError("%d bytes for %dx%d" % (len(raw), w, h))
    return raw


def normal_convention(w, h, rgba):
    """Which green-channel convention a tangent-space normal map was made in, from its pixels: an integrable height
    field has no curl, so the convention under which the gradient field (-nx/nz, +-ny/nz) curls less is the one the
    map was made in. -> {verdict: opengl | directx | flat | undecided | not-a-normal-map, blueMean, curlOpenGL,
    curlDirectX}. Roblox reads normal maps as OpenGL (+Y up)."""
    n = w * h
    if n < 9:
        return {"verdict": "undecided", "why": "too few pixels"}
    nx, ny, nz = [0.0] * n, [0.0] * n, [0.0] * n
    blue = 0.0
    for i in range(n):
        r, g, b = rgba[4 * i] / 127.5 - 1, rgba[4 * i + 1] / 127.5 - 1, rgba[4 * i + 2] / 127.5 - 1
        nx[i], ny[i], nz[i] = r, g, max(b, 0.05)
        blue += rgba[4 * i + 2] / 255.0
    blue /= n
    out = {"blueMean": round(blue, 3)}
    if blue < 0.6:
        return dict(out, verdict="not-a-normal-map", why="the mean blue is %.2f; a tangent-space normal map's is "
                                                         "near 1" % blue)
    p = [-nx[i] / nz[i] for i in range(n)]          # dh/dx
    q = [ny[i] / nz[i] for i in range(n)]           # dh/dy (image rows down) under OpenGL; its negation under DirectX
    c_gl = c_dx = mag = 0.0
    for y in range(h - 1):
        for x in range(w - 1):
            i = y * w + x
            dp_dy = p[i + w] - p[i]
            dq_dx = q[i + 1] - q[i]
            c_gl += abs(dp_dy - dq_dx)
            c_dx += abs(dp_dy + dq_dx)
            mag += abs(dp_dy) + abs(dq_dx)
    cells = (w - 1) * (h - 1)
    out.update(curlOpenGL=round(c_gl / cells, 5), curlDirectX=round(c_dx / cells, 5))
    if mag / cells < 1e-3:
        return dict(out, verdict="flat", why="no slope in the patch read")
    if c_dx >= CURL_RATIO * c_gl:
        return dict(out, verdict="opengl")
    if c_gl >= CURL_RATIO * c_dx:
        return dict(out, verdict="directx")
    return dict(out, verdict="undecided", why="the two conventions curl within %.1fx of each other" % CURL_RATIO)


def image_size(uri, patch=0):
    """(Size {x, y}, pixels or None, error) of an image by AssetService:CreateEditableImageAsync, released after; with
    patch, the RGBA of a centre square up to patch pixels (EditableImage:ReadPixelsBuffer)."""
    em = T.rbx_call("AssetService", "CreateEditableImageAsync", [uri], timeout=60)
    ev = em.get("value")
    h = ev.get("handle") if isinstance(ev, dict) else None
    if not h:
        return None, None, em.get("error") or "CreateEditableImageAsync returned %r" % (ev,)
    try:
        g = T._rbx("get_props", target={"handle": h}, props=["Size"])
        size = V.decode((g.get("values") or {}).get("Size")) if g.get("ok") else None
        if not isinstance(size, dict):
            return None, None, g.get("error") or "the EditableImage's Size read as %r" % (size,)
        px = None
        if patch:
            w, hh = min(patch, int(size["x"])), min(patch, int(size["y"]))
            x0, y0 = (int(size["x"]) - w) // 2, (int(size["y"]) - hh) // 2
            r = T.rbx_call({"handle": h}, "ReadPixelsBuffer", [[x0, y0], [w, hh]], timeout=60)
            v = r.get("value") if r.get("ok") else None
            b64 = v.get("base64") if isinstance(v, dict) else None
            px = {"w": w, "h": hh, "rgba": _pixels(b64, w, hh)} if b64 else {"error": r.get("error") or "no pixels"}
        return size, px, None
    finally:
        T.rbx_release_handle(h)


def gpu_bytes(w, h):
    """An upper bound on one image's memory: RGBA8 with a full mip chain (4/3), before any GPU compression."""
    return int(w * h * 4 * 4 / 3)


@_tool
def rbx_texture_budget(root: Any = "game", sizes_of: int = 40, normal_check: bool = True) -> dict:
    "Roblox Studio: every image the place uses under root ('game' reads the place's own services; or a path), by map: MeshPart.TextureID and SpecialMesh.TextureId (color), SurfaceAppearance and MaterialVariant ColorMap, NormalMap, RoughnessMap and MetalnessMap, Decal and Texture (decal), ParticleEmitter, Beam and Trail Texture (vfx), ImageLabel and ImageButton images (ui) and Sky faces (sky). Each image id with its maps, uses and first path; for the sizes_of images used most (0-200, default 40) the pixel size by AssetService:CreateEditableImageAsync (released after; an image this account may not open says so) and its memory bound (RGBA8 with mips, before GPU compression). byMap and byMaterial (MaterialVariant base materials) total images and bytes. With normal_check, every sized normal map's centre (up to 128 px square, EditableImage:ReadPixelsBuffer) is judged: Roblox reads normal maps as OpenGL (+Y up), and the convention whose gradient field curls less is the one the map was made in, so a directx verdict is a fail finding (normal-map-directx: flip the green channel), not-a-normal-map (mean blue under 0.6) a warn; flat and undecided are listed. An id used as a normal map and as another map is warned (normal-map-reused). An image that will not open is listed under notSized, not failed. A root with no image fails. Read only."
    if not isinstance(sizes_of, int) or isinstance(sizes_of, bool) or not 0 <= sizes_of <= 200:
        return _no("sizes_of is 0-200 images")
    uses, unread, truncated, err = _image_uses(root, IMAGE_PROPS)
    if err:
        return err
    imgs = {}
    for u in uses:
        g = imgs.setdefault(u["id"], {"id": u["id"], "uri": u["uri"], "maps": set(), "uses": 0, "first": u["path"],
                                      "bases": set()})
        g["maps"].add(u["map"])
        g["uses"] += 1
        if u["className"] == "MaterialVariant" and u["base"]:
            g["bases"].add(u["base"])
    findings, not_sized = {}, []
    order = sorted(imgs.values(), key=lambda g: (-g["uses"], g["id"]))
    for i, g in enumerate(order):
        if "normal" in g["maps"] and len(g["maps"]) > 1:
            _finding(findings, "normal-map-reused", "warn", g["first"],
                     "image %d is used as a normal map and as %s" % (g["id"], ", ".join(sorted(g["maps"] - {"normal"}))),
                     "give the normal slot a normal map and the other slots their own images", id=g["id"])
        if i >= sizes_of:
            continue
        want = NORMAL_PATCH if normal_check and "normal" in g["maps"] else 0
        size, px, e = image_size("rbxassetid://%d" % g["id"], want)
        if e:
            g["error"] = e
            not_sized.append({"id": g["id"], "error": e})
            continue
        g["size"] = [int(size["x"]), int(size["y"])]
        g["bytes"] = gpu_bytes(*g["size"])
        if px and px.get("rgba"):
            nc = normal_convention(px["w"], px["h"], px["rgba"])
            g["normal"] = nc
            if nc["verdict"] == "directx":
                _finding(findings, "normal-map-directx", "fail", g["first"],
                         "the map's gradients curl less read as DirectX (green down); Roblox reads OpenGL (green up), so "
                         "its bumps light from the wrong side", "flip the map's green channel and upload it again",
                         id=g["id"], curlOpenGL=nc["curlOpenGL"], curlDirectX=nc["curlDirectX"])
            elif nc["verdict"] == "not-a-normal-map":
                _finding(findings, "not-a-normal-map", "warn", g["first"], nc["why"],
                         "put a tangent-space normal map in the normal slot", id=g["id"])
        elif px and px.get("error"):
            g["normal"] = {"verdict": "unread", "error": px["error"]}
    by_map, by_mat, total = {}, {}, 0
    for g in order:
        b = g.get("bytes")
        total += b or 0
        for m in g["maps"]:
            e = by_map.setdefault(m, {"images": 0, "sized": 0, "bytes": 0})
            e["images"] += 1
            e["sized"] += b is not None
            e["bytes"] += b or 0
        for base in g["bases"]:
            e = by_mat.setdefault(base, {"images": 0, "bytes": 0})
            e["images"] += 1
            e["bytes"] += b or 0
    out = {"root": "game" if root in (None, "game") else V.join_path(V.split_path(root)), "images": len(imgs),
           "uses": len(uses), "sized": sum(1 for g in order if g.get("size")), "bytes": total,
           "megabytes": round(total / 1048576, 2), "byMap": by_map, "byMaterial": by_mat,
           "list": [{"id": g["id"], "maps": sorted(g["maps"]), "uses": g["uses"], "first": g["first"],
                     "size": g.get("size"), "bytes": g.get("bytes"),
                     **({"normal": g["normal"]} if g.get("normal") else {}),
                     **({"error": g["error"]} if g.get("error") else {})} for g in order[:200]],
           "notSized": not_sized[:SAMPLES], "normalConvention": "OpenGL (+Y up), as Roblox reads normal maps"}
    return _verdict(out, findings, len(imgs), "image id", unread, truncated)


# ---------------------------------------------------------------- rbx_place_assets
CONTENT_PROPS = dict(IMAGE_PROPS, **{
    "MeshPart": [("MeshId", "mesh"), ("TextureID", "image")],
    "SpecialMesh": [("MeshId", "mesh"), ("TextureId", "image")],
    "Sound": [("SoundId", "audio")], "AudioPlayer": [("Asset", "audio")],
    "Animation": [("AnimationId", "animation")], "VideoFrame": [("Video", "video")],
    "Shirt": [("ShirtTemplate", "clothing")], "Pants": [("PantsTemplate", "clothing")],
    "ShirtGraphic": [("Graphic", "clothing")], "Tool": [("TextureId", "image")],
})
ASSET_TYPES = {1: "Image", 2: "TShirt", 3: "Audio", 4: "Mesh", 5: "Lua", 8: "Hat", 9: "Place", 10: "Model",
               11: "Shirt", 12: "Pants", 13: "Decal", 24: "Animation", 38: "Plugin", 40: "MeshPart", 62: "Video"}


def script_ids(root, max_scripts=5000):
    """([{id, path, line}], read count, None) of every asset id literal in the scripts under root, or (None, 0,
    refusal)."""
    from mif_roblox import domain_logic as DLG
    got, refusal = DLG._audit_sources(root, None, None, max_scripts)
    if got is None:
        return None, 0, refusal
    sources = got[0]
    out = []
    for s in sources:
        path = s.get("path")
        path = V.join_path(path) if isinstance(path, list) else path
        for ln, line in enumerate((s.get("source") or "").splitlines(), 1):
            for m in ASSET_ID.finditer(line):
                out.append({"id": int(m.group(1)), "path": path, "line": ln})
    return out, len(sources), None


@_tool
def rbx_place_assets(root: Any = "game", scripts: bool = True, info: bool = False) -> dict:
    "Roblox Studio: every asset id the place references under root ('game' reads the place's own services; or a path), in one table: the content properties of MeshPart, SpecialMesh, SurfaceAppearance, MaterialVariant, Decal and Texture, ParticleEmitter, Beam, Trail, ImageLabel, ImageButton, Sky, Sound, AudioPlayer, Animation, VideoFrame, Shirt, Pants, ShirtGraphic and Tool, and with scripts (default true) every rbxassetid:// or asset ?id= literal in the scripts there (script_scan). Each id with its kinds (mesh, image, audio, animation, video, clothing...), its uses and the first few paths (a script use with its line), and its load result: ContentProvider:GetAssetFetchStatus of rbxassetid://id (Success, Failure, TimedOut, Loading, or None for an id this Studio has not asked for), up to 500 ids. With info, a public Marketplace read for up to 100 ids (MarketplaceService:GetProductInfoAsync, as rbx_product_info; no key, nothing bought): the asset type, name and creator. Findings: load-failed (fail: Failure or TimedOut - a broken or private id), kind-mismatch (warn, with info: an id whose Marketplace type is not what its property takes, such as a Decal id in an image slot) and not-requested (info: None). A root with no asset id fails. Read only; nothing is uploaded or written."
    uses, unread, truncated, err = _image_uses(root, CONTENT_PROPS)
    if err:
        return err
    sids, nscripts = [], 0
    if scripts:
        sids, nscripts, refusal = script_ids(root)
        if sids is None:
            return refusal
    ids = {}
    for u in uses:
        g = ids.setdefault(u["id"], {"id": u["id"], "kinds": set(), "uses": 0, "paths": []})
        g["kinds"].add(u["map"] if u["map"] in ("mesh", "audio", "animation", "video", "clothing") else "image")
        g["uses"] += 1
        if len(g["paths"]) < 5:
            g["paths"].append("%s.%s" % (u["path"], u["prop"]))
    for s in sids:
        g = ids.setdefault(s["id"], {"id": s["id"], "kinds": set(), "uses": 0, "paths": []})
        g["kinds"].add("script")
        g["uses"] += 1
        if len(g["paths"]) < 5:
            g["paths"].append("%s:%d" % (s["path"], s["line"]))
    order = sorted(ids.values(), key=lambda g: (-g["uses"], g["id"]))
    status = _fetch_status(g["id"] for g in order)
    findings = {}
    want_type = {"mesh": ("Mesh", "MeshPart"), "audio": ("Audio",), "animation": ("Animation",), "video": ("Video",),
                 "image": ("Image",), "clothing": ("Shirt", "Pants", "TShirt", "Image")}
    for i, g in enumerate(order):
        st = status.get(g["id"], "not read (past %d)" % MAX_FETCH)
        g["fetchStatus"] = st
        if st in ("Failure", "TimedOut"):
            _finding(findings, "load-failed", "fail", g["paths"][0], "rbxassetid://%d answers %s: a broken, deleted or "
                     "private id" % (g["id"], st), "replace the id, or grant this experience the asset", id=g["id"])
        elif st == "None":
            _finding(findings, "not-requested", "info", g["paths"][0],
                     "Studio has not asked for rbxassetid://%d (a script id, or an instance not drawn)" % g["id"],
                     "load it once (a play test) to see its status", id=g["id"])
        if info and i < MAX_INFO:
            r = T.rbx_call("MarketplaceService", "GetProductInfoAsync", [g["id"], "Asset"], timeout=60)
            rec = r.get("value") if r.get("ok") and isinstance(r.get("value"), dict) else None
            if rec:
                creator = rec.get("Creator") if isinstance(rec.get("Creator"), dict) else {}
                tname = ASSET_TYPES.get(rec.get("AssetTypeId"), rec.get("AssetTypeId"))
                g["info"] = {"type": tname, "name": rec.get("Name"), "creator": creator.get("Name"),
                             "creatorType": creator.get("CreatorType")}
                kinds = g["kinds"] - {"script"}
                if len(kinds) == 1 and tname not in want_type.get(next(iter(kinds)), (tname,)):
                    _finding(findings, "kind-mismatch", "warn", g["paths"][0],
                             "id %d is a %s on Roblox, used as %s" % (g["id"], tname, next(iter(kinds))),
                             "use the %s inside it (a Decal's image id), or the right asset" % tname, id=g["id"])
            else:
                g["info"] = {"error": r.get("error") or "no record"}
    out = {"root": "game" if root in (None, "game") else V.join_path(V.split_path(root)), "ids": len(ids),
           "instanceUses": len(uses), "scriptUses": len(sids), "scriptsRead": nscripts,
           "byKind": {}, "byStatus": {},
           "assets": [{"id": g["id"], "kinds": sorted(g["kinds"]), "uses": g["uses"], "paths": g["paths"],
                       "fetchStatus": g["fetchStatus"], **({"info": g["info"]} if g.get("info") else {})}
                      for g in order]}
    for g in order:
        for k in g["kinds"]:
            out["byKind"][k] = out["byKind"].get(k, 0) + 1
        s = g["fetchStatus"] if isinstance(g["fetchStatus"], str) else "error"
        out["byStatus"][s] = out["byStatus"].get(s, 0) + 1
    return _verdict(out, findings, len(ids), "asset id", unread, truncated)


# ---------------------------------------------------------------- rbx_audio_audit
SOUND_PROPS = ["SoundId", "IsLoaded", "TimeLength", "Volume", "Looped", "Playing", "PlaybackSpeed", "RollOffMode",
               "RollOffMinDistance", "RollOffMaxDistance", "SoundGroup"]
PLAYER_PROPS = ["Asset", "IsReady", "TimeLength", "Volume", "Looping", "AutoLoad"]


@_tool
def rbx_audio_audit(root: Any = "game") -> dict:
    "Roblox Studio: every Sound and AudioPlayer under root ('game' reads the place's own services; or a path), with each SoundGroup. A Sound's SoundId, IsLoaded, TimeLength, Volume, Looped, Playing, PlaybackSpeed, RollOffMode, RollOffMinDistance, RollOffMaxDistance and SoundGroup; an AudioPlayer's Asset, IsReady, TimeLength, Volume, Looping and AutoLoad; each id's ContentProvider:GetAssetFetchStatus. Findings grouped by kind with count and paths: load-failed (fail: not loaded and its id answers Failure or TimedOut), empty-id (warn), loud (warn: Volume above 2), rolloff-inverted (warn: a sound in a part or attachment whose RollOffMaxDistance is not above RollOffMinDistance), not-loaded (info: not loaded, fetch not failed), silent (info: Volume 0), heard-everywhere (info: a positional sound with RollOffMaxDistance above 10000 studs), no-sound-group (info: not routed to a SoundGroup, so no mixer slider reaches it), playing-saved (info: Playing true is saved and starts on load) and duplicate (info: one id in several Sounds with the same settings). byGroup counts the Sounds per SoundGroup. Nothing is played. A root with no Sound or AudioPlayer fails. Read only."
    rows, truncated, err = collect(root, ["Sound", "AudioPlayer", "SoundGroup"])
    if err:
        return err
    unread, err = read(rows, lambda c: SOUND_PROPS if c == "Sound" else PLAYER_PROPS if c == "AudioPlayer"
                       else ["Volume"])
    if err:
        return err
    sounds = [r for r in rows if r["className"] == "Sound"]
    players = [r for r in rows if r["className"] == "AudioPlayer"]
    groups = [r for r in rows if r["className"] == "SoundGroup"]
    ids = {asset_id(r["values"].get("SoundId") if r["className"] == "Sound" else r["values"].get("Asset"))
           for r in sounds + players} - {None}
    status = _fetch_status(sorted(ids))
    cat = T._catalog()[0]
    findings, by_group, same = {}, {}, {}
    for r in sounds + players:
        v, path = r["values"], r["path"]
        is_sound = r["className"] == "Sound"
        uri = v.get("SoundId") if is_sound else v.get("Asset")
        n = asset_id(uri)
        loaded = v.get("IsLoaded") if is_sound else v.get("IsReady")
        st = status.get(n) if n else None
        r["fetchStatus"] = st
        if not uri:
            _finding(findings, "empty-id", "warn", path, "no %s set" % ("SoundId" if is_sound else "Asset"),
                     "set the id or remove the object")
        elif loaded is False and st in ("Failure", "TimedOut"):
            _finding(findings, "load-failed", "fail", path, "%s does not load (fetch %s): a broken, deleted or private "
                     "id" % (uri, st), "replace the id, or grant this experience the audio", id=n)
        elif loaded is False:
            _finding(findings, "not-loaded", "info", path, "not loaded yet (fetch %s)" % st,
                     "read again after Studio has fetched it", id=n)
        vol = v.get("Volume")
        if _num(vol) and vol > LOUD:
            _finding(findings, "loud", "warn", path, "Volume %s amplifies past twice the clip's level" % vol,
                     "lower it to 1 or less and raise its SoundGroup instead", volume=vol)
        elif vol == 0:
            _finding(findings, "silent", "info", path, "Volume 0", "remove it, or give it a level")
        if not is_sound:
            continue
        group = v.get("SoundGroup")
        by_group[group or "(none)"] = by_group.get(group or "(none)", 0) + 1
        if not group:
            _finding(findings, "no-sound-group", "info", path, "not routed to a SoundGroup: no mixer slider reaches it",
                     "set its SoundGroup (rbx_sound sound_group)")
        par = _parent(path)
        pr = T._rbx("resolve", target=V.split_path(par)) if par else {}
        positional = bool(pr.get("ok")) and (cat.is_a(pr.get("className") or "", "BasePart")
                                             or cat.is_a(pr.get("className") or "", "Attachment"))
        lo, hi = v.get("RollOffMinDistance"), v.get("RollOffMaxDistance")
        if positional and _num(lo) and _num(hi):
            if hi <= lo:
                _finding(findings, "rolloff-inverted", "warn", path, "RollOffMaxDistance %s is not above "
                         "RollOffMinDistance %s" % (hi, lo), "set the max above the min", min=lo, max=hi)
            elif hi > FAR:
                _finding(findings, "heard-everywhere", "info", path, "RollOffMaxDistance %s studs reaches a whole map"
                         % hi, "bring it down to where it should fade out", max=hi)
        if v.get("Playing"):
            _finding(findings, "playing-saved", "info", path, "Playing true is saved: it starts when the place loads",
                     "leave it off and play it from a script, unless it is ambient")
        if n:
            key = (n, v.get("Volume"), v.get("Looped"), v.get("PlaybackSpeed"), v.get("RollOffMode"), lo, hi, group)
            same.setdefault(key, []).append(path)
    for paths in same.values():
        for p in paths[1:]:
            _finding(findings, "duplicate", "info", p, "the same id and settings as %s" % paths[0],
                     "keep one Sound and play it from each place, or SoundService:PlayLocalSound for one-shots",
                     same=paths[0])
    out = {"root": "game" if root in (None, "game") else V.join_path(V.split_path(root)), "sounds": len(sounds),
           "audioPlayers": len(players), "soundGroups": [{"path": g["path"], "volume": g["values"].get("Volume")}
                                                       for g in groups],
           "ids": len(ids), "byGroup": by_group,
           "byStatus": {s: sum(1 for x in status.values() if x == s) for s in {x for x in status.values()
                                                                                 if isinstance(x, str)}},
           "list": [{"path": r["path"], "className": r["className"], "id": asset_id(r["values"].get("SoundId")
                                                                                   or r["values"].get("Asset")),
                     "loaded": r["values"].get("IsLoaded", r["values"].get("IsReady")),
                     "timeLength": r["values"].get("TimeLength"), "volume": r["values"].get("Volume"),
                     "fetchStatus": r.get("fetchStatus")} for r in (sounds + players)[:200]]}
    return _verdict(out, findings, len(sounds) + len(players), "Sound or AudioPlayer", unread, truncated)


# ---------------------------------------------------------------- rbx_vfx_preset
TEX = "rbxasset://textures/particles/"     # textures Studio and every client ship with (content/textures/particles)


def _seq(keys):
    return [list(k) for k in keys]


VFX = {
    "fire": [
        ("ParticleEmitter", "Flames", {"Texture": TEX + "fire_main.dds", "Rate": 45, "Lifetime": [0.6, 1.1],
                                       "Speed": [3, 5], "SpreadAngle": [12, 12], "LightEmission": 1, "LightInfluence": 0,
                                       "Acceleration": [0, 3, 0], "Rotation": [0, 360], "RotSpeed": [-60, 60],
                                       "Color": [[0, 1, 0.75, 0.3], [0.5, 1, 0.4, 0.1], [1, 0.6, 0.1, 0.05]],
                                       "Size": [[0, 1.6], [1, 0.4]], "Transparency": [[0, 0.2], [0.8, 0.5], [1, 1]]}),
        ("ParticleEmitter", "Smoke", {"Texture": TEX + "smoke_main.dds", "Rate": 8, "Lifetime": [2, 3], "Speed": [2, 3],
                                      "LightInfluence": 1, "Acceleration": [0, 1, 0], "Rotation": [0, 360],
                                      "RotSpeed": [-20, 20], "Color": [[0, 0.25, 0.25, 0.25], [1, 0.4, 0.4, 0.4]],
                                      "Size": [[0, 1.5], [1, 4]], "Transparency": [[0, 0.7], [1, 1]]}),
        ("PointLight", "Glow", {"Color": [1, 0.6, 0.25], "Brightness": 2, "Range": 12}),
    ],
    "smoke": [
        ("ParticleEmitter", "Smoke", {"Texture": TEX + "smoke_main.dds", "Rate": 14, "Lifetime": [3, 5],
                                      "Speed": [1.5, 3], "Drag": 0.5, "LightInfluence": 1, "Acceleration": [0, 0.8, 0],
                                      "Rotation": [0, 360], "RotSpeed": [-15, 15], "SpreadAngle": [15, 15],
                                      "Color": [[0, 0.45, 0.45, 0.45], [1, 0.6, 0.6, 0.6]],
                                      "Size": [[0, 2], [1, 6]], "Transparency": [[0, 0.5], [1, 1]]}),
    ],
    "explosion": [
        ("ParticleEmitter", "Core", {"Texture": TEX + "explosion01_core_main.dds", "Rate": 0, "Lifetime": [0.3, 0.6],
                                     "Speed": [10, 25], "SpreadAngle": [180, 180], "LightEmission": 1, "Drag": 4,
                                     "Rotation": [0, 360], "Color": [[0, 1, 0.9, 0.5], [0.4, 1, 0.5, 0.1],
                                                                     [1, 0.5, 0.1, 0.05]],
                                     "Size": [[0, 2], [1, 6]], "Transparency": [[0, 0], [1, 1]]}, 30),
        ("ParticleEmitter", "Smoke", {"Texture": TEX + "smoke_main.dds", "Rate": 0, "Lifetime": [1.5, 2.5],
                                      "Speed": [4, 8], "SpreadAngle": [180, 180], "Drag": 2, "LightInfluence": 1,
                                      "Rotation": [0, 360], "Color": [[0, 0.2, 0.2, 0.2], [1, 0.35, 0.35, 0.35]],
                                      "Size": [[0, 3], [1, 8]], "Transparency": [[0, 0.3], [1, 1]]}, 15),
        ("PointLight", "Flash", {"Color": [1, 0.6, 0.2], "Brightness": 6, "Range": 24}),
    ],
    "hit_spark": [
        ("ParticleEmitter", "Sparks", {"Texture": TEX + "fire_sparks_main.dds", "Rate": 0, "Lifetime": [0.15, 0.35],
                                       "Speed": [18, 30], "SpreadAngle": [60, 60], "LightEmission": 1, "Drag": 6,
                                       "Acceleration": [0, -20, 0], "Orientation": "VelocityParallel",
                                       "Color": [[0, 1, 1, 0.9], [1, 1, 0.7, 0.2]],
                                       "Size": [[0, 0.25], [1, 0]], "Transparency": [[0, 0], [1, 0.4]]}, 20),
    ],
    "pickup_glimmer": [
        ("ParticleEmitter", "Glimmer", {"Texture": TEX + "sparkles_main.dds", "Rate": 6, "Lifetime": [0.8, 1.4],
                                        "Speed": [0.3, 0.8], "SpreadAngle": [180, 180], "LightEmission": 1,
                                        "Rotation": [0, 360], "RotSpeed": [-90, 90],
                                        "Color": [[0, 1, 0.95, 0.6], [1, 1, 0.85, 0.3]],
                                        "Size": [[0, 0], [0.5, 0.5], [1, 0]], "Transparency": [[0, 0], [1, 0.3]]}),
        ("PointLight", "Glow", {"Color": [1, 0.9, 0.5], "Brightness": 1, "Range": 6}),
    ],
    "aura": [
        ("ParticleEmitter", "Rise", {"Texture": TEX + "sparkles_main.dds", "Rate": 25, "Lifetime": [1, 1.5],
                                     "Speed": [1, 2], "SpreadAngle": [10, 10], "LightEmission": 1,
                                     "Acceleration": [0, 1, 0], "Color": [[0, 0.4, 0.7, 1], [1, 0.6, 0.3, 1]],
                                     "Size": [[0, 0.4], [1, 0]], "Transparency": [[0, 0], [1, 0.5]]}),
        ("Beam", "Band", {"Width0": 4, "Width1": 4, "Segments": 20, "CurveSize0": 3, "CurveSize1": -3,
                          "LightEmission": 1, "FaceCamera": True, "Texture": TEX + "forcefield_glow_main.dds",
                          "TextureSpeed": 1, "Color": [[0, 0.4, 0.7, 1], [1, 0.6, 0.3, 1]],
                          "Transparency": [[0, 0.6], [1, 0.9]]}),
        ("PointLight", "Glow", {"Color": [0.5, 0.6, 1], "Brightness": 1, "Range": 10}),
    ],
}
SCALED = {"Speed": "range", "Size": "seq", "Range": "num", "Acceleration": "vec", "Width0": "num", "Width1": "num",
          "CurveSize0": "num", "CurveSize1": "num"}
BEAM_REACH = 2.5            # studs from the effect's centre to each end of a Beam (times scale)


def preset_items(preset, scale=1.0, color=None):
    """[(class, name, props, burst)] of a preset with scale and a tint applied: scale multiplies sizes, speeds,
    accelerations, light ranges and beam widths; color [r, g, b] replaces the first emitter's and the beam's colors
    (darkening to 60% at the end) and the light's."""
    out, tinted = [], False
    for item in VFX[preset]:
        cls, name, props = item[0], item[1], {k: (_seq(v) if isinstance(v, list) and v and isinstance(v[0], list)
                                                  else (list(v) if isinstance(v, list) else v))
                                              for k, v in item[2].items()}
        burst = item[3] if len(item) > 3 else 0
        for k, how in SCALED.items():
            if k not in props:
                continue
            v = props[k]
            if how == "num":
                props[k] = v * scale
            elif how in ("range", "vec"):
                props[k] = [x * scale for x in v]
            elif how == "seq":
                props[k] = [[t, x * scale] + rest for t, x, *rest in v]
        if color is not None:
            if cls == "PointLight":
                props["Color"] = list(color)
            elif cls == "Beam" or (cls == "ParticleEmitter" and not tinted):
                props["Color"] = [[0] + list(color), [1] + [c * 0.6 for c in color]]
                tinted = tinted or cls == "ParticleEmitter"
        out.append((cls, name, props, burst))
    return out


@_tool
def rbx_vfx_preset(preset: str, parent: Any = None, position: list = None, name: str = None, scale: float = 1.0,
                   color: list = None, capture: bool = True) -> dict:
    "Roblox Studio: a named effect built from ParticleEmitters, a Beam and a PointLight, in one undo step. preset is fire (flames, smoke, a warm light), smoke, explosion (a core and a smoke burst and a flash light: Rate 0, the burst size in each emitter's MifVfxBurst attribute for game code to Emit), hit_spark (a burst of streaks thrown along their velocity, falling), pickup_glimmer (slow twinkles and a soft light) or aura (rising motes, a curved glowing Beam band and a light). Textures are the particle images Studio and every client ship with (rbxasset://textures/particles). parent is a BasePart the effect hangs from; without it a new anchored, invisible, non-colliding Part goes under Workspace.MifScratch at position ([x, y, z], default [0, 5, 0]). The effect is an Attachment named name (default the preset's name, made unique) under that part holding the emitters and the light; an aura's Beam runs between two more attachments 2.5 studs below and above. scale (0.1-10) multiplies sizes, speeds, accelerations, light range and beam widths; color [r, g, b] (0-1) tints the first emitter, the beam and the light. Every property read back. Then each burst emitter Emits its burst and, with capture, the effect is framed and captured (rbx_screenshot; Studio draws nothing while its window is minimized, RB1037). rbx_undo takes the whole effect away in one step. Writes outside MifScratch: Full mode, or MifBridge's own scratch place."
    if preset not in VFX:
        return _no("preset is one of %s" % ", ".join(VFX))
    if not _num(scale) or not 0.1 <= scale <= 10:
        return _no("scale is 0.1-10")
    if color is not None and not (isinstance(color, list) and len(color) == 3 and all(_num(c) and 0 <= c <= 1
                                                                                       for c in color)):
        return _no("color is [r, g, b], each 0-1")
    if position is not None and not G._vec(position):
        return _no("position is [x, y, z]")
    if parent is not None and position is not None:
        return _no("give parent (a part the effect hangs from) or position (a new part there), not both")
    if name is not None and not (isinstance(name, str) and name and "." not in name):
        return _no("name is a non-empty name with no dot")
    cat, err = T._catalog()
    if err:
        return err
    pparts = V.split_path(parent) if parent is not None else ["Workspace", "MifScratch"]
    if not pparts:
        return _no("parent is a path to a BasePart", refusedRule="type")
    gate = DL._write_gate([pparts], "rbx_vfx_preset")
    if gate:
        return gate
    if parent is not None:
        rs = T._rbx("resolve", target=pparts)
        if not rs.get("ok"):
            return rs
        if not cat.is_a(rs.get("className") or "", "BasePart"):
            return _no("parent %s is a %s: the effect hangs from a BasePart" % (V.join_path(pparts), rs.get("className")),
                       refusedRule="type")
    elif not T._rbx("resolve", target=pparts).get("ok"):
        mk = T.rbx_create("Folder", "Workspace", name="MifScratch")
        if not mk.get("ok"):
            return mk
    items = preset_items(preset, scale, color)
    label = name or preset
    made, results = [], []

    def fail(res, why):
        cancelled = bool(T.rbx_undo_group("cancel").get("ok"))
        return dict(res, ok=False, verified=False, cancelled=cancelled, made=[],
                    error="%s; %s" % (why, "the undo group was cancelled, so nothing stays" if cancelled
                                      else "the cancel failed: %s may hold a part-made effect" % made))
    g = T.begin_group("MifBridge vfx " + label)
    if not g.get("ok"):
        return dict(g, ok=False, error="no undo group could be opened, so nothing was written: %s" % g.get("error"))
    if parent is None:
        pname = T._unique_name(pparts, "MifVfx_" + label)
        p = T.rbx_create("Part", V.join_path(pparts), name=pname, props={
            "Anchored": True, "CanCollide": False, "CanQuery": False, "CanTouch": False, "Transparency": 1,
            "Size": [1, 1, 1], "CFrame": {"position": list(position or [0, 5, 0])}})
        if not p.get("ok"):
            return fail(p, "the holder part was not made: %s" % p.get("error"))
        part = V.split_path(p["path"])
        made.append(p["path"])
    else:
        part = pparts
    a = T.rbx_create("Attachment", V.join_path(part), name=T._unique_name(part, label))
    if not a.get("ok"):
        return fail(a, "the effect's Attachment was not made: %s" % a.get("error"))
    att = a["path"]
    made.append(att)
    bursts = []
    for cls, iname, props, burst in items:
        props = dict(props)
        if cls == "Beam":
            ends = []
            for tag, y in (("Bottom", -BEAM_REACH * scale), ("Top", BEAM_REACH * scale)):
                e = T.rbx_create("Attachment", V.join_path(part), name=T._unique_name(part, "%s_%s" % (label, tag)),
                                 props={"Position": [0, y, 0]})
                if not e.get("ok"):
                    return fail(e, "the Beam's %s attachment was not made: %s" % (tag, e.get("error")))
                made.append(e["path"])
                ends.append(e["path"])
            props.update(Attachment0=ends[0], Attachment1=ends[1])
        r = T.rbx_create(cls, att, name=iname, props=props)
        results.append({"className": cls, "name": iname, "path": r.get("path"), "ok": r.get("ok"),
                        "verified": r.get("verified"), **({"mismatch": r["mismatch"]} if r.get("mismatch") else {})})
        if not r.get("ok") or not r.get("verified"):
            return fail(dict(r, items=results), "%s %s did not read back: %s" % (cls, iname, r.get("error")
                                                                                 or r.get("mismatch")))
        made.append(r["path"])
        if burst:
            s = T.rbx_attributes(r["path"], set={"MifVfxBurst": burst})
            if not s.get("ok"):
                return fail(s, "the MifVfxBurst attribute on %s was not set: %s" % (r["path"], s.get("error")))
            bursts.append((r["path"], burst))
    c = T.rbx_undo_group("commit")
    if not c.get("ok"):
        return dict(c, ok=False, made=made, error="the undo group did not commit: %s" % c.get("error"))
    out = {"ok": True, "verified": True, "preset": preset, "part": V.join_path(part), "attachment": att,
           "made": made, "items": results, "undoSteps": 1, "scale": scale, "color": color}
    emitted = []
    for path, n in bursts:
        e = T.rbx_call(path, "Emit", [n])
        emitted.append({"path": path, "count": n, "ok": bool(e.get("ok")), **({"error": e["error"]} if e.get("error")
                                                                             else {})})
    out["bursts"] = emitted
    if capture:
        pos = T.rbx_get_props(V.join_path(part), ["Position"]).get("values", {}).get("Position")
        if isinstance(pos, dict):
            c0 = [pos["x"], pos["y"], pos["z"]]
            cam = {"position": [c0[0], c0[1] + 2 * scale, c0[2] + 14 * scale], "look_at": [c0[0], c0[1] + scale, c0[2]]}
            from mif_roblox import domain_showcase as SC
            with SC._Window() as w:
                s = SC._shot(cam, 640, "vfx_" + preset, None)
            out["capture"] = dict({k: s.get(k) for k in ("ok", "file", "width", "height", "frame", "error") if k in s},
                                  camera=cam, **w.info())
        else:
            out["capture"] = {"ok": False, "error": "the part's Position did not read"}
    return out


# ---------------------------------------------------------------- rbx_lighting_audit
LIGHTING_PROPS = ["Brightness", "ExposureCompensation", "ClockTime", "Ambient", "OutdoorAmbient",
                  "EnvironmentDiffuseScale", "EnvironmentSpecularScale", "GlobalShadows", "LightingStyle"]
EFFECT_PROPS = {"ColorCorrectionEffect": ["Enabled", "Brightness", "Contrast", "Saturation"],
                "BloomEffect": ["Enabled", "Intensity", "Threshold", "Size"],
                "Atmosphere": ["Density", "Haze", "Glare", "Offset"],
                "BlurEffect": ["Enabled", "Size"]}
# Thresholds of a frame's luminance (0-255), chosen by eye as starting points and said so in the answer.
CRUSH, BLOW = 8, 247
CRUSHED_SHARE, BLOWN_SHARE, FLAT_SPREAD, DARK_MEAN, BRIGHT_MEAN = 0.15, 0.05, 60, 50, 205


def histogram(w, h, rgba, bins=16):
    """Luminance (Rec. 709) of every pixel: bins counts, mean, the 5th/50th/95th percentiles and the crushed (<= 8)
    and blown (>= 247) shares."""
    n = w * h
    counts = [0] * 256
    for i in range(n):
        y = int(0.2126 * rgba[4 * i] + 0.7152 * rgba[4 * i + 1] + 0.0722 * rgba[4 * i + 2] + 0.5)
        counts[min(255, y)] += 1

    def pct(p):
        k, acc = p * n, 0
        for v, c in enumerate(counts):
            acc += c
            if acc >= k:
                return v
        return 255
    mean = sum(v * c for v, c in enumerate(counts)) / n if n else 0
    step = 256 // bins
    return {"pixels": n, "bins": [sum(counts[b * step:(b + 1) * step]) for b in range(bins)], "mean": round(mean, 1),
            "p5": pct(0.05), "p50": pct(0.5), "p95": pct(0.95),
            "crushed": round(sum(counts[:CRUSH + 1]) / n, 4) if n else 0,
            "blown": round(sum(counts[BLOW:]) / n, 4) if n else 0}


def judge_frame(hist):
    """[(kind, why)] for one frame's histogram."""
    out = []
    if hist["crushed"] >= CRUSHED_SHARE:
        out.append(("crushed-blacks", "%.0f%% of the frame is at luminance %d or under" % (100 * hist["crushed"], CRUSH)))
    if hist["blown"] >= BLOWN_SHARE:
        out.append(("blown-highlights", "%.0f%% of the frame is at luminance %d or over" % (100 * hist["blown"], BLOW)))
    if hist["p95"] - hist["p5"] < FLAT_SPREAD:
        out.append(("flat-contrast", "the 5th to 95th percentile spread is %d (under %d)" % (
            hist["p95"] - hist["p5"], FLAT_SPREAD)))
    if hist["mean"] < DARK_MEAN:
        out.append(("too-dark", "the mean luminance is %s (under %d)" % (hist["mean"], DARK_MEAN)))
    elif hist["mean"] > BRIGHT_MEAN:
        out.append(("too-bright", "the mean luminance is %s (over %d)" % (hist["mean"], BRIGHT_MEAN)))
    return out


def suspects(kind, look):
    """The Lighting values that push a frame toward kind, as they read now."""
    L, fx = look.get("Lighting") or {}, look.get("effects") or {}
    cc = next((v for k, v in fx.items() if k.startswith("ColorCorrectionEffect") and v.get("Enabled")), {})
    bloom = next((v for k, v in fx.items() if k.startswith("BloomEffect") and v.get("Enabled")), {})
    atm = next((v for k, v in fx.items() if k.startswith("Atmosphere")), {})
    s = {}

    def lum(c):
        return 0.2126 * c["r"] + 0.7152 * c["g"] + 0.0722 * c["b"] if isinstance(c, dict) else None
    ec = L.get("ExposureCompensation")
    if kind in ("blown-highlights", "too-bright"):
        if _num(ec) and ec > 0:
            s["Lighting.ExposureCompensation"] = ec
        if _num(L.get("Brightness")) and L["Brightness"] > 3:
            s["Lighting.Brightness"] = L["Brightness"]
        if _num(cc.get("Brightness")) and cc["Brightness"] > 0:
            s["ColorCorrectionEffect.Brightness"] = cc["Brightness"]
        if _num(bloom.get("Threshold")) and bloom["Threshold"] < 1:
            s["BloomEffect.Threshold"] = bloom["Threshold"]
        if _num(bloom.get("Intensity")) and bloom["Intensity"] > 1:
            s["BloomEffect.Intensity"] = bloom["Intensity"]
    if kind in ("crushed-blacks", "too-dark"):
        if _num(ec) and ec < 0:
            s["Lighting.ExposureCompensation"] = ec
        for k in ("Ambient", "OutdoorAmbient"):
            if lum(L.get(k)) is not None and lum(L[k]) < 0.1:
                s["Lighting." + k] = L[k]
        ct = L.get("ClockTime")
        if _num(ct) and (ct < 6 or ct > 18.5):
            s["Lighting.ClockTime"] = ct
        if _num(cc.get("Contrast")) and cc["Contrast"] > 0.3:
            s["ColorCorrectionEffect.Contrast"] = cc["Contrast"]
        if _num(cc.get("Brightness")) and cc["Brightness"] < 0:
            s["ColorCorrectionEffect.Brightness"] = cc["Brightness"]
    if kind == "flat-contrast":
        if _num(atm.get("Haze")) and atm["Haze"] > 1.5:
            s["Atmosphere.Haze"] = atm["Haze"]
        if _num(atm.get("Density")) and atm["Density"] > 0.4:
            s["Atmosphere.Density"] = atm["Density"]
        if _num(cc.get("Contrast")) and cc["Contrast"] < 0:
            s["ColorCorrectionEffect.Contrast"] = cc["Contrast"]
        if L.get("GlobalShadows") is False:
            s["Lighting.GlobalShadows"] = False
        if _num(L.get("EnvironmentDiffuseScale")) and L["EnvironmentDiffuseScale"] > 0.8 \
                and lum(L.get("Ambient")) is not None and lum(L["Ambient"]) > 0.4:
            s["Lighting.Ambient"] = L["Ambient"]
    return s


def _look():
    """Lighting's values and its effects (and the Atmosphere) as they read now."""
    g = T.rbx_get_props("Lighting", LIGHTING_PROPS)
    look = {"Lighting": {k: v for k, v in (g.get("values") or {}).items()} if g.get("ok") else {"error": g.get("error")},
            "effects": {}}
    kids = T.rbx_find(root="Lighting", limit=200)
    for m in kids.get("matches") or []:
        cls = m.get("className")
        if cls in EFFECT_PROPS and V.split_path(m["path"])[:-1] == ["Lighting"]:
            r = T.rbx_get_props(m["path"], EFFECT_PROPS[cls])
            look["effects"]["%s %s" % (cls, V.split_path(m["path"])[-1])] = r.get("values") or {"error": r.get("error")}
    return look


@_tool
def rbx_lighting_audit(cameras: list = None, max_width: int = 640) -> dict:
    "Roblox Studio: how the place's lighting exposes, from captures. cameras is a list of 1-8 {position: [x, y, z], look_at: [x, y, z], fov?, name?}; without it the editor camera's own view (Workspace.CurrentCamera) is the one shot. Each view is captured in edit mode through rbx_screenshot (max_width 64-1920, the person's camera put back after; Studio draws nothing while its window is minimized, RB1037, and the Studio rbx_launch started for this port is restored without activation) and its luminance (Rec. 709) histogram read: 16 bins, mean, 5th, 50th and 95th percentiles, the crushed (luminance 8 or under) and blown (247 or over) shares. Findings per view, thresholds chosen by eye as starting points: crushed-blacks (15% or more crushed), blown-highlights (5% or more blown), flat-contrast (5th to 95th percentile spread under 60), too-dark (mean under 50) and too-bright (mean over 205), each with suspects - the Lighting, ColorCorrectionEffect, BloomEffect and Atmosphere values read now that push a frame that way (ExposureCompensation, Brightness, Ambient, OutdoorAmbient, ClockTime, Contrast, Threshold, Haze, Density...). Answers the look read (Lighting and its effects) and each view's file, size and histogram. Findings are warn: ok stays true with findings listed; a capture that fails or is blank fails. Read only: the camera is put back."
    if not isinstance(max_width, int) or isinstance(max_width, bool) or not 64 <= max_width <= 1920:
        return _no("max_width is 64-1920 pixels")
    if cameras is not None:
        if not isinstance(cameras, list) or not 1 <= len(cameras) <= 8:
            return _no("cameras is a list of 1-8 {position, look_at, fov?, name?}")
        for i, c in enumerate(cameras):
            if not isinstance(c, dict) or not G._vec(c.get("position")) or not G._vec(c.get("look_at")) \
                    or set(c) - {"position", "look_at", "fov", "name"}:
                return _no("camera %d is {position: [x, y, z], look_at: [x, y, z], fov?, name?}" % (i + 1))
    from mif_roblox import domain_showcase as SC
    from mif_roblox import png as P
    views = []
    if cameras is None:
        cur = T._rbx("get_props", target=["Workspace", "CurrentCamera"], props=["CFrame"])
        cf = G._cf((cur.get("values") or {}).get("CFrame")) if cur.get("ok") else None
        if cf is None:
            return _no("the editor camera's CFrame did not read: %s" % (cur.get("error") or "no value"), ran=True)
        rot, pos = cf["rotation"], cf["position"]
        look = [pos[0] - 10 * rot[2], pos[1] - 10 * rot[5], pos[2] - 10 * rot[8]]
        views = [{"name": "editor", "position": pos, "look_at": look}]
    else:
        views = [dict(c, name=c.get("name") or "view%d" % (i + 1)) for i, c in enumerate(cameras)]
    look = _look()
    findings, shots, problems = {}, [], []
    with SC._Window() as win:
        for v in views:
            cam = {"position": list(v["position"]), "look_at": list(v["look_at"])}
            if v.get("fov") is not None:
                cam["fov"] = v["fov"]
            s = SC._shot(cam, max_width, "lighting_%s" % re.sub(r"[^A-Za-z0-9_-]", "_", str(v["name"]))[:40], None)
            row = {"name": v["name"], "camera": cam, "ok": bool(s.get("ok")), "file": s.get("file"),
                   "size": [s.get("width"), s.get("height")]}
            if not s.get("ok"):
                row["error"] = s.get("error")
                problems.append("%s: %s" % (v["name"], s.get("error")))
                shots.append(row)
                continue
            with open(s["file"], "rb") as fh:
                w, h, rgba = P.decode_rgba(fh.read())
            row["histogram"] = histogram(w, h, rgba)
            row["findings"] = []
            for kind, why in judge_frame(row["histogram"]):
                sus = suspects(kind, look)
                row["findings"].append({"kind": kind, "why": why, "suspects": sus})
                _finding(findings, kind, "warn", v["name"], why, "change the suspects, then audit again",
                         suspects=sus)
            shots.append(row)
    out = {"views": shots, "look": look, "window": win.info(),
           "thresholds": {"crushedAtOrUnder": CRUSH, "blownAtOrOver": BLOW, "crushedShare": CRUSHED_SHARE,
                          "blownShare": BLOWN_SHARE, "flatSpread": FLAT_SPREAD, "darkMean": DARK_MEAN,
                          "brightMean": BRIGHT_MEAN, "chosen": "by eye, as starting points"}}
    out = _verdict(out, findings, sum(1 for s in shots if s.get("histogram")), "captured view")
    if problems:
        out.update(ok=False, error="; ".join(problems + ([out["error"]] if out.get("error") else [])))
    return out


# ---------------------------------------------------------------- rbx_cutscene
MARK = "-- MifBridge cutscene"
NO_GETVALUE = ("Spring", "Bezier")


def _lua_v3(v):
    return "Vector3.new(%s)" % ", ".join(repr(float(x)) for x in v)


def cutscene_source(name, keys, play_on_start=True):
    """The LocalScript's Luau: KEYS with times, positions, look-at points, field of view and each key's easing (the
    move INTO that key), played by RenderStepped with TweenService:GetValue. A Play BindableEvent under the script runs
    it again; Finished fires at the end."""
    lines = ["%s %s: written by rbx_cutscene. Each key's style and dir shape the move INTO it." % (MARK, name),
             "-- Fire script.Play (a BindableEvent) to run it; script.Finished fires when it ends.",
             'local RunService = game:GetService("RunService")',
             'local TweenService = game:GetService("TweenService")',
             "", "local KEYS = {"]
    for k in keys:
        lines.append("\t{t = %r, pos = %s, look = %s, fov = %r, style = Enum.EasingStyle.%s, dir = "
                     "Enum.EasingDirection.%s}," % (float(k["time"]), _lua_v3(k["position"]), _lua_v3(k["look_at"]),
                                                     float(k["fov"]), k["easing"], k["direction"]))
    lines += ["}", "local PLAY_ON_START = %s" % ("true" if play_on_start else "false"), "",
              'local playEvent = Instance.new("BindableEvent")', 'playEvent.Name = "Play"',
              "playEvent.Parent = script", 'local finished = Instance.new("BindableEvent")',
              'finished.Name = "Finished"', "finished.Parent = script", "local running = false", "",
              "local function play()",
              "\tif running then return end",
              "\trunning = true",
              "\tlocal camera = workspace.CurrentCamera",
              "\tlocal oldType, oldFov = camera.CameraType, camera.FieldOfView",
              "\tcamera.CameraType = Enum.CameraType.Scriptable",
              "\tlocal start = os.clock()",
              "\tlocal last = KEYS[#KEYS].t",
              "\twhile true do",
              "\t\tlocal now = os.clock() - start",
              "\t\tif now >= last then break end",
              "\t\tlocal i = 1",
              "\t\twhile KEYS[i + 1].t <= now do i += 1 end",
              "\t\tlocal a, b = KEYS[i], KEYS[i + 1]",
              "\t\tlocal alpha = TweenService:GetValue((now - a.t) / (b.t - a.t), b.style, b.dir)",
              "\t\tcamera.CFrame = CFrame.lookAt(a.pos:Lerp(b.pos, alpha), a.look:Lerp(b.look, alpha))",
              "\t\tcamera.FieldOfView = a.fov + (b.fov - a.fov) * alpha",
              "\t\tRunService.RenderStepped:Wait()",
              "\tend",
              "\tlocal k = KEYS[#KEYS]",
              "\tcamera.CFrame = CFrame.lookAt(k.pos, k.look)",
              "\tcamera.CameraType = oldType",
              "\tcamera.FieldOfView = oldFov",
              "\trunning = false",
              "\tfinished:Fire()",
              "end", "",
              "playEvent.Event:Connect(play)",
              "if PLAY_ON_START then",
              "\tif not game:IsLoaded() then game.Loaded:Wait() end",
              "\ttask.defer(play)",
              "end", ""]
    return "\n".join(lines)


def check_keys(keys, cat):
    """(keys with defaults, None) or (None, refusal)."""
    # TweenService:GetValue refuses Spring and Bezier ("does not support", measured 2026-11-29 on 0.748): the script
    # eases with it, so neither is offered
    styles = [s for s in cat.enums.get("EasingStyle") or [] if s not in NO_GETVALUE]
    dirs = cat.enums.get("EasingDirection") or []
    if not isinstance(keys, list) or not 2 <= len(keys) <= 50:
        return None, _no("keyframes is a list of 2-50 {time, position, look_at, fov?, easing?, direction?}")
    out, last = [], None
    for i, k in enumerate(keys):
        if not isinstance(k, dict) or set(k) - {"time", "position", "look_at", "fov", "easing", "direction"}:
            return None, _no("keyframe %d is {time, position, look_at, fov?, easing?, direction?}" % (i + 1))
        t = k.get("time")
        if not _num(t) or t < 0 or (i == 0 and t != 0) or (last is not None and t <= last):
            return None, _no("keyframe %d: time is seconds from the start, the first 0, each later than the one "
                             "before" % (i + 1))
        if not G._vec(k.get("position")) or not G._vec(k.get("look_at")):
            return None, _no("keyframe %d: position and look_at are [x, y, z]" % (i + 1))
        d = [k["look_at"][j] - k["position"][j] for j in range(3)]
        ln = math.sqrt(sum(x * x for x in d))
        if ln < 1e-3 or abs(d[1]) / ln > 0.9999:
            return None, _no("keyframe %d: look_at must differ from position and not be straight up or down "
                             "(CFrame.lookAt has no roll there)" % (i + 1))
        fov = k.get("fov", 70)
        if not _num(fov) or not 1 <= fov <= 120:
            return None, _no("keyframe %d: fov is 1-120 degrees" % (i + 1))
        e, dr = k.get("easing", "Sine"), k.get("direction", "InOut")
        if e not in styles or dr not in dirs:
            return None, _no("keyframe %d: easing is an Enum.EasingStyle (%s) and direction an Enum.EasingDirection "
                             "(%s)" % (i + 1, ", ".join(styles), ", ".join(dirs)))
        out.append({"time": float(t), "position": [float(x) for x in k["position"]],
                    "look_at": [float(x) for x in k["look_at"]], "fov": float(fov), "easing": e, "direction": dr})
        last = t
    return out, None


def sample(keys, t, alpha_of):
    """The camera {position, look_at, fov} at time t, as the script computes it: the segment's alpha from
    alpha_of(fraction, style, direction) (TweenService:GetValue), positions and look-at points lerped."""
    i = 0
    while i + 2 < len(keys) and keys[i + 1]["time"] <= t:
        i += 1
    a, b = keys[i], keys[i + 1]
    frac = min(1.0, max(0.0, (t - a["time"]) / (b["time"] - a["time"])))
    al = alpha_of(frac, b["easing"], b["direction"])
    lerp = lambda u, v: [u[j] + (v[j] - u[j]) * al for j in range(3)]  # noqa: E731
    return {"position": lerp(a["position"], b["position"]), "look_at": lerp(a["look_at"], b["look_at"]),
            "fov": a["fov"] + (b["fov"] - a["fov"]) * al, "alpha": al, "segment": i + 1}


def _tween_alpha(frac, style, direction):
    r = T.rbx_call("TweenService", "GetValue", [frac, style, direction])
    if not r.get("ok") or not _num(r.get("value")):
        raise RuntimeError("TweenService:GetValue(%s, %s, %s): %s" % (frac, style, direction, r.get("error")))
    return r["value"]


@_tool
def rbx_cutscene(keyframes: list, name: str = "MifCutscene", stills: int = 5, play_on_start: bool = True,
                 replace: bool = False, max_width: int = 640) -> dict:
    "Roblox Studio: a camera path from keyframes, written as a LocalScript named name under StarterPlayer.StarterPlayerScripts and previewed as stills. keyframes is a list of 2-50 {time (seconds from the start: the first 0, then rising), position [x, y, z], look_at [x, y, z], fov (1-120, default 70), easing (an Enum.EasingStyle but Spring and Bezier, which TweenService:GetValue refuses; default Sine), direction (an Enum.EasingDirection, default InOut)}; each key's easing shapes the move INTO it. The script sets the camera Scriptable, moves it every RenderStepped with TweenService:GetValue easing, position and look-at point lerped (CFrame.lookAt) and field of view blended, then puts the camera type and field of view back; it plays once the game has loaded when play_on_start (default true), and again whenever its Play BindableEvent fires; Finished fires at the end. The source is refused before writing if it does not compile; read back by sha256 (rbx_script_create). An existing script of that name is refused unless replace is true and it is one rbx_cutscene wrote (its first line says so). stills (0-12, default 5) frames evenly spaced along the path, start and end included, computed as the script does with Studio's own TweenService:GetValue, captured in edit mode (rbx_screenshot, max_width 64-1920; the person's camera put back after; Studio draws nothing while its window is minimized, RB1037). The script is a write outside MifScratch: Full mode, or MifBridge's own scratch place. A script editor write is not an undo step on Studio 0.748 (RB3089): remove it with rbx_destroy."
    cat, err = T._catalog()
    if err:
        return err
    keys, err = check_keys(keyframes, cat)
    if err:
        return err
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name):
        return _no("name is a script name: letters, digits and _, not starting with a digit")
    if not isinstance(stills, int) or isinstance(stills, bool) or not 0 <= stills <= 12:
        return _no("stills is 0-12")
    if not isinstance(max_width, int) or isinstance(max_width, bool) or not 64 <= max_width <= 1920:
        return _no("max_width is 64-1920 pixels")
    parent = ["StarterPlayer", "StarterPlayerScripts"]
    gate = DL._write_gate([parent + [name]], "rbx_cutscene")
    if gate:
        return gate
    source = cutscene_source(name, keys, bool(play_on_start))
    from mif_roblox import luau_syntax
    bad = luau_syntax.refusal(V.join_path(parent + [name]), source)
    if bad:
        return dict(bad, error="the generated cutscene does not compile (a bridge fault): %s" % bad["error"])
    out = {"path": V.join_path(parent + [name]), "keys": len(keys), "duration": keys[-1]["time"]}
    have = T._rbx("resolve", target=parent + [name])
    if have.get("ok"):
        if not replace:
            return _no("%s already exists (a %s): nothing written; replace true swaps a cutscene this tool wrote"
                       % (out["path"], have.get("className")), refusedRule="exists", path=out["path"])
        old = T.rbx_script_read(out["path"])
        if not (old.get("ok") and (old.get("source") or "").startswith(MARK)):
            return _no("%s is not a script rbx_cutscene wrote (its first line is not '%s ...'): nothing replaced"
                       % (out["path"], MARK), refusedRule="not-ours", path=out["path"])
        d = T.rbx_destroy(out["path"])
        if not d.get("ok"):
            return dict(d, ok=False, error="the old cutscene was not removed: %s" % d.get("error"))
        out["replaced"] = True
    made = T.rbx_script_create("LocalScript", V.join_path(parent), name, source)
    want = hashlib.sha256(source.encode("utf-8")).hexdigest()
    out["script"] = {k: made.get(k) for k in ("ok", "verified", "sha256", "error", "refusedRule") if k in made}
    if not made.get("ok") or made.get("sha256") != want:
        return dict(out, ok=False, verified=False, error="the script was not written as sent: %s" % (
            made.get("error") or "sha256 %s, sent %s" % (made.get("sha256"), want)))
    back = T.rbx_script_read(out["path"])
    out["readBack"] = {"sha256": back.get("sha256"), "same": back.get("sha256") == want}
    if back.get("sha256") != want:
        return dict(out, ok=False, verified=False, error="the script reads back as sha256 %s, sent %s" % (
            back.get("sha256"), want))
    shots, problems = [], []
    if stills:
        from mif_roblox import domain_showcase as SC
        times = [keys[-1]["time"] * i / (stills - 1) for i in range(stills)] if stills > 1 else [0.0]
        with SC._Window() as win:
            for i, t in enumerate(times):
                try:
                    at = sample(keys, t, _tween_alpha)
                except RuntimeError as exc:
                    problems.append(str(exc))
                    break
                cam = {"position": at["position"], "look_at": at["look_at"], "fov": at["fov"]}
                s = SC._shot(cam, max_width, "cutscene_%s_%02d" % (name, i + 1), None)
                shots.append({"time": round(t, 4), "segment": at["segment"], "alpha": _r(at["alpha"], 5),
                              "camera": _r(cam["position"], 4), "lookAt": _r(cam["look_at"], 4),
                              "fov": _r(cam["fov"], 3), "ok": bool(s.get("ok")), "file": s.get("file"),
                              **({"error": s["error"]} if s.get("error") else {})})
                if not s.get("ok"):
                    problems.append("still %d: %s" % (i + 1, s.get("error")))
        out["window"] = win.info()
    out.update(stills=shots, ok=not problems, verified=True, sha256=want,
               notChecked=["playback in a play test: the stills use the script's own formula and Studio's "
                           "TweenService:GetValue, not a running client"])
    if problems:
        out["error"] = "; ".join(problems)
    return out


T._join_late(__all__, globals())
