"""File work beside save and open: the copies a crash leaves to recover from, a bundle of assets written to its own
.blend, and the catalog file an asset library sorts by (2026-11-29).

  file_recover    the .blend backups (.blend1, .blend2 ... beside a file), the autosaves and quit.blend in Blender's
                  temporary folder, and any folder given: each with its size, time and the header read off its bytes
                  (version, compression), newest first. Read-only; recovering is bl_open_file on the path it names.
  asset_bundle    named datablocks, or every asset of this file, written to a NEW .blend with what they depend on
                  (bpy.data.libraries.write), the catalogs they use copied beside it, and the file read back
  asset_catalog   a library's blender_assets.cats.txt: LIST, ADD, RENAME (a catalog and every one under it, UUIDs kept
                  so assets keep their place) and REMOVE, each read back off the file

THE DATA PATH. A .blend's header is its first bytes: 'BLENDER', then the pointer size ('_' 4 bytes, '-' 8) and the
byte order ('v' little, 'V' big) and three version digits (306 = 3.6) - or, from 5.0, '17-01v0500' (a 17-byte header,
format 01, version 05.00). A zstd-compressed file (from 3.0; the default from 5.0) starts 28 B5 2F FD and is read
through the zstandard module Blender bundles. Catalogs are one line each, 'UUID:path:simple name', in
blender_assets.cats.txt at the library's root; ops_pose owns the reader and the line writer, and this module rewrites
the file only for RENAME and REMOVE, keeping every other line as it was. An asset points at its catalog by UUID
(AssetMetaData.catalog_id), so a renamed catalog keeps its assets; a removed one leaves them unassigned.
"""
import glob
import os
import re
import uuid as uuidlib

import bpy

from .ops_common import (MifOpError, check_output_path, file_before, reject_unknown, replaced_fields, take, take_bool,
                         take_int)


# ======================================================================================================= file_recover

FILE_RECOVER_PARAMS = ("file", "folders", "limit")
_BACKUP = re.compile(r"\.blend(\d+)$", re.I)
_AUTOSAVE = re.compile(r"autosave\.blend$", re.I)


def blend_header(path):
    """{version, pointerBytes, endian, compressed, format} off a .blend's first bytes; version None when unreadable."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
    except OSError as exc:
        return {"version": None, "error": str(exc)}
    out = {"compressed": None}
    if head[:4] == b"\x28\xb5\x2f\xfd":
        out["compressed"] = "zstd"
        try:
            import zstandard                                    # noqa: PLC0415 - bundled with Blender 3.x-5.x
            with open(path, "rb") as fh:
                head = zstandard.ZstdDecompressor().stream_reader(fh).read(64)
        except Exception as exc:                                # noqa: BLE001 - a broken stream is a finding
            out.update({"version": None, "error": "zstd: %s" % exc})
            return out
    elif head[:2] == b"\x1f\x8b":
        out["compressed"] = "gzip"
        import gzip                                             # noqa: PLC0415 - files saved before 3.0
        try:
            with gzip.open(path, "rb") as fh:
                head = fh.read(64)
        except OSError as exc:
            out.update({"version": None, "error": "gzip: %s" % exc})
            return out
    if not head.startswith(b"BLENDER"):
        out.update({"version": None, "error": "not a .blend (no BLENDER header)"})
        return out
    if head[7:9].isdigit():                                     # 5.0+: BLENDER17-01v0500
        v = head[13:17].decode("ascii", "replace")
        out.update({"format": head[10:12].decode("ascii", "replace"), "pointerBytes": 8,
                    "endian": "little" if head[12:13] == b"v" else "big",
                    "version": "%d.%d" % (int(v[:2]), int(v[2:])) if v.isdigit() else None})
    else:
        v = head[9:12].decode("ascii", "replace")
        out.update({"format": "legacy", "pointerBytes": 8 if head[7:8] == b"-" else 4,
                    "endian": "little" if head[8:9] == b"v" else "big",
                    "version": "%d.%d" % (int(v[0]), int(v[1:])) if v.isdigit() else None})
    return out


def _temp_base():
    t = bpy.context.preferences.filepaths.temporary_directory
    if t and os.path.isdir(bpy.path.abspath(t)):
        return os.path.abspath(bpy.path.abspath(t))
    return os.path.dirname(os.path.normpath(bpy.app.tempdir))


def op_file_recover(params):
    """List what a .blend can be recovered from, newest first: its backups (.blend1, .blend2 ...), Blender's autosaves
    and quit.blend in the temporary folder, and the .blend files of any folders given - each with size, modified time
    and the version and compression read off its header. Read-only; open one with bl_open_file.

    params:
      file (str)       the .blend whose backups to find (default the open file)
      folders (list)   more folders to look in (their .blend and .blendN files, not below)
      limit (int)      rows listed (default 50)
    """
    tail = "NOTHING was read."
    reject_unknown(params, FILE_RECOVER_PARAMS, "file_recover")
    raw = take(params, "file", default=None, kind=str)
    target = os.path.abspath(bpy.path.abspath(raw)) if raw else (bpy.data.filepath or None)
    if raw and not target.lower().endswith(".blend"):
        raise MifOpError("file '%s' is not a .blend. %s" % (raw, tail))
    folders = params.get("folders")
    if folders is not None:
        if not isinstance(folders, list) or not all(isinstance(f, str) for f in folders):
            raise MifOpError("folders is a list of folder paths. %s" % tail)
        missing = [f for f in folders if not os.path.isdir(bpy.path.abspath(f))]
        if missing:
            raise MifOpError("not folders: %s. %s" % (missing, tail))
    limit = take_int(params, "limit", default=50)
    if not 1 <= limit <= 2000:
        raise MifOpError("limit is 1-2000, got %d. %s" % (limit, tail))
    seen, rows = set(), []

    def add(p, kind):
        p = os.path.abspath(p)
        key = os.path.normcase(p)
        if key in seen or not os.path.isfile(p):
            return
        seen.add(key)
        st = os.stat(p)
        from .journal import iso                                # noqa: PLC0415 - the one UTC formatter
        rows.append({"path": p, "kind": kind, "bytes": int(st.st_size), "modified": iso(st.st_mtime),
                     "_mtime": st.st_mtime, "header": blend_header(p)})

    if target:
        for p in glob.glob(glob.escape(target) + "[0-9]*"):
            m = _BACKUP.search(p)
            if m:
                add(p, "backup")
    base = _temp_base()
    for p in glob.glob(os.path.join(glob.escape(base), "*.blend")):
        name = os.path.basename(p).lower()
        if name == "quit.blend":
            add(p, "quit")
        elif _AUTOSAVE.search(name):
            add(p, "autosave")
    for f in folders or ():
        d = os.path.abspath(bpy.path.abspath(f))
        for p in sorted(glob.glob(os.path.join(glob.escape(d), "*.blend*"))):
            n = os.path.basename(p)
            if n.lower().endswith(".blend") or _BACKUP.search(n):
                add(p, "backup" if _BACKUP.search(n) else "quit" if n.lower() == "quit.blend" else
                    "autosave" if _AUTOSAVE.search(n) else "file")
    tmt = os.path.getmtime(target) if target and os.path.isfile(target) else None
    rows.sort(key=lambda r: -r["_mtime"])
    for r in rows:
        r["newerThanFile"] = None if tmt is None else r["_mtime"] > tmt
        del r["_mtime"]
    fp = bpy.context.preferences.filepaths
    by_kind = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    return {"file": target, "fileExists": bool(target and os.path.isfile(target)), "candidates": rows[:limit],
            "candidateCount": len(rows), "byKind": by_kind, "temporaryFolder": base,
            "saveVersions": int(fp.save_version),
            "autoSave": {"enabled": bool(fp.use_auto_save_temporary_files), "minutes": int(fp.auto_save_time)},
            "recover": "bl_open_file filepath=<a candidate's path> (discard_unsaved over a dirty session) opens it; "
                       "bl_save_file then writes it where it belongs",
            "rule": "a backup is <file>.blendN beside the file (Blender keeps saveVersions of them, .blend1 the newest); "
                    "an autosave is *autosave.blend and quit.blend the session at its last quit, both in the temporary "
                    "folder; the version and compression come from each file's own header"}


# ======================================================================================================== asset_bundle

ASSET_BUNDLE_PARAMS = ("file", "filepath", "path", "datablocks", "assets", "overwrite", "relativePaths", "catalogs",
                       "compress")
_KINDS = {"OBJECT": "objects", "MATERIAL": "materials", "COLLECTION": "collections", "NODE_GROUP": "node_groups",
          "NODE_TREE": "node_groups", "ACTION": "actions", "WORLD": "worlds", "IMAGE": "images", "MESH": "meshes",
          "BRUSH": "brushes"}
_READ_BACK = ("objects", "meshes", "materials", "collections", "node_groups", "actions", "worlds", "images", "armatures",
              "textures", "brushes")
_ASSET_COLLS = ("objects", "materials", "collections", "node_groups", "actions", "worlds", "brushes")


def _file_names(path, assets_only=False):
    """{collection: [names]} of a .blend, read through libraries.load without linking anything."""
    libs_before = set(bpy.data.libraries)
    out = {}
    with bpy.data.libraries.load(path, assets_only=assets_only) as (src, _dst):
        for k in _READ_BACK:
            names = list(getattr(src, k, []) or [])
            if names:
                out[k] = sorted(names)
    for lib in [x for x in bpy.data.libraries if x not in libs_before]:
        bpy.data.libraries.remove(lib)
    return out


def op_asset_bundle(params):
    """Write datablocks - named ones, or every asset of this file - to a new .blend with everything they depend on, copy
    the catalogs their assets use into blender_assets.cats.txt beside it, and read the file back: what it holds, which
    of it came in as a dependency, which are assets. The open file and its path are not changed.

    params:
      file / filepath / path (str)  the .blend to write (not the open file)
      datablocks (list)             [{kind, name}] - kind OBJECT, MATERIAL, COLLECTION, NODE_GROUP, ACTION, WORLD, IMAGE,
                                    MESH or BRUSH
      assets (bool)                 or every datablock of this file marked as an asset
      overwrite (bool)              replace an existing file (default false: refused)
      relativePaths (bool)          external file paths made relative to the new file (default true)
      catalogs (bool)               copy the used catalogs beside the file (default true)
      compress (bool)               write it compressed (default false)
    """
    tail = "NOTHING was written."
    reject_unknown(params, ASSET_BUNDLE_PARAMS, "asset_bundle")
    raw = take(params, "file", "filepath", "path", required=True, kind=str)
    path = os.path.abspath(bpy.path.abspath(raw))
    if not path.lower().endswith(".blend"):
        raise MifOpError("file '%s' must end in .blend. %s" % (raw, tail))
    if bpy.data.filepath and os.path.normcase(path) == os.path.normcase(os.path.abspath(bpy.data.filepath)):
        raise MifOpError("'%s' is the open file - a bundle is a new file; bl_save_file writes this one. %s" % (path, tail))
    every = take_bool(params, "assets", default=False)
    raw_list = params.get("datablocks")
    if (raw_list is not None) == every:
        raise MifOpError("pass datablocks [{kind, name}] or assets true, one of them. %s" % tail)
    ids = []
    if every:
        for k in _ASSET_COLLS:
            ids += [x for x in getattr(bpy.data, k, []) if x.asset_data is not None and x.library is None]
        if not ids:
            raise MifOpError("no datablock of this file is marked as an asset - bl_mark_asset marks one. %s" % tail)
    else:
        if not isinstance(raw_list, list) or not raw_list:
            raise MifOpError("datablocks is a non-empty list of {kind, name}. %s" % tail)
        for i, d in enumerate(raw_list):
            if not isinstance(d, dict):
                raise MifOpError("datablocks[%d] is {kind, name}, got %r. %s" % (i, d, tail))
            extra = sorted(str(k) for k in d if k not in ("kind", "name"))
            if extra:
                raise MifOpError("datablocks[%d]: unknown key(s) %s - a row takes kind, name. %s"
                                 % (i, ", ".join(extra), tail))
            kind = str(take(d, "kind", required=True, kind=str)).upper()
            if kind not in _KINDS:
                raise MifOpError("datablocks[%d].kind %r is one of %s. %s" % (i, kind, ", ".join(sorted(_KINDS)), tail))
            name = take(d, "name", required=True, kind=str)
            idb = getattr(bpy.data, _KINDS[kind]).get(name)
            if idb is None:
                raise MifOpError("no %s named '%s'. %s" % (kind, name, tail))
            ids.append(idb)
    overwrite = take_bool(params, "overwrite", default=False)
    rel = take_bool(params, "relativePaths", default=True)
    want_cats = take_bool(params, "catalogs", default=True)
    compress = take_bool(params, "compress", default=False)
    if os.path.exists(path) and not overwrite:
        raise MifOpError("'%s' already exists - pass overwrite true to replace it. %s" % (path, tail))
    check_output_path(raw, path)
    from .ops_pose import _CATS, _read_catalogs, _write_catalog  # noqa: PLC0415 - the one catalog reader and writer
    used = sorted({x.asset_data.catalog_id for x in ids if x.asset_data is not None
                   and x.asset_data.catalog_id.strip("0-")})
    here = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else None
    by_uuid = {v.lower(): k for k, v in _read_catalogs(here).items()} if here else {}
    before = file_before(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.data.libraries.write(path, set(ids), path_remap="RELATIVE_ALL" if rel else "NONE", fake_user=True,
                             compress=compress)
    if not os.path.isfile(path) or os.path.getsize(path) <= 0:
        raise MifOpError("libraries.write reported no error and '%s' is %s." % (
            path, "empty" if os.path.isfile(path) else "not on disk"))
    cats_written, cats_unknown = [], []
    folder = os.path.dirname(path)
    if want_cats and used:
        there = {v.lower() for v in _read_catalogs(folder).values()}
        for cid in used:
            cpath = by_uuid.get(cid.lower())
            if cpath is None:
                cats_unknown.append(cid)
            elif cid.lower() not in there:
                _write_catalog((cid, cpath, folder))
                cats_written.append(cpath)
    in_file = _file_names(path)
    assets_in = _file_names(path, assets_only=True)
    asked = {}
    for x in ids:
        coll = next((k for k in _READ_BACK if getattr(bpy.data, k, None) is not None
                     and getattr(bpy.data, k).get(x.name) == x), None)
        asked.setdefault(coll, []).append(x.name)
    deps = {k: [n for n in v if n not in asked.get(k, [])] for k, v in in_file.items()}
    missing = {k: [n for n in v if n not in in_file.get(k, [])] for k, v in asked.items()}
    return {"file": path, "bytes": os.path.getsize(path), **replaced_fields(before),
            "written": {k: sorted(v) for k, v in asked.items()}, "inFile": in_file,
            "dependencies": {k: v for k, v in deps.items() if v} or None,
            "missingFromFile": {k: v for k, v in missing.items() if v} or None, "assetsInFile": assets_in,
            "catalogsWritten": cats_written, "catalogFile": os.path.join(folder, _CATS) if cats_written or (
                want_cats and used) else None, "catalogsNotFound": cats_unknown or None,
            "relativePaths": rel, "compressed": compress, "sessionFile": bpy.data.filepath or None,
            "next": "bl_set_asset_library ADD the folder to browse the bundle; bl_append_from_file brings one back",
            "rule": "bpy.data.libraries.write writes the datablocks and every datablock they use, each with a fake "
                    "user so the file keeps it; read back with libraries.load"}


# ======================================================================================================= asset_catalog

ASSET_CATALOG_PARAMS = ("action", "folder", "library", "path", "newPath", "force")
_CAT_LINE = re.compile(r"^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}):([^:]*)(?::(.*))?$")


def _cat_path(raw, key, tail):
    if not isinstance(raw, str) or not raw.strip("/ "):
        raise MifOpError("%s is a catalog path like 'Props/Crates', got %r. %s" % (key, raw, tail))
    if ":" in raw:
        raise MifOpError("%s may not hold ':' - the catalog file uses it between fields. %s" % (key, tail))
    return "/".join(p.strip() for p in raw.strip().split("/") if p.strip())


def _cat_lines(folder):
    """[(line, uuid or None, path or None)] - every line of the catalog file, catalogs parsed."""
    from .ops_pose import _CATS                                 # noqa: PLC0415
    p = os.path.join(folder, _CATS)
    if not os.path.isfile(p):
        return []
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh.read().splitlines():
            m = _CAT_LINE.match(line.strip())
            out.append((line, m.group(1).lower(), m.group(2)) if m and not line.lstrip().startswith("#")
                       else (line, None, None))
    return out


def _local_asset_catalogs():
    n = {}
    for k in _ASSET_COLLS:
        for x in getattr(bpy.data, k, []):
            if x.asset_data is not None and x.library is None:
                c = x.asset_data.catalog_id.lower()
                n.setdefault(c, []).append(x.name)
    return n


def _under(path, root):
    return path == root or path.startswith(root + "/")


def op_asset_catalog(params):
    """Edit an asset library's catalogs (blender_assets.cats.txt): LIST them with the assets of this file in each, ADD
    a path, RENAME a catalog and every one under it (UUIDs kept, so assets stay in them), REMOVE one and those under it.
    Each change is read back off the file.

    params:
      action (str)     LIST (default), ADD, RENAME or REMOVE
      folder (str)     the library's root folder | library (str) an asset library's name in the Preferences
                       (default the open file's folder - the Current File library)
      path (str)       the catalog (ADD, RENAME, REMOVE)
      newPath (str)    RENAME's new path
      force (bool)     REMOVE a catalog assets of this file are in (default false: refused)
    """
    reject_unknown(params, ASSET_CATALOG_PARAMS, "asset_catalog")
    action = str(take(params, "action", default="LIST", kind=str)).upper()
    if action not in ("LIST", "ADD", "RENAME", "REMOVE"):
        raise MifOpError("action is LIST, ADD, RENAME or REMOVE, got %r. NOTHING was changed." % action)
    tail = "NOTHING was read." if action == "LIST" else "NOTHING was changed."
    from .ops_pose import _CATS, _library, _write_catalog          # noqa: PLC0415
    if params.get("folder") is not None and params.get("library") is not None:
        raise MifOpError("pass folder or library, not both. %s" % tail)
    if params.get("library") is not None:
        _name, folder = _library(take(params, "library", kind=str), "read" if action == "LIST" else "changed")
    elif params.get("folder") is not None:
        folder = os.path.abspath(bpy.path.abspath(take(params, "folder", kind=str)))
        if not os.path.isdir(folder):
            raise MifOpError("folder '%s' is not a folder. %s" % (folder, tail))
    else:
        if not bpy.data.filepath:
            raise MifOpError("this file is not saved, so the Current File library has no folder - save it or pass "
                             "folder or library. %s" % tail)
        folder = os.path.dirname(bpy.data.filepath)
    for k in ("path", "newPath", "force"):
        if params.get(k) is not None and (action == "LIST" or (k == "newPath" and action != "RENAME")
                                         or (k == "force" and action != "REMOVE")):
            raise MifOpError("%s does not apply to %s. %s" % (k, action, tail))
    lines = _cat_lines(folder)
    cats = [(u, p) for _l, u, p in lines if u]
    by_path = {p: u for u, p in cats}
    local = _local_asset_catalogs()
    changed, removed_assets = None, None
    cat_file = os.path.join(folder, _CATS)
    if action != "LIST":
        path = _cat_path(params.get("path"), "path", tail)
        if action == "ADD":
            if path in by_path:
                raise MifOpError("catalog '%s' is already there (%s). %s" % (path, by_path[path], tail))
            check_output_path(cat_file, cat_file, "changed")
            cid = str(uuidlib.uuid4())
            _write_catalog((cid, path, folder))
            changed = {"added": {"uuid": cid, "path": path}}
        else:
            # A PARENT NEED NOT HAVE A LINE: 'Props' is a catalog in the browser when only 'Props/Metal' is written
            hit = {u for u, p in cats if _under(p, path)}
            if not hit:
                raise MifOpError("no catalog '%s' in %s, nor any under it; there are: %s. %s" % (
                    path, cat_file, sorted(by_path)[:30] or "(none)", tail))
            if action == "RENAME":
                new = _cat_path(params.get("newPath"), "newPath", tail)
                if new == path or _under(new, path):
                    raise MifOpError("newPath '%s' is the catalog itself or under it. %s" % (new, tail))
                clash = sorted(p for u, p in cats if _under(p, new) and u not in hit)
                if clash:
                    raise MifOpError("newPath '%s' is taken: %s. %s" % (new, clash, tail))
                out, moved = [], []
                for line, u, p in lines:
                    if u in hit:
                        np_ = new + p[len(path):]
                        out.append("%s:%s:%s" % (u, np_, np_.replace("/", "-")))
                        moved.append({"uuid": u, "from": p, "to": np_})
                    else:
                        out.append(line)
                changed = {"renamed": moved}
            else:
                inside = {u: local[u] for u in hit if u in local}
                force = take_bool(params, "force", default=False)   # read whatever the file holds, not only when
                if inside and not force:                             # assets are inside, so a bad value always refuses
                    raise MifOpError("assets of this file are in '%s' or under it: %s - they would show as unassigned. "
                                     "Pass force true to remove it anyway. %s" % (path, inside, tail))
                out = [line for line, u, _p in lines if u not in hit]
                changed = {"removed": sorted(p for u, p in cats if u in hit)}
                removed_assets = inside or None
            check_output_path(cat_file, cat_file, "changed")
            with open(cat_file, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(out) + "\n")
        lines = _cat_lines(folder)
        cats = [(u, p) for _l, u, p in lines if u]
    rows = [{"uuid": u, "path": p, "assetsInFile": sorted(local.get(u, []))} for u, p in sorted(cats, key=lambda c: c[1])]
    return {"action": action, "folder": folder, "catalogFile": cat_file, "fileExists": os.path.isfile(cat_file),
            "catalogs": rows, "catalogCount": len(rows), "changed": changed, "assetsLeftUnassigned": removed_assets,
            "rule": "a catalog is a line UUID:path:simple name in blender_assets.cats.txt at the library's root; an asset "
                    "holds the UUID, so a rename keeps its assets and a removal leaves them unassigned"}


OPS = {
    "file_recover": op_file_recover,
    "asset_bundle": op_asset_bundle,
    "asset_catalog": op_asset_catalog,
}
