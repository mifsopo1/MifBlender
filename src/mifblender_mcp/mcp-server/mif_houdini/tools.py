# Copyright 2026 Mifsopo. All Rights Reserved.
"""The hou_* tools: one typed function per Houdini endpoint, plus the hand-offs
mif_send_to_houdini and mif_send_from_houdini (section 12).

Every tool goes through backend._houdini with the endpoint's own parameter names: test_houdini_offline holds each tool's
endpoint and keys to tools/houdini-addon/python/mifhoudini/endpoints.json, the one table.
"""
import os
import time

from mif_houdini import backend
from mif_houdini.backend import _houdini

# The other backends' transports, handed in by server.py's _load_houdini (server._blender, server._post). None when this
# module runs alone.
BLENDER = None
UNREAL = None
EXPORT_TIMEOUT = 600.0
# How close a hand-off's sizes must agree, relative (with a floor in metres): the same file read by two programs.
SIZE_TOL = 1e-3
SIZE_FLOOR_M = 1e-4


def hou_use(pid: int = None) -> dict:
    "Pin this MCP server to one listening Houdini by its pid (when several are running); no pid unpins. Changes nothing in Houdini."
    return backend.use(pid)


def hou_instances() -> dict:
    "List the listening Houdinis with the MifHoudini package: pid, port, Houdini version from the registry, checked against the process table; the write mode and .hip as each one answers now (live true), or live false with the start values under atStart when it does not answer within 3 s."
    rows = backend.list_instances()
    return {"ok": True, "instances": [backend.live_public(r) for r in rows], "count": len(rows),
            "pinned": backend._PIN["pid"], "registry": backend.registry_dir()}


def hou_status() -> dict:
    "Houdini's identity and state: ready, or starting, stalled, down, noInstance, selectInstance, wrongInstance with what to do; the licence, the write mode and the scratch network and folder. Says untestedHoudini on a version no suite has run on."
    return backend.state_of()


def hou_describe_endpoint(name: str) -> dict:
    "One Houdini endpoint's row from the package's table: access (read, observe, write), every param with type, required and doc."
    return _houdini("describe_endpoint", name=name)


def hou_self_audit() -> dict:
    "The Houdini bridge's write mode (scratch, read or full, set only by a person; below full mode nothing over the bridge runs code), version, licence, port, scratch network and folder, and every endpoint's access, from the same table the gate reads."
    return _houdini("self_audit")


def hou_request_status(requestId: str, includeResult: bool = None) -> dict:
    "What became of a request id in Houdini: running, done (with its reply when includeResult and kept) or unknown, plus the instance's start time. When this server sent the id to a Houdini that has since restarted, unknown carries instanceChanged true and sentTo: the outcome is unknown, so read the target."
    return _houdini("request_status", requestId=requestId, includeResult=includeResult)


def hou_scene_info() -> dict:
    "The open Houdini .hip: path, unsaved changes, fps, frame range, current frame, metres per unit, licence and version."
    return _houdini("scene_info")


def hou_node_tree(root: str = None, depth: int = None, limit: int = None) -> dict:
    "A Houdini network's children, depth first: path, type, category, display/render/bypass flags, error and warning counts. root defaults to /obj, depth to 2 (levels below root; 0 returns the root alone)."
    return _houdini("node_tree", root=root, depth=depth, limit=limit)


def hou_node_get(node: str, parms: list = None, allParms: bool = None) -> dict:
    "A Houdini node's type, parameters (value, and expression with its language), inputs, outputs, flags, position, errors and warnings. parms names the ones to read; default every parameter not at its default."
    return _houdini("node_get", node=node, parms=parms, allParms=allParms)


def hou_node_type_describe(category: str, node_type: str) -> dict:
    "A Houdini node type's parameter templates (name, label, type, size, default, menu items, folder), input count range, and whether it is a digital asset. Ask this before naming a parameter; never guess one. category is Sop, Object, Lop, Dop, Top, Cop2, Driver, Vop or Chop."
    return _houdini("node_type_describe", category=category, **{"type": node_type})


def hou_node_types_list(category: str, filter: str = None, limit: int = None) -> dict:  # noqa: A002 - the endpoint's name
    "The Houdini node type names of a category (Sop, Object, Lop, Dop, Top, Cop2, Driver, Vop, Chop), filtered by a substring of the name or label, with each one's label."
    return _houdini("node_types_list", category=category, filter=filter, limit=limit)


def hou_geometry_info(node: str) -> dict:
    "A Houdini SOP's cooked geometry: point, primitive and vertex counts, bounds (min, max, size, centre), attributes (name, class, type, size), groups and primitive types. Cooks the node."
    return _houdini("geometry_info", node=node)


def hou_geometry_attrib_values(node: str, attrib: str, attribClass: str = None, offset: int = None,
                               limit: int = None) -> dict:
    "The values of one attribute of a Houdini SOP's cooked geometry (P, N, Cd, uv...), from offset, at most limit elements. attribClass is point (default), prim, vertex or detail."
    return _houdini("geometry_attrib_values", node=node, attrib=attrib, attribClass=attribClass, offset=offset,
                    limit=limit)


def hou_node_cook(node: str, force: bool = None) -> dict:
    "Cook a Houdini node and return its errors, warnings and cook time. ok is false when it cooks with errors."
    return _houdini("node_cook", node=node, force=force)


def hou_frame_set(frame: float) -> dict:
    "Set Houdini's current frame and read it back. Nothing on disk, nothing in the undo history."
    return _houdini("frame_set", frame=frame)


def hou_node_create(node_type: str, parent: str = None, name: str = None, parms: dict = None,
                    moveToGoodPosition: bool = None) -> dict:
    "Create a Houdini node (node_type: geo, box, attribwrangle...) under a parent as one undo group, with parms set and read back. In scratch mode, the default, the parent must be /obj/_mif or under it; no parent means /obj/_mif. A bad parm takes the new node back out, and /obj/_mif when the call made it. Below full mode a node type that runs code (python..., shell, scriptsolver, fetch, ropfetch...) is refused (code-runs)."
    return _houdini("node_create", parent=parent, name=name, parms=parms, moveToGoodPosition=moveToGoodPosition,
                    **{"type": node_type})


def hou_node_delete(nodes: list) -> dict:
    "Delete Houdini nodes and their children as one undo group, read back as gone. Manager networks (/obj, /out, /stage) are refused."
    return _houdini("node_delete", nodes=nodes)


def hou_node_rename(node: str, name: str) -> dict:
    "Rename a Houdini node, read back. Refused when a sibling has the name."
    return _houdini("node_rename", node=node, name=name)


def hou_node_connect(source: str, target: str, input: int = None, output: int = None) -> dict:  # noqa: A002
    "Wire a Houdini node's output into another node's input as one undo group, read back from the input side."
    return _houdini("node_connect", source=source, target=target, input=input, output=output)


def hou_node_disconnect(node: str, input: int = None) -> dict:  # noqa: A002
    "Clear one input of a Houdini node, read back as empty."
    return _houdini("node_disconnect", node=node, input=input)


def hou_parm_set(node: str, values: dict) -> dict:
    "Set parameters on a Houdini node as one undo group, each converted by its parameter template and read back: a number, a string, a bool for a toggle, a list for a tuple (t, r, s, a colour), a menu token, or {expression, language} with language hscript or python. An unknown parameter or a wrong shape refuses the whole call with nothing changed. Below full mode code is refused (code-runs): a python expression, an hscript expression or backtick string calling system, run, unix or python*, and a script parameter (a non-VEX script editor, or a ROP's pre/post render script)."
    return _houdini("parm_set", node=node, values=values)


def hou_node_flags_set(node: str, display: bool = None, render: bool = None, bypass: bool = None,
                       template: bool = None) -> dict:
    "Set a Houdini node's display, render, bypass and template flags, read back."
    return _houdini("node_flags_set", node=node, display=display, render=render, bypass=bypass, template=template)


def hou_wrangle_set(node: str, snippet: str, runOver: str = None) -> dict:
    "Set a Houdini Attribute Wrangle's VEX snippet (runOver points, primitives, vertices, detail or numbers), cook it, and return the VEX compile errors and warnings. The write stands even when the code does not compile; ok is false then, with vexErrors."
    return _houdini("wrangle_set", node=node, snippet=snippet, runOver=runOver)


def hou_export_geometry(node: str, file: str, overwrite: bool = None, frame: float = None) -> dict:
    "Write a Houdini SOP's cooked geometry to a file, the format from the extension: .bgeo.sc, .bgeo, .obj, .ply, .fbx, .gltf, .glb, .abc, .usd, .usda, .usdc. The file is read back (size, and point count where Houdini loads it). In scratch mode the file must be under the scratch folder; a bare name goes there. frame cooks and writes that frame, then puts Houdini back on the frame it was on."
    return _houdini("export_geometry", node=node, file=file, overwrite=overwrite, frame=frame, _timeout=EXPORT_TIMEOUT)


def hou_import_file(file: str, name: str = None) -> dict:
    "Read a geometry file (.bgeo, .bgeo.sc, .obj, .ply, .abc, .gltf, .glb, .fbx) into a new Geometry object under /obj/_mif in Houdini (an Alembic SOP for .abc, a glTF SOP for .gltf and .glb, a File SOP for the rest, importFBX for .fbx), and read it back: the reply's geometry is what hou_geometry_info returns, summed over the meshes for an .fbx."
    return _houdini("import_file", file=file, name=name, _timeout=EXPORT_TIMEOUT)


def hou_hip_save(file: str = None) -> dict:
    "Save the Houdini .hip. Outside full mode only as a new path under the scratch folder (an existing file is refused); with no file in full mode, save in place. A non-commercial licence writes .hipnc, which is the file read back. The scratch folder stays where it was when the listener started; a save-as does not move it."
    return _houdini("hip_save", file=file)


# ---------------------------------------------------------------------------------------------------------------------
# Hand-offs. Houdini is Y up, Blender and Unreal Z up: a size (x, y, z) in Houdini is
# (x, z, y) in the other two - Unreal in centimetres.
# ---------------------------------------------------------------------------------------------------------------------
def _size_check(expected, measured):
    """(ok, per-axis ratio measured/expected) for two sizes in the same frame and unit."""
    ratios, ok = [], True
    for e, m in zip(expected, measured):
        e, m = float(e), float(m)
        ratios.append(round(m / e, 6) if abs(e) > 1e-12 else None)
        if abs(e - m) > max(SIZE_FLOOR_M, SIZE_TOL * abs(e)):
            ok = False
    return ok, ratios


def _swap_up(size):
    """A size between Y up (Houdini) and Z up (Blender, Unreal): (x, y, z) <-> (x, z, y), its own inverse."""
    return [size[0], size[2], size[1]]


def _blender_world_size(objects):
    if not objects:
        return None, {"error": "no objects to measure"}
    info = BLENDER("object_info", object=objects[0], objects=objects[1:] or None)
    if not info.get("ok", True) or info.get("error"):
        return None, info
    if len(objects) > 1:
        return info.get("unionBoundsWorldSizeBU"), info
    return ((info.get("object") or {}).get("boundsWorldSizeBU")), info


def mif_send_to_houdini(objects: list, name: str = None) -> dict:
    "Blender to Houdini in one call: the named Blender objects are written as glTF (.glb) into Houdini's scratch folder, read into a new Geometry object under /obj/_mif, and checked: Houdini's bounds against Blender's world bounds, Z up turned Y up. Blender and Houdini must share a disk."
    tail = "NOTHING was written."
    if BLENDER is None:
        return {"ok": False, "error": "no Blender transport here: this runs from the MCP server. %s" % tail}
    if not isinstance(objects, list) or not objects or not all(isinstance(o, str) for o in objects):
        return {"ok": False, "error": "objects is a list of Blender object names. %s" % tail}
    name = name or objects[0]
    if not backend.SEND_NAME.match(name):
        return {"ok": False, "error": "name goes in a folder and a file name: letters, digits, _ and -, got %r. %s"
                                      % (name, tail)}
    st = backend.state_of()
    if not st.get("ok"):
        return dict(st, step="hou_status")
    if st.get("mode") == "read":
        return {"ok": False, "refusedRule": "read-mode", "step": "hou_status",
                "error": "Houdini's bridge is in read mode; a send writes. %s" % tail}
    folder = st.get("scratchFolder")
    if not folder:
        return {"ok": False, "step": "hou_status", "error": "Houdini named no scratch folder. %s" % tail}
    size_bl, info = _blender_world_size(objects)
    if size_bl is None:
        return {"ok": False, "step": "bl_object_info", "error": (info or {}).get("error") or "Blender gave no world "
                "bounds for %s. %s" % (objects, tail)}
    glb = os.path.join(folder, name, name + ".glb")
    sent = BLENDER("export_scene", objects=objects, file=glb)
    if not sent.get("ok", True) or sent.get("error"):
        return {"ok": False, "step": "bl_export_scene", "error": sent.get("error")}
    steps = ["bl_object_info", "bl_export_scene"]
    imp = hou_import_file(glb, name=name)
    steps.append("hou_import_file")
    out = {"ok": True, "file": glb, "completed": steps, "houdiniObject": imp.get("object"), "houdiniNode": imp.get("node")}
    if not imp.get("ok"):
        return dict(out, ok=False, step="hou_import_file", error=imp.get("error"), leftBehind=glb, importReply=imp)
    bounds = (imp.get("geometry") or {}).get("bounds") or {}
    size_hou = bounds.get("size")
    out["sizeBlender"] = size_bl
    out["sizeHoudini"] = size_hou
    if not size_hou:
        return dict(out, ok=False, error="imported, and the geometry has no bounds to measure")
    ok, ratios = _size_check(_swap_up(size_bl), size_hou)
    out["sizeMatches"] = ok
    out["ratios"] = ratios
    if not ok:
        out["ok"] = False
        out["error"] = ("imported, and Houdini's size %s is not Blender's %s turned Y up (ratios %s): the axis or unit "
                        "reading is wrong for this route" % (size_hou, size_bl, ratios))
    return out


def mif_send_from_houdini(node: str, target: str, name: str = None, destination: str = None,
                          save: bool = None) -> dict:
    "Houdini to Blender or Unreal in one call: a SOP's cooked geometry written by Houdini (glTF for blender, FBX for unreal) into its scratch folder, imported (Blender beside the scene, not cleared; Unreal as a static mesh under destination, /Game/...), and checked: the imported size against Houdini's bounds, Y up turned Z up, Unreal in centimetres. Refused in read mode before anything cooks. The programs must share a disk."
    tail = "NOTHING was written."
    if target not in ("blender", "unreal"):
        return {"ok": False, "error": "target is blender or unreal, got %r. %s" % (target, tail)}
    link = BLENDER if target == "blender" else UNREAL
    if link is None:
        return {"ok": False, "error": "no %s transport here: this runs from the MCP server. %s" % (target, tail)}
    name = name or (node.rstrip("/").rsplit("/", 1)[-1] if isinstance(node, str) else None)
    if not name or not backend.SEND_NAME.match(name):
        return {"ok": False, "error": "name goes in a folder and a file name: letters, digits, _ and -, got %r. %s"
                                      % (name, tail)}
    if target == "unreal" and not (isinstance(destination, str) and destination.startswith("/")):
        return {"ok": False, "error": "destination is an Unreal content folder such as /Game/Houdini. %s" % tail}
    st = backend.state_of()
    if not st.get("ok"):
        return dict(st, step="hou_status")
    if st.get("mode") == "read":
        return {"ok": False, "refusedRule": "read-mode", "step": "hou_status",
                "error": "Houdini's bridge is in read mode; a send writes a file. %s" % tail}
    folder = st.get("scratchFolder")
    if not folder:
        return {"ok": False, "step": "hou_status", "error": "Houdini named no scratch folder. %s" % tail}
    ext = ".glb" if target == "blender" else ".fbx"
    path = os.path.join(folder, name, name + ext)
    exp = hou_export_geometry(node, path)
    steps = ["hou_export_geometry"]
    if not exp.get("ok"):
        return {"ok": False, "step": "hou_export_geometry", "error": exp.get("error"), "exportReply": exp,
                "completed": steps}
    src = (exp.get("source") or {}).get("bounds") or {}
    size_hou = src.get("size")
    mpu = exp.get("metresPerUnit") or 1.0
    if not size_hou:
        return {"ok": False, "step": "hou_export_geometry", "error": "the SOP has no bounds to send", "completed": steps}
    size_m = [float(s) * float(mpu) for s in size_hou]
    out = {"ok": True, "file": path, "completed": steps, "sizeHoudini": size_hou, "metresPerUnit": mpu,
           "licence": exp.get("licence")}
    if target == "blender":
        imp = BLENDER("import_mesh", file=path, clearScene=False)
        steps.append("bl_import_mesh")
        if not imp.get("ok", True) or imp.get("error"):
            return dict(out, ok=False, step="bl_import_mesh", error=imp.get("error"), leftBehind=path)
        made = [o.get("name") for o in imp.get("imported") or [] if isinstance(o, dict) and o.get("type") == "MESH"]
        out["blenderObjects"] = made
        if not made:
            return dict(out, ok=False, step="bl_import_mesh", error="the import made no mesh object")
        measured, _info = _blender_world_size(made)
        steps.append("bl_object_info")
        expected = _swap_up(size_m)
        unit = "m"
    else:
        imp = UNREAL("import_asset", _timeout=EXPORT_TIMEOUT, file=path.replace("\\", "/"), destination=destination,
                     name=name, save=save)
        steps.append("import_asset")
        if not imp.get("ok"):
            return dict(out, ok=False, step="import_asset", error=imp.get("error"), leftBehind=path)
        meshes = [r for r in imp.get("imported") or [] if isinstance(r, dict)
                  and str(r.get("class", "")).endswith("StaticMesh") and r.get("objectPath")]
        if len(meshes) != 1:
            return dict(out, ok=False, step="import_asset", error="expected ONE static mesh from the import, got %s"
                        % [r.get("class") for r in imp.get("imported") or [] if isinstance(r, dict)])
        asset = meshes[0]["objectPath"]
        out["asset"] = asset
        back_file = os.path.splitext(path)[0] + "_readback.fbx"
        back = UNREAL("export_asset", _timeout=EXPORT_TIMEOUT, asset=asset, file=back_file.replace("\\", "/"),
                      overwrite=True, levelOfDetail=False, collision=False)
        steps.append("export_asset")
        try:
            os.remove(back_file)
        except OSError:
            pass
        measured = ((back or {}).get("mesh") or {}).get("boundsSizeUU")
        expected = [v * 100.0 for v in _swap_up(size_m)]
        unit = "uu"
    out["expected"] = expected
    out["measured"] = measured
    out["unit"] = unit
    if not measured:
        return dict(out, ok=False, step=steps[-1], error="the %s side gave no size to check against" % target)
    ok, ratios = _size_check(expected, measured)
    out["sizeMatches"] = ok
    out["ratios"] = ratios
    if not ok:
        out["ok"] = False
        out["error"] = ("imported, and the size in %s %s is not Houdini's turned Z up %s (ratios %s): the axis or unit "
                        "reading is wrong for this route" % (target, measured, expected, ratios))
    out["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return out


TOOLS = {name: fn for name, fn in sorted(globals().items())
         if name.startswith("hou_") and callable(fn) and getattr(fn, "__module__", None) == __name__}
TOOLS["mif_send_to_houdini"] = mif_send_to_houdini
TOOLS["mif_send_from_houdini"] = mif_send_from_houdini

# What the MCP server's pack machinery reads, as the Unity, Roblox and Godot backends' PACK. Not in packs.json, not in the
# default list. test_houdini_offline reads each tool's body for the endpoint and keys it sends.
PACK = {
    "title": "Houdini (preview)",
    "description": "PREVIEW, loaded only with MIF_PREVIEW_BACKENDS=houdini. Drive a live Houdini 19.5+ session through typed, read-back calls: networks and nodes, parameters "
                   "with expressions, node type templates, cooked geometry and attributes, VEX wrangles with their "
                   "compile errors, geometry export and import, and the Blender and Unreal hand-offs. Needs the "
                   "MifHoudini package (tools/houdini-addon).",
    "backend": "houdini",
    "tools": sorted(TOOLS),
    "rules": [
        {"rule": "Ask hou_node_type_describe before naming a parameter, and hou_describe_endpoint before naming a "
                 "parameter of a call; never guess one. A guessed parameter refuses the whole call with didYouMean.",
         "tools": ["hou_node_type_describe", "hou_describe_endpoint", "hou_parm_set", "hou_node_create"]},
        {"rule": "ok on a write means Houdini was asked afterwards and holds the value. Each write is one undo group "
                 "in Houdini's history, so one Ctrl+Z takes a whole call back.",
         "tools": ["hou_parm_set", "hou_node_create", "hou_node_delete", "hou_node_connect", "hou_node_flags_set"]},
        {"rule": "In scratch mode, the default, writes go under /obj/_mif and files under the scratch folder "
                 "hou_status names, and anything that runs code (a python node, a python or system() expression, a "
                 "render script) is refused (code-runs). A person raises the mode with the MifBridge shelf's Write "
                 "mode tool; below full mode nothing over the bridge can. Full mode runs code as the person's UI does.",
         "tools": ["hou_node_create", "hou_parm_set", "hou_export_geometry", "hou_import_file", "hou_hip_save",
                   "hou_status"]},
        {"rule": "A tuple parameter takes a list (t: [x, y, z]); a menu its token; an expression "
                 "{\"expression\": \"$F\", \"language\": \"hscript\"}. hou_wrangle_set is ok only when the VEX compiles.",
         "tools": ["hou_parm_set", "hou_node_create", "hou_wrangle_set"]},
        {"rule": "outcomeUnknown means Houdini did not answer in time (a cook or a render holds its main thread): read "
                 "the target, or send the identical call, which replays the first reply instead of running twice.",
         "tools": ["hou_request_status", "hou_status"]},
    ],
}
