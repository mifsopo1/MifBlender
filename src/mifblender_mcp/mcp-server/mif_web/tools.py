# Copyright 2026 Mifsopo. All Rights Reserved.
"""The phaser_*, playcanvas_*, cocos_*, figma_* and construct_* tools: one typed function per endpoint of
each program's table (tools/web-bridge/<program>/endpoints.json), each a call through backend.call with the endpoint's
own parameter names. test_web_offline holds every tool's endpoint and keys to the table.
"""
import json
import os
import re

from mif_web import backend
from mif_web.backend import call


def _shot(program, reply, out_file, name):
    """A screenshot or export reply carries a blobId: fetch it and write it to out_file (or a dated file)."""
    return backend.save_blob(program, reply, out_file or backend.default_out(program, name), what=name)


# ===================================================================================================== generic, per program
def phaser_status() -> dict:
    "The Phaser relay and its host: whether a game page is connected, its page, Phaser version and write mode, and how to connect one when none is. Starts this server's Phaser relay on port 8601 if none runs. A preview backend: loaded only when MIF_PREVIEW_BACKENDS names phaser."
    return backend.status("phaser")


def phaser_describe_endpoint(name: str) -> dict:
    "One Phaser endpoint's row from the host's table: access (read or write), what scratch mode allows, and every param with type, required and doc."
    return call("phaser", "describe_endpoint", name=name)


def phaser_self_audit() -> dict:
    "The connected Phaser host's program version, write mode (read, scratch or full, set only by the person), and every endpoint's access."
    return call("phaser", "self_audit")


def phaser_request_status(requestId: str) -> dict:
    "What became of a Phaser call's requestId at the relay: queued, handing (being handed to the host), dispatched, done with its reply, late, orphaned (the host reconnected while holding it: it may have run), withdrawn or unknown. Use it after an outcomeUnknown answer."
    return backend.request_status("phaser", requestId)


def playcanvas_status() -> dict:
    "The PlayCanvas relay and its host: whether an Editor tab or an engine page (served from localhost) is connected, which (the first word of programVersion), its version and write mode, and how to connect one when none is. Starts this server's PlayCanvas relay on port 8602 if none runs. A preview backend: loaded only when MIF_PREVIEW_BACKENDS names playcanvas."
    return backend.status("playcanvas")


def playcanvas_describe_endpoint(name: str) -> dict:
    "One PlayCanvas endpoint's row from the host's table: access (read or write), what scratch mode allows, which route (editor or engine) answers it, and every param with type, required and doc."
    return call("playcanvas", "describe_endpoint", name=name)


def playcanvas_self_audit() -> dict:
    "The connected PlayCanvas host's route (editor or engine), the engine version when the page has one (null otherwise), write mode (set only by the person), and every endpoint's access."
    return call("playcanvas", "self_audit")


def playcanvas_request_status(requestId: str) -> dict:
    "What became of a PlayCanvas call's requestId at the relay: queued, handing (being handed to the host), dispatched, done with its reply, late, orphaned (the host reconnected while holding it: it may have run), withdrawn or unknown."
    return backend.request_status("playcanvas", requestId)


def cocos_status() -> dict:
    "The Cocos Creator relay and its host: whether an editor with the mifbridge extension is connected, its project, Creator version and write mode, and how to connect one when none is. Starts this server's Cocos relay on port 8603 if none runs. A preview backend: loaded only when MIF_PREVIEW_BACKENDS names cocos."
    return backend.status("cocos")


def cocos_describe_endpoint(name: str) -> dict:
    "One Cocos Creator endpoint's row from the extension's table: access (read or write), what scratch mode allows, and every param with type, required and doc."
    return call("cocos", "describe_endpoint", name=name)


def cocos_self_audit() -> dict:
    "The connected Cocos Creator extension's version, write mode (set only by the person), and every endpoint's access."
    return call("cocos", "self_audit")


def cocos_request_status(requestId: str) -> dict:
    "What became of a Cocos Creator call's requestId at the relay: queued, handing (being handed to the host), dispatched, done with its reply, late, orphaned (the host reconnected while holding it: it may have run), withdrawn or unknown."
    return backend.request_status("cocos", requestId)


def figma_status() -> dict:
    "The Figma relay and its host: whether the MifBridge Figma plugin is connected, the file it runs in, and its write mode, and how to connect it when it is not. Starts this server's Figma relay on port 8604 if none runs. A preview backend: loaded only when MIF_PREVIEW_BACKENDS names figma."
    return backend.status("figma")


def figma_describe_endpoint(name: str) -> dict:
    "One Figma endpoint's row from the plugin's table: access (read or write), what scratch mode allows, and every param with type, required and doc."
    return call("figma", "describe_endpoint", name=name)


def figma_self_audit() -> dict:
    "The connected Figma plugin's write mode (set only by the person in its panel) and every endpoint's access."
    return call("figma", "self_audit")


def figma_request_status(requestId: str) -> dict:
    "What became of a Figma call's requestId at the relay: queued, handing (being handed to the host), dispatched, done with its reply, late, orphaned (the host reconnected while holding it: it may have run), withdrawn or unknown."
    return backend.request_status("figma", requestId)


# ===================================================================================================== Phaser
def phaser_game_info() -> dict:
    "The running Phaser game: version, renderer (WEBGL or CANVAS), canvas size, fps, frame, whether the loop runs, and its scenes by key and status."
    return call("phaser", "game_info")


def phaser_scene_list() -> dict:
    "Every Phaser scene: key, status (RUNNING, PAUSED, SLEEPING...), visible, object count, camera count, and whether it has arcade physics."
    return call("phaser", "scene_list")


def phaser_object_list(scene: str, type: str = None, name: str = None, limit: int = None) -> dict:
    "A Phaser scene's display list, depth first through containers: ref ('@N', stable for the page's life), name, type, x, y, visible, alpha, depth, texture, frame, and mif (made by the bridge). Filter by type or a name fragment."
    return call("phaser", "object_list", scene=scene, type=type, name=name, limit=limit)


def phaser_object_get(scene: str, object: str, properties: list = None) -> dict:
    "One Phaser object's properties by name or ref, all or the names given: x, y, angle, rotation, scaleX, scaleY, alpha, visible, depth, originX, originY, tint, flipX, flipY, scrollFactorX, scrollFactorY, active, name, text, texture, frame, width, height, displayWidth, displayHeight, fillColor, data and body (its arcade body). Ask this before setting; never guess a property."
    return call("phaser", "object_get", scene=scene, object=object, properties=properties)


def phaser_texture_list(limit: int = None) -> dict:
    "The Phaser texture manager's keys with each texture's source size and frame count."
    return call("phaser", "texture_list", limit=limit)


def phaser_camera_get(scene: str) -> dict:
    "A Phaser scene's main camera: scroll, zoom, rotation, viewport, background color, bounds and what it follows."
    return call("phaser", "camera_get", scene=scene)


def phaser_physics_list(scene: str, limit: int = None) -> dict:
    "A Phaser scene's arcade physics bodies: game object ref and name, position, velocity, size, static, enabled, blocked sides, and the world gravity. noPhysics when the scene has none."
    return call("phaser", "physics_list", scene=scene, limit=limit)


def phaser_registry_get(scene: str = None, keys: list = None) -> dict:
    "Values in the Phaser game registry, or in one scene's data manager when scene is given, as JSON."
    return call("phaser", "registry_get", scene=scene, keys=keys)


def phaser_log_read(since: int = None, level: str = None, limit: int = None) -> dict:
    "The game page's console lines and uncaught errors since the bridge loaded: seq, level, text, t (the time, ms since 1970). Pass since=lastSeq to read only what is new."
    return call("phaser", "log_read", since=since, level=level, limit=limit)


def phaser_screenshot(out_file: str = None) -> dict:
    "A PNG of the Phaser game canvas after its next frame, never stepping the game: a paused game is drawn once without an update (drawnPaused), written to out_file (default a dated file under the Phaser relay's out folder): file, width, height, bytes. Read the image to see the game."
    return _shot("phaser", call("phaser", "screenshot"), out_file, "phaser_screenshot.png")


def phaser_object_set(scene: str, object: str, properties: dict) -> dict:
    "Set properties on a Phaser object and read each back (x, y, angle, scaleX, alpha, visible, depth, originX, tint, text, texture, frame, displayWidth, fillColor, data...). In scratch mode, the default, only objects phaser_object_add made. Runtime only: nothing is saved and Phaser has no undo."
    return call("phaser", "object_set", scene=scene, object=object, properties=properties)


def phaser_object_add(scene: str, kind: str, name: str = None, x: float = None, y: float = None, texture: str = None,
                      frame: object = None, text: str = None, style: dict = None, width: float = None, height: float = None,
                      radius: float = None, color: int = None, parent: str = None, properties: dict = None) -> dict:
    "Add an image, sprite, text, rectangle, circle or container to a running Phaser scene and read it back (frame is a name or an index). It is marked mif so scratch mode may change it; in scratch mode a parent container must be one the bridge made. A read-back that fails removes it. Runtime only: nothing is saved."
    return call("phaser", "object_add", scene=scene, kind=kind, name=name, x=x, y=y, texture=texture, frame=frame, text=text,
                style=style, width=width, height=height, radius=radius, color=color, parent=parent, properties=properties)


def phaser_object_remove(scene: str, object: str) -> dict:
    "Destroy a Phaser object (a container with its children) and read back that the scene no longer holds it. In scratch mode only objects the bridge made."
    return call("phaser", "object_remove", scene=scene, object=object)


def phaser_scene_control(scene: str, action: str, data: dict = None) -> dict:
    "Start, stop, restart, pause, resume, sleep or wake a Phaser scene and read back its status. In scratch mode pause, resume, sleep and wake reach any scene; start, stop and restart only _mif scenes."
    return call("phaser", "scene_control", scene=scene, action=action, data=data)


def phaser_scene_add(key: str, start: bool = None) -> dict:
    "Add an empty Phaser scene, started unless start is false, and read back that the scene manager holds it. In scratch mode the key starts _mif."
    return call("phaser", "scene_add", key=key, start=start)


def phaser_texture_load(key: str, url: str = None, dataBase64: str = None, mime: str = None, replace: bool = None,
                        file: str = None) -> dict:
    "Load an image into the Phaser texture manager from a URL the page can fetch, base64 bytes, or a local file (read here and sent as base64), and read back its size. With replace, the old texture is swapped out only once the new image has loaded. In scratch mode the key starts _mif."
    if file:
        if url or dataBase64:
            return {"ok": False, "ran": False, "error": "give one of file, url or dataBase64"}
        try:
            import base64
            with open(file, "rb") as fh:
                dataBase64 = base64.b64encode(fh.read()).decode("ascii")
        except OSError as exc:
            return {"ok": False, "ran": False, "error": "could not read %s: %s" % (file, exc)}
        mime = mime or ("image/jpeg" if file.lower().endswith((".jpg", ".jpeg")) else "image/png")
    return call("phaser", "texture_load", key=key, url=url, dataBase64=dataBase64, mime=mime, replace=replace)


def phaser_camera_set(scene: str, scrollX: float = None, scrollY: float = None, zoom: float = None,
                      rotation: float = None, backgroundColor: str = None) -> dict:
    "Set a Phaser scene's main camera scroll, zoom, rotation (radians) or background color (#rrggbb, or #rrggbbaa with its alpha read back too) and read each back; every value is checked before the first write. The view only; nothing is saved."
    return call("phaser", "camera_set", scene=scene, scrollX=scrollX, scrollY=scrollY, zoom=zoom, rotation=rotation,
                backgroundColor=backgroundColor)


def phaser_loop_control(action: str, frames: int = None, deltaMs: float = None) -> dict:
    "Pause or resume the Phaser game loop, or step a paused game a number of fixed frames (deltaMs each), and read back the frame counter. Stepping makes a run repeatable."
    return call("phaser", "loop_control", action=action, frames=frames, deltaMs=deltaMs)


def phaser_input_key(key: str, action: str = None, scene: str = None) -> dict:
    "Send a keyboard key (a, ArrowLeft, Space, Enter...) to the Phaser page: down, up or press (default), then read back the scene keyboard's isDown for it."
    return call("phaser", "input_key", key=key, action=action, scene=scene)


def phaser_input_pointer(x: float, y: float, action: str = None) -> dict:
    "Send a mouse event to the Phaser canvas at game coordinates: down, up, move or click (default), then read back the pointer's position and isDown."
    return call("phaser", "input_pointer", x=x, y=y, action=action)


def phaser_registry_set(key: str, value: object, scene: str = None) -> dict:
    "Set a value in the Phaser game registry, or a scene's data manager, and read it back. In scratch mode the key starts _mif."
    return call("phaser", "registry_set", key=key, value=value, scene=scene)


_DEP = re.compile(r"^[\^~>=<\s]*v?(\d+(?:\.\d+){0,2})")


def phaser_project_info(project: str) -> dict:
    "A Phaser project folder read from disk, no browser needed: the Phaser version it asks for and the one installed, the bundlers in its dependencies (vite, webpack, parcel...), whether vite.config holds the mifbridge plugin, its package scripts, and its asset files by folder."
    root = os.path.abspath(project or "")
    pkg_path = os.path.join(root, "package.json")
    try:
        with open(pkg_path, encoding="utf-8") as fh:
            pkg = json.load(fh)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": "no readable package.json in %s: %s" % (root, exc)}
    deps = dict(pkg.get("devDependencies") or {}, **(pkg.get("dependencies") or {}))
    out = {"ok": True, "project": root, "name": pkg.get("name"), "phaserAsked": deps.get("phaser"),
           "scripts": pkg.get("scripts") or {}}
    try:
        with open(os.path.join(root, "node_modules", "phaser", "package.json"), encoding="utf-8") as fh:
            out["phaserInstalled"] = json.load(fh).get("version")
    except (OSError, ValueError):
        out["phaserInstalled"] = None
    out["bundlers"] = [b for b in ("vite", "webpack", "parcel", "esbuild", "rollup") if b in deps]
    cfgs = [f for f in os.listdir(root) if re.match(r"^vite\.config\.(m?js|cjs|ts|mts)$", f)]
    out["viteConfig"] = cfgs[0] if cfgs else None
    if cfgs:
        with open(os.path.join(root, cfgs[0]), encoding="utf-8", errors="replace") as fh:
            src = fh.read()
        out["mifbridgePlugin"] = "mifbridge" in src
    if not out.get("mifbridgePlugin"):
        out["toConnect"] = ("npm install --save-dev %s, then in vite.config: import mifbridge from \"mifbridge-phaser\"; "
                            "plugins: [mifbridge()]" % os.path.join(backend.BRIDGE_DIR, "phaser"))
    assets, total = {}, 0
    for top in ("public", "assets", "src/assets"):
        base = os.path.join(root, top)
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ("node_modules", ".git")]
            for f in files:
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".svg", ".json", ".atlas", ".fnt", ".xml",
                                       ".mp3", ".ogg", ".wav", ".m4a", ".tmj", ".glb", ".gltf")):
                    rel = os.path.relpath(os.path.join(dirpath, f), root).replace("\\", "/")
                    assets.setdefault(os.path.dirname(rel), []).append(os.path.basename(rel))
                    total += 1
    out["assets"] = {k: sorted(v)[:200] for k, v in sorted(assets.items())}
    out["assetCount"] = total
    m = _DEP.match(str(deps.get("phaser") or ""))
    out["phaserMajor"] = int(m.group(1).split(".")[0]) if m else None
    return out


# ===================================================================================================== PlayCanvas
def _b64_of(file, data_b64):
    """(base64 text, None) from a local file or the given base64, or (None, error)."""
    if file:
        if data_b64:
            return None, "give file or dataBase64, not both"
        try:
            import base64
            with open(file, "rb") as fh:
                return base64.b64encode(fh.read()).decode("ascii"), None
        except OSError as exc:
            return None, "could not read %s: %s" % (file, exc)
    return data_b64, None


def playcanvas_scene_info() -> dict:
    "The connected PlayCanvas host's route and scene: editor (project and branch ids, entity and asset counts, undo state) or engine (version, canvas size, time scale, fps, entity and asset counts)."
    return call("playcanvas", "scene_info")


def playcanvas_entity_list(root: str = None, depth: int = None, name: str = None, tag: str = None, limit: int = None) -> dict:
    "PlayCanvas entities depth first from root (default the scene root): path, name, guid, enabled, components, tags, children, mif (under the _mif entity). Filter by a name fragment or a tag."
    return call("playcanvas", "entity_list", root=root, depth=depth, name=name, tag=tag, limit=limit)


def playcanvas_entity_get(entity: str, paths: list = None) -> dict:
    "One PlayCanvas entity by path, name or guid: transform, enabled, tags, parent, children and each component's data; paths reads only those (position, rotation, components.light.intensity...) and names the missing ones."
    return call("playcanvas", "entity_get", entity=entity, paths=paths)


def playcanvas_entity_create(name: str, parent: str = None, position: list = None, rotation: list = None,
                             scale: list = None, components: dict = None, tags: list = None, enabled: bool = None) -> dict:
    "Create a PlayCanvas entity with components ({\"render\": {\"type\": \"box\"}}) and read it back. In scratch mode, the default, it goes under the _mif entity (madeMif when this call made it). Every argument is checked before anything is made, and a read-back that fails removes what the call made (leftBehind names anything that stayed). Editor route: saved by the editor; the Editor API records the create in its undo history, and on the first scratch use the _mif entity is a create of its own before it; undoable is the history's canUndo read back. Engine route: runtime only."
    return call("playcanvas", "entity_create", name=name, parent=parent, position=position, rotation=rotation, scale=scale,
                components=components, tags=tags, enabled=enabled)


def playcanvas_entity_set(entity: str, values: dict) -> dict:
    "Set values on a PlayCanvas entity by path (position, rotation, scale as [x, y, z], enabled, name, tags, components.<c>.<field>) and read each back. Any other path (parent, children, ids: entity_reparent moves an entity), a path the entity lacks, or a value of the wrong type refuses the call with nothing changed. Scratch mode: entities under _mif only."
    return call("playcanvas", "entity_set", entity=entity, values=values)


def playcanvas_entity_delete(entity: str) -> dict:
    "Delete a PlayCanvas entity and its children and read back that it is gone. The root is refused; scratch mode reaches _mif entities only. Undoable on the editor route."
    return call("playcanvas", "entity_delete", entity=entity)


def playcanvas_entity_reparent(entity: str, parent: str, index: int = None, preserveTransform: bool = None) -> dict:
    "Move a PlayCanvas entity under another parent (at index), keeping its world transform unless preserveTransform is false, and read back its parent."
    return call("playcanvas", "entity_reparent", entity=entity, parent=parent, index=index, preserveTransform=preserveTransform)


def playcanvas_asset_list(type: str = None, name: str = None, limit: int = None) -> dict:
    "PlayCanvas assets: id, name, type, and folder (editor: the ids of its folder assets, outermost first) or file URL and loaded (engine). Filter by type or a name fragment."
    return call("playcanvas", "asset_list", type=type, name=name, limit=limit)


def playcanvas_selection_get() -> dict:
    "What is selected in the PlayCanvas Editor: each item's kind, name and guid or id. Editor route only."
    return call("playcanvas", "selection_get")


def playcanvas_selection_set(entities: list) -> dict:
    "Select entities in the PlayCanvas Editor by path, name or guid (an empty list clears) and read the selection back. Editor route only."
    return call("playcanvas", "selection_set", entities=entities)


def playcanvas_history_undo() -> dict:
    "Undo the PlayCanvas Editor's last history entry and read back canUndo and canRedo. Full mode only: the last entry may be the person's own edit."
    return call("playcanvas", "history_undo")


def playcanvas_history_redo() -> dict:
    "Redo the PlayCanvas Editor's next history entry and read back canUndo and canRedo. Full mode only."
    return call("playcanvas", "history_redo")


def playcanvas_material_create(name: str, data: dict = None) -> dict:
    "Create a PlayCanvas material asset with data (diffuse [r, g, b], metalness, gloss, emissive...) and read its data back. Editor route; scratch mode puts it in an asset folder named _mif."
    return call("playcanvas", "material_create", name=name, data=data)


def playcanvas_asset_upload(filename: str, file: str = None, dataBase64: str = None, type: str = None,
                            name: str = None) -> dict:
    "Upload a local file (or base64 bytes) to the PlayCanvas Editor as a new asset: a glb, fbx, png, jpg... and read back its id and type. Editor route; scratch mode puts it in the _mif folder."
    b64, err = _b64_of(file, dataBase64)
    if err or not b64:
        return {"ok": False, "ran": False, "error": err or "give file or dataBase64"}
    return call("playcanvas", "asset_upload", filename=filename, dataBase64=b64, type=type, name=name, _timeout=180)


def playcanvas_asset_load(name: str, type: str, file: str = None, dataBase64: str = None, url: str = None,
                          filename: str = None, instantiate: bool = None) -> dict:
    "Load a texture or a glb container into a running PlayCanvas app from a local file, base64 bytes or a URL; a container is instantiated under _mif and its mesh count and world AABB read back. In scratch mode the name starts _mif. A read-back that fails removes the entity and the asset (leftBehind names what stayed). Engine route; runtime only."
    b64, err = _b64_of(file, dataBase64)
    if err:
        return {"ok": False, "ran": False, "error": err}
    if file and not filename:
        filename = os.path.basename(file)
    return call("playcanvas", "asset_load", name=name, type=type, dataBase64=b64, url=url, filename=filename,
                instantiate=instantiate, _timeout=120)


def playcanvas_time_control(timeScale: float) -> dict:
    "Set a running PlayCanvas app's time scale (0 pauses updates, 1 is normal) and read it back. Engine route."
    return call("playcanvas", "time_control", timeScale=timeScale)


def playcanvas_screenshot(out_file: str = None) -> dict:
    "A PNG of the PlayCanvas app's canvas at the end of its next frame, written to out_file (default a dated file under the relay's out folder): file, width, height, bytes. Engine route."
    return _shot("playcanvas", call("playcanvas", "screenshot"), out_file, "playcanvas_screenshot.png")


def playcanvas_log_read(since: int = None, level: str = None, limit: int = None) -> dict:
    "The PlayCanvas page's console lines and uncaught errors since the host loaded: seq, level, text, t (the time, ms since 1970). Pass since=lastSeq to read only what is new."
    return call("playcanvas", "log_read", since=since, level=level, limit=limit)


# ===================================================================================================== Cocos Creator
def cocos_scene_info() -> dict:
    "The connected Cocos Creator editor: version, project path, whether the scene is ready and dirty, the scene root, its node count, and the write mode."
    return call("cocos", "scene_info")


def cocos_node_tree(root: str = None, depth: int = None, name: str = None, limit: int = None) -> dict:
    "The open Cocos Creator scene's nodes depth first: path, name, uuid, active, component classes, children, mif (under _mif)."
    return call("cocos", "node_tree", root=root, depth=depth, name=name, limit=limit)


def cocos_node_get(node: str, paths: list = None) -> dict:
    "One Cocos Creator node by uuid, path or name: name, active, position, rotation, scale, layer and each component's properties (components.<Class>.<prop>; a second component of one class is components.<Class>#2.<prop>), as plain values."
    return call("cocos", "node_get", node=node, paths=paths)


def cocos_node_create(name: str, parent: str = None, position: list = None, components: list = None,
                      assetUuid: str = None) -> dict:
    "Create a Cocos Creator node with components by class name (cc.Sprite, cc.Label...) and a position, or from an asset (prefab, model), and read it back. Every argument (components, position as [x, y, z], the asset, the parent) is checked before anything is made, the _mif node included. One undo step, the _mif node included (undoable false when the snapshot message failed); scratch mode puts it under the _mif node."
    return call("cocos", "node_create", name=name, parent=parent, position=position, components=components, assetUuid=assetUuid)


def cocos_node_set(node: str, values: dict) -> dict:
    "Set values on a Cocos Creator node by path (position, rotation, scale as [x, y, z], active, name, layer, components.<Class>.<prop> or components.<Class>#2.<prop> for a second of one class; a color as [r, g, b, a] 0-255) and read each back. The dump type comes from the node; a path it lacks, or a value of the wrong shape for it, refuses the call with nothing changed. One undo step."
    return call("cocos", "node_set", node=node, values=values)


def cocos_node_remove(node: str) -> dict:
    "Remove a Cocos Creator node and its children and read back that it is gone. The scene root is refused; scratch mode reaches _mif nodes only."
    return call("cocos", "node_remove", node=node)


def cocos_node_reparent(node: str, parent: str, keepWorldTransform: bool = None) -> dict:
    "Move a Cocos Creator node under another parent, keeping its world transform unless keepWorldTransform is false, and read back its parent."
    return call("cocos", "node_reparent", node=node, parent=parent, keepWorldTransform=keepWorldTransform)


def cocos_component_add(node: str, component: str) -> dict:
    "Add a component by class name to a Cocos Creator node and read back that it holds it. Ask cocos_component_classes for the names."
    return call("cocos", "component_add", node=node, component=component)


def cocos_component_classes(name: str = None, limit: int = None) -> dict:
    "The component classes the Cocos Creator editor can add, engine and project scripts: name, cid, script path."
    return call("cocos", "component_classes", name=name, limit=limit)


def cocos_asset_list(pattern: str = None, ccType: str = None, limit: int = None) -> dict:
    "Cocos Creator assets from the asset database by db:// glob (default db://assets/**) and type: url, uuid, type, importer."
    return call("cocos", "asset_list", pattern=pattern, ccType=ccType, limit=limit)


def cocos_asset_info(asset: str) -> dict:
    "One Cocos Creator asset by url, uuid or path: file on disk, importer, type and its sub-assets."
    return call("cocos", "asset_info", asset=asset)


def cocos_asset_create(url: str, text: str = None, dataBase64: str = None, overwrite: bool = None) -> dict:
    "Write a new Cocos Creator asset file (text, or base64 bytes) through the asset database and read its info back: verified means an asset exists at the new uuid, not that its bytes match. Not undoable. A url with a . or .. segment is refused in every mode; scratch mode: urls under db://assets/_mif/."
    return call("cocos", "asset_create", url=url, text=text, dataBase64=dataBase64, overwrite=overwrite)


def cocos_asset_import(source: str, url: str, overwrite: bool = None) -> dict:
    "Import a file from disk (glb, fbx, png...) into the Cocos Creator asset database at url and read back its sub-assets. Not undoable. A url with a . or .. segment is refused in every mode; scratch mode: urls under db://assets/_mif/."
    return call("cocos", "asset_import", source=source, url=url, overwrite=overwrite, _timeout=180)


def cocos_scene_open(scene: str, discardUnsaved: bool = None) -> dict:
    "Open a Cocos Creator scene asset (url or uuid), replacing the open scene without saving it, and read back that it is open. A non-scene asset is refused; while the open scene has unsaved changes, or when its state cannot be read, the call is refused unless discardUnsaved is true (cocos_scene_save first). Not undoable. Scratch mode: scenes under db://assets/_mif/."
    return call("cocos", "scene_open", scene=scene, discardUnsaved=discardUnsaved)


def cocos_scene_save() -> dict:
    "Save the open Cocos Creator scene and read back that it is clean. Not an undo step. Scratch mode saves only a scene under db://assets/_mif/."
    return call("cocos", "scene_save")


def cocos_log_read(since: int = None, level: str = None, limit: int = None) -> dict:
    "The Cocos Creator extension's console.log, info, warn and error lines since its host started (uncaught errors of the editor process are not captured): seq, level, text, t (the time, ms since 1970)."
    return call("cocos", "log_read", since=since, level=level, limit=limit)


# ===================================================================================================== Figma
def figma_file_info() -> dict:
    "The Figma file the MifBridge plugin runs in: name, editor type, pages, current page, selection count, write mode."
    return call("figma", "file_info")


def figma_node_tree(page: str = None, root: str = None, depth: int = None, type: str = None, limit: int = None) -> dict:
    "A Figma page's nodes depth first: id, name, type, x, y, width, height, visible, children, mif (on the _mif page). Filter by type (FRAME, TEXT, COMPONENT...)."
    return call("figma", "node_tree", page=page, root=root, depth=depth, type=type, limit=limit)


def figma_node_get(node: str) -> dict:
    "One Figma node's design values by id or name: geometry, rotation, opacity, fills and strokes (#rrggbbaa), corner radius, text and font, auto layout, and a component's or instance's properties."
    return call("figma", "node_get", node=node)


def figma_selection_get() -> dict:
    "The nodes selected in Figma on the current page: id, name, type, geometry."
    return call("figma", "selection_get")


def figma_variables_get(collection: str = None) -> dict:
    "The Figma file's local variables as design tokens: collections with modes, each variable's type and value per mode (colors #rrggbbaa, aliases by name)."
    return call("figma", "variables_get", collection=collection)


def figma_styles_get() -> dict:
    "The Figma file's local paint styles (each with its paints, a solid one's color as #rrggbbaa) and text styles (fontName, fontSize, lineHeight and letterSpacing as Figma's {unit, value} objects)."
    return call("figma", "styles_get")


def figma_node_create(kind: str, name: str = None, parent: str = None, x: float = None, y: float = None,
                      width: float = None, height: float = None, fill: str = None, text: str = None,
                      fontSize: float = None, fontFamily: str = None, fontStyle: str = None, layoutMode: str = None,
                      itemSpacing: float = None) -> dict:
    "Create a Figma frame, rectangle, ellipse or text node with geometry, fill and text, and read it back. Every argument and the font are checked before anything is made, the _mif page included. One undo step; scratch mode puts it on a page named _mif."
    return call("figma", "node_create", kind=kind, name=name, parent=parent, x=x, y=y, width=width, height=height, fill=fill,
                text=text, fontSize=fontSize, fontFamily=fontFamily, fontStyle=fontStyle, layoutMode=layoutMode,
                itemSpacing=itemSpacing)


def figma_node_set(node: str, values: dict) -> dict:
    "Set design values on a Figma node (x, y, width, height, rotation, opacity, visible, name, fill, cornerRadius, characters, fontSize, auto layout) and read each back. A value its type lacks, or a value of the wrong type, refuses the call with nothing changed. Scratch mode: the _mif page only."
    return call("figma", "node_set", node=node, values=values)


def figma_node_remove(node: str) -> dict:
    "Remove a Figma node and read back that it is gone. Scratch mode: the _mif page only."
    return call("figma", "node_remove", node=node)


def figma_image_place(file: str = None, dataBase64: str = None, name: str = None, x: float = None, y: float = None,
                      width: float = None, height: float = None) -> dict:
    "Place a PNG or JPEG (a local file, such as an engine screenshot, or base64) in Figma as an image-filled rectangle at x, y (default 0, 0), and read back its size and hash. The bytes are read before anything is made; a failure after the rectangle exists removes it. Scratch mode: on the _mif page."
    b64, err = _b64_of(file, dataBase64)
    if err or not b64:
        return {"ok": False, "ran": False, "error": err or "give file or dataBase64"}
    return call("figma", "image_place", dataBase64=b64, name=name, x=x, y=y, width=width, height=height)


def figma_log_read(since: int = None, level: str = None, limit: int = None) -> dict:
    "Since the Figma plugin started, the plugin sandbox's own log (a start line and every error that is not a refusal; the plugin UI's console is not read): seq, level, text, t (the time, ms since 1970)."
    return call("figma", "log_read", since=since, level=level, limit=limit)


_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def figma_export(nodes: list, folder: str = None, format: str = None, scale: float = None) -> dict:
    "Render Figma nodes (PNG or JPG at a scale, SVG, PDF) and write each file into folder (default a dated folder under the Figma relay's out folder) with manifest.json: each node's id, name, type, position, size in design units, pixel size (calculated as size times scale) and file. A node whose bytes did not arrive fails the call. The import route's first half: engines take the folder."
    out = call("figma", "export", nodes=nodes, format=format, scale=scale, _timeout=180)
    if not out.get("ok"):
        return out
    folder = os.path.abspath(folder or backend.default_out("figma", "export"))
    os.makedirs(folder, exist_ok=True)
    ext = {"PNG": ".png", "JPG": ".jpg", "SVG": ".svg", "PDF": ".pdf"}[format or "PNG"]
    rows, bad = [], []
    for f in out.get("files") or []:
        if not f.get("blobId"):
            # no bytes came for this node: a failure, never a saved file (2026-12-03 accuracy audit)
            bad.append("no bytes arrived for node %s" % f.get("id"))
            rows.append(dict({k: f.get(k) for k in ("id", "name", "type", "format")}, file=None))
            continue
        path = os.path.join(folder, (_SAFE.sub("_", f.get("name") or "node") or "node") + "_" + _SAFE.sub("-", f["id"]) + ext)
        saved = backend.save_blob("figma", {"ok": True, "blobId": f.get("blobId"), "bytes": f.get("bytes")}, path, what="export")
        row = {k: f.get(k) for k in ("id", "name", "type", "format", "x", "y", "absX", "absY", "width", "height",
                                          "pixelWidth", "pixelHeight")}
        row["file"] = saved.get("file")
        if not saved.get("ok"):
            bad.append(saved.get("error"))
        rows.append(row)
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"source": "figma", "files": rows}, fh, indent=1)
    return {"ok": not bad and bool(rows), "folder": folder, "manifest": os.path.join(folder, "manifest.json"),
            "files": rows, "count": len(rows), "errors": bad or None}


def mif_send_figma_to_phaser(nodes: list, scene: str = None, scale: float = None, place: bool = None) -> dict:
    "Figma to a running Phaser game in one call: the nodes are rendered as PNG inside Figma, loaded as textures named _mif_<name>_<node id> (so two nodes of one name never share a texture), and (place, default true when scene is given) added as images at the nodes' page positions times the export scale (an image's centre at (x + width/2) x scale, so the layout keeps its proportions at any scale); each texture's size is read back against the export's pixels."
    ex = figma_export(nodes, format="PNG", scale=scale)
    if not ex.get("ok"):
        return dict(ex, step="figma_export")
    steps, rows, ok = ["figma_export"], [], True
    for f in ex["files"]:
        # the node id keeps two nodes of one name apart (2026-12-03 accuracy audit: they overwrote one texture)
        key = "_mif_" + _SAFE.sub("_", f["name"] or "node") + "_" + _SAFE.sub("-", str(f["id"]))
        t = phaser_texture_load(key, file=f["file"], replace=True)
        row = {"node": f["id"], "texture": key, "width": t.get("width"), "height": t.get("height"),
               "sizeMatches": (t.get("width"), t.get("height")) == (f.get("pixelWidth"), f.get("pixelHeight"))}
        if not t.get("ok") or not row["sizeMatches"]:
            ok = False
            row["error"] = t.get("error") or "the texture's size is not the export's"
        elif scene and place is not False:
            # one unit throughout: the page position (absolute, not parent-relative) scaled as the pixels were, plus
            # half the image (found 2026-12-03 writing the book: design units were added to scaled pixels)
            s = (float(f["pixelWidth"]) / float(f["width"])) if f.get("width") and f.get("pixelWidth") else float(scale or 1)
            ax = f.get("absX") if f.get("absX") is not None else f.get("x")
            ay = f.get("absY") if f.get("absY") is not None else f.get("y")
            im = phaser_object_add(scene, "image", name=key, x=(ax or 0) * s + (f.get("pixelWidth") or 0) / 2.0,
                                   y=(ay or 0) * s + (f.get("pixelHeight") or 0) / 2.0, texture=key)
            row["object"] = im.get("object")
            ok = ok and bool(im.get("ok"))
            if "phaser_object_add" not in steps:
                steps.append("phaser_object_add")
        rows.append(row)
    steps.insert(1, "phaser_texture_load")
    return {"ok": ok, "steps": steps, "folder": ex["folder"], "textures": rows}


def mif_send_figma_to_playcanvas(nodes: list, scale: float = None) -> dict:
    "Figma to a running PlayCanvas app (engine route) in one call: the nodes are rendered as PNG inside Figma and loaded as texture assets named _mif_<name>_<node id>; each texture's size is read back against the export's pixels."
    ex = figma_export(nodes, format="PNG", scale=scale)
    if not ex.get("ok"):
        return dict(ex, step="figma_export")
    rows, ok = [], True
    for f in ex["files"]:
        name = "_mif_" + _SAFE.sub("_", f["name"] or "node") + "_" + _SAFE.sub("-", str(f["id"]))
        t = playcanvas_asset_load(name, "texture", file=f["file"])
        row = {"node": f["id"], "asset": t.get("asset"), "width": t.get("width"), "height": t.get("height"),
               "sizeMatches": (t.get("width"), t.get("height")) == (f.get("pixelWidth"), f.get("pixelHeight"))}
        ok = ok and bool(t.get("ok")) and row["sizeMatches"]
        rows.append(row)
    return {"ok": ok, "steps": ["figma_export", "playcanvas_asset_load"], "folder": ex["folder"], "textures": rows}


# ===================================================================================================== Construct 3
def construct_status() -> dict:
    "The Construct 3 relay and its host: whether an editor page with a MifBridge object in its open project is connected, the editor release (r506-4), the project and write mode, and how to connect one when none is. Starts this server's Construct relay on port 8643 if none runs. A preview backend: loaded only when MIF_PREVIEW_BACKENDS names construct."
    return backend.status("construct")


def construct_describe_endpoint(name: str) -> dict:
    "One Construct 3 endpoint's row from the addon's table: access (read or write), what scratch mode allows, and every param with type, required and doc."
    return call("construct", "describe_endpoint", name=name)


def construct_self_audit() -> dict:
    "The connected Construct 3 host's editor release, project, number of MifBridge objects open, write mode (set only by the person, in the editor page), and every endpoint's access."
    return call("construct", "self_audit")


def construct_request_status(requestId: str) -> dict:
    "What became of a Construct 3 call's requestId at the relay: queued, handing (being handed to the host), dispatched, done with its reply, late, orphaned (the host reconnected while holding it: it may have run), withdrawn or unknown."
    return backend.request_status("construct", requestId)


def construct_project_info() -> dict:
    "The Construct 3 project the MifBridge object is in: name, the object's layout, that layout's layers and event sheet, how many MifBridge objects are open, the write mode."
    return call("construct", "project_info")


def construct_layout_list(maxUid: int = None) -> dict:
    "The Construct 3 layouts that hold at least one world instance, found by a UID scan (the editor SDK lists no layouts): name, layers, event sheet, instance count."
    return call("construct", "layout_list", maxUid=maxUid)


def construct_object_type_get(name: str) -> dict:
    "One Construct 3 object type or family by name (matched case-insensitively): kind, instance count, animations with frame counts, a family's members."
    return call("construct", "object_type_get", name=name)


def construct_object_type_create(plugin: str, name: str) -> dict:
    "Create a Construct 3 object type of a plugin (Sprite, Text, TiledBg...) and read it back by name. A clashing name is renamed by Construct (mif_Box becomes mif_Box2): the answer gives requested, name and renamed. Scratch mode: names starting mif_."
    return call("construct", "object_type_create", plugin=plugin, name=name)


def construct_object_type_delete(name: str) -> dict:
    "Delete a Construct 3 object type or family (its instances with it) and read back that the name is gone. The MifBridge object's own type is refused. Scratch mode: names starting mif_."
    return call("construct", "object_type_delete", name=name)


def construct_family_create(name: str, members: list) -> dict:
    "Create a Construct 3 family of object types (all of one plugin) and read back its name and members. Scratch mode: the family and every member named mif_."
    return call("construct", "family_create", name=name, members=members)


def construct_instance_list(objectType: str = None, layout: str = None, maxUid: int = None, limit: int = None) -> dict:
    "Construct 3 world instances found by a UID scan: uid, objectType, layout, layer, x, y, width, height, angle in degrees, opacity 0-1. Filter by object type or layout."
    return call("construct", "instance_list", objectType=objectType, layout=layout, maxUid=maxUid, limit=limit)


def construct_instance_get(uid: int, properties: list = None) -> dict:
    "One Construct 3 instance by UID: object type, layout, layer, position, z elevation, size, angle in degrees, opacity, color, and the plugin property values named in properties (the SDK cannot list a plugin's property ids)."
    return call("construct", "instance_get", uid=uid, properties=properties)


def construct_instance_create(objectType: str, layer: str = None, x: float = None, y: float = None, width: float = None,
                              height: float = None, angle: float = None, opacity: float = None) -> dict:
    "Place a Construct 3 instance of an object type on a layer (of the MifBridge object's layout, or layout/layer) and read back its UID and every value set. Angle in degrees, opacity 0-1. Scratch mode: object types named mif_."
    return call("construct", "instance_create", objectType=objectType, layer=layer, x=x, y=y, width=width, height=height,
                angle=angle, opacity=opacity)


def construct_instance_set(uid: int, values: dict) -> dict:
    "Set values on a Construct 3 instance and read each back: x, y, zElevation, width, height, angle (degrees), opacity (0-1), property:<id> for a plugin property. An unknown key refuses the call with nothing changed. Scratch mode: instances of object types named mif_."
    return call("construct", "instance_set", uid=uid, values=values)


def construct_project_file_add(name: str, text: str = None, file: str = None, dataBase64: str = None, kind: str = None) -> dict:
    "Add or replace a Construct 3 project file (the Files folder) from text, a local file or base64 bytes, and read its bytes back. Scratch mode: names starting mif_."
    b64, err = _b64_of(file, dataBase64)
    if err:
        return {"ok": False, "ran": False, "error": err}
    return call("construct", "project_file_add", name=name, text=text, dataBase64=b64, kind=kind)


def construct_project_file_get(name: str, asText: bool = None, maxBytes: int = None) -> dict:
    "A Construct 3 project file by name: path, size, and its content as text or base64, up to maxBytes (truncated says when cut)."
    return call("construct", "project_file_get", name=name, asText=asText, maxBytes=maxBytes)


def construct_log_read(since: int = None, level: str = None, limit: int = None) -> dict:
    "The Construct 3 editor page's console.log, info, warn and error lines and uncaught errors since the host started: seq, level, text, t (the time, ms since 1970)."
    return call("construct", "log_read", since=since, level=level, limit=limit)


# ===================================================================================================== the packs
_PREFIX = {"phaser": "phaser_", "playcanvas": "playcanvas_", "cocos": "cocos_", "figma": "figma_", "construct": "construct_"}
_SENDS = {"figma": ["mif_send_figma_to_phaser", "mif_send_figma_to_playcanvas"]}
TOOLS = {name: fn for name, fn in sorted(globals().items())
         if name.startswith(tuple(_PREFIX.values())) and callable(fn) and getattr(fn, "__module__", None) == __name__}
for _n in _SENDS["figma"]:
    TOOLS[_n] = globals()[_n]

_RULES_COMMON = [
    {"rule": "Ask <p>_describe_endpoint before naming a parameter, and read before you set; never guess a shape. An unknown "
             "param or property refuses the whole call with nothing changed, with a suggestion where a name is near "
             "(didYouMean on an unknown param)."},
    {"rule": "ok on a write means the host read the target back and holds what was sent (verified). The write mode is the "
             "person's, set in the host (a mode it does not know acts as read); scratch, the default, changes saved content "
             "only in what the bridge made (_mif).<runtime>"},
    {"rule": "editorState noPlugin: no host is connected; <p>_status says how to connect one. outcomeUnknown: read the "
             "target, or ask <p>_request_status, before sending anything else; the identical write replays, never runs twice."},
]
# what scratch mode lets reach the person's own game: runtime controls that change no saved content
_RUNTIME = {"phaser": " Scratch also lets runtime controls act on the person's game, as they change no saved content: "
                      "loop_control, camera_set, input_key, input_pointer, and scene_control pause, resume, sleep and wake "
                      "on any scene.",
            "playcanvas": " Scratch also lets runtime controls act on the person's game or Editor, as they change no saved "
                          "content: time_control (the engine page's whole app) and selection_set (the Editor's selection)."}
_TITLES = {"phaser": ("Phaser", "Drive a running Phaser 3.60+ or 4.x game through typed, read-back calls: scenes, the display "
                                "list, objects, textures, cameras, arcade bodies, the loop (pause and step), input, the "
                                "registry, the console and screenshots. Needs the mifbridge Vite plugin (tools/web-bridge/phaser)."),
           "playcanvas": ("PlayCanvas", "Drive the PlayCanvas Editor (Editor API: entities, components, assets, materials, "
                                        "uploads, selection, undo) or a page served from localhost running the engine (entities, glb and texture "
                                        "loading, time scale, screenshots) through typed, read-back calls."),
           "cocos": ("Cocos Creator", "Drive a Cocos Creator 3.8 editor through typed, read-back calls: the scene's nodes and "
                                      "components (each scene edit one undo step), the asset database (create, import a glb or "
                                      "fbx) and scene files (not undoable). Needs the mifbridge extension (tools/web-bridge/cocos)."),
           "figma": ("Figma", "Read and edit a Figma file through the MifBridge plugin: nodes, design values, variables and "
                              "styles as tokens, export to files with a manifest, and send frames into a running Phaser or "
                              "PlayCanvas game as textures with their size read back."),
           "construct": ("Construct 3", "Read and edit the project open in the Construct 3 editor (the free guest edition "
                                        "works) through typed, read-back calls: object types, families, instances and their "
                                        "plugin properties, project files. No event writes and no instance delete (the "
                                        "editor SDK reads no event back and deletes no instance). Needs the MifBridge addon "
                                        "and one MifBridge object on a layout (tools/web-bridge/construct).")}


def _pack(program):
    names = sorted(n for n in TOOLS if n.startswith(_PREFIX[program])) + _SENDS.get(program, [])
    rules = [{"rule": r["rule"].replace("<p>", program).replace("<runtime>", _RUNTIME.get(program, "")), "tools": [n for n in names if n.endswith(("_describe_endpoint", "_status", "_request_status"))]}
             for r in _RULES_COMMON]
    # a preview (the owner, 2026-12-02): loaded only when MIF_PREVIEW_BACKENDS names the program (server._load_web)
    return {"title": _TITLES[program][0] + " (preview)", "preview": True,
            "description": "PREVIEW, loaded only with MIF_PREVIEW_BACKENDS=%s. %s" % (program, _TITLES[program][1]),
            "backend": program, "tools": names, "rules": rules}


PACKS = {p: _pack(p) for p in _PREFIX}
