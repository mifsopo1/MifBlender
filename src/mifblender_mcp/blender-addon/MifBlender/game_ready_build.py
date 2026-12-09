"""The closing step of a build: a game-ready verdict on every mesh a build op made, and an optional fix (1.5.4).

WHY (found 2026-12-07 on a public review). The tools to clean a mesh up after a build exist (bl_mesh_quality's game_ready,
bl_recipe_game_ready) and the book says to run them on every mesh, but nothing made a build end with that check, so a build
the agent forgot to check shipped unchecked. Every op that creates a mesh now ends its reply with `gameReady`: a one-line
verdict, the reasons, and the recipe call that fixes it. With the session switch on (set_game_ready_on_build), the recipe is
run on each new mesh first and the verdict is read after it.

One door: server._execute calls snapshot() before and finish() after, so none of the ~40 build ops carries its own copy.
"""
import bpy

from .ops_common import MifOpError, take, reject_unknown

STATE = {"on": False, "target": None}      # the session switch; lives with the Blender process, not the file
_MAX = 12                                  # meshes checked per build reply
_PLAIN = {"create_mesh", "create_primitive", "sdf_union"}
_NOT_MESH_BUILDS = {"build_node_graph", "build_pass_composite"}


def applies(endpoint):
    return isinstance(endpoint, str) and endpoint not in _NOT_MESH_BUILDS and (endpoint in _PLAIN or endpoint.startswith("build_"))


def snapshot(endpoint):
    return set(bpy.data.objects.keys()) if applies(endpoint) else None


def _reasons(obj):
    me, out = obj.data, []
    sc, rot = obj.scale, obj.rotation_euler
    if any(abs(v - 1.0) > 1e-4 for v in sc) or (any(abs(v) > 1e-4 for v in rot) and not obj.parent):
        out.append("unapplied scale/rotation")
    ng = sum(1 for p in me.polygons if len(p.vertices) > 4)
    if ng:
        out.append("%d ngon%s" % (ng, "" if ng == 1 else "s"))
    if not me.uv_layers:
        out.append("no UV layer")
    return out


def _triangulate(obj):
    import bmesh   # noqa: PLC0415
    from .ops_common import triangulate_ngons
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        n = triangulate_ngons(bm)[0]
        if n:
            bm.to_mesh(obj.data)
            obj.data.update()
        return n
    finally:
        bm.free()


def _recipe_args(name):
    args = {"object": name}
    if STATE["target"]:
        args["target"] = STATE["target"]
    return args


def finish(endpoint, before, response):
    """Add `gameReady` to a successful build reply. Never raises and never turns a good build into a failure."""
    if before is None or not isinstance(response, dict) or response.get("ok") is not True:
        return response
    if isinstance(response.get("gameReady"), dict):
        return response           # the op ran its own, richer verdict (mesh_quality's, with the budget); this one would replace it
    try:
        new = [bpy.data.objects[n] for n in bpy.data.objects.keys()
               if n not in before and bpy.data.objects[n].type == "MESH"]
        if not new:
            return response
        fixed = []
        if STATE["on"]:
            from . import server
            import time
            for o in new[:_MAX]:
                r = server._dispatch({"endpoint": "recipe_game_ready", "params": _recipe_args(o.name)}, time.perf_counter())
                if isinstance(r, dict) and r.get("ok") is True:
                    steps = [s.get("step") for s in r.get("steps") or [] if s.get("changed")]
                    if _triangulate(o):                       # the recipe leaves n-gons; an engine splits them its own way
                        steps.append("triangulateNgons")
                    fixed.append({"object": o.name, "concerns": r.get("recipeConcerns") or [], "steps": steps})
        bad = []
        for o in new[:_MAX]:
            why = _reasons(o)
            extra = next((f["concerns"] for f in fixed if f["object"] == o.name), None)
            if extra:
                why = why + [str(c)[:120] for c in extra[:3]]
            if why:
                bad.append({"object": o.name, "reasons": why,
                            "recipe": "bl_recipe_game_ready(object=%r%s)" % (o.name, ", target=%r" % STATE["target"] if STATE["target"] else "")})
        ok = not bad
        gr = {"ok": ok, "checked": min(len(new), _MAX), "ranRecipe": bool(fixed),
              "line": ("game-ready: %d mesh%s checked, none flagged" % (min(len(new), _MAX), "" if len(new) == 1 else "es")) if ok else
                      ("NOT game-ready: %s (%s)" % (bad[0]["object"], ", ".join(bad[0]["reasons"])) +
                       (" and %d more" % (len(bad) - 1) if len(bad) > 1 else "") + " - fix with " + bad[0]["recipe"] + ", or bl_game_ready_on_build(enabled=true) to do it on every build")}
        if bad:
            gr["flagged"] = bad[:5]
        if fixed:
            gr["recipeChanged"] = [{"object": f["object"], "steps": f["steps"]} for f in fixed if f["steps"]]
        if len(new) > _MAX:
            gr["note"] = "only the first %d of %d new meshes were checked" % (_MAX, len(new))
        response["gameReady"] = gr
    except Exception as exc:  # noqa: BLE001 - a verdict must never cost the build
        response["gameReady"] = {"ok": None, "error": "verdict failed: %s" % exc}
    return response


def op_set_game_ready_on_build(params):
    """Turn the closing step on or off for this Blender session; with it on, every build op runs recipe_game_ready on its
    new meshes before it replies. Changes no scene data."""
    reject_unknown(params, {"enabled", "target"}, "set_game_ready_on_build")
    enabled = take(params, "enabled", default=None)
    if enabled is not None and not isinstance(enabled, bool):
        raise MifOpError("enabled must be true or false, got %r." % (enabled,))
    target = take(params, "target", default=None)
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise MifOpError("target must be a non-empty engine name (the one recipe_game_ready's target takes), or omitted.")
    if enabled is None and target is None:
        return {"ok": True, "enabled": STATE["on"], "target": STATE["target"], "changed": False}
    if enabled is not None:
        STATE["on"] = enabled
    if target is not None:
        STATE["target"] = target.strip()
    return {"ok": True, "enabled": STATE["on"], "target": STATE["target"], "changed": True,
            "note": "applies to the next build op in this Blender session; it is not saved in the file"}


OPS = {"set_game_ready_on_build": op_set_game_ready_on_build}
