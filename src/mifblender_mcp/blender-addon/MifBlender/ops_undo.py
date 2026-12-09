"""Undo and redo for the bridge's own calls - one Blender undo step per call that can change the scene.

WHY IT EXISTS, 2026-09-16. A Discord user's agent reported MifBlender had no undo, and the answer was "there should be". Every
op here writes through bpy.data or calls operators from Python, and NEITHER leaves an undo step. MEASURED 2026-09-16,
plain bpy, --background, identical on 3.6.23, 4.2.17, 4.4.0, 5.0.1 and 5.2.1:
  - a bpy.ops call from Python pushes NO step of its own: base push, primitive_cube_add(), ed.undo() -> "poll() failed"
    (nothing to undo), the cube still there. Only primitive_cube_add('EXEC_DEFAULT', True) pushes one.
  - one ed.undo_push after any number of writes is ONE step: two operators then one push, one undo removed both.
  - a write made AFTER the last push is LOST by the next undo - and redo does not bring it back.
  - with no base step at all, the first undo has nothing to go back to and fails.
  - a push when nothing changed still makes a step, so a read op must not push: it would spend an undo on nothing.
  - undo_push costs 0.4 ms on 10 objects, ~2 ms on 300, 12-50 ms on 1,500 (5.2.1).
  - a Python reference taken before an undo raises ReferenceError after it - no crash.
  - Blender keeps 32 steps by default (preferences.edit.undo_steps); past that the oldest go.
  - undo after freeing a rigid body bake brings the bake back (isBaked, its frames) marked "cache is outdated".

So server.py pushes a BASE step before the first call that can change anything, and a step AFTER every such call -
success or refusal, because a refusal that wrote something before refusing is otherwise a write the next undo loses.
READ_ONLY_OPS never push. undo / redo move through those steps and report what the scene gained and lost.

THE JOURNAL IS THE BRIDGE'S OWN. Blender offers Python no way to read its undo stack, so the step names here are the
ones this server pushed. In an INTERACTIVE Blender, edits made in the UI are steps too, and undo walks back through
them in whatever order they happened; the objects added and removed are always measured, so the response says what
really changed even when the journal's names do not line up with it.
"""
import os

import bpy

from .ops_common import MifOpError, reject_unknown, take_int

# OPS THAT CANNOT CHANGE THE SCENE, so no undo step follows them. Classified 2026-09-16 with audit_mutate_then_deny's
# own write predicates over every op whose name reads as a query: 42 of 44 showed no write at all, and the other two
# put back what they touch - evaluate_at_frame restores the frame in a finally, compare_to_reference removes the
# images it loads. Everything NOT listed here pushes a step: a redundant step costs one slot of 32, a missing one
# loses a write on the next undo.
READ_ONLY_OPS = frozenset({
    "audit_placement", "book", "call_log", "pick_pixel", "set_game_ready_on_build", "retopo_ring_report", "closest_point_on_mesh", "compare_to_reference", "compositor_info", "curve_measure",
    "audit_placement", "call_log", "closest_point_on_mesh", "compare_to_reference", "compositor_info", "curve_bend_check", "curve_measure",
    "describe_material", "describe_op", "evaluate_at_frame", "face_info", "file_info", "gen_status", "image_stats",
    "list_actions", "list_animation_data",
    "list_bones", "list_cameras", "list_collections", "list_constraints", "list_custom_properties", "list_group_nodes",
    "artifact_inventory", "list_images", "list_keyframes", "list_lights", "list_markers", "list_materials", "list_modifiers",
    "list_node_groups", "list_objects", "list_particles", "list_previews", "list_scenes", "list_shape_keys",
    "list_vertex_groups",
    "list_view_layers", "list_worlds", "camera_frustum_check", "light_exposure_meter", "material_pbr_check",
    "material_texture_audit", "material_complexity_report", "material_uv_usage", "node_group_input_usage", "mesh_quality", "mesh_stats", "object_info", "objects_overlap", "physics_info",
    "list_view_layers", "list_worlds", "camera_frustum_check", "camera_occlusion_report", "camera_project_points", "light_exposure_meter", "light_linking_report",
    "light_power_budget", "world_ambient_probe", "material_pbr_check",
    "material_texture_audit", "mesh_quality", "mesh_stats", "object_info", "objects_overlap", "physics_info",
    "ping", "print_overhangs", "print_wall_thickness", "ray_cast", "render_info", "render_status", "scene_info", "uv_info", "vertex_info", "world_info",
    "uv_overlap_report", "hem_fold_report",
    "select_boundary_loop", "select_by_attribute", "select_by_vertex_group", "select_grow_shrink", "select_linked", "select_mirror",
    "select_random", "select_shortest_path", "select_similar",
    "mesh_diff", "modifier_cost", "node_graph_cost", "diff_node_graphs",
    "ping", "print_overhangs", "print_wall_thickness", "ray_cast", "render_info", "render_status",
    "scene_dependency_report", "scene_info", "scene_name_collision_report", "scene_scale_audit", "scene_stats",
    "scene_transform_audit", "scene_unused_report", "uv_info", "vertex_info", "world_info",
    "ping", "print_overhangs", "print_wall_thickness", "ray_cast", "render_info", "rigid_body_overlap_report", "render_status", "scene_info", "uv_info", "vertex_info", "vse_gap_report", "vse_sync_check", "world_info",
    "ping", "print_overhangs", "print_wall_thickness", "ray_cast", "render_info", "rigid_body_overlap_report", "render_status", "scene_info", "uv_info", "vertex_info", "vse_gap_report", "world_info",
    "anim_foot_slide_report", "anim_pose_diff",
    "cloth_intersection_report", "fluid_domain_report", "render_noise_report", "sim_cache_report", "sim_stability_check", "ik_chain_report",
    "list_addons", "memory_report", "performance_profile",
    "anim_audit", "driver_diagnose", "ping", "print_overhangs", "print_wall_thickness", "ray_cast", "render_info", "render_status", "rig_audit", "rig_weight_report", "scene_info", "shape_key_delta_report", "uv_info", "vertex_info", "world_info",
    "anim_audit", "driver_diagnose", "ping", "print_overhangs", "print_wall_thickness", "ray_cast", "render_info", "render_status", "rig_audit", "rig_deform_test", "rig_skeleton_profile", "rig_weight_report", "scene_info", "shape_key_delta_report", "uv_info", "vertex_info", "world_info",
    "file_recover", "gltf_validate", "unity_humanoid_check", "usd_stage_report",
    "addon_conflict_check", "file_diff",
    "list_exr_layers",
    "scene_keyframe_summary",
    "modifier_order_audit", "lod_chain_report", "collision_hull_check",
    "mesh_crossing_report",
    # a timed-out call's record, read (2026-11-29): answered on the socket thread, and through describe_op or a batch here
    "request_status",
})
# STATUS POLLS OF AN OP THAT ALSO WRITES (FOUND 2026-11-29 from use: every bake status poll pushed an undo step, so
# polling a bake filled Blender's 32 steps with nothing). bake_texture_set and recipe_detail_bake START a job and, called
# with that one key alone, read its status - so READ_ONLY_OPS, which goes by op name, cannot hold them. A call whose
# only key is the one named here pushes no step and counts no write, unless the poll itself writes: the poll that sees
# the job finish builds the baked material (and draws a detail bake's stitches) in this session, and calls poll_writes()
# first, so that one keeps its step.
STATUS_POLLS = {"bake_texture_set": "jobId", "recipe_detail_bake": "jobId"}
_POLL = {"active": False, "wrote": False}
# The undo ops themselves move through the stack; pushing after them would erase the redo they just made. undo_settings
# writes two preferences, not the scene: a step after it would spend a slot on nothing and end the redo history.
UNDO_OPS = frozenset({"undo", "redo", "undo_history", "undo_settings"})
# OPS WHOSE ONLY EFFECT IS A FILE ON DISK (2026-11-29): they read the scene and write a file, so they are neither a write
# to count nor a step to push. render_farm_job counted one, so the session read as unsaved right after it and the next
# render offload (which reads render_farm_job's unsavedChanges) refused a file saved a moment before. Not READ_ONLY_OPS:
# those also mark the MCP tool read-only (gen_tool_access), and a file written is not read-only.
# 2026-12-02: vse_export_edl, vse_export_subtitles and uefn_marker_manifest read the scene (strips, markers) and write
# a file the same way - read through, nothing in them sets a property or makes a datablock - and were not in the set.
FILE_ONLY_OPS = frozenset({"render_farm_job", "vse_export_edl", "vse_export_subtitles", "uefn_marker_manifest"})
# FILE-ONLY BY ACTION (2026-12-02): pose_json, action_json and layout_json EXPORT a file and IMPORT into the scene (a
# pose written onto bones, a new action, placed objects), so the op's name cannot say which. A call whose action - the
# value named here when it is left out - is EXPORT is file-only; an IMPORT is a write like any other. begin_poll reads it
# off the call's params, as it reads a status poll.
FILE_ONLY_ACTIONS = {"pose_json": "EXPORT", "action_json": "EXPORT", "layout_json": "EXPORT"}
_CALL = {"endpoint": None, "fileOnly": False}
# A FILE LOAD REPLACES THE STACK. After it the next write pushes a fresh base.
RESETS_STACK = frozenset({"open_file"})
# WHAT UNDO CANNOT TAKE BACK: files written to disk and renders. Named in the response when one is in the range undone.
EXTERNAL_EFFECTS = frozenset({"export_mesh", "export_scene", "save_file", "render_still", "render_animation", "render_batch",
                              "bake_texture", "gen_image", "gen_texture", "gen_mesh", "gen_asset", "mixdown_audio",
                              "extract_audio", "asset_bundle", "asset_catalog", "io_roundtrip_check",
                              "uefn_marker_manifest", "render_farm_job", "vse_export_edl",
                              "pose_json", "action_json", "layout_json",
                              "vse_export_subtitles"})

_STATE = {"based": False, "journal": [], "cursor": 0, "skipped": None, "writes": 0, "dropped": 0, "unrecorded": 0,
          # Beside "journal", index for index: the journal.py seq of the call each step holds (None for the base step).
          # What undo {toCall} and the panel's Changes view read to find a call's step.
          "owners": []}
# "unrecorded" counts the calls that changed the scene with no undo step holding them (recording off, a push skipped
# outside OBJECT mode, a push that raised) since the add-on loaded. reset() leaves it alone on purpose: a caller compares
# it before and after one call (mif_workflow), and a count that a file load zeroed would read as fewer, not as none.


def bridge_writes():
    """How many calls that can change the scene this bridge has run since the file was loaded or saved to itself.

    THE DIRTY FLAG BLENDER DOES NOT KEEP FOR US. Reported against the addon: file_info said
    isDirty false after verified writes, and open_file trusts that flag before discarding a session. MEASURED
    2026-09-16 from a saved file, plain bpy, --background: on 5.2.1 bpy.data.is_dirty reads false after moving
    vertices, a BMesh bisect, a new object, a bpy.ops cube, a transform, a delete and a modifier - every one - and
    true only once ed.undo_push runs; on 3.6-5.0 it already reads true the moment the file opens. So the undo step
    after each write sets it where it works, and this count covers the rest: recording off, a push skipped outside
    OBJECT mode, a build whose flag does not move."""
    return _STATE["writes"]


def _stack_available():
    """(on, why not) for Blender's undo stack itself: MIF_BLENDER_UNDO=0 - the showcase renderer's choice - or Blender's
    global undo preference off. undo and redo need only this."""
    if os.environ.get("MIF_BLENDER_UNDO", "").strip() in ("0", "false", "False", "off"):
        return False, "MIF_BLENDER_UNDO=0 is set in this Blender's environment, so no undo steps are recorded"
    edit = getattr(bpy.context.preferences, "edit", None)
    if edit is not None and not getattr(edit, "use_global_undo", True):
        return False, "Blender's Global Undo preference is off (Edit > Preferences > System), so there is no undo stack"
    return True, None


def _fluid_domains(limit=3):
    """The first few objects carrying a Mantaflow DOMAIN - the fluid modifier that holds the simulation."""
    names = []
    for ob in bpy.data.objects:
        if any(m.type == "FLUID" and getattr(m, "fluid_type", None) == "DOMAIN" for m in getattr(ob, "modifiers", ())):
            names.append(ob.name)
            if len(names) >= limit:
                break
    return names


# AN UNDO STEP KILLS A MANTAFLOW SIMULATION when it is pushed after a flow object changes. Reported by the second seat
# (mailbox ids 149/151): a liquid splash rendered as empty domain cubes once this bridge pushed a step per call.
# MEASURED 2026-09-16 in plain bpy, no add-on (scratchpad measure_push_trigger_recovery.py, measure_push_trigger_files.py,
# measure_keyframe_push_mantaflow2.py): seat 2's scene - a 2 BU LIQUID domain, resolution 32, REPLAY cache 1-40, a 0.45
# sphere GEOMETRY inflow keyed at 1 and 3 and out of the world at 4 - with an ed.undo_push after each setup step and
# after each of the three keys, stepped to frame 30, evaluates to the bare 8-vertex cube on 4.2.17, 4.4.0, 5.0.1 and
# 5.2.1 and steps in 0.45-0.55 s; without the pushes after the keys, 24,994-25,236 vertices of liquid in 1.6-1.8 s. The
# flow moved three times with a push after each does the same; keys on an unrelated object, keys on the domain, and a
# single key with a single push do not. On 3.6.23 the setup grows no surface to count, and stepping
# halved the same way (0.59 s to 0.29 s). A depsgraph update before each push did not prevent it; rewriting a fluid
# setting afterwards recovered it on 4.2+ but not 3.6 and would restart any simulation stepped one call at a time. Through
# the bridge (bisect_undo_mantaflow.py) the steps after set_keyframe were the ones that mattered. So while the file holds
# a fluid domain no step is pushed, and undo_history says why.
def recording():
    """(on, why not): _stack_available, and no Mantaflow domain in the file (see above)."""
    on, why = _stack_available()
    if not on:
        return on, why
    domains = _fluid_domains()
    if domains:
        return False, ("this file holds a Mantaflow fluid domain (%s), and an undo step pushed after a flow object "
                       "changes stops the domain simulating - measured on 4.2-5.2, frame 30 the empty 8-vertex cube "
                       "instead of 24,994 vertices of liquid - so no undo steps are recorded while one exists. Steps "
                       "recorded before it are still there for undo." % ", ".join(domains))
    return True, None


def _window_override():
    """A window to run ed.undo / ed.undo_push in, when this Blender has one - None in --background."""
    wm = bpy.context.window_manager
    if bpy.context.window is None and wm is not None and wm.windows:
        win = wm.windows[0]
        return {"window": win, "screen": win.screen}
    return None


def _run(op, **kw):
    over = _window_override()
    if over and hasattr(bpy.context, "temp_override"):
        with bpy.context.temp_override(**over):
            return op(**kw)
    return op(**kw)


def _push(message, owner=None):
    mode = getattr(bpy.context, "mode", "OBJECT")
    if mode != "OBJECT":
        # AN EDIT-MODE STEP IS A DIFFERENT STACK. A global step pushed from edit mode is an edit-mode step, which a later
        # global undo does not walk the same way - so none is pushed, and undo_history says why.
        _STATE["skipped"] = "%s was not recorded: Blender was in %s mode, not OBJECT" % (message, mode)
        return False
    _run(bpy.ops.ed.undo_push, message=message)
    del _STATE["journal"][_STATE["cursor"]:]            # a new step ends the redo history, as it does in Blender
    del _STATE["owners"][_STATE["cursor"]:]
    _STATE["journal"].append(message)
    _STATE["owners"].append(owner)
    # BLENDER KEEPS preferences.edit.undo_steps STEPS BACK AND DROPS THE OLDEST, so this journal does too. Measured
    # 2026-09-21 in plain bpy on 3.6.23 and 5.0.1: after a base step and 40 pushes with undo_steps 32, exactly 32
    # ed.undo calls succeed and the 33rd fails its poll; after 25 with undo_steps 10, exactly 10. Unbounded, the journal
    # said undoAvailable 124 after test_blender_reject_unknown's refusals while Blender could take back 31, and undo
    # stopped on "poll() failed" instead of saying why.
    limit = _undo_limit()
    extra = len(_STATE["journal"]) - (limit + 1)
    if limit > 0 and extra > 0:
        del _STATE["journal"][:extra]
        del _STATE["owners"][:extra]
        _STATE["dropped"] += extra
    _STATE["cursor"] = len(_STATE["journal"])
    return True


def _undo_limit():
    """preferences.edit.undo_steps - how many steps back Blender keeps - or 0 when it cannot be read."""
    edit = getattr(bpy.context.preferences, "edit", None)
    try:
        return int(getattr(edit, "undo_steps", 0)) if edit is not None else 0
    except (TypeError, ValueError):
        return 0


def _extension_read(endpoint):
    """An op a separate add-on registered with undo "read" (extensions.py) pushes no step, as READ_ONLY_OPS do."""
    from . import extensions
    return extensions.undo_class(endpoint) == "read"


def status_poll(endpoint, params):
    """True for a call that only reads a job's status (STATUS_POLLS): the op's poll key and nothing else."""
    key = STATUS_POLLS.get(endpoint)
    return key is not None and isinstance(params, dict) and set(params) == {key}


def file_only(endpoint, params=None):
    """True for a call whose only effect is a file: an op in FILE_ONLY_OPS, or an EXPORT of FILE_ONLY_ACTIONS (read off
    params, or off the call begin_poll armed when params are not given)."""
    if endpoint in FILE_ONLY_OPS:
        return True
    default = FILE_ONLY_ACTIONS.get(endpoint)
    if default is None:
        return False
    if params is None:
        return _CALL["endpoint"] == endpoint and _CALL["fileOnly"]
    action = params.get("action", default) if isinstance(params, dict) else default
    return isinstance(action, str) and action.upper() == "EXPORT"


def begin_poll(endpoint, params):
    """server.py, before the call: arm the poll flag, and note whether this call only writes a file (file_only). True
    when this call is a status poll."""
    _POLL.update(active=status_poll(endpoint, params), wrote=False)
    _CALL.update(endpoint=endpoint, fileOnly=file_only(endpoint, params))
    return _POLL["active"]


def poll_writes(endpoint):
    """Called by a status poll right before it writes into the session (the baked material): the step it then needs,
    with the base step first when the stack has none yet."""
    if _POLL["active"] and not _POLL["wrote"]:
        _POLL["wrote"] = True
        before_write(endpoint)


def end_poll():
    """server.py, after the call: (was a poll, the poll wrote). Disarms the flag."""
    out = (_POLL["active"], _POLL["wrote"])
    _POLL.update(active=False, wrote=False)
    return out


def before_write(endpoint):
    """Called by server.py before a call that can change the scene: the base step, once per stack."""
    if _POLL["active"] and not _POLL["wrote"]:
        return                                  # a status poll: poll_writes() bases the stack if it comes to write
    if (endpoint in READ_ONLY_OPS or endpoint in UNDO_OPS or file_only(endpoint) or _STATE["based"]
            or _extension_read(endpoint)):
        return
    if not recording()[0]:
        return
    try:
        if _push("MifBlender: before the first bridge call"):
            _STATE["based"] = True
    except Exception as exc:                                                  # noqa: BLE001 - never breaks the op
        _STATE["skipped"] = "the base undo step could not be pushed: %s" % exc


def after_write(endpoint, label=None, result=None, refused=False):
    """Called by server.py after a call that can change the scene - whether it succeeded or refused. `result` is the
    op's response when it succeeded, None when it refused or raised; `refused` is true for a MifOpError refusal, which
    the op's contract says changed nothing (a raw exception is not one).

    Returns (pushed, why not): whether an undo step now holds this call, and the reason when none does - what a batch's
    atomicNote says, since whether undo can take a batch back depends on it."""
    if endpoint in UNDO_OPS or endpoint in READ_ONLY_OPS or _extension_read(endpoint):
        return False, "%s changes nothing an undo step would hold" % endpoint
    if file_only(endpoint):
        return False, "%s writes a file and changes nothing in the scene" % endpoint
    if endpoint in RESETS_STACK:
        if result is not None:
            reset()
        return False, "a file load starts Blender's undo stack again"
    # A SAVE CHANGES NOTHING IN THE SCENE, so it is neither a write to count nor a step to push - and it clears the count
    # only when it saved the SESSION'S OWN file. save_file copies by default: the session keeps pointing at its old path,
    # whose contents did not change, so the unsaved work is still unsaved there.
    if endpoint == "save_file":
        if (isinstance(result, dict) and result.get("filepath")
                and os.path.normcase(str(result.get("sessionFilepath") or ""))
                == os.path.normcase(str(result["filepath"]))):
            _STATE["writes"] = 0
        return False, "a save changes nothing in the scene"
    # A REFUSED FILE WRITE CHANGED NOTHING (FOUND 2026-11-09): a factory scene after only reads and one refused export
    # counted one write, and open_file then refused for unsaved work that did not exist. An op whose effect is a file
    # on disk that refused wrote neither the file nor the scene.
    if refused and endpoint in EXTERNAL_EFFECTS:
        return False, "%s refused and changed nothing" % endpoint
    _STATE["writes"] += 1
    from . import journal
    owner = journal.active_call()
    journal.mark(owner, write=True)
    on, why = recording()
    if not on:
        _STATE["unrecorded"] += 1
        return False, why
    try:
        if _push("MifBlender: %s" % (label or endpoint), owner):
            return True, None
        _STATE["unrecorded"] += 1
        return False, _STATE["skipped"]
    except Exception as exc:                                                  # noqa: BLE001 - never breaks the op
        _STATE["unrecorded"] += 1
        _STATE["skipped"] = "the undo step for %s could not be pushed: %s" % (endpoint, exc)
        return False, _STATE["skipped"]


def reset(*_args):
    """A new file: Blender's stack starts again, so ours does, and nothing in memory is unsaved. Also load_post."""
    _STATE.update(based=False, journal=[], owners=[], cursor=0, skipped=None, writes=0, dropped=0)


def _snapshot():
    counts = {}
    for attr in ("objects", "meshes", "materials", "collections", "cameras", "lights", "images", "node_groups",
                 "actions", "curves", "armatures", "worlds", "scenes", "speakers", "sounds"):
        coll = getattr(bpy.data, attr, None)
        if coll is not None:
            counts[attr] = len(coll)
    return {"objects": {o.name for o in bpy.data.objects}, "counts": counts,
            "frame": bpy.context.scene.frame_current if bpy.context.scene else None}


def _diff(before, after):
    changed = {k: [before["counts"][k], after["counts"].get(k)] for k in before["counts"]
               if before["counts"][k] != after["counts"].get(k)}
    return {"objectsAdded": sorted(after["objects"] - before["objects"]),
            "objectsRemoved": sorted(before["objects"] - after["objects"]),
            "datablockCountsChanged": changed or None}


def _refuse_unless_ready(verb):
    on, why = _stack_available()
    if not on:
        raise MifOpError("cannot %s: %s. NOTHING was changed." % (verb, why))
    mode = getattr(bpy.context, "mode", "OBJECT")
    if mode != "OBJECT":
        raise MifOpError("cannot %s in %s mode - the bridge's steps are object-mode steps, and an edit-mode undo walks "
                         "a different stack. Leave edit mode first. NOTHING was changed." % (verb, mode))


def _move(params, backward, op):
    """Walk the stack: backward for undo, forward for redo. `op` is the caller's name, for its messages."""
    steps = take_int(params, "steps", default=1)
    if steps < 1 or steps > 64:
        raise MifOpError("steps must be 1 to 64, got %d. NOTHING was changed." % steps)
    _refuse_unless_ready(op)
    j = _STATE["journal"]
    before = _snapshot()
    moved, stopped = [], None
    for _ in range(steps):
        if backward and _STATE["cursor"] <= 1:
            if _STATE["dropped"]:
                stopped = ("at the oldest step Blender still keeps - preferences.edit.undo_steps is %d, and the %d "
                           "bridge step(s) before it are gone" % (_undo_limit(), _STATE["dropped"]))
            else:
                stopped = ("at the first step this bridge recorded - nothing older is the bridge's to take back" if j
                           else "this bridge has recorded no step since Blender started or the file was opened")
            break
        if not backward and _STATE["cursor"] >= len(j):
            stopped = "nothing to go forward to - no step has been taken back, or a newer call replaced that history"
            break
        try:
            _run(bpy.ops.ed.undo if backward else bpy.ops.ed.redo)
        except RuntimeError as exc:
            stopped = "Blender refused to go %s further: %s" % ("back" if backward else "forward", str(exc)[:160])
            break
        if backward:
            _STATE["cursor"] -= 1
            moved.append(j[_STATE["cursor"]])
        else:
            moved.append(j[_STATE["cursor"]])
            _STATE["cursor"] += 1
    after = _snapshot()
    names = [m.replace("MifBlender: ", "", 1) for m in moved]
    out = {("undone" if backward else "redone"): names, "steps": len(moved), "askedSteps": steps,
           "stoppedBecause": stopped, "undoAvailable": max(0, _STATE["cursor"] - 1),
           "redoAvailable": len(j) - _STATE["cursor"], "frame": after["frame"]}
    out.update(_diff(before, after))
    external = sorted({n.split(" ")[0] for n in names} & EXTERNAL_EFFECTS)
    if external:
        out["notReverted"] = ("%s wrote outside the scene - files on disk and renders stay as they are; only the scene "
                              "moved." % ", ".join(external))
    if moved and not (out["objectsAdded"] or out["objectsRemoved"] or out["datablockCountsChanged"]):
        out["note"] = ("no object or datablock was added or removed - the step changed properties, which were restored "
                       "but this summary does not list them. Read the objects you care about to confirm.")
    return out


def plan_to_call(seq):
    """What undo {toCall: seq} would take back now: {possible, steps, steps names newest first, why}.

    BLENDER DOES NOT LET AN ADD-ON READ ITS UNDO LIST, so only the bridge's own steps can be named. In an interactive
    Blender an edit made in the UI is a step too, and ed.undo takes it back first - the plan says so rather than pretending
    to list it (the Unreal panel lists such edits by name because UE's stack can be read)."""
    owners, cur = _STATE["owners"], _STATE["cursor"]
    idx = next((i for i in range(len(owners) - 1, -1, -1) if owners[i] == seq), None) if seq is not None else None
    if idx is None:
        return {"possible": False, "why": "no undo step holds this call - it changed nothing undo can hold, Blender "
                                          "dropped its step (undo_steps), or a file load started the stack again"}
    if idx >= cur:
        return {"possible": False, "why": "already undone - redo brings it back"}
    names = [m.replace("MifBlender: ", "", 1) for m in reversed(_STATE["journal"][idx:cur])]
    return {"possible": True, "steps": cur - idx, "bridgeSteps": names,
            "laterBridgeSteps": max(0, cur - idx - 1),
            "uiEditsUnlisted": bool(getattr(bpy.context, "window_manager", None) and bpy.context.window_manager.windows
                                    and not bpy.app.background)}


def op_undo(params):
    """Undo the bridge's last call(s) that changed the scene.

    params:
      steps (int)   how many, default 1, at most 64. Blender keeps preferences.edit.undo_steps (32 by default).
      toCall (int)  instead of steps: undo back to just before that call (call_log's seq) - its step and every newer one.

    Stops at the first step this bridge recorded, and says why whenever it stops short. Reports the steps undone by
    name, what the scene gained and lost (objectsAdded / objectsRemoved / datablockCountsChanged), and how many steps
    are left each way.
    """
    reject_unknown(params, {"steps", "toCall"}, "undo")
    if "toCall" in params:
        if "steps" in params:
            raise MifOpError("pass steps or toCall, not both. NOTHING was changed.")
        seq = take_int(params, "toCall", required=True)
        plan = plan_to_call(seq)
        if not plan["possible"]:
            raise MifOpError("cannot undo to call %d: %s. NOTHING was changed." % (seq, plan["why"]))
        out = _move({"steps": plan["steps"]}, True, "undo")
        out["toCall"] = seq
        return out
    return _move(params, True, "undo")


def op_redo(params):
    """Redo what undo took back. A call that changes the scene after an undo ends the redo history, as in Blender.

    params:
      steps (int)   how many, default 1, at most 64.
    """
    reject_unknown(params, {"steps"}, "redo")
    return _move(params, False, "redo")


def op_undo_history(params):
    """The steps this bridge has recorded since Blender started or the file was opened, and where undo stands."""
    reject_unknown(params, (), "undo_history")
    on, why = recording()
    edit = getattr(bpy.context.preferences, "edit", None)
    j, cur = _STATE["journal"], _STATE["cursor"]
    return {"recording": on, "whyNotRecording": why,
            "undoStepsLimit": int(getattr(edit, "undo_steps", 0)) if edit is not None else None,
            "steps": [{"index": i, "step": m.replace("MifBlender: ", "", 1), "applied": i < cur,
                       "call": _STATE["owners"][i] if i < len(_STATE["owners"]) else None}
                      for i, m in enumerate(j)],
            "undoAvailable": max(0, cur - 1), "redoAvailable": len(j) - cur,
            # How many of the bridge's older steps Blender has let go of - it keeps undo_steps back.
            "olderStepsDropped": _STATE["dropped"],
            "lastSkipped": _STATE["skipped"],
            # Calls since the add-on loaded that changed the scene with no undo step holding them: undo cannot reach them.
            "unrecordedWrites": _STATE["unrecorded"],
            "note": ("the bridge's own steps. In an interactive Blender, edits made in the UI are undo steps too and are "
                     "not listed here - undo walks back through them in the order they happened.")}


_UNDO_PREFS = (("steps", "undo_steps"), ("memoryLimitMB", "undo_memory_limit"))


def op_undo_settings(params):
    """Read or set how much undo Blender keeps: the step count and the memory limit, in one call.

    params (each optional; none reads):
      steps (int)           preferences.edit.undo_steps - how many steps back Blender keeps (32 by default)
      memoryLimitMB (int)   preferences.edit.undo_memory_limit - the stack's ceiling in MB, 0 for none (the default)
    The ranges are this build's own (5.0.1: steps 0-256, memoryLimitMB 0 and up); a value outside one is refused, and
    both are checked before either is written.

    RUNTIME STATE, NEVER SAVED BY THIS CALL (FOUND 2026-11-26 measuring a SUBSURF's evaluated size: the stack's count and
    ceiling are part of what a heavy edit costs, and nothing read or set them). Both are preferences, and Blender writes
    dirty preferences to userpref.blend on quit when Auto-Save Preferences is on. So the preferences' dirty flag is put
    back to what it was before the write: this call alone never makes Blender save them. The values hold until Blender
    quits; a preferences save afterwards - by the person, or the auto-save when something else made them dirty - keeps
    them. Reply: before, after, changed, preferencesDirty, autoSavePreferences and a note saying so.
    """
    reject_unknown(params, {"steps", "memoryLimitMB"}, "undo_settings")
    prefs = bpy.context.preferences
    edit = getattr(prefs, "edit", None)
    if edit is None or not all(hasattr(edit, a) for _k, a in _UNDO_PREFS):
        raise MifOpError("this Blender (%s) has no preferences.edit.undo_steps / undo_memory_limit to read. NOTHING was "
                         "changed." % bpy.app.version_string)

    def read():
        return {k: int(getattr(edit, a)) for k, a in _UNDO_PREFS}

    plan = []
    for key, attr in _UNDO_PREFS:
        if params.get(key) is None:
            continue
        value = take_int(params, key)
        prop = edit.bl_rna.properties[attr]
        lo, hi = int(prop.hard_min), int(prop.hard_max)
        if not lo <= value <= hi:
            raise MifOpError("%s is %d to %d on this Blender (%s), got %d. NOTHING was changed."
                             % (key, lo, hi, bpy.app.version_string, value))
        plan.append((attr, value))
    before = read()
    was_dirty = bool(getattr(prefs, "is_dirty", False))
    for attr, value in plan:
        setattr(edit, attr, value)
    if plan and hasattr(prefs, "is_dirty"):
        # NOT SAVED: the write marks the preferences dirty, and a dirty set is written on quit when auto-save is on
        prefs.is_dirty = was_dirty
    after = read()
    return {"before": before, "after": after, "changed": sorted(k for k in after if after[k] != before[k]),
            "unlimitedMemory": after["memoryLimitMB"] == 0,
            "preferencesDirty": bool(getattr(prefs, "is_dirty", False)),
            "autoSavePreferences": bool(getattr(prefs, "use_preferences_save", False)),
            "note": ("runtime state: these hold until Blender quits and this call saved nothing - the preferences' "
                     "dirty flag was put back. A preferences save afterwards (by hand, or Blender's auto-save on quit "
                     "when something else made them dirty) would keep them. A lower step count takes effect at the "
                     "next step pushed.") if plan else None}


OPS = {
    "undo": op_undo,
    "redo": op_redo,
    "undo_history": op_undo_history,
    "undo_settings": op_undo_settings,
}


# A FILE LOADED ANY WAY AT ALL - open_file, the File menu, a script - replaces Blender's stack, so the journal starts
# again with it. Persistent, or the first load would unregister it; replaced by name, so reloading this module does not
# stack a second copy. GUARDED, because test_blender_refusals imports every ops module under a stub bpy with no
# app.handlers - an unguarded registration at import took the whole op table down with it there.
def _mif_undo_on_load(*_args):
    reset()


def _install_load_handler():
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers is None or not hasattr(handlers, "load_post"):
        return False
    for h in [h for h in handlers.load_post if getattr(h, "__name__", "") == "_mif_undo_on_load"]:
        handlers.load_post.remove(h)
    persistent = getattr(handlers, "persistent", None)
    handlers.load_post.append(persistent(_mif_undo_on_load) if persistent else _mif_undo_on_load)
    return True


_install_load_handler()
