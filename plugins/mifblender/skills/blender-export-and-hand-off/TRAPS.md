# Traps: Export and hand-off from Blender, through MifBlender

The server's rules for the packs the `blender-export-and-hand-off` skill uses (`mif_help('<pack>')` gives the same). Read a pack's section before you first use its tools.

## blender_engine_checks

- Unity's Humanoid avatar needs 15 bones: Hips, Spine, Head and both UpperLeg, LowerLeg, Foot, UpperArm, LowerArm and Hand, each under its human parent. bl_unity_humanoid_check guesses them by name; pass map where the names do not read, and fix a hierarchy fail in the rig.
- One action holding several moves goes out as one file per clip: bl_anim_clip_split makes a trimmed copy per clip (ranges, or pose markers - clips meet on a frame), the source unchanged, then bl_export_actions writes each with its take named after it.
- Run bl_gltf_validate on a glTF before handing it over: each error is a glTF 2.0 MUST with its JSON path - POSITION min and max, indices past the vertices, a buffer view past its buffer. A cube written by bl_export_scene validates with no error.
- A USD stage with no metersPerUnit is in centimeters (0.01) and with no upAxis is Y up; bl_export_scene's USD writes 1 and Z. bl_usd_stage_report says which are authored, the default prim (none: a reference to the file composes nothing) and what does not resolve.
- To know what a format drops for an object, bl_io_roundtrip_check exports it, imports it back and compares: a cube with a material and a shape key keeps all of it through FBX, loses the shape key through OBJ, and the UVs and material too through STL.
- bl_uefn_marker_manifest writes markers in Unreal's frame: Blender (1, 2, 3) m is (100, -200, 300) cm, and an Empty turned 90 degrees about Z is yaw -90. It names markers under 1 cm apart (stacked), mirrored ones (Unreal has no negative-scale device) and ones naming no device.
- Godot reads a name suffix after -, _ or $ in any case as an instruction: Wall_col gets a collider, Spawn_noimp is dropped. bl_export_scene profile godot lists every hint in the glTF it writes, and a mesh hint on an Empty, which does nothing there.
- bl_pose_json writes each bone's own channels, so a pose lands the same on a rig whose rests match; flipped mirrors it across X onto the partner bones. bl_action_json IMPORT makes a new action: maxValueError is each curve evaluated at its keys against the file.
- bl_layout_json keeps Blender's metres and world matrix: IMPORT makes objects sharing the named mesh or Empties instancing the named collection, so append the data first. A missing source refuses the whole call unless skip_missing.

## blender_asset_audits

- bl_modifier_order_audit flags a Hook or Mesh Deform below a modifier that makes geometry: a hook on a cube's vertex 0 below a level-1 Subdivision Surface moves 1 of 26 vertices, above it 25. On Blender 5.2 a new Hook lands at the top of the stack: read the order.
- bl_lod_chain_report reads an FBX LodGroup Empty's children or <name>_LOD<n> beside <name>, triangles off the evaluated mesh; a level over max_ratio (0.75) of the one before is notReducing, and materials or UV maps unlike LOD0's are named.
- bl_collision_hull_check runs bl_create_collision_hull's own audit on every UCX_/UBX_/USP_/UCP_ mesh and tests the source's vertices against all its hulls at once, so a compound covers what no single hull does. Read sources[].verticesOutside.

## blender_io

- bl_import_mesh adds to the scene by default (clear_scene false). clear_scene=True deletes, right before the import, the objects of the scene it imports into (clear_scope 'scene', the default) or every scene's with clear_scope 'file'; clearedObjects lists what went.
- bl_gen_image, bl_gen_mesh, bl_gen_texture and bl_gen_asset block Blender for the whole ComfyUI job (minutes). In an interactive Blender a job longer than the add-on's job timeout (150 s default) errors while generation goes on: raise it, run one job at a time, don't retry blind.
- bl_gen_image appends a fixed product-shot suffix to every prompt (single object, plain background, whole object in frame): it makes reference images for mesh generation, not tiling textures or scenes. bl_gen_texture paints an existing mesh and needs the image it came from.
- bl_gen_status, bl_gen_image, bl_gen_mesh, bl_gen_texture and bl_gen_asset reach ComfyUI at `host`, else Blender's MIF_COMFY_HOST, else 127.0.0.1:8188. Off this machine, Blender's MIF_COMFY_HOST or MIF_COMFY_ALLOW_REMOTE must name it. The MCP server's environment is never read.
- Before a session's first bl_gen_image, bl_gen_mesh, bl_gen_texture or bl_gen_asset, tell the person the license terms of the model it runs and that following them is their responsibility; bl_gen_status's license block has all three. MifBridge checks no location.
- After a crash, bl_file_recover lists the .blend1 backups, autosaves and quit.blend newest first, each with the version off its header (read through zstd: from 5.0 Blender saves compressed by default). Open one with bl_open_file, then bl_save_file it where it belongs.
- bl_asset_bundle writes assets with everything they use to a new .blend and copies their catalogs beside it. bl_asset_catalog RENAME keeps each UUID, so assets stay in the catalog; REMOVE leaves them unassigned and is refused while assets of this file are in it.
- bl_file_diff reads each .blend in a background Blender, so the session is not touched: without against it compares a saved file with the session in memory - objects added, removed and moved field by field. A file and its byte copy read identical.
- bl_render_farm_job writes a job file and submits nothing. bl_save_file first: the farm renders the .blend on disk. Frames 1-25 in chunks of 10 are 1-10, 11-20 and 21-25, each a blender -b ... -s -e -j -a line; it names missing and absolute-path files a farm machine would lack.
- bl_vse_export_edl writes non-drop-frame: a strip trimmed by 2 frames starts its source at 00:00:00:02 and the first scene frame records at 01:00:00:00; a CROSS between picture strips is a D event, a speed an M2 line; other effects are listed as not carried.

## blender_handoff

- bl_export_mesh bakes every enabled modifier into the FBX (use_mesh_modifiers is on by default), and any enabled modifier other than an exported rig's Armature drops the mesh's shape keys. bl_export_scene to glTF/GLB does the opposite: no modifiers unless apply_modifiers=True.
- To export a rigged mesh, give bl_export_mesh the MESH and object_types=['MESH','ARMATURE'] - the rig is found through its Armature modifier. Without ARMATURE the mesh is written as a static mesh frozen in its current pose (deformerNotExportedWarning).
- An FBX from bl_export_mesh lands in Unreal with Blender +Y as Unreal -Y (X and Z keep their sign) at 100 Unreal units per metre: Blender (x, y, z) m is Unreal (100x, -100y, 100z). Convert both ways when placing or checking actors against Blender coordinates.
- Give every mesh a UV layer before exporting it for Unreal: with none, Unreal cannot build tangents and warns 'degenerate tangent bases'. bl_object_info lists uvLayers; bl_recipe_game_ready unwraps only when there is no layer (force_unwrap replaces one).
