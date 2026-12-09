# Traps: Rigging in Blender, through MifBlender

The server's rules for the packs the `blender-rigging` skill uses (`mif_help('<pack>')` gives the same). Read a pack's section before you first use its tools.

## blender_rigging

- bl_generate_rigify_rig: an elbow or knee bent under about 0.6 degrees gets an IK that does not bend - Rigify takes a near-straight chain's axis from the bone roll. dry_run reports each limb's bend; bend the joint slightly in the metarig rather than passing allow_straight_chains.
- A regenerate replaces every bone and bone collection of the target rig, so an edit made on a generated rig is erased (erased names it, the backup keeps it). Make collection edits on the metarig with bl_set_bone_collections, then bl_generate_rigify_rig again.
- From Blender 4.2 a rig generates only when a bone collection other than Root, DEF, ORG and MCH has a UI row: give one with bl_set_bone_collections ui_row on the metarig (3.6 generates without). The Rigify tools enable the bundled add-on for the session themselves.
- bl_rig_weight_report counts a vertex group as an influence only when it names a deform bone: a vertex weighted only to a bone with deform off is unweighted, and the weights are listed under weightsOnNonDeformBones. Fix sums and influence counts with bl_normalize_weights.
- A constraint whose target object was deleted keeps reading valid and does nothing; bl_rig_audit lists it under invalidConstraints, with side bones that have no partner or sit out of mirror (offBy, rollOffDeg) and extra deform roots.
- bl_rig_clear_pose does not key: a cleared channel an action animates is named in animatedChannels and takes its keyed value back at the next frame change. Key a rest pose at a frame with bl_key_pose reset.
- Read bl_shape_key_delta_report before an export or a mirror: it names keys that move nothing (keysMoveNothing) and copies (identicalKeys). bl_shape_key_split_sides makes <key>_L (+X) and <key>_R (-X), a vertex on the plane half to each; maxSumError 0 means they add back.
- bl_rig_weight_repair fills only the vertices no deform bone holds - what a failed heat bind leaves - and keeps every other weight: on a strip with an empty middle ring, DIFFUSE gave each vertex half the ring below and half the ring above.
- bl_rig_deform_test bends each bone each way and puts the pose back, unkeyed. A vertex that moves though it lies nearest a bone outside the bent chain is a weightLeak; one in the chain that stays put is verticesLeftBehind - fix with bl_rig_weight_repair.
- bl_particles_to_mesh reads the system as it evaluates at the current frame: an emitter's particles become world-space points with velocity, size and age; hair goes through Blender's Convert, which refuses an emitter. The emitter is not changed.

## blender_rig_controls

- bl_rig_face_sliders drives each key from its bone's local Z after the Limit Location, so a slider pushed past its travel holds the key at 1.0. The drivers are simple expressions (no Python). Animate with bl_key_pose on the slider bones: a driven key's own value is overwritten.
- bl_object_lod_switch drives each level's hide_viewport and hide_render from its distance to the camera. Comparisons joined by or are a simple expression; 'a if c else b' is not, and needs Python. Exporters still write every level - an engine switches its own.
- bl_driver_namespace SET runs the source given, so it is gated by the same preference as bl_run_python. The entry lasts the session; persist keeps it in a text block that only runs where the file's scripts may. Read driversUsing for each driver's value after the change.
- bl_anim_cycle_offset gives each object of a shared cycle its own copy (the first keeps the action) and a CYCLES modifier, so at frame 11 offsets 0, 5, 10 of a 20-frame loop play its frames 11, 6, 1. A clip ending off its start value pops at each wrap: bl_anim_loop_cycle first.
- bl_camera_match_vanishing needs lines along two world axes, each drawn toward its + end, with the picture's centre as the principal point. A known length (scale_reference) fixes the size; without one the origin is distance units away. Read maxVanishingError after apply.
- bl_separate_armature moves bones to a new armature, but each skinned mesh's Armature modifier still reads the old one, so vertices in the moved bones' groups stop following. Read skinnedMeshesOnMovedBones and add an ARMATURE modifier for the new part (bl_add_modifier).
- bl_switch_bone_direction makes a chain's old tip its root with no parent and clears the parent of every bone hanging off the chain - read parentsCleared and put them back with bl_set_bone_properties parent. Skinned meshes deform from the old rest until re-bound.
- bl_subdivide_bones keeps a bone's name on its first segment, so with weights KEEP its whole group deforms with that segment alone and the new ones move nothing. weights SPLIT shares each vertex between the two segments it lies between, its sum kept.
- A wrong IK pole angle twists the chain about its root-target line: a leg bent toward +Y with its pole in front needs 90 degrees, and 0 swings the knee to -X. bl_ik_pole_angle finds the angle that holds the pose; bl_ik_chain_report lists the chains that cannot work.
- bl_apply_visual_pose writes what constraints show into the bones' own channels, but kept constraints act again on top (clear_constraints removes them), and an action keying those channels plays its values back at the next frame change. Key the pose with bl_key_pose.

## blender_animation

- A pose bone starts in QUATERNION mode, where rotation_euler keys do nothing (see rotationModeNote from bl_set_keyframe). Key rotation_quaternion, or set an Euler mode first: rotation_mode in bl_set_bone_pose, rotationMode per bone in bl_create_armature. Switching keeps the pose.
- Read where an object is from bl_evaluate_at_frame's top-level location, rotationEuler and scale (the world matrix). A data_paths entry such as 'location' is the object's own channel: keys and drivers move it, a parent, constraint or rigid body never does.
- A bl_transform_object write to an animated channel reads back, then the animation restores its own value at the next frame change (animatedNote says so). To move an animated object, key the new value with bl_set_keyframe or edit its keys.
- The first shape key on a mesh is the Basis and moves nothing. bl_add_shape_key starts every key at value 0 unless you pass value (Blender 5.0+ alone would start it at 1), so an edited key shows only after bl_set_shape_key raises its value.
- An NLA strip below full influence with nothing beneath it blends toward 0, not toward the object's own value: at 0.25 a z keyed 0.6 to 2.6 plays 0.15 to 0.65. Key such motion as offsets from 0, or put a full-influence strip beneath; bl_add_nla_strip's influenceNote warns.
- To key a Geometry Nodes input with bl_set_keyframe, use data_path modifiers["Mod"]["<identifier>"] with the identifier from bl_list_group_nodes interface rows (Input_N on 3.6, Socket_N later). Before 5.2 a wrong identifier silently keys a new, unused property.
- Shape-key animation lives on the mesh's Key datablock: bl_list_keyframes and bl_list_animation_data show it under shape_keys, but bl_move_keyframes, bl_edit_fcurve, bl_delete_keyframe and bl_add_fcurve_modifier look only at the object and its data and miss those curves.
- connect:true in bl_create_armature or bl_add_bones welds the bone's head onto its parent's tail and discards the head you gave. Leave it false for bones placed at an offset (sockets, IK targets) and check heads with bl_list_bones.
- A bone's local Y runs along the bone from head to tail, so rotating about Y only twists it; bend it about local X or Z (on a chain laid along +X, local X is the hinge). bl_set_bone_pose values are in that bone space.
- An ELASTIC key at Blender's defaults reaches its target almost at once and then buzzes. Shape it per key with bl_edit_fcurve: period in frames (longer arrives later), amplitude for the swing, back for a BACK key's overshoot; each is inert on other interpolations.
