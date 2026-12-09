# Traps: Animation in Blender, through MifBlender

The server's rules for the packs the `blender-animation` skill uses (`mif_help('<pack>')` gives the same). Read a pack's section before you first use its tools.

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

## blender_motion

- To make a drawn line into geometry - a tube, a Follow Path path, a profile - use bl_gp_to_curve: one spline per stroke in world space, closed where the stroke is. bl_convert_object's Grease Pencil targets go the other way. bevel_depth keeps each point's width on 4.3+.
- Read where an object is from bl_evaluate_at_frame's top-level location, rotationEuler and scale (the world matrix). A data_paths entry such as 'location' is the object's own channel: keys and drivers move it, a parent, constraint or rigid body never does.
- A bone's local Y runs head to tail: a turn about Y only twists; bend about X or Z. A pose bone starts in QUATERNION mode, where euler keys do nothing (bl_set_keyframe's rotationModeNote): key the quaternion or set rotation_mode first (bl_set_bone_pose, bl_create_armature).
- A driver reading zero: bl_driver_diagnose says why (a lost target, path or bone, an unknown name), and bl_driver_edit fixes it in place - set_variables re-points a variable whose object was deleted, rename_variables rewrites the expression's names.
- Key many properties or frames with one bl_anim_insert_keys_bulk call: every row is checked before the first key, keys go onto the curve without writing the property frame by frame, and maxReadbackError reads each curve back. A vector without index takes [x, y, z] per frame.
- Shorten a clip with bl_anim_action_trim, not by deleting keys: it keys each end where the curve passes, so the motion inside is kept (maxDeviation reads it), and sets the manual range an exporter writes. An NLA strip keeps its own range.
- A curve on a removed bone, or euler keys on a QUATERNION bone, animates nothing and still exports: run bl_anim_audit after renaming or removing bones and read channelsAnimateNothing and channelsIgnoredByRotationMode.
- A loop pops where it wraps unless its end keys match: bl_anim_loop_cycle keys both ends, matches them, adds CYCLES (REPEAT_OFFSET on offset_channels that travel or turn) and reads the seam's pop and slope break. A LINEAR curve keeps its corner at the wrap.
- bl_rename_bones rewrites the action the rig plays, not a clip it does not play (one kept by a fake user): rename that clip's channels with bl_anim_rename_channels bones or prefix, and check_on counts the curves that resolve on the rig.
- bl_driver_bake turns a driver into keys: the driven value read on every frame, the driver removed, the values keyed on the datablock that owns the property (a shape key's on its Key) and re-read - maxError 0 when the keys play what the driver gave.

## blender_keys

- Blender 3.6 gives a key inserted through its fast path type MOVING_HOLD (4.2 and later KEYFRAME); bl_set_keyframe_type key_type KEYFRAME with all true resets them. A key's type is how the timeline draws it and never changes the motion.
- bl_snap_keyframes sends a half up (2.5 to 3) and moves both handles with each key. Two keys meeting on one frame are refused unless merge true, which keeps the key that was nearer (1.8 over 2.3, both reaching 2).
- Blender 4.4 and later drop a channel group by itself when its last curve leaves; 3.6 and 4.2 keep it empty. bl_group_fcurves and bl_remove_fcurves name the ones Blender dropped in groupsDroppedByBlender; REMOVE_EMPTY clears the rest.
- bl_nla_tweak_mode reads the mode back: Blender enters only on the active track's selected strip and says nothing otherwise. bl_nla_transition blends across the gap, so at its middle frame strips ending on 5 and starting on 10 play 7.5.
- bl_convert_rotation_mode keeps each key's rotation exactly (quaternions at 0, 90 and 180 degrees about Z become Euler z 0, pi/2, pi, and back), but between keys the new curves interpolate in another space: read maxBetweenErrorDegrees.
