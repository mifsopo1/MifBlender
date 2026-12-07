# Chapter 8. Animation

## What you'll be able to do after this chapter

- Key a property and know which datablock the key belongs to.
- Read where an object really is at a frame, whatever is moving it.
- Layer motion with actions and the non-linear editor without the blend-to-zero surprise.
- Check a bake of motion by what moved, not by how many keys it has.
- Trim, loop, cut, merge and rename a clip, and read back that the motion inside didn't change.
- Turn drivers and curve modifiers into plain keys before an export.

Everything in this chapter uses MifBlender only.

## A key lives on a datablock

`bl_set_keyframe` keys a property at a frame. The first thing that goes wrong is *where* the property lives.

An object's position is on the object. A light's power is on the light's *data*, a separate datablock. A shape key's value is on the mesh's *key* datablock, a third one. Blender refuses a key or a driver whose path crosses from one datablock into another, and for a shape-key value the refusal once came after the write. The key tool now moves a shape-key path onto the key datablock. The driver tools (the one that adds a driver is `bl_add_driver`) move such a path onto the right datablock, and refuse any other crossing before they add anything.

A property with several components, such as a location, takes its value as a list, or as one number with an index. The same list sent as text is refused.

**Euler keys do nothing on a quaternion.** A rotation keyed as Euler angles moves nothing on an object or a pose bone whose rotation mode is quaternion or axis-angle. A pose bone starts in quaternion mode. Key the quaternion, or set an Euler mode first. To change the mode of a rotation that's already keyed, convert the keys with it: `bl_convert_rotation_mode`, in Chapter 7.

**Easing has per-key settings.** An elastic key at Blender's defaults reaches its target almost at once and then buzzes. Its period, in frames, decides when it arrives. Its amplitude decides the swing. A "back" key has an overshoot amount. Each setting does nothing on other kinds of key. `bl_set_keyframe` itself takes `interpolation` CONSTANT, LINEAR or BEZIER. An eased start or stop is BEZIER; a flicker needs CONSTANT.

**Keys in bulk.** From MifBlender 1.5.1, `bl_anim_insert_keys_bulk` keys many properties of many objects at many frames in one call, routed to the owning datablock as the key tool routes them. It checks every row before it writes the first key, puts the keys straight onto the curves rather than writing the property frame by frame, and then evaluates every curve at every keyed frame against the value asked for. Its `allPlaying` says whether every curve is one its object actually plays. It refuses an enum or a text property; key those one at a time with `bl_set_keyframe`. In the test, three objects' locations at ten frames, one single element and a shape key's value went in as one call and every key read back.

## Where is it, really?

An object can be moved by five things: its own keys, a driver, a parent, a constraint and a rigid-body simulation. Only the first two change the object's own position channel. A parent, a constraint and a rigid body move only the object's world transform.

So there are two questions, and two answers:

- **"What is this channel's value?"** Read the channel.
- **"Where is the object?"** Read the world transform. `bl_evaluate_at_frame` reports it at the top level of its reply.

> **What goes wrong: a move that lasted one frame**
>
> An object's position was keyed on two axes. It was then moved with the transform tool, `bl_transform_object`. The write read back correctly on the property and in the world. Then the frame changed, and the keyed axes went back to their animated values. The one axis that wasn't keyed kept the new value.
>
> **The habit:** to move an animated object, key the new value or edit its keys. The transform tool's reply says when a channel is animated.

**Keeping where a constraint put it.** From MifBlender 1.5.1, `bl_apply_visual_transform` writes the world transform that constraints and a parent give objects, or pose bones, into their own location, rotation and scale, as Blender's Apply Visual Transform does. Remove the constraints in the same call, or the result may not hold. A kept constraint acts again on the new transform. An absolute one such as Copy Location lands in the same place. A relative one such as Child Of moves the object on: in the test, an object at (1, 2, 3) went to (2, 4, 6) with its Child Of kept, and stayed at (1, 2, 3) with it removed. The reply's `maxWorldDrift` says how far each one moved from where it was, and a note appears past 0.0001. A child sheared by a parent stretched along one axis has no exact location, rotation and scale, and the drift says how close the nearest one is.

## Actions

An action is a named set of animation curves. Two version facts matter if you ever touch actions from a script.

From Blender 4.4.0 on, an action keeps its curves in *slots*, and an object plays only the slot bound to it. Assigning the action to a second object leaves that object's slot empty, and it doesn't move. The action tool, `bl_assign_action`, binds the slot. On Blender 5.2.1 an action's curves are reached through its slot and not directly. The old direct path raises an error.

**Assigning a new action doesn't reset what the old one left.** On an armature, every pose channel the new action doesn't drive stays at the value the previous action left there. A clip that left its root at the reference pose played with the last clip's root turn, until the pose was reset to rest first. The action tool has a switch for that.

## Editing a clip without changing its motion

From MifBlender 1.5.1, the motion-editing tools cut, loop, merge and rename actions that are already keyed. Each one writes, then plays the result back against the motion before and reports the largest difference: `maxDeviation`, `maxDifference` or `maxError`, by tool. Read that number every time. Near zero means the motion inside the clip is what it was. Load the motion-editing pack (blender_motion in `MIF_TOOL_PACKS`) for most of them.

**A new clip needs a fake user.** An action that no object plays is deleted on the next save. The tools that make clips give each new one a fake user, and say so in the reply (`fakeUser`). A clip you make any other way needs one too.

- **Trim.** `bl_anim_action_trim` cuts an action to a frame range, with a key put at each end where the curve passes, so the motion inside stays as it was: a Bezier segment cut by an end is split exactly. It can shift the clip to start at a given frame, and by default it sets the action's manual frame range, which is the clip length an exporter writes. The largest deviation is measured at every whole frame. In the test it was under 0.0001 after the trim and after the shift. An eased segment, such as a sine or an elastic one, can't be split exactly, so it's approximated and named in `approximatedOn`. An NLA strip using the action keeps its own range, and the reply lists those strips.
- **Cut a take into clips.** `bl_anim_clips_by_markers` makes one action per timeline marker (or per pose marker of the take), each trimmed the same way, from its marker to the next. `bl_anim_clip_split` does it by frame ranges you give, or by the action's pose markers. Both leave the take as it was. Clips cut at markers share a frame: a loop's last pose is the next clip's first. If a clip must stop short of the next marker, the marker tool takes a gap. In the tests, a 61-frame take cut at three markers gave Idle 1-21, Walk 21-41 and Run 41-61, each shifted to start at frame 1 with its motion kept, and a range cut in the middle of a segment kept its motion to under 0.0001.
- **Loop.** `bl_anim_loop_cycle` matches the end keys, puts a Cycles modifier on every curve, smooths the handles across the wrap and marks the action cyclic. It measures the pop (the jump in value) and the slope break at the seam before and after. A channel that travels or turns on each cycle, such as a walk's forward motion, is named as an offset channel and repeats with its offset instead of snapping back. A linear curve keeps its corner at the seam, and the reply says so rather than hiding it: in the test, a linear curve's slope break was still 0.4 after the loop, while a Bezier curve wrapped smooth. Keys outside the loop are refused; trim first.
- **Lay a loop out.** `bl_copy_keyframes` with `repeat` and `period` pastes copies of a loop a period apart. The default period is the copied keys' span, so a loop keyed with a closing key equal to its first lands that key on the next copy's first; key one, or the loop is a frame short. In the test, a 3-key clip repeated 3 times at period 20 read the same at frames 26 and 46 as at 6.
- **Stagger one cycle across many objects.** `bl_anim_cycle_offset` shifts each object's keys by its own offset, gives each object its own copy of a shared action, and adds a Cycles modifier so the clip still repeats. It checks each object's motion against the source played that many frames earlier. A cycle that doesn't end where it starts pops at every wrap, and the reply names those objects. In the test, three objects sharing a 20-frame cycle, staggered by 0, 5 and 10 frames, played 1.0, 0.5 and 0.0 at frame 11. Load the rig-controls pack (blender_rig_controls) for it.
- **Merge.** `bl_anim_action_merge` copies other actions' curves into one, so a body clip and a face clip, or an upper and a lower half, export as one take. A channel both actions hold is refused by default. Choose to skip it or replace it. In the test, a face action's rotation was merged into a body action, the shared height channel was refused and then skipped, and each copy matched its source exactly.
- **Plain keys from modifiers.** `bl_anim_sample` re-keys curves every so many frames from what they evaluate to, curve modifiers included, and removes the modifiers. Its deviation is 0 at the samples and shows the interpolation's error between them: in the test, a curve under a Noise modifier keyed every frame had a deviation of 0, and keyed every second frame deviated on the frames between.
- **Backwards.** `bl_reverse_action` mirrors every key in time about the keyed range, with handles, easing and key types carried, so an ease in becomes an ease out. It checks every whole frame against the old curve played in reverse. A Noise or envelope modifier keeps its own timing and is named. In the test, every frame f of the reversed clip played the old frame 22 - f.
- **Carry a clip as a file.** `bl_action_json` writes the action animating an object to a JSON file, with every key's interpolation, easing and handles, and reads one back into a new action, each curve checked at its keys. Curve modifiers are named in the file and not rebuilt. A curve for a property the object lacks is kept and listed. On import, the object's previous action stays in the file, and the reply says whether a save keeps it: in the test, the action an import replaced had no user left, so the next save would have dropped it.

**Renaming bones leaves the clips on the shelf behind.** When a bone is renamed with `bl_rename_bones`, Blender rewrites the action the rig is playing. A clip kept by a fake user and played by nothing keeps the old bone names, and animates nothing on the renamed rig. `bl_anim_rename_channels` renames the channels of such an action: bones by a map or a name prefix, whole paths by a map, and each bone's channel group with them. Give it the rig as the object to check on, and it counts the curves that resolve there before and after. In the test, after a bone was renamed, the played action had followed, and the shelf clip resolved 10 of its 20 curves until it was renamed, then all 20. The same tool moves a clip library keyed on another rig's prefixed names onto a rig without the prefix: 0 curves resolved before, 20 after.

## Keys, channels and markers

From MifBlender 1.5.1, a second pack edits keyed animation in place: key types, snapping, channel groups and whole channels, NLA tweak mode and transitions, curve modifiers, and markers. Load the keys pack (blender_keys in `MIF_TOOL_PACKS`). These tools reach an object's own curves, its data's and its shape keys'.

- **Key types for a pose-to-pose pass.** `bl_set_keyframe_type` marks keys as breakdowns, extremes, moving holds and the rest, by frame, by a frame window, or at every local extreme of a curve. It changes how the timeline draws a key, never a value. The first and last keys, and a flat top of two equal keys, are never extremes. On Blender 3.6.23, a key inserted by the fast path arrives as a moving hold; setting every key back to a keyframe puts that right.
- **Keys between frames.** `bl_snap_keyframes` moves keys to whole frames, to multiples of a step, or their values to multiples of a value step, with the handles moving with each key. A half goes up: 2.5 goes to 3, where Python's own rounding would send it to 2. Two keys that would land on one frame are refused, each named, unless you ask it to merge them, which keeps the one that was nearer. The audit in "Reading an animation's timing" finds the keys between frames; this fixes them.
- **Channel groups.** `bl_group_fcurves` lists, fills, renames and removes the groups curves are filed under, or files every bone's curves under its bone's name. Blender 4.4 and later drop a group by themselves when its last curve leaves; 3.6 and 4.2 keep it, empty, until it's removed.
- **A channel that must not export.** `bl_remove_fcurves` deletes whole channels by path, bone or group. `bl_delete_keyframe` removes keys and leaves the curve; this removes the curve itself. Every name you give must match a curve, so a typo is refused rather than removing less than you asked. Run it with `dryRun` first to see the list.
- **Markers from keys.** `bl_markers_from_keyframes` makes timeline markers at every keyed frame, at curve extremes, at each action's or strip's start, or every so many frames. A key between frames marks its nearest frame and is counted. By default a frame that already holds a marker gets no second one, since Blender allows two on one frame. Markers made this way are what `bl_anim_clips_by_markers` cuts at.
- **Where the keys are, across the scene.** `bl_scene_keyframe_summary` counts every animated object's keys per frame, lists the busiest frames, each object's key range, and the spans where nothing is keyed (10 frames or longer by default). It reads the active actions only; NLA strips aren't expanded. In the test, keys at frames 1, 11, 41 and 12.5 made frame 11 the busiest, counted 12.5 at 13, and found frames 14 to 40 bare. It changes nothing.

## Layering motion

The non-linear editor stacks actions as strips. One behavior there surprises everyone once.

**A strip at partial influence with nothing under it blends toward zero.** Not toward the object's own value. A height keyed from 0.6 to 2.6, played at an influence of 0.25, plays from 0.15 to 0.65. Key such motion as offsets from zero, or put a full-influence strip underneath. The strip tool's reply (`bl_add_nla_strip`) warns.

A smaller one: the strip tool's name for a new strip was ignored on Blender 3.6.23 and 4.4.0, which name the strip after the action, and honored on 4.2.17, 5.0.1 and 5.2.1. Note the order: 4.2.17 has the fix and 4.4.0 doesn't, because 4.2.17 was released later. A higher version number doesn't mean a later build.

**Name a track from the list.** The track tool, `bl_set_nla_track`, mutes, solos, locks, renames or removes one track by its `track` name. A name that isn't there is refused, and the refusal lists the tracks that are. Updated versions read `"*"` as every track for `mute`, `lock` and `remove`, and for `solo` only as `solo: false` (clear solo everywhere); `rename` and `solo: true` with `"*"` are refused, because one name cannot go on every track and only one track can be soloed. Earlier versions read `"*"` as every track only for `remove`; for the other settings it was taken as a track's name. In one user's error report, 21 calls sent `"*"` to mute or solo and were refused. On an earlier version, send one call per track.

**Editing one strip, and blending two.** From MifBlender 1.5.1, `bl_nla_tweak_mode` enters tweak mode on one strip, so its action is the one being edited. Keys set while in it land in that action, at frames mapped through the strip's position and scale, and the tracks above it don't play. Leave tweak mode when you're done; leaving puts back the action the object held before. `bl_nla_transition` adds a transition strip in the gap between two neighboring strips on one track: in the test, a clip ending at 5 and one starting at 10 played 7.5 at the gap's middle frame. It runs Blender's own operator in an editor area borrowed from the window, so it's refused in a Blender with no window to borrow from.

## Drivers

A driver computes one property from others.

- **A new driver curve isn't empty.** Measured on Blender 5.2.1, it carries a key and a generator, and response keys added beside them keep both. A map meant to read 0.5 at mid-range read 0.71. Remove both first.
- **A value written by subscript doesn't reach the driver until it's tagged.** A custom property written as `object["name"] = value` isn't seen by an object that has already been evaluated. A driver on another object that tried to read it found nothing and was marked invalid. It stayed invalid after the tag, until the driver itself was written again. The custom-property tool, `bl_set_custom_property`, tags for you. In a script, call the object's update tag, and do it before you add the driver.
- **A constrained bone reads zero through the simple variable.** A bone turned by a copy-rotation constraint reads its own unturned rotation through a single-property variable, and the real turn through a transform variable.

**Modes of tools you already have.** `bl_filter_keys` smooths and decimates keys, `bl_copy_keyframes` flips, `bl_edit_action_slots` edits slots, `bl_apply_pose_asset` and `bl_spread_pose` blend poses, and `bl_motion_paths` gives speed. `bl_set_custom_property` with `bl_add_driver` makes a slider, and `bl_add_driver`'s TRANSFORMS variable with `map_range` drives a shape key from a bone. `bl_shape_key_delta_report` reads symmetry.

From MifBlender 1.5.1, these tools work on drivers that already exist. Load the motion-editing pack (blender_motion); the namespace tool is in the rig-controls pack (blender_rig_controls).

- **Find the driver that doesn't evaluate.** `bl_driver_diagnose` checks every driver in the file, or on one object, and says why one fails: a lost target, path or bone, a variable name Blender won't evaluate, an expression that reads a name that is neither a variable nor in Blender's driver namespace, or Python that's blocked while Auto Run Python Scripts is off. It also names a driver Blender flagged as failed once and now skips. In the test, of three drivers, it found the one whose target object was deleted and the one whose bone was removed, and passed the one that worked. It writes nothing.
- **Fix it in place.** `bl_driver_edit` edits an existing driver: its expression and type, and variables added, removed, renamed or pointed at a new target. A rename carries into the expression. Every name is checked before the first write, and then the driver is evaluated again and read back. Its `recheck` clears the stale failed flag. It can also rewrite the driver's response curve, by points or by a map from one range to another, which clears the key and generator a new driver curve carries. In the test, a driver whose target object had been deleted was pointed at another object and read that object's value.
- **Copy a driver to another object.** `bl_driver_copy` copies a driver's expression, variables and response curve onto another object or property, with bones renamed by a map. A variable that read the source object is pointed at the destination; one that read a third object keeps it. In the test, a driver reading a control object still read the control after the copy, and one reading its own object read the new object's value, 4 and not the source's 3.
- **A function an expression can call.** `bl_driver_namespace` lists, sets or removes the functions in Blender's driver namespace. Setting one runs the Python you give it, so it's refused while the Allow run_python preference is off, the same switch `bl_run_python` needs. The function lives for the session unless you ask it to persist as a text block in the file, and then it comes back on load only where the file's scripts may run. A driver that calls it is a Python expression, so it's blocked wherever Auto Run Python Scripts is off: a file that relies on one isn't portable to a machine that keeps that off.
- **Drivers into keys.** `bl_driver_bake` is covered in "Getting animation out", because that's when you need it.
- **Remove them all.** `bl_remove_driver` with `all` removes every driver of an object, its data, its shape keys and its materials.

## Modifiers on curves

A curve modifier added at its defaults can change nothing: a limit with no bound switched on, an envelope with no control points. Blender also clamps an out-of-range setting without a word. After adding one, sample the curve at a few frames and compare with the samples from before.

From MifBlender 1.5.1, `bl_edit_fcurve_modifier` changes a modifier that's already on a curve: mute it, set its influence, restrict it to a frame range with a blend in and out, or set its own settings, checked against the running build. It does the sampling for you: 25 frames across the keyed range and a range either side, before and after, and it answers `noEffect` when nothing changed. In the test, a curve rising from 0 to 10 under a limit of 5 played 7.5 at its end at half influence, 10 muted, and 9 at half influence with the limit raised to 8. Outside a restricted range the modifier does nothing at all.

## Baking motion

Baking turns motion that's driven by constraints or a simulation into plain keys. The usual failure keeps the right *number* of keys and loses the motion, so a bake is judged by the evaluated transform across the range and not by a key count.

One blind spot: comparing the object before and after the bake can't see a bake that lost the motion while the constraints are still on, because the constraints drive both ends of the comparison. The check that works replays the baked action with every constraint muted, against the source. `bl_bake_to_keyframes` takes `objects` or a `collection` and bakes them all in one pass, with a row for each object.

## Limbs through the body

A clip can look fine from the front and push a claw through the chest from the side. `bl_self_clipping` measures it for a skinned mesh: for each clip and frame, how deep the vertices of the limbs you name go into the rest of the body, the deepest vertex, the frames past a tolerance, and the swing at each joint of that limb that would lift the deepest vertex out. It builds a distance grid of the body at rest, with an inside test that doesn't flip on open or overlapping surfaces such as scale plates. Coarse physics capsules were tried for this first and flagged even an idle clip. To measure a pose vertex by vertex yourself, `bl_mesh_stats` with `frame` and `attribute_values {component: "MESH", domain: "POINT", name: "position"}` reads the evaluated positions at that frame, in the mesh's own vertex order, on Blender 5.0 and later. Compare them with the rest positions.

**One-frame jumps.** The other fault to scan a clip for is a seam: a frame where the whole pose jumps, or a bone's twist flips. Clips keyed on every frame had them, and someone stepping through saw the pop while no clipping measure did. `bl_pose_seams` lists, for each action, the frames where a bone turns relative to its parent by more than a limit in one frame (60 degrees by default) or its twist jumps by more than another (90 by default). With its `fix` option it fades each jumping bone out from the frame before, over a few frames (6 by default), scans again, and reports the largest per-frame turn and twist jump before and after. It looks at rotation only, not at a jump in location.

## The frame range

Three facts, each of which has put out a wrong clip.

- **The preview range isn't what a render uses.** With a preview range on, a final render still renders the scene's full range.
- **Blender's two preview-range setters overwrite each other** while the preview range is off. Whichever end is written second wipes the first. The range tool, `bl_set_frame_range`, sets them in a way that holds.
- **A refusal used to leave the range moved.** It doesn't now.

To look at a range of frames quickly, `bl_render_viewport` makes a playblast. A still takes `file_path`. A range takes `folder` with `frame_start` and `frame_end`, and writes one PNG per frame. A range sent with `file_path` is refused, which 24 calls in one user's error report hit.

**Retime a whole scene.** `bl_move_keyframes` takes `scene`: every action in the file, its NLA strips, the markers and the frame range are retimed in one call.

**Fit and stretch the range.** `bl_set_frame_range` with `fit_to_keys` (SCENE or PREVIEW) and `objects` sets the range to their keys. `time_remap {old, new}` writes Blender's Time Stretching: every animation is evaluated at the frame times old over new, so old 100 and new 200 plays at half speed.

## Shape keys and geometry-node inputs

Shape-key animation lives on the mesh's key datablock. The listing tools show it. The older tools that move, edit and delete keys look only at the object and its data, and miss those curves. The key-type and snapping tools, `bl_set_keyframe_type` and `bl_snap_keyframes`, reach the shape keys' curves too.

To key an input of a geometry-nodes modifier, the path needs the input's stored identifier, and that identifier differs by build. Take it from the tool that lists the group's interface. On builds before 5.2.1, a wrong identifier silently keys a new, unused property.

## Sound, briefly

MifBlender can put sound on the timeline (`bl_add_sound`) and mix it down (`bl_mixdown_audio`). Three things to know. A new scene renders video with no audio stream until an audio codec is named. That one setting is the whole switch. And the property that mutes a scene's audio means opposite things on 3.6.23 and on 4.2.17 and later, under the same name. A third, on Blender 5.2: a mixdown runs as a job that only the interface retires, so a background Blender writes only the first mixdown of its session. `bl_mixdown_audio` waits for the file and refuses the second, saying why. Mix each one down in a fresh background Blender, or in one with a window.

A speaker is a sound placed in the scene, whose level falls with distance from the camera. From MifBlender 1.5.1, `bl_set_speaker` changes an existing speaker's level, pitch, distance falloff and cone, or mutes it. A value Blender would clamp is refused instead, and so is an inner cone wider than the outer. The reply says whether the speaker plays, and when it doesn't, why: no sound, muted, no strip, or the sound not loaded. Read that field before you render a mixdown and wonder where the sound went.

## Reading an animation's timing

Three reads answer most questions about how an animation moves. None of them changes anything.

- **The keys, as stored:** `bl_list_keyframes` gives every curve with its frames and values. It reads Blender 5.0's newer layout for actions as well as the old one. On baked motion, cap it: measured at about 15 bytes a key, a 60-channel rig over 3,000 frames would be about 686,000 tokens in one reply.
- **Where the motion comes from:** `bl_list_animation_data` reports the action, the drivers and the strips. An object moved only by drivers lists no curves in the keyframe read. This one says so, and it counts drivers whose targets no longer exist, which evaluate to zero and report nothing.
- **The path through space:** `bl_motion_paths` gives an object's or some bones' world position on every frame, with the gap from the frame before. For a hand, ask for the bone's tail.

From those three, a timing check is arithmetic:

- **On ones, twos or threes:** the frame difference between neighboring keys on the main channels.
- **Holds:** neighboring keys with the same values, or a run of frames whose path gap is zero.
- **Eases:** path gaps that shrink into a key and grow out of it. Even gaps are an even speed. Bunched gaps are an ease.
- **Arcs:** the path's points seen from the side. A straight run where the motion should curve is a missing arc.
- **Overlap:** the frame of the same peak on a parent bone and on its children. The children's later frames are the overlap.

Ask the agent for the numbers and the frames, not for a verdict on the style. MifBlender has no typed report of this check.

Defects are a different question, and `bl_anim_audit` answers it. It reads one action, every action an object plays, or every action in the file, and changes nothing. It reports channels that animate nothing, such as a curve on a bone that was renamed or removed, or euler keys on a bone whose rotation mode is quaternion. It also reports keys between frames, two keys on the same frame, euler flips (a step of more than 180 degrees between keys), keys that aren't finite numbers, curves with no keys, and actions the next save will delete because nothing uses them. Each finding comes with its fix. From Blender 4.4 it checks each curve against only the users bound to its slot. In the test, a channel on a removed bone, euler keys on a quaternion bone, a key at frame 2.5, a flip and an unused action were each found, and a cleanly keyed action came back clean.

From MifBlender 1.5.1, three more reads measure motion on a rig. None of them changes the animation, and each puts the frame back.

- **Feet that slide.** `bl_anim_foot_slide_report` reads each foot bone's world position on every frame, constraints and IK included, finds the spans where the foot is planted (within 0.02 units of its lowest point by default), and measures how far it travels across the ground in each one. A span that travels more than the tolerance (0.01 units by default) is sliding. Both defaults are design choices; set them to your rig's scale. It finds the feet by bone name (foot, ankle, toe or ball) unless you name them. In the test, a foot planted over frames 1 to 10 that slid 0.1 was found, and one planted still over 16 to 25 was not.
- **Two poses, bone by bone.** `bl_anim_pose_diff` compares two frames, two actions or two armatures, each bone's location, rotation and scale difference in the space you choose. The space decides the answer. In the test, one bone turned 30 degrees: compared in local space, only that bone differed; compared in armature space, its child differed too, its head moved 0.518 by the turn. Use local space to find the channel that changed, and armature space to see what it carried.
- **The path, kept as a curve.** `bl_motion_paths` shows a path and returns its points. `bl_motion_path_to_curve` keeps it as a curve object, through every sample or smoothed, to look at from the side for arcs, or to use as a guide or a camera rail. Its reply gives the path's length. In the test, a move from 0 to 10 sampled every second frame gave six points and a length of 10.

## Getting animation out

When a rig's animation is exported to FBX, Blender's exporter has two options that are both on by default: one for all actions, the other for strips. With both on, it wrote one take for each action. With the first off and the second left on, a rig with a keyed action exported no animation and no error. With both off, it writes one take from the timeline. With all actions on, every action in the file that fits the rig goes out as its own take, named `<object>|<action>`. For a delivery that carries one clip, set both `bake_anim_all_actions` and `bake_anim_nla` false on `bl_export_mesh`, since all actions off with strips left on writes nothing. That single take is named after the *scene*, not the action, so the clip-export tool, `bl_export_actions`, renames the scene for the write and reads the take's name back.

Coming back in, Blender's FBX importer shifts every key by one frame by default. A clip written from frame 1 comes back starting at frame 2.

A glTF export of several clips at once can take longer than a call waits. Chapter 13 has what to do before you retry one.

Each exported clip is now checked against the file. `bl_export_actions` reads every take's own span back out of the FBX it wrote (`fileTakes`: its seconds, and frames counted as the action's are) and warns with `lengthWarning` when one is more than half a frame off the action. On 3.6 and 5.0 the exporter wrote the asked range exactly at 24 fps, 29.97 fps, with a time remap and with a bake step of 2; the one-frame shift after a re-import is Blender's importer, not the file.

**No exporter writes a driver.** A corrective shape key driven by a bone arrives in the engine still. From MifBlender 1.5.1, `bl_driver_bake` reads each driven value on every frame, removes the driver, keys the values on the datablock that owns the property (a shape key's on its key datablock), and reads every frame again against what the driver gave. Nothing is written until every value has read as one number. In the test, a location driver and a shape key's driver were baked with an error of 0, and no driver was left. `bl_clean_keyframes` thins the keys after. Curve modifiers are the same problem, and `bl_anim_sample`, above, bakes them.

**One file per clip.** The clip-export tool writes one file per action, so a timeline that holds several moves goes out as one file per clip after `bl_anim_clip_split` or `bl_anim_clips_by_markers` has cut it. Each clip carries its manual frame range, which is the length an exporter writes.

## Grease Pencil from animation

From MifBlender 1.5.1, three tools move between Grease Pencil drawings and the rest of a scene, on both generations of Grease Pencil: the older one in 3.6 and 4.2, and the one from 4.3.

- **An animated mesh, drawn.** `bl_gp_from_mesh_animation` draws an animated mesh's edges into a Grease Pencil object, one keyframe per frame: all edges, the outline, the seams or the sharp edges. The mesh is read as evaluated, with its modifiers, shape keys and armature. It refuses to step another live simulation in the scene unless you allow it. In the test, a cube's 12 edges were drawn on three keyframes with every point where its vertex was, and the outline of a closed cube was, correctly, no stroke at all.
- **Strokes into a curve.** `bl_gp_to_curve` turns strokes into a new curve object, one spline per stroke, in world space, with an optional bevel that renders the curve as a tube at the stroke's width. The Grease Pencil object is left as it was. A legacy stroke's width is in pixels, with no size in meters, so its tube follows the pen pressure instead. In the test, two strokes came back as a 2-meter open spline and a 4-meter closed one.
- **Vertex color.** `bl_gp_vertex_paint` paints points or fills one color, a gradient along each stroke, a linear gradient between two points or a radial falloff, or clears it. A vertex color's fourth channel is a mix: at 0 the material's color shows, at 1 the painted one. A painted stroke with a mix of 0 looks unpainted. In the test, a three-point stroke graded red to blue read half and half at its middle point.
- **Strokes by material.** `bl_edit_grease_pencil_strokes` takes `SET_MATERIAL`.

## A prompt that works

> For this clip, don't tell me how many keys there are. Sample the object's world position at the first frame, the last frame and five frames between, and print the seven rows. Then mute every constraint, sample again, and print both tables side by side. If they differ, the bake lost motion.

## Checklist: animation

- [ ] Every key is on the datablock that owns the property.
- [ ] Rotation keys match each object's and each bone's rotation mode.
- [ ] "Where is it" was answered from the world transform, not from a channel.
- [ ] Animated objects were moved by keys, not by the transform tool, `bl_transform_object`.
- [ ] Partial-influence strips have something under them, or are keyed as offsets from zero.
- [ ] Baked motion was checked with constraints muted.
- [ ] The render range is the scene range, checked, and not the preview range.
- [ ] An exported clip's take was read back by name and length.
- [ ] The action audit, `bl_anim_audit`, ran on every clip that will be exported.
- [ ] Timing was judged from key frames and path gaps, not from a description.
- [ ] Every clip edit's deviation was read from its reply, and new clips have a fake user.
- [ ] After a bone rename, every clip on the shelf was renamed and its channels resolve on the rig.
- [ ] Drivers and curve modifiers on exported motion were baked to keys.
