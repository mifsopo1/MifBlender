# Chapter 7. Rigging

## What you'll be able to do after this chapter

- Build an armature through typed calls and check that the bones landed where you put them.
- Bind a mesh to a rig and prove that every vertex is actually weighted.
- Generate a control rig with Blender's bundled rig generator and avoid its three silent failures.
- Check a posed joint for the twist that no direction test can see.
- Audit a rig for unpaired bones, lost constraint targets, weights no bone reads, and skin that tears when a joint bends.

Everything in this chapter uses MifBlender only.

## Bones

An armature is a set of bones. Three facts about bones explain most rigging surprises.

**Bones can only be built in edit mode.** Building them means switching mode and switching back. Being left in edit mode strands every call that follows, so the tools treat "the mode was restored" as part of the job. And Blender silently deletes a bone whose head and tail are the same point.

**A connected bone gives up its head.** Asking for a bone to be connected welds its head onto its parent's tail and throws away the head position you gave. Leave it unconnected for bones placed at an offset, such as sockets and control targets, and read the heads back.

**A bone has its own axes.** A bone's local Y axis runs along the bone, from head to tail. Turning a bone about Y only twists it. To bend it, turn it about local X or Z. The values the pose tool, `bl_set_bone_pose`, takes are in that bone space. A pose bone's *location* is in bone space as well: for an upright bone, "local Y" is up in the world.

![A bone from head to tail with its local Y axis along its length and X and Z across it, and a note that a new pose bone starts in quaternion mode.](../assets/diagrams/15_bone_axes.svg)

*Figure: A bone's own axes. Y runs along the bone.*

**A new pose bone stores its rotation as a quaternion.** An Euler rotation written to it moves nothing. The pose tool refuses an Euler unless a rotation mode comes with it. Switching mode converts the current rotation, so the pose survives the switch. It refuses the reverse too, a quaternion sent to a bone in an Euler mode. One user's error report had 28 calls refused either way, each sent without reading the bone's mode.

**A keyed rotation needs its keys converted too.** Switching the mode converts the pose you see. Keys sit on one mode's channels, so keys left on the old mode's channels move nothing in the new one. From MifBlender 1.5.1, `bl_convert_rotation_mode` converts an object's or a pose bone's rotation mode with its keys. Every frame that has a rotation key is read, turned into the new mode and keyed again with the old key's interpolation and type, and the old curves are removed. A quaternion keeps the sign of the key before it, and an Euler takes the angles nearest the key before it, so the new curves don't flip. On a key the rotation is the same. Between keys the new curves interpolate in another space, so the motion there differs a little, and the reply says by how much. In the test, a bone keyed at 0, 90 and 180 degrees about Z as quaternions came back as Euler Z of 0, π/2 and π. It refuses a rotation with no keys (the pose tool converts a static pose) and curves with modifiers, which have to be baked first. It's in the keys pack (blender_keys in `MIF_TOOL_PACKS`).

> **What goes wrong: a chain that landed short**
>
> A chain of bones was laid out along a straight line and then posed to follow a curve. It landed short of the curve. A bone of length L that's turned by an angle advances L times the cosine of that angle along the line, not L. Laying the bone heads out at the curve's own arc length removed the gap.
>
> **The habit:** when bones must follow a shape, place them by distance along the shape.

`bl_set_bone_properties` takes `ik`: a pose bone's own IK locks, limits, stiffness and stretch. `bl_rename_bones` takes `sides` (AUTOSIDE names by side, FLIP flips), and `bl_retarget_action` takes `map_only`, the bone map without a bake.

**A skeleton from a mesh.** `bl_fit_armature` with `from_mesh` makes the preset humanoid skeleton from any standing mesh's cross-sections (A or T pose), checks every bone lies inside the mesh and can bind it.

## Binding and weights

`bl_set_parent` with an armature binds a mesh to a rig. The weights are what make the mesh follow, and weights are where a rig can look finished and do nothing.

**A group can exist and deform nothing.** A vertex group whose every weight is zero reads back exactly like a working one. So the tools count *non-zero* weights, not group membership.

**Automatic weights can skip vertices without an error.** A closed box inside a closed box was bound with automatic weights. Of 16 vertices, the inner 8 got no weight at all, and one bone got none. The bind tool has a fallback that fills such vertices by distance to the bones.

**Automatic weights cost memory by the vertex.** Measured on Blender 5.0.1, the peak was about 10 to 11 kilobytes for each mesh vertex. The bind tool refuses a mesh whose estimate is over the memory that's free, less a reserve. For a dense mesh, weight a decimated copy and transfer the weights. `bl_transfer_weights` does the transfer, and it reads nothing from a source hidden in the viewport, because Blender samples the evaluated source and a hidden object isn't evaluated: a transfer to a 16,894-vertex remake weighted none of them and refused, and the same call with the source shown weighted all of them. Two more tools carry data across meshes of different topology, which is how part of a rigged character, such as a face, is rebuilt without editing the rigged mesh in place. `bl_transfer_shape_keys` binds the target with Surface Deform and carries each key across by name, sliders and relative keys kept, warning when the target moves under 1% of the source. `bl_transfer_mesh_data` copies UVs, colors, custom normals, edge flags, face sets or named attributes, making the target's layers first. It doesn't copy weights: that's `bl_transfer_weights`.

**Subtracting to zero removes the vertex from the group.** That's what Blender does, and an early read-back counted it as a failure.

Before you mirror weights, shape keys or bones from one side to the other, run the symmetry report (`bl_symmetrize_mesh`). If it finds unmatched vertices, mirrored data will pick the wrong partners.

**Writing and painting weights.** `bl_set_vertex_weights` takes a `mode` of REPLACE, ADD or SUBTRACT, or one of the group-wide modes MIRROR, SMOOTH, QUANTIZE, CLEAN, INVERT and LEVELS. There's no MULTIPLY. `bl_paint_weights` paints along a `path` of world points with a world `radius`. A stroke that changes no weight is refused, with nothing changed. The report took three such refusals for silent successes. The refusal was right: no vertex lay within reach of the stroke. `from_attribute` takes each vertex's weight from a float point attribute, clamped to 0 to 1, which is how weights computed outside Blender come in: write the attribute with `bl_set_mesh_attribute`, then load it into the group.

**Measuring stretch.** The stretch report, `bl_deformation_stretch`, divides each posed edge's length by its rest length, per region, over the frames you give. It refuses three things the report sent:

- a mesh whose modifiers change its topology, since posed edges then don't match rest edges (6 calls);
- an action, on a mesh with no Armature modifier that points at a rig (8 calls);
- a box written as `{min, max}`. A box is `[[minX,minY,minZ],[maxX,maxY,maxZ]]` in world units (13 calls).

**Keep each bone's weight in its capsule.** `bl_limit_weights`, and `bl_set_parent` with `ARMATURE_AUTO` capsules, keep each bone's weight inside a capsule and hand the rest to its parent. `bl_read_mesh_data` writes vertex weights. A refused `bl_build_body` bind removes what the build made, the body and the armature the call made, and names them; before, a bind refused on memory said nothing was changed with the body and skeleton still in the scene. The heat weighting's reserve is now the job's estimate within 0.5 to 4 GB. Heat weighting spreads a bone's weight into whatever sits near it: long hair fused to a sleeve, and a coat hem, moved with a raised arm. The stretch can be worked out ahead. A weight that changes by dw over a distance d, at radius r from the joint, turned by theta radians, stretches the skin's edges by about 1 + dw × r × theta / d. A capelet whose weight changed by 0.6 over 10 centimeters stretched 2.3 to 2.5 times when the arm lifted. With 0.35 over 15 centimeters, and the lift moved to a shoulder bone turned 20 degrees, it stretched 1.53 to 1.58 times.

**A hard-surface character is rigid-skinned.** A robot whose plates and limbs each ride one bone has every vertex of a part weighted 1.0 to that bone and to nothing else. `bl_set_vertex_weights` does it in one call per part: `all_vertices` weights the whole part, and `exclusive` takes those vertices out of every other group, naming each group it cleared in `otherGroupsCleared`. Keep that structure when you remake one at a lower triangle count. A voxel remesh of the whole model fuses neighboring parts into one shell, and one shell can't be rigid: where a part on one bone is fused to a part on the next, the skin between them has to stretch every time the joint turns. Remake it part by part: split each part off by its vertex group (`bl_separate_mesh` with `vertex_group`), remesh and decimate each to its share of the budget, weight it exclusively to its bone, and join the parts (`bl_join_objects`). Remade that way, a 268,356-triangle robot came down to 35,138 triangles and passed the game-ready check.

From MifBlender 1.5.1, the rigging pack (blender_rigging in `MIF_TOOL_PACKS`) reads and repairs a skin that's already bound.

**Read the skin against its rig.** `bl_rig_weight_report` reads every vertex's weights against the armature's deform bones, which are the groups Blender's Armature modifier reads. It names vertices no deform bone holds (they stay behind when the character moves), weights that don't sum to 1, vertices on more bones than a limit (4 by default), and weights on bones that don't deform, which the modifier ignores. A vertex weighted only to a bone with deform off counts as unweighted. Each finding lists its vertices and the tool that fixes it. A cloth pin group or a mask group is read by its own modifier, so it's noted and not failed, and so is a deform bone that holds nothing, such as a root. It writes nothing.

**Check the two sides against each other.** With its mirror option, the weight report also compares each vertex on the + side with the vertex at its mirrored position: its weight in `arm.L` against the partner's in `arm.R`. It names pairs apart by more than a tolerance (0.01 by default), and vertices with no vertex at the mirrored position, which means the mesh isn't symmetric there. In the test, an arm weighted 1.0 on one side against 0.5 on the other was named, and so was a vertex with no mirror.

**Fill what a failed bind left empty.** Blender's heat weighting can fail to find a solution for part of a mesh, and it says so only on the console. The vertices it leaves have no deform weight at all. `bl_rig_weight_repair` fills those vertices and only those: every other vertex's weights stay as they were, and the reply says how many changed, which should be 0. Its `DIFFUSE` method spreads the weighted neighbors' weights in along the mesh's edges, one ring at a time. `NEAREST` weighs a vertex by its distance to the nearest bones, and you can limit which bones a fill may use. In the test, a strip with its middle ring left empty got each vertex half from the ring below and half from the ring above, and a second run wrote nothing. Because it keeps every existing weight, it's safe on a skin with hand-painted weights elsewhere.

**Order and fold the groups.** Two more tools work on the vertex groups themselves, and they're in the rig set-up pack (blender_rig_controls in `MIF_TOOL_PACKS`):

- `bl_sort_vertex_groups` puts the groups in order by name, by the bone hierarchy (parents first), or by a list you give, and checks that every vertex's weights read the same afterwards. An engine importer reads skin influences in group order.
- `bl_merge_vertex_groups` folds groups into one: added, the largest, or the average per vertex. Folding a twist or helper bone's weights into its parent makes those vertices move with the parent. An added weight is written at most 1, and the reply counts the vertices it clamped: in the test, one vertex that summed to 1.2 was written as 1. It also names any deform bone whose group is now gone, because that bone moves nothing anymore.

## Changing an armature after it's built

From MifBlender 1.5.1, the rig set-up pack (blender_rig_controls in `MIF_TOOL_PACKS`) runs Blender's own armature edits and names what each one broke. Blender's edits clear parents and leave skins behind without a word. The replies are where you find out. Read them before the next step.

- **Cut a part off.** `bl_separate_armature` moves bones, with their descendants by default, into a new armature object. It names the parents it cut, the objects parented to moved bones, and the skinned meshes still on the old armature. Those meshes' Armature modifiers still read the old armature, so vertices in the moved bones' groups stop following. Add an Armature modifier for the new part. In the test, the moved bone's parent was cut and the skinned mesh's two groups were named.
- **Split a bone into segments.** `bl_subdivide_bones` cuts a bone into equal connected segments. The name stays on the first segment and the children move to the last. By default each bone's vertex group stays on its first segment, so the whole group deforms with that segment alone and the new segments move nothing. Its `SPLIT` weights option shares each vertex between the two segments it lies between, by where it sits along the old bone, with its sum kept. In the test, a 3 m bone cut twice gave three 1 m segments, and a vertex at 2 m went half to each of the first two. The new segments' numbering order differs by Blender version, so read the segments from the reply.
- **Turn bones end for end.** `bl_switch_bone_direction` swaps heads and tails, and reverses a chain as one. Blender makes the chain's old tip its root with no parent, and clears the parent of every bone that hung off the chain. The reply lists each parent cleared, so you can put it back with `bl_set_bone_properties`. A skinned mesh still deforms from the old rest until it's bound again.
- **A chain along a curve.** `bl_bones_along_curve` lays a connected chain of equal bones along a curve's one spline, placed by distance along it, which is the habit from "a chain that landed short" above. It can add a Spline IK that keeps the chain on the curve, and hang the chain from a bone of an existing armature. Tails, ropes and cables start here. In the test, a 4 m corner path gave four 1 m bones at the samples.
- **An armature from a Skin modifier.** `bl_armature_from_skin` runs Blender's Create Armature on a mesh with a Skin modifier: a bone per edge, a vertex group per bone with each edge's two vertices weighted 1, and an Armature modifier after the Skin. It reports how far any bone end sits from the nearest vertex, which is 0 when the bones sit on the skin. It refuses a mesh that already has an Armature modifier.

The first three refuse an armature in Edit Mode, and one whose armature data another object shares.

## Generating a control rig

Blender comes with a rig generator. You place a simple "metarig", set what each part is, and it generates a full control rig. MifBlender's rigging pack drives it, and adds the refusals the generator itself doesn't make.

**The generator must be enabled the right way.** Enabled for the session in the obvious way, the bundled add-on half-registers: it had 3 properties where it should have 90 or more, and generation threw an error after leaving a partial rig of 159 bones. The tools enable it properly and put the preferences' unsaved-changes flag back as it was.

**A nearly straight limb gets a control that doesn't bend.** For a nearly straight limb, the generator takes the bend axis from the bone roll. An arm bent by 0.55 degrees got an elbow control that didn't bend. At 0.6 degrees it bent the right way. At exactly zero, generation failed. The dry-run option of `bl_generate_rigify_rig` reports each limb's bend. Bend the joint a little in the metarig.

**On newer builds, a rig needs a row in the interface.** On Blender 4.4.0 and 5.2.1 the generator refuses a rig none of whose bone collections has a row in its interface panel, and it says so only after it has run. Blender 3.6.23 generates the same rig without one. The tool checks before running.

**Regenerating erases your edits to the generated rig.** A regenerate removes every bone and bone collection of the target rig before it rebuilds. A bone you added to the generated rig is gone. The tool lists what will be erased and keeps a backup. Make your edits on the metarig and generate again.

**Some faults are only reported after part of the rig exists.** Two kinds of metarig mistake make the generator throw after building a partial rig.

A scaled metarig generates a rig of the matching size with the same bone count: at three times the size, a human rig came out exactly three times as tall, with the same 706 bones.

## Posing, and the twist nobody measured

`bl_set_bone_pose` sets a bone's location, rotation and scale. Its location is in the bone's own space. Rotation is Euler angles in radians or a quaternion, never both. The rotation mode is applied before the values.

> **What goes wrong: a forearm that candy-wrapped**
>
> A scripted fix turned each forearm of a character so that it pointed forward. It turned the forearm about the upper arm's axis. The forearm sat 45 degrees off that axis, so the turn also rolled the forearm about its own length, and the skin at the elbow twisted like a candy wrapper. The checks measured direction and bend angle only. They passed.
>
> Even the shortest possible swing from the old direction to the new one left 17 to 25 degrees of roll at swings of 40 to 70 degrees. It took a second pass, canceling the measured roll with a turn about the bone's own new axis, to reach zero.
>
> **The habit:** any step that rotates bones gets a roll check: the child's twist about its own length relative to its parent, before and after, on every frame. Then look at the joint close up.

The pose tool does that second pass for you. Its `aim` option turns a bone to point along a world direction, or swings it about its own axes, by the shortest arc, and then turns it about its own new length by whatever its twist relative to its parent changed. Given a frame range, it does this on every frame from the pose there and keys the rotation. The reply gives, for each frame, the angle turned, the twist change (zero when the twist is kept) and what the arc alone would have changed it by. It refuses a bone that a constraint moves; mute the constraint first.

**An IK target has to be in reach.** Given `ik`, the pose tool refuses a target farther from the chain's root than its two bones' lengths added, or nearer than their difference, and gives the distance and the reach. In one user's error report, 25 hand and foot targets sat just past reach, 0.1607 from the root against a reach of 0.1600. `bl_list_bones` reports each bone's `length`; add the chain up before you place a target.

On updated versions, `armature` is read as the pose tool's `object` and as the bone list's `object_name`, and the reply says so in `argsRenamed`.

Three more pose facts:

- **A connected bone can't be turned about its tail.** Its head is welded to its parent. Asked to turn about any other point, Blender keeps the rotation, drops the move, and says nothing. The tool refuses and names the parent to turn instead.
- **A parent with uneven scale shears its children.** Writing a child's pose under a parent scaled differently on each axis puts skew into the child's own scale.
- **"Apply pose as rest pose" doesn't carry the mesh.** After it, a skinned mesh goes back to its undeformed shape.

For reach controls, the angle that keeps a two-bone chain lying on its rest pose has a sign, and with the sign reversed the reach chain's knee on a forward-bent leg sat 10 centimeters behind the deforming knee. The control-rig tool, `bl_add_control_rig`, reports the rest error for each chain.

**Modes of tools you already have.** Several jobs that looked like missing tools are options of existing ones. `bl_copy_pose` with `flip` pastes a pose flipped. `bl_set_vertex_weights` has LEVELS, and gradients `by_axis` and `by_radius`. `bl_apply_transform` with `scale_actions` scales a rig's clips' location keys with it. `bl_set_bone_rest` takes `recalc_roll`, and `bl_list_bones` reports each bone's length.

**Solve the pole angle instead of guessing its sign.** That sign trap holds for any IK chain with a pole target. A wrong pole angle twists the chain about the line from its root to its target: on a leg bent toward +Y with its pole in front, the angle that holds is 90 degrees, and 0 swings the knee out to the side. From MifBlender 1.5.1, `bl_ik_pole_angle` reads the chain with the IK muted, which is the pose it should keep, then finds and sets the angle that holds it there. It reports the chain's error before and after. In the test, a two-bone leg at a pole angle of 0 swung its knee to -X. The solve answered 90 degrees, and at 90 the chain held its pose within 0.001. A target that sits off the chain's end still moves the chain whatever the angle, and the reply says so.

**List the chains that can't work.** `bl_ik_chain_report` reads every IK chain on an armature: its bones, length, target, pole, locks and limits, and what keeps it from working. The findings name a chain with no target, a target past the chain's reach with nothing allowed to stretch, a pole on the chain's own axis, a bone with every axis locked, a target inside its own chain, a bone shared by two chains, and a chain that runs all the way to the root. A muted IK is listed and not judged. It writes nothing. In the test, each of those planted faults was found, and the leg solved above came back clean.

**Keep what the constraints show.** `bl_apply_visual_pose` writes the pose a rig's constraints produce into the bones' own location, rotation and scale, in each bone's own rotation mode, and reports how far any bone moved doing it (0 when the pose held). Two catches. By default the constraints stay, as with Blender's own Apply Visual Transform, so they act again on top of the written pose; its option to clear them removes them. And it keys nothing, so an action that animates those channels puts its own values back at the next frame change. The reply names those channels. In the test, a bone held by a Copy Location kept its head where the constraint had put it after the constraint was cleared.

**Carry a pose as a file.** `bl_pose_json` writes each bone's own location, rotation and scale to a JSON file, or reads one back onto an armature, each bone read back. Those channels are relative to the rest pose, so a pose lands the same on any rig whose rests match. On the way in it can flip the pose onto the other side by Blender's side naming. It names the bones in the file the rig doesn't have. It writes the pose and keys nothing, so the same action warning applies. In the test, a posed rig was written, cleared, and read back exactly, and a flipped read put the left arm's pose, mirrored, on the right arm. It's in the engine checks pack (blender_engine_checks in `MIF_TOOL_PACKS`).

## Auditing a rig

A rig can look right and fail later, in a mirrored pose, at the bind or in the engine. From MifBlender 1.5.1, the rigging pack (blender_rigging in `MIF_TOOL_PACKS`) reads a rig for the faults behind that. Every tool in this section except the pose clear is read-only.

**The rig itself.** `bl_rig_audit` pairs side bones by Blender's own naming rule (`.L` and `.R`, Left and Right and the like), or by a suffix pair or a table you give. It names a side bone with no partner, and a pair that isn't a mirror image across X within a tolerance (1 millimeter in a meter scene by default), with how far off and the roll difference. It names extra deform roots, because an engine binds to one root, bones shorter than a limit, bones hidden by their collections, drivers that don't evaluate, and weights on bones that don't deform. In the test, a left leg with no partner, a hand 0.05 out of mirror, two deform roots and a 0.0005 bone were each found, and the mirrored arms passed.

**A constraint whose target was deleted still reads as valid.** Delete the object a constraint points at, and Blender keeps reporting the constraint as valid. It does nothing. That was measured on 3.6.23, 4.2.17, 4.4.0, 5.0.1 and 5.2.1. The audit checks for a missing target as well as Blender's own flag, so the constraint is named. A script of your own that trusts the flag alone will pass it.

**Bend every joint and measure the skin.** The audits above read a rig at rest. `bl_rig_deform_test` moves it. It turns each deform bone in turn through a range-of-motion test, 45 degrees each way about its own X and Z by default (Y, down the bone, is twist), and reads every skinned mesh after the whole modifier stack. It names edges stretched or crushed past a limit (1.5 times by default), faces that collapse, volume lost on a closed mesh, and two weighting faults. A weight leak is a vertex that moves though it lies nearest a bone outside the bent chain. A vertex left behind lies in the bent chain's region and barely moves. It also names a deform bone that moves none of the vertices nearest it. The pose is put back, value for value, and nothing is keyed. In the test, a prop weighted to the wrong bone came back as a leak for the chain that moved it, and as left behind for its own bone, and a rigid one-bone skin came back clean. Fix a leak or a vertex left behind in the weights, then run the test again.

**What kind of skeleton is this?** `bl_rig_skeleton_profile` reads a skeleton you were handed. It reports its naming and side style (and whether styles are mixed), the humanoid roles it found and the ones missing (upper arm, lower arm, hand, thigh, calf, foot and ball on each side, the pelvis, neck and head), the spine, finger, twist and end bones, its height in meters, and which way it faces and which way is up. It lists bones whose tail points more than 30 degrees off their one child, which is what an import that kept the source's bone axes looks like. In the test, a humanoid in an engine's naming came back 1.85 m tall, facing -Y, with the one bone named in another side style flagged as mixed. A prefixed humanoid built facing +Y in centimeters was still found as a humanoid, its facing read as +Y, and its height of 180 units flagged as outside 0.3 to 3 meters, which is the sign of a rig in the wrong units. A rig that isn't a humanoid wasn't called one. It's the first read to make on a skeleton you were given, like the Unreal one later in this chapter.

**Back to rest without keys.** `bl_rig_clear_pose` clears bones to their rest pose, in each bone's own rotation mode, and keys nothing. Its reply names the channels an action still animates: those take the action's value back at the next frame change. It also names bones that a constraint, a posed parent or a driver still holds away from rest. To key a rest pose at a frame, use `bl_key_pose` with its reset.

The audit, weight and deform suites have a passing record on every tested build, 5.3.0 included.

## Shape keys

A shape key is a stored alternate shape of a mesh, blended in by a value.

- **The first key is the basis and moves nothing.**
- **A new key's starting value differs by version.** Blender 3.6.23, 4.2.17 and 4.4.0 start a new key at 0. Blender 5.0.1 and 5.2.1 start it at 1. The shape-key tool, `bl_add_shape_key`, starts every key at 0 unless you pass a value, so an edited key shows only after you raise it.
- **Editing the mesh moves every key.** A mesh edit written back to a mesh with shape keys moves the base and carries every other key by the same offset. Writing one key's own points changes only that key.
- **Shape keys deform with no modifier.** Code that assumes "no modifiers means the base mesh" reads the rest shape of a keyed mesh.

- **A key can move nothing and still export.** From MifBlender 1.5.1, `bl_shape_key_delta_report` reads each key's offsets from the key it's relative to: how many vertices move, the largest offset and where, which side of the mesh it moves, and how much of it is mirror-symmetric. It names keys that move nothing, which an export still carries, keys with the same offsets as another, and keys masked by a vertex group the mesh doesn't have. Read it before an export or a mirror. It writes nothing.

**Splitting a key.** A face is often sculpted as one key, a smile across the whole mouth, and animated as several. Two tools split a key so the parts add back to exactly what the one key moved, and both read that sum back (`maxSumError`, 0 when exact). The new keys keep the original's relative key, slider range and vertex group.

- **By side.** `bl_shape_key_split_sides` splits a key across a mirror plane into `<key>_L` for +X and `<key>_R` for -X, Blender's side convention. With no blend band, a vertex on the plane goes half to each side. A blend band eases the split across the plane, so the two halves don't meet at a crease. In the test, a row of three vertices split hard and with a blend added back to the key both times.
- **By region.** `bl_shape_key_split_face_sets` splits a key into one key per sculpt face set, a brow, a cheek, a lip. A vertex on a border between two sets moves by the share of its faces in each. Split by only some of the sets, and a moved vertex that touches a set you left out is carried only in part; the reply counts those vertices. In the test, a two-quad strip whose key moved six vertices split into two keys of four vertices each, the middle two half in each, with the sum exact.

**A slider panel for the face.** `bl_rig_face_sliders` builds a bone per key, or one bone per pair of opposite keys such as brow up and brow down, held to its travel by a Limit Location, and drives each key from its bone through a simple-expression driver, which needs no Python. Every slider is moved to its stops and the key read back at each. Travel is 0.1 units by default, which is a design choice, and a slider pushed past its travel holds the key at 1. Animate the face by keying the slider bones with `bl_key_pose`: a driven key's own value is overwritten by its driver. In the test, a slider posed 0.05 up drove its key to 0.5. The splits and the sliders are in the rig set-up pack (blender_rig_controls in `MIF_TOOL_PACKS`), except the side split, which is in the rigging pack.

## A stylized character on an existing Unreal skeleton

When a character has to play clips made for a skeleton you already have, such as Unreal 5's mannequin, build the character to that skeleton rather than building a rig of your own. The order that works:

1. **Work in meters at a unit scale of 1.0** (`bl_set_scene_units`), so the export's conversion to Unreal units is the plain one from Chapter 13.
2. **Bring the skeleton in from its FBX** with `bl_import_mesh`, and keep its bone names. On MifBlender 1.5.0 and earlier, pass `clear_scene=false`, or the import deletes the scene you're building in (Chapter 13).
3. **Model to its proportions,** against front and side reference images (Chapter 5), so a clip plays on the character as it does on the skeleton, with no retargeting.
4. **Apply the scale before you bind** (`bl_apply_transform`). An object scale left on the mesh is one of the usual failures on import.
5. **Bind with automatic weights:** `bl_set_parent` with type `ARMATURE_AUTO`. As the section on binding says, they can skip vertices with no error, so read the reply's lists of bones that got no weight and vertices that got none.
6. **Normalize the weights** with `bl_normalize_weights`, which also caps how many bones move one vertex. Unreal's importer drops the smallest weights past its limit, silently.
7. **Export the mesh with its armature,** as the next section says.

## Exporting a rigged mesh

To export a rigged mesh, give the export tool, `bl_export_mesh`, the *mesh* and ask for both meshes and armatures: `object_types` ["MESH", "ARMATURE"]. The rig is found through the mesh's armature modifier and added to the export for you. Without armatures in the request, the mesh is written as a static mesh frozen in its current pose, and the reply warns that the deformer wasn't exported.

Chapter 13 covers export in full, and Chapter 14 covers matching a skeleton that already exists in a game.

## A prompt that works

> After binding, list every vertex group with its count of non-zero weights, and the count of vertices with no weight at all. Then pose the rig at three test poses I'll name, and for each joint that moved, print the child bone's twist about its own length relative to its parent, before and after. Render a close-up of each elbow and knee and show me.

## Checklist: rigging

- [ ] Bone heads were read back after creation; connected bones were connected on purpose.
- [ ] Bends were made about local X or Z, never Y.
- [ ] Every pose bone's rotation mode is known, and keys match it.
- [ ] Non-zero weights were counted for every group, and unweighted vertices were counted.
- [ ] The weight report, `bl_rig_weight_report`, and the rig audit, `bl_rig_audit`, came back clean, or a person accepted each finding.
- [ ] The deform test, `bl_rig_deform_test`, found no weight leak and no vertex left behind.
- [ ] After any separate, subdivide or direction switch, the parents the reply said were cleared were put back, and the skin still follows.
- [ ] The metarig's limbs are bent a little, and a dry run reported each bend.
- [ ] Edits were made on the metarig, not on the generated rig.
- [ ] Every scripted pose change had a roll check, and the joints were looked at close up.
- [ ] A hard-surface model with one bone per part was weighted with `all_vertices` and `exclusive`, one part per bone.
