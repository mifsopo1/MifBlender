# Chapter 11. Physics and particles

## What you'll be able to do after this chapter

- Set up rigid bodies, cloth, soft bodies, fluids and particles through typed calls.
- Bake a simulation, and prove the bake holds the frames you asked for.
- Check a simulation for what blows it up before the first frame, and settle bodies and cloth into a rest pose you keep.
- Render a simulated clip that actually moves.
- Recognize the particle and smoke setups that render nothing at all.

Everything in this chapter uses MifBlender only.

## A simulation is stepped, cached and baked

Three ideas run through every kind of simulation in Blender.

**A simulation is stepped forward.** It computes each frame from the one before. Jump straight to a late frame and you see the rest pose until the cache is baked.

**A cache lives in memory until it's baked.** An unbaked cache belongs to the running session. A bake fixes it so that it can be played back, and so that it can be saved.

**A report can agree with itself and not with the world.** Almost every trap in this chapter is a field that reads right while the frames are wrong.

## Bake, then save, then render

This is the rule that matters most, so it comes first.

`bl_render_animation` doesn't render your session. It renders the *saved file*, in a second Blender. What an unbaked simulation does there was measured on all five tested builds:

| Kind | Unbaked, rendered from the saved file |
|---|---|
| Rigid body | Doesn't move |
| Soft body | Doesn't move |
| Cloth | Simulates only if the render starts at the cache's first frame |
| Emitter particles | Simulate either way |

So: bake with `bl_bake_physics`, save, then render.

![Three boxes: your session, the saved file, and a second Blender that renders from the saved file; below, the order bake, save, render, read frames from disk.](../assets/diagrams/12_bake_save_render.svg)

*Figure: The render reads the saved file, not your session.*

> **What goes wrong: every guard passed and the clip was frozen**
>
> A simulated clip passed every check. One check even stepped the simulation. The finished video had the same picture at frame 18 and frame 60.
>
> The check had stepped the simulation in the live session. The clip was rendered by a second Blender from the saved file, and the cache had never been baked. The guard and the render were different processes.
>
> **The habit:** every simulated scene ends its build with a bake, then a save. And a simulated clip is checked from its frames on disk: compare two frames far apart.

## Proving a bake

**A bake keeps an existing bake.** After you add or change bodies, joints, forces or settings, ask for a rebake. Otherwise the old frames replay and new bodies never move.

**A cache can read a range it doesn't hold.** A cloth cache baked for frames 1 to 60 was asked for 1 to 120 without being cleared. It then reported a range of 1 to 120 and "baked: true". The count of frames stored was still 60. Read the stored-frame count. It and the reply's warning were the only two fields that didn't agree with the lie.

**A particle cache bakes the scene's range, whatever you write on it.** In a scene of 300 frames on Blender 4.4.0, a particle cache asked for 200 frames or for 600 stored 300 both times, and the cache's own end-frame field went on reading 600.

**A rigid body bake is stored by position in a list.** It outlives the bodies it was baked for and replays onto whatever takes their places. After one body was deleted, the next body in the list played the deleted body's motion. A body added to an already baked world never moved, even through a rebake that only freed the cache.

> **What goes wrong: a fountain frozen at the nozzle**
>
> A particle clip was published with its fountain frozen from frame 251 of 600. The bake tool, `bl_bake_physics`, had listed the cache among the ones whose range it applied. Review stills taken at 15%, 50% and 85% of the clip couldn't show the problem. A still can't show that nothing moves, and the camera kept moving.
>
> **The habit:** check a simulated clip by its cache: frames stored against frames in the scene. Then compare frames.

### Checking a simulation before it runs, and where its caches are

From MifBlender 1.5.1, the simulation checks pack (blender_sim in `MIF_TOOL_PACKS`) reads a scene for what goes wrong before and after a bake. None of its checks changes anything.

**What blows up in the first steps.** `bl_sim_stability_check` reads every cloth, soft body, rigid body and joint for the faults that make a simulation explode on its first frames: cloth edges of no length, faces of no area, vertices no face uses, rigid bodies that start inside each other, a joint between two moving bodies whose masses differ by more than 10 to 1, and a joint whose body has left the rigid body world. Each finding says why it breaks a simulation and which tool fixes it. In the test, one planted zero-length edge, zero-area face and loose vertex were each counted once, and a 100-to-1 joint and a joint whose body was unlinked from the world were both found. A scene with nothing to check is refused, because an empty check isn't a clean one.

**Where every cache lives.** `bl_sim_cache_report` lists each simulation cache, for the rigid body world, every cloth and soft body, every particle system, every dynamic paint surface and every fluid domain, and says whether it's in memory, on disk beside the saved file, or in an outside folder. For a disk cache it counts the files and bytes there. It names caches that are outdated, caches short of the scene's range, a disk cache on an unsaved file, missing files, and two fluid domains writing to one folder, where one bake overwrites the other. In the test, a cloth baked to disk over 5 frames was 5 files on disk, and was reported short of the scene's range. It answers the stored-frames question above for the whole file at once.

## Rigid bodies

`bl_add_rigid_body` makes an object fall and collide. `bl_add_rigid_body_constraint` joins two bodies.

**Bounce needs bounciness on both bodies.** A very bouncy ball on a floor with none doesn't bounce. Neither does a dull ball on a bouncy floor. Both at 0.99: it rebounds. Give the floor some too.

**Bounce fades as the step rate rises.** The step rate is frames per second times substeps per frame. A sphere dropped 3 meters rebounded about 1.4 to 1.6 meters at 240 steps a second, 0.91 at 300, 0.43 at 360, 0.13 at 420, and not at all from 480. It's the product that matters: 30 frames a second at 10 substeps behaved like 60 at 5. A scene at 60 frames a second with the default 10 substeps is 600 steps a second, so it never bounces. Lower the substeps with `bl_set_physics_world` before the bake.

![Bar chart of rebound height after a 3 meter drop against simulation steps per second: about 1.4 to 1.6 m at 240, 0.91 at 300, 0.43 at 360, 0.13 at 420, zero from 480.](../assets/diagrams/16_bounce_by_step_rate.svg)

*Figure: Bounce against step rate, measured on Blender 4.4.0 and 5.2.1.*

**A joint works along its own axes.** A hinge turns about the joint object's local Z. A slider, a piston and a motor move along its local X. The reply gives the axis in world space. Check it.

**Limits and springs go on the call.** `bl_add_rigid_body_constraint` takes `limits` (a range for each linear and angular axis, or false to free it) and `springs` (stiffness and damping per axis), when it makes a joint and with `update`, and reads them back. Limits are what make a generic joint hold like a ragdoll's.

**The cache steps every frame.** A rigid body world's "frame step" setting doesn't take a write. It reads back 1 whatever you send, with no error.

**Find the bodies that start inside each other.** A simulation throws such a pair apart on its first frames. From MifBlender 1.5.1, `bl_rigid_body_overlap_report` finds them by their real geometry, not their boxes. Surfaces that only meet are listed apart, as resting contact. Two passive bodies never push each other, so their pairs are skipped by default. The test reads each body's mesh. A body with a primitive collision shape, such as a box or a sphere, collides as the solver's own shape around that mesh, and the reply notes it. Run it before the first bake.

**Settle, then keep the pose.** `bl_rigid_body_settle` steps the world frame by frame until every body's fastest bounding-box corner stays under a speed (0.05 meters a second by default) for a few frames running, then writes each body's resting transform as its own: rocks on a slope, props in a crate. The bodies stay rigid bodies, and the scene is left on the cache's first frame, so the next play starts at rest. In the test, a cube dropped from 2 meters and one dropped onto it came to rest on what was under them, and settling them again hardly moved them.

**Settled is a speed, not a position.** A simulation repeats exactly only on one build, so judge a rest pose by its speed, never by comparing positions. The settle tools refuse while another live simulation would step too, unless you allow it, and a body or a cloth that doesn't come to rest is measured and not written. The rigid settle refuses a baked cache: free the bake first. Load the curves and settling pack (blender_curves_fx in `MIF_TOOL_PACKS`) for the overlap report and both settle tools.

**Ropes, chains and ragdolls are built from bodies and joints.** Two builders in the simulation checks pack make them in one call, and read back every link and joint.

- **A rope or a chain.** `bl_rope_chain` lays equal links along points or a curve, each a rigid body with a capsule shape, joined by ball joints where they meet, with each pair of neighbors kept from colliding. One end, both ends or neither is held, by making the end links passive. In the test, a rope of 8 links between two points 4 meters apart had its joints within 0.00001 of the link ends. Stepped 40 frames, its free end swung down while every joint held within 2 cm.
- **A ragdoll.** `bl_ragdoll_from_armature` makes a rigid body for each deform bone in its current pose, a joint limited to 45 degrees each way by default where each bone meets its parent, and a constraint named Ragdoll that makes each bone follow its body. Bodies that touch at the start and share no joint, such as two thighs at a pelvis, get a joint with collisions off, because they would push each other apart on the first frame. The mass is split by bone length, not volume: split by volume, a thigh came out 11 times a pelvis, more than a joint holds steadily. Mute the Ragdoll constraints to give the bones back to their animation. It refuses an armature at a scale other than 1.

Settle either one with `bl_rigid_body_settle`, or bake it with `bl_bake_physics`.

> **What goes wrong: deleting a body crashed Blender, differently on each build**
>
> Removing a rigid body or a joint directly frees its physics data without taking it out of the physics world. A joint and its bodies point at each other, so whichever is removed second reads freed memory. On one build Blender crashed when the joint was deleted after its bodies. "Delete joints first" looked like the fix there. On another build, deleting a body after its joint crashed.
>
> One build's safe order proved nothing about another's. The fix was to use Blender's own teardown for each joint and then each body, before removing any object.
>
> **The habit:** delete through the delete tool, `bl_delete_object`, which does that teardown. And re-run any crash fix on every build you support, not only the one that crashed.

> **What goes wrong: a mesh edit, then a frame change, and Blender died**
>
> A rigid body left at its default mesh source, "deform", that also carries a collision or particle-system modifier, crashes Blender at the next frame change after its mesh is written. It's a Blender bug, reproduced with no add-on loaded, and it struck every build from 3.6 to 5.3. Holding those bodies at the "base" mesh source stopped it on all six. Holding them at "final", the first fix, stopped it only from 5.0.
>
> MifBlender's typed calls now hold such bodies at "base" for the call and put "deform" back after. Code you run through `bl_run_python` or `bl_call_operator` isn't guarded: if it writes a mesh and then steps frames, set the mesh source to "base" itself.
>
> **The habit:** the same as for the delete crash. A crash fix is tested on every build, and the one value that held on one build is not assumed for the rest.

## Soft bodies and cloth

**A soft body's goal is on by default**, and it pins every vertex to where it started, so the body barely moves. Turn it off for a free body. With a pin group, each vertex's pin is its weight *times* the goal default. A goal default of zero beside a pin group pins nothing, and that combination is refused.

**A cloth's disk cache needs a saved file.** On Blender 5.2.1, Blender declines a disk cache on an unsaved file without an error, and the setting reads back off. MifBlender's writer reads the setting back and refuses the call.

**A stepped cloth fills its cache without a bake** (measured on Blender 5.2.1), and the calls that free a bake leave those frames in place. Changing a cloth setting marks the cache outdated, and it's emptied the next time the scene sits at its start frame.

**Cloth ignores its "rest shape" key.** On Blender 5.2.1, a cloth told to use a half-size shape key as its rest shape stayed full width. Controls in the same run proved the simulation was live. The read-back still named the key.

**More cloth and cache tools.** `bl_add_cloth` with `settle` pins the cloth by height, steps it against its colliders, writes the shape back with the mesh's attributes kept, and pushes out what stayed inside. `bl_cloth_settle` with `write_at_end` keeps a run of a fixed length. `bl_export_mesh_cache` writes any animated mesh to PC2 or MDD, and `bl_set_cache_file` opens or edits an Alembic or USD cache, its object paths and users.

**Measure a hem, not only its look.** `bl_hem_fold_report` reads a garment's hem loop in plan, from the cloth's current frame: folds per meter, their depth, a verdict of cloth, flat, crumpled or banded, and the take-up against the garment's `kind` (CAPE, CLOAK, FLARED or STRAIGHT). Its thresholds are starting values to confirm by measurement: cloth reads 2 to 4 folds a meter at 20 to 40 mm. Measure the hem again after any reduction of the mesh.

**Check where the cloth starts.** From MifBlender 1.5.1, `bl_cloth_intersection_report` finds the cloth vertices that start inside a collider, or closer to it than the gap the solver keeps, and the places the cloth passes through itself. The solver pushes those vertices off at the first step, which is the jump on frame 1. The gap is the cloth's collision distance plus the collider's outer thickness, 0.015 plus 0.02 by default. In the test, a sheet 0.02 above a floor had every vertex closer than that gap, so a cloth placed a hair above its collider still starts in collision. Lift it clear before the drape.

**Drape, then keep the drape.** `bl_cloth_settle` steps a cloth until its fastest vertex stays under a speed for a few frames, and keeps the drape as the mesh, with the cloth modifier removed, or as a new shape key with the mesh untouched. A vertex faster than 50 meters a second is a cloth running away, and nothing is written. The settle rules under "Rigid bodies" hold here too: a speed, not a position. In the test, a sheet dropped on a floor came to rest on it.

**Sew panels together.** `bl_cloth_sewing` pairs the vertices of two edges, from vertex groups or index lists, adds a loose edge between each pair, and turns on the cloth's sewing springs. The cloth pulls each seam closed as it steps, so the seam closes in `bl_cloth_settle` or a bake, not in the call. In the test, two panels 0.2 apart were sewn as 5 pairs, and settled with gravity off, the seam closed. Its `remove` deletes every loose edge of the mesh: every sewing edge, and any other loose edge too.

## Force fields

From MifBlender 1.5.1, `bl_set_force_field` makes any object a force field, changes its field's type or settings, or takes it off: wind from a mesh's surface, a vortex on an empty that already exists. Every value is checked against the running build's own field definition before anything is written, and a refusal puts every value back. Setting a minimum or maximum distance also switches that distance on. In the test, a wind under a weightless sheet lifted it.

## Keeping a simulation without simulating

A baked cache still belongs to its simulation, and a change to the simulation's settings outdates it. From MifBlender 1.5.1, two tools keep the motion as something that doesn't simulate at all.

- **A point cache file.** `bl_bake_mesh_cache` steps a cloth or a soft body and writes every frame's vertices to a PC2 file, plays the file with a Mesh Cache modifier where the simulation was, and switches the simulation off without removing it. It checks the playback against the steps at the first, middle and last frame. In the test, 20 frames of a 5 by 5 cloth were the 6,032 bytes the format predicts, and played back equal. One trap: the Mesh Cache modifier ignores the file's own start frame and plays from the frame it's told, so a cache baked from frame 5 needs the modifier's start frame at 5. The tool sets it. It's in the simulation checks pack.
- **Shape keys.** `bl_bake_sim_to_shape_keys` bakes a mesh's simulated or animated frames into one shape key per frame, keyed so each plays at its own frame and blends into the next, and switches the modifiers off. It checks the playback the same way. It refuses a mesh that already has shape keys, and stops at 500 keys. Load the lattices, text, particles and caches pack (blender_curve_cache in `MIF_TOOL_PACKS`) for it.

## Particles

`bl_add_particles` adds a particle system. Its first trap is the most common one in this whole chapter.

**The default emitter renders nothing.** A new emitter's render type is one that draws nothing in EEVEE, in Cycles or in the fast preview engine. Three other setups also draw nothing: a render type of "none", "object" with no object chosen, and "collection" with no collection chosen. Pass an object or a collection to instance, and read the reply's render note.

**Hair length and "normal velocity" are one stored value.** Hair length reads as four times the other. Send only one. At zero, a hair system renders nothing in any engine.

**A collection used for instancing has two rules.** Members hidden from render are skipped, and each copy is offset by the member's own position. Keep the members renderable and at the world origin.

**A short preview shows the wrong density.** Blender spreads a particle count across the emission range. A preview a third as long, with the same count, looks three times denser. One scene passed its preview and failed its own final.

**EEVEE doesn't give instances their age.** A material that colors each particle by its age rendered every instance at the first color in EEVEE on Blender 5.2.1. Cycles colored each one by its own age.

`bl_add_particles` and `bl_set_particles` take `collection.weights`, how many of each collection member a system instances.

### Working with particle systems

From MifBlender 1.5.1, five tools handle what `bl_add_particles` can't. The first four are in the lattices, text, particles and caches pack (blender_curve_cache), the last in the control rigs pack (blender_rigging).

- **Groomed hair doesn't follow the surface.** Hair that was groomed keeps its own strands. Move the emitter's vertices and the strands stay where they were. `bl_particle_hair_connect` disconnects hair before such an edit and connects it after, and reports each root's distance to the surface before and after. In the test, disconnected hair stayed put while its plane moved up 1 unit, and connecting put every root back on the surface. Hair that was never groomed is regrown from the surface every frame, so it follows either way.
- **Copy a groom.** `bl_copy_particle_systems` copies particle systems, with their seeds and groomed strands, from one mesh to others, which a new system on the target can't give. By default the copies share the source's settings, so an edit to one is an edit to all, and the reply names the copies that share. Ask for independent settings when each copy should change on its own.
- **A flock.** `bl_set_boids` sets a boids system's flock: its speeds and abilities, and a state's whole list of rules, such as goal, avoid, separate and follow leader, with how they combine. Every value is first written to a scratch copy that's then deleted, so a wrong key or value is refused before the system is touched. Make the system a boids system first, with the particle settings tool.
- **Curves behind a setting.** `bl_edit_curve_mapping` shapes the curve behind a particle system's clump, roughness or twist, and the same kind of curve elsewhere: a Hook or Warp modifier's falloff, a vertex weight map, the view transform's color curves, the motion blur shutter. It reads back each curve sampled by Blender itself. A clump curve doesn't exist until the setting that uses it is on, so pass `use` in the same call. In the test, a hook falloff drawn through (0.5, 0.2) evaluated 0.2 at 0.5.
- **Particles as a mesh.** `bl_particles_to_mesh` keeps a system's state at the current frame as a new mesh: an emitter's particles as points carrying their velocity, size, age and index as attributes, a hair system's strands as polylines. Move to the frame you want first, since that steps the system. Children an emitter makes on the fly have no position Blender exposes, and are left out.
- **Hair as game cards.** `bl_hair_to_cards` turns hair, a Curves object or a mesh's hair particles, into a new mesh of cards: strands clumped by their roots into `cards` ribbons (24 by default), each tapering from root to tip and given its own atlas cell, V running from root to tip. Bake the strand texture onto the cards from the hair with `bl_bake_texture`.

## Smoke, fire and liquid

`bl_add_fluid` makes a fluid domain, a flow or an obstacle.

**Smoke needs a volume material, set up one particular way.** A gas domain with no material renders as a solid box in EEVEE and as nothing in Cycles. A volume shader with *no* surface shader renders the smoke in both. A surface shader left in place hides it.

**A flow's "surface distance" is in grid cells, not meters.** On Blender 4.4.0, at 0.08 a small burner emitted nothing and the domain rendered empty. Blender's default is 1.5.

**A fire's color follows the attribute you read.** On Blender 4.4.0, a volume shader reading "temperature" lit a fire's whole smoke plume as an orange cloud. Reading "flame" lit only where it burned.

**EEVEE draws volumes coarsely by default.** On Blender 4.4.0 at the default setting, a baked flame rendered as a soft blob. At a finer setting the same frame looked close to a Cycles still, in about a second against 20 to 44.

**No undo is recorded while a file holds a fluid domain.** An undo step taken after a flow object changes stops the domain from simulating. So the undo tool, `bl_undo`, reaches only steps from before the domain existed. Save before fluid changes you might want to take back.

**The cache is a folder of files.** A fluid bake writes a file per frame into the domain's cache folder. On Blender 4.4.0, a domain's cache range written from a script reached the original and not the copy that simulates: a domain made for 50 frames, then set to 240, simulated 50. On the same build a range can start before frame 1, which gives a fire that's already burning at frame 1.

**Reading one property can kill Blender.** Reading a gas domain's density grid before it has simulated crashed Blender 4.4.0 outright. It was found by a tool that listed every readable property of a new domain.

**Check the domain before the bake.** From MifBlender 1.5.1, `bl_fluid_domain_report` sizes the grid as the fluid solver does: the domain's longest side gets the resolution's number of cells, and each other side its length over that cell size. A 2 by 1 by 0.5 domain at 32 has cells 0.0625 across and a grid of 32 by 16 by 8. It names a flow or obstacle outside the domain, a flow of the wrong kind for it, such as a liquid flow in a smoke domain, anything thinner than 2 cells, and a cache folder another domain also writes to. In the test it found all four. It changes nothing, and it's in the simulation checks pack.

**A volume object needs a volume shader too.** A volume object holds grids from an OpenVDB file, such as a baked smoke. `bl_set_volume` reads its grids and changes how it draws and renders: the viewport density, the render step size, the grid the viewport shows, the grid motion blur reads velocity from, and a file sequence's timing. Each value is checked against the build's own range before the first write, so a value Blender would clamp is refused rather than stored as the nearest bound. It also says whether a material feeds a volume shader into the object's output. With none, it renders nothing, and the reply says so.

**A flipbook for a game.** `bl_compose_atlas` tiles rendered frames into one atlas image, left to right and top to bottom, the order Unreal's SubUV reads. Choose `alpha_mode` on purpose. `film` keeps the rendered alpha, for smoke on a transparent film. `luminance` takes alpha from the brightness, for fire rendered over black, whose film alpha is about 0 because emission absorbs nothing. `hybrid` takes both, from two renders of the same frames.

**Older builds simulate smoke differently.** Before Blender 5.0, the smoke solver applied swirl and dissolve once per solver step, whatever the step's length. From 5.0 both follow simulated time. The same settings can give a different-looking sim on 3.6.23 or 4.4.0 than on 5.2.1. And on 3.6.23, one liquid setup that worked on the newer builds produced no liquid surface at all.

**Metaballs and speakers.** `bl_set_metaball` edits elements by index, adds and removes them, and reads back the surface they polygonize to. `bl_create_metaball` takes a `CHAIN` element (points, radius, spacing) so a limb is one element, and reports `evaluatedBounds`; at Blender's 0.005 resolution floor it advises building at ten times the size and scaling the object 0.1. `bl_set_speaker` sets a speaker's level, pitch, falloff and cone, or mutes it.

## Painted surfaces

A "dynamic paint" canvas records where a brush object touches it, as color or as dents.

- **Dents render only from a disk bake beside a saved file.** Live, or baked in memory, a displacement canvas renders flat.
- **A brush set up in the wrong order paints nothing**, until any one of its settings is written, even to its default value. The tool, `bl_add_dynamic_paint`, now sets the brush up in the order that works.
- **One canvas can carry several surfaces**, such as a wetmap beside the dents. A canvas arrives with one. `bl_add_dynamic_paint` with `add_surface` adds another and makes it active, `active_surface` picks the one later settings reach, and the reply lists them all. `bl_set_modifier` reaches a brush's settings and a canvas's active surface too.

## A prompt that works

> End this build with: bl_bake_physics with rebake on, then save. Paste, for each cache, the frames stored and the scene's frame range. Then render frames 1, the middle frame and the last frame from the saved file, and tell me the mean pixel difference between each pair. If two frames are identical, stop and tell me.

## Checklist: physics and particles

- [ ] The build ends with a bake, then a save, then the render.
- [ ] After any change to bodies, joints or forces, the bake was a rebake.
- [ ] For every cache, frames stored equals frames needed.
- [ ] Bounce: both bodies have bounciness, and frames per second times substeps is 240 or less.
- [ ] Every joint's world axis was read from the reply.
- [ ] Before the first bake, the stability check, `bl_sim_stability_check`, came back clean, and `bl_rigid_body_overlap_report` found no rigid bodies starting inside each other.
- [ ] A cloth starts clear of its colliders by more than the collision gap: `bl_cloth_intersection_report` came back clean.
- [ ] A rest pose was judged by its settle speed, never by comparing positions.
- [ ] Every particle system instances an object or a collection, and its render note is clean.
- [ ] Smoke has a volume material with no surface shader.
- [ ] The clip was checked by comparing frames from disk, not by a still.
