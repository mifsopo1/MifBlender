# Appendix B. Index of checklists

Tick a line only with evidence: a read-back, a count, a file on disk, a picture you looked at. "I think so" is not a tick.

## Where each checklist is

| Checklist | Use it | Where |
|---|---|---|
| Before you let an agent touch Blender | Before your first session on a project | End of Chapter 1 |
| Session cost | Before a long session, a benchmark, or any setup you'll repeat | End of Chapter 2 (short); B.1 (with the record table) |
| The rules in your project file | When you write or review the instruction file | End of Chapter 3 |
| First scene | When the first build step is done | End of Chapter 4 |
| Before you call a tool | Before the first call of any tool in a session | B.3 |
| Modeling | Before you call a mesh done | End of Chapter 5 |
| Materials, UVs and baking | Before a bake, and after it | End of Chapter 6 |
| Rigging | After binding, and after any scripted pose change | End of Chapter 7 |
| Animation | Before a clip is rendered or exported | End of Chapter 8 |
| Lights, cameras and the world | Before judging a lit scene | End of Chapter 9 |
| Geometry nodes | After assigning a group | End of Chapter 10 |
| Physics and particles | Before rendering any simulated clip | End of Chapter 11 |
| Rendering and compositing | Before a final render | End of Chapter 12 |
| Export and hand-off | Before a file leaves Blender | End of Chapter 13; B.2 (full) |
| Assets for a game you can only mod | Before and after an import into a game's editor | End of Chapter 14 |
| Versions | When you change Blender builds | End of Chapter 15 |

## Find a check by what went wrong

| If this happened | Look at |
|---|---|
| Calls time out but Blender looks alive | Chapter 1, a busy main thread; Chapter 3, Rule 8 |
| A call was refused and you don't know what changed | Chapter 1, reading a result; Chapter 3, Rule 7 |
| The connection is reset on every call | Chapter 2, the healthy Blender that looked dead |
| The agent is talking to the wrong Blender | Chapter 2, step 4; Chapter 3, Rule 6 |
| A new tool "isn't there" | Chapter 3, Rule 6, the copy that wasn't the code |
| There are two of something, one with ".001" | Chapter 1, the name that was already taken; Chapter 4 |
| An object is turned wildly wrong | Chapter 4, rotations are radians |
| The scene looks flat gray | Chapter 4, the lighting that "wasn't there"; Chapter 9 |
| The frame renders empty | Chapter 4, the camera's far limit; Chapter 9, the quick engine |
| A material vanished after a save or a clear | Chapter 1, an unsaved file; Chapter 4 |
| A mesh number doesn't match what you see | Chapter 5, three meshes in one object |
| A boolean left a slab or a filled window | Chapter 5, booleans |
| A bevel did less than asked, or the mesh crosses itself | Chapter 5, bevels |
| A part floats, and the check says it doesn't | Chapter 5, contact, overlap and placement |
| A hidden part turned up in the export | Chapter 5, working on part of a mesh |
| A mirrored object is inside out after export | Chapter 5, placing and arranging objects |
| A mask or a ramp does nothing | Chapter 6, the range of noise |
| Relief is far too deep or nearly flat | Chapter 6, bump height; Chapter 15, materials and nodes |
| A texture slides when the mesh changes | Chapter 6, procedural textures and their three defaults |
| A baked map is black, flat or the marker color | Chapter 6, baking |
| A color looks washed out | Chapter 6 and Chapter 12, color management |
| A rig control doesn't bend | Chapter 7, generating a control rig |
| Skin twists at a joint | Chapter 7, the twist nobody measured |
| Skin tears, or a part moves with the wrong bone, when a joint bends | Chapter 7, auditing a rig |
| A constraint or a driver does nothing | Chapter 7, auditing a rig; Chapter 8, drivers |
| Rotation keys do nothing | Chapter 7, bones; Chapter 8, a key lives on a datablock |
| A moved object snaps back | Chapter 8, where is it, really |
| A blended strip plays near zero | Chapter 8, layering motion |
| An exported clip has no animation | Chapter 8, getting animation out |
| A clip animates nothing after bones were renamed | Chapter 8, editing a clip without changing its motion |
| A driven shape key doesn't move in the engine | Chapter 8, getting animation out |
| The scene is twice as bright as it should be | Chapter 9, a second key light |
| Area lights are dimmer on Blender 3.6 | Chapter 9, lights |
| An object vanished after a node group was assigned | Chapter 10, the object that vanishes |
| Generated geometry is gray | Chapter 10, what generated geometry doesn't carry |
| A modifier input changes nothing | Chapter 10, working on a whole graph |
| A simulated clip is frozen | Chapter 11, bake, then save, then render |
| A cloth or rigid body jumps on the first frames | Chapter 11, checking a simulation before it runs; rigid bodies |
| Nothing bounces | Chapter 11, rigid bodies |
| Particles or smoke don't render | Chapter 11, particles; smoke, fire and liquid |
| An animation render is very slow | Chapter 12, using the graphics card |
| The compositor changes nothing | Chapter 12, the compositor |
| A rendered edit has black frames, or picture and sound drift apart | Chapter 12, cutting in the sequencer |
| An exported file is valid and empty | Chapter 13, a file can be valid and empty |
| A model arrives mirrored or misplaced | Chapter 13, where a point lands in Unreal |
| Shape keys are missing from the export | Chapter 13, the mesh export tool |
| A name came out cut short, or two names clash | Chapter 13, sweeping the scene before export |
| A slicer refuses the model, or it prints the wrong size | Chapter 13, printing a model |
| A name came out cut short, or a modifier lost its object and says nothing | Chapter 13, sweeping the scene before export |
| A USD file arrives far too small | Chapter 13, checking a file before an engine reads it |
| Materials are on the wrong parts after import | Chapter 14, matching material slots |
| Collision or levels of detail are gone after import | Chapter 14, matching levels of detail and collision |
| A tool behaves differently on another Blender | Chapter 15, what moved, by area |
| A call came back "No such tool" | Chapter 4, a tool you can't see is called by name |
| A batch failed and its reply has no error | Chapter 4, reading a failed batch |
| `selectMissing` lists `error` | Chapter 4, asking for fewer fields |
| A refusal says a name isn't there | Chapter 4, name only what a list showed you |
| An export timed out | Chapter 13, a long export can outlast the call |
| A silhouette score is high and the model still looks wrong | Chapter 5, shaping a model to a drawing |
| A hidden-faces unwrap shrank faces a player sees | Chapter 6, UVs |
| A bake set given only a width baked a long thin map | Chapter 6, baking |
| A later save overwrote the original | Chapter 4, step 6: save |
| Objects I deleted came back | Chapter 4, opening a file |
| Undo took back a measurement, not my edit | Chapter 4, undo |
| A tool read nothing from a hidden object | Chapter 4, keep the approved version in the file |
| Every level of detail has the first level's triangle count | Chapter 13, hand-made levels of detail |
| The engine shows an old vertex color, not the bake | Chapter 13, every color attribute goes in |
| A camera copied from the viewport frames tighter than the view | Chapter 9, a viewport's lens isn't a camera's lens |

---

## B.1. Session-cost checklist

Use this before a long agent session, a benchmark, or any setup you'll repeat. Every item comes from measured runs (Chapter 2). Your numbers will differ by tool and model version; the habits hold.

> Unofficial; not affiliated with Anthropic or OpenAI. Count tokens, not the dollar figure a client shows you.

### Tools

- [ ] Tool definitions are a tiny always-loaded set, or deferred. Not hundreds loaded up front.
- [ ] The task's own packs are loaded, not only the three default tools, for any task longer than a few calls.
- [ ] The script tool, `run_python`, is available for math and loops, and the instruction file says a refusal is never routed around with it.

### Replies

- [ ] Tool searches (`find_tools`) use a specific phrase and a small limit.
- [ ] Listing tools are given a limit.
- [ ] Renders are returned as pictures, never as text-encoded data.

### The session

- [ ] The tool list doesn't change mid-session.
- [ ] Helper sessions don't sit idle past the cache lifetime.
- [ ] Unattended runs start outside a repository, with lean settings.
- [ ] The model and the effort are set explicitly.

### The record

Fill this in from the session's own usage records.

| Setup | Tasks | Runs each | Total tokens | Verified correct | Notes |
|---|---|---|---|---|---|
| A: everything loaded up front | 8 | 3 | | | |
| B: three tools + task packs | 8 | 3 | | | |
| C: three tools only, no packs | 8 | 3 | | | |

Read the "verified correct" column first. Then the totals. Then the notes.

---

## B.2. Before a file leaves Blender

Use this before you hand an asset to a game engine, a store or another person.

### The mesh

- [ ] The game-ready check, `bl_mesh_quality`, passes, or every remaining reason was accepted by a person. (Chapter 5)
- [ ] There are no floating parts, checked with the overlap tool, `bl_objects_overlap`, where the check and your eyes disagree.
- [ ] Booleans: bounds compared before and after; openings checked with rays.
- [ ] Nothing meant to be gone is only hidden. Hidden faces still export. (Chapter 5)
- [ ] No object is mirrored by a negative scale. (Chapter 5)
- [ ] The object's scale is applied, and its pivot fits the kind of piece. (Chapter 13)

### UVs and materials

- [ ] Every mesh has a UV layer. A lightmap layer, if needed, is last. (Chapters 6, 13)
- [ ] Neighboring pieces share a texel density.
- [ ] Procedural materials are baked. Each map's file exists and isn't empty, flat or the marker color.
- [ ] Base color was baked as base color.
- [ ] The texture audit and the UV-usage check came back clean, and a lightmap layer has no overlaps and nothing off the tile. (Chapter 6)
- [ ] Material names are the names the target expects. (Chapter 14)

### Rig and animation, if any

- [ ] Every vertex has weight. (Chapter 7)
- [ ] The weight report and the rig audit came back clean, or each finding was accepted. (Chapter 7)

- [ ] The weight report, the rig audit and the deform test came back clean, or each finding was accepted. (Chapter 7)
- [ ] Bone names match the target skeleton.
- [ ] Clips were checked frame to frame for one-frame jumps.
- [ ] Each exported clip's take was read back by name and length. (Chapter 8)
- [ ] Drivers and curve modifiers were baked to keys before export. (Chapter 8)

### The file

- [ ] The format carries what you need it to. (Chapter 13, the table)
- [ ] The written file was read back: meshes, names, counts, box.
- [ ] The scene audits found no clashing or cut names, no negative scale and no dangling references. (Chapter 13)
- [ ] The hull check and the level-of-detail chain report came back clean. (Chapter 13)
- [ ] Shape keys that should be there are there.
- [ ] Levels of detail and collision hulls are in the file.

### After import

- [ ] Size, triangles per level, slot names, hull count and bone names were read from the new asset and compared. (Chapter 14, the table)
- [ ] Every asset the import created is saved.
- [ ] A person looked at it in the target.

---

## B.3. Before you call a tool

Use this before the first call of any tool in a session, and after any refusal. (Chapter 4)

- [ ] The tool was described first (`bl_describe_op`), and every argument name was copied from that reply, not from memory.
- [ ] A tool that isn't loaded was called through `mif_call`, not directly.
- [ ] Every object, bone, vertex group, shape key, action and track named in the call was read from a list this session.
- [ ] Every coordinate has a known space, local or world, and a region was placed from a vertex that was read.
- [ ] A call that takes indices or a full vertex list was checked against the target's vertex count, by its exact name.
- [ ] After the call: `error` was read, and `ok`, and for a batch every row of `results`. `ok` alone was not taken as success.
- [ ] A refusal was read for the names it lists, and the call was fixed from them before it was sent again.
- [ ] A call that timed out was checked on disk or with `bl_request_status` before any retry.
