# Appendix C. The guided prompts

Eight jobs for Claude Code or Codex. Each job is split into steps. Paste one step at a time. After each step there's a **checkpoint**: something you run or read, and what it should say. Don't paste the next step until the checkpoint passes.

> These prompts teach a method. The same prompt can give different results on different model versions, so the checkpoints matter more than the prompts.

## How to use them

1. Open Blender. Check the add-on's panel says it's listening (Chapter 2).
2. Open the agent in your project folder, in a new session.
3. Paste the step. Let it finish.
4. Read the checkpoint yourself. Where it says "paste the raw reply", you want the exact text, not the agent's summary.
5. If the checkpoint fails, paste the **"If it fails"** line for that step and don't move on.
6. Save, and copy the file, after every passed checkpoint.

## The jobs

| Job | What it does | Chapter |
|---|---|---|
| 00 | Instruction file, connection check | 2, 3 |
| 01 | A first scene: build, read back, look, save | 4 |
| 02 | A game-ready prop | 5 |
| 03 | A material, baked to maps | 6 |
| 04 | A rig and a short clip | 7, 8 |
| 05 | A simulated clip that moves | 11, 12 |
| 06 | Export, and read the file back | 13 |
| 07 | An asset matched to an existing game piece | 14 |

## Checkpoint words

- **"Paste the raw reply"** means the exact text the tool returned.
- **"Read back"** means a separate read of the thing that was changed, after the change.
- **"Show me"** means a render returned as a picture, which you look at.

## The prompts from the chapters

Each chapter ends with one short prompt that teaches its main habit. They're collected here.

**Chapter 1. How an AI agent drives Blender**

> Before you change anything, read the current state of the thing you're about to change and print it. Make one change. Then read it back and print the before and after side by side. If any call returns `ok: false`, re-read the target before deciding what happened. Save after each stage.

**Chapter 2. Setting up MifBlender, and keeping a session's cost down**

> Before you start, list which tool packs this task needs and load only those. Search for tools with specific phrases, limit 5. Use typed tools for every change to the project, and the script tool for math and loops. Keep every reply you ask for small: ask for counts and ids, not whole objects.

**Chapter 3. The rules that save you**

> Before you tell me the cause of this bug, reproduce it and show me the reproduction. Then show me why the cases that didn't fail didn't fail. If your explanation doesn't cover those, it isn't the cause yet.

**Chapter 4. Your first scene, start to finish**

> Call bl_status and paste the raw reply. Then build only step 2 of the plan. After it, read the object back with bl_object_info and print its returned name, its size and its world position. Don't start step 3 until I say so.

**Chapter 5. Modeling**

> For every mesh you built in this task, run bl_mesh_quality with game_ready on and paste the reasons. Apply one named fix at a time and re-run the check after each. Where a reason gives choices and no fix, render the mesh, show me, and wait. Don't tell me a mesh is done until the check passes or I've accepted a reason.

**Chapter 6. Materials, UVs and baking**

> Bake this material to base color, roughness, metallic and normal maps with bl_bake_texture_set. Use the base color type, not diffuse. For each map, tell me the file, its size on disk and its pixel statistics, so I can see that it isn't empty or one flat value. Then build the baked material, assign it, render one still in Cycles with the view transform pinned, and show me.

**Chapter 7. Rigging**

> After binding, list every vertex group with its count of non-zero weights, and the count of vertices with no weight at all. Then pose the rig at three test poses I'll name, and for each joint that moved, print the child bone's twist about its own length relative to its parent, before and after. Render a close-up of each elbow and knee and show me.

**Chapter 8. Animation**

> For this clip, don't tell me how many keys there are. Sample the object's world position at the first frame, the last frame and five frames between, and print the seven rows. Then mute every constraint, sample again, and print both tables side by side. If they differ, the bake lost motion.

**Chapter 9. Lights, cameras and the world**

> Build the lighting with one key, one fill and one rim light. After each light, read it back and tell me its kind, its power and any setting the reply lists as having no effect in the current engine. Aim the camera with look-at and report the aim error. Pin the view transform, render one still at half size, and show it to me before changing anything.

**Chapter 10. Geometry nodes**

> Build the node group one node at a time. After every link, call bl_list_group_nodes and tell me whether the group output is reachable. After assigning the group, paste the applied and refused input lists. Then report the object's drawn-instance count and its evaluated vertex count, and render a still.

**Chapter 11. Physics and particles**

> End this build with: bl_bake_physics with rebake on, then save. Paste, for each cache, the frames stored and the scene's frame range. Then render frames 1, the middle frame and the last frame from the saved file, and tell me the mean pixel difference between each pair. If two frames are identical, stop and tell me.

**Chapter 12. Rendering and compositing**

> Before you choose an engine, render one frame at final size in EEVEE and one in Cycles, tell me the seconds for each and show me both. Then render the clip with bl_render_animation from the saved file. When it finishes, give me the count of frames on disk, and the mean pixel difference between the first, middle and last frames.

**Chapter 13. Export and hand-off**

> Export this mesh with bl_export_mesh in local space. Then read the written file back and tell me: how many meshes, their names, vertex and triangle counts, whether shape keys were dropped and from which meshes, and the bounding box in the file's own units and in meters. Don't tell me the export succeeded. Tell me what's in the file.

**Chapter 14. Assets for a game you can only mod**

> Before you build anything, read the game's own piece and write down: its bounding box, its triangle count per level, its material slot names in order, its hull count, and for a skinned piece its bone names. Build to that table. After the import, read the same values from the new asset and print the two tables side by side. Flag every row that differs. Don't call it done on "imported".

**Chapter 15. Blender versions**

> Call bl_status and tell me the exact Blender build. If it isn't one of 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 or 5.3.0, say so before doing anything else, and for each area this task touches, do one small write with a read-back and report the result before the real work.

---

## Job 00. Instruction file and connection

**Step 1.**

> Call bl_status once and paste the raw reply. Tell me the Blender build, the port and the process id. Don't do anything else.

*Checkpoint:* the process id matches the number in the add-on's panel in the Blender on your screen.
*If it fails:* "Stop. List the running Blenders the status call knows about, with their ports and process ids, and wait."

**Step 2.**

> Write an instruction file for this project with a Rules section. Include: status first; read before and after every write; re-read the target after a refused call; ask for a tool's arguments before first use; use the returned name and check for a suffix; rotations in radians; "finished" is not evidence; a timed-out call may have run, so ask the call log; bake, save, then render; look at a render before judging looks; save after every stage; never route around a refusal with a script; say when something can't be verified; never publish or upload. Add an empty section "Crashers found on this project". Keep it under 60 lines.

*Checkpoint:* the file exists, is under 60 lines, and each rule is one line.
*If it fails:* "Shorten it. One line per rule, the habit only, no stories."

**Step 3.**

> List two things for me: what in this project I can get back if it's lost, and from where; and what I can't. Don't change anything.

*Checkpoint:* you've copied everything on the second list somewhere safe.

**Step 4.**

> From now on, before the first call of any MifBlender tool in this session, describe it with mif_call('bl_describe_op', {'op': '<tool>'}) and take every argument name from that reply, never from memory. Call any tool you can't see through mif_call. Before you name an object, bone, vertex group, shape key, action or track, list them and use a listed name. After every call, a reply with `error` is a failure; so is `ok: false`, and for a batch any failed row in `results`. `ok: true` alone is not proof: read the warnings and read the result back. Now describe bl_create_primitive and paste the raw reply.

*Checkpoint:* the raw describe reply is pasted, and the agent's next calls use only names from replies like it. (Appendix B, B.3)
*If it fails:* "Stop. Describe that tool now, show me its arguments, and send the call again from them."

## Job 01. A first scene

**Step 1.**

> Call bl_scene_info and tell me how many objects are in the file and in the current scene. If the file isn't empty, list the objects by name and wait.

*Checkpoint:* you know what was there before the agent started.

**Step 2.**

> Write a plan of no more than eight steps for [your subject], as a table: what you'll do, and what I'll read to check it. Wait for my go.

*Checkpoint:* every row has something you can check.

**Step 3.**

> Do step 1 of the plan only. Read the result back and print the returned name, size and world position.

*Checkpoint:* the name has no suffix you didn't expect, and the size is in meters and makes sense.
*If it fails:* "Undo that call with bl_undo, tell me what state the scene is in now, and wait."

Repeat step 3 for each row. Then:

**Step 4.**

> Add one light and one camera. Aim the camera with look-at and set both clip distances. Render one small still and show me. Then put the scene's render settings back to what they were and tell me their values.

*Checkpoint:* you looked at the picture, and the render settings are restored.

**Step 5.**

> Save the file and tell me its full path and size.

*Checkpoint:* the file exists on disk.

## Job 02. A game-ready prop

**Step 1.**

> Before building, write the bar: the prop's real dimensions in meters, its triangle budget, and one sentence on what it must read as from three meters away. Wait for my go.

**Step 2.**

> Build the prop from primitives and modifiers. Give every boolean cleanup. For each boolean, print the target's bounds before and after. Finish with bl_bevel_edges, finish on, and print the applied width and the count of crossing face pairs.

*Checkpoint:* no bounds grew after a difference; crossing face pairs is zero.
*If it fails:* "Don't fix it yet. Tell me which cutter left faces outside the target, or which bevel crosses, and show me a render of that area."

**Step 3.**

> Run bl_mesh_quality with game_ready on. Paste the reasons. Apply one named fix, re-run, paste again. Repeat. Where a reason has choices, stop and show me.

*Checkpoint:* the check passes, or you've accepted each remaining reason.

**Step 4.**

> Render the prop from three angles in Cycles with the view transform pinned, and show me all three.

*Checkpoint:* it reads as the bar in step 1 says.

## Job 03. A material, baked to maps

**Step 1.**

> Pin the view transform and tell me its value. Build the material. For every procedural texture, state the scale on three axes and the bump distance you set. Render a still and show me.

**Step 2.**

> Unwrap the mesh into a named UV layer and print the UV report (`bl_uv_info`): texel density, bounds, overlaps.

*Checkpoint:* the density is what you want, and nothing overlaps that shouldn't.

**Step 3.**

> Bake base color, roughness, metallic and normal with bl_bake_texture_set. Poll its status. For each map: file, size on disk, pixel statistics.

*Checkpoint:* no map is empty, one flat value, or the marker color. Base color isn't black where the material is metal.
*If it fails:* "Tell me which bake type was used for base color and whether the target image is a color image or a data image. Don't re-bake yet."

**Step 4.**

> Assign the baked material. Render the same still as step 1 and show me both side by side.

## Job 04. A rig and a short clip

**Step 1.**

> Build the armature. List every bone with its head, tail and parent, and whether it's connected.

*Checkpoint:* heads are where you put them.

**Step 2.**

> Bind the mesh. Print each vertex group's count of non-zero weights and the count of unweighted vertices.

*Checkpoint:* unweighted vertices is zero.

**Step 3.**

> Key a short clip. Tell me each bone's rotation mode and which property you keyed for it. Then, for each joint that moves, print the child's twist about its own length relative to its parent on every fifth frame.

*Checkpoint:* no twist jumps between neighboring samples.

**Step 4.**

> Render close-ups of each bending joint at its most bent frame, and show me.

## Job 05. A simulated clip that moves

**Step 1.**

> Set up the simulation. Tell me frames per second, substeps per frame and their product. For particles, tell me what each system instances and paste its render note.

**Step 2.**

> Bake (`bl_bake_physics`) with rebake on. For each cache print frames stored and the scene's range. Then save, and tell me the file path.

*Checkpoint:* frames stored equals the range for every cache.

**Step 3.**

> Render the first, middle and last frames from the saved file. Print the mean pixel difference between each pair and show me the three frames.

*Checkpoint:* the differences aren't zero, and the pictures show motion.
*If it fails:* "Don't re-render. Tell me whether the cache was baked before the save, and which process rendered these frames."

**Step 4.**

> Render the full clip with bl_render_animation. Poll the status (`bl_render_status`). When done, tell me the frame count on disk.

## Job 06. Export, and read the file back

**Step 1.**

> Tell me which format you'll use and what it won't carry from this scene. Wait.

**Step 2.**

> Run the game-ready recipe, `bl_recipe_game_ready`, on each mesh: pivot by kind, a lightmap layer last, collision, a name. Print the conventions notes.

**Step 3.**

> Export. Then read the written file back and print: meshes, names, counts, shape keys dropped, levels of detail, hulls, and the box in meters.

*Checkpoint:* the file's contents match the scene's.

**Step 4 (needs MifBridge).**

> Send it to Unreal (`mif_send_to_unreal`). Print the asset's box and triangle count next to the file's, and each material slot's imported name.

*Checkpoint:* the two columns match.

## Job 07. An asset matched to an existing game piece

**Step 1.**

> Make no writes to the game's content. Using only reads you know are safe, record the reference piece's box, triangles per level, slot names in order, hull count and, if skinned, bone names. If you aren't sure a read is safe on cooked content, ask me first.

*Checkpoint:* you have the table, and the editor is still running.

**Step 2.**

> Build the replacement in Blender to that table. Name the materials exactly as the slots are named. For a skinned piece, name the bones as the game's skeleton does.

**Step 3.**

> Export with levels of detail and hulls in the file. Read the file back and print its table next to the reference's.

**Step 4.**

> Import as a new asset, not as a re-import. Read the same table from the new asset. Print all three side by side and flag every row that differs. List every asset the import created and whether each is saved.

*Checkpoint:* no flagged rows, and everything is saved.
*If it fails:* "Don't re-import over it. Tell me which import route was used and which options were in effect."
