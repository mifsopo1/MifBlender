# Chapter 4. Your first scene, start to finish

## What you'll be able to do after this chapter

- Run a whole small build in Blender through an agent: status, build, check, look, save.
- Read the three reports you'll use all day: the scene report, the object report and a render.
- Avoid the four traps that catch every first session: names, radians, file-wide counts and the unsaved file.
- Take a mistake back with undo, and know where undo stops.

Everything in this chapter uses MifBlender only.

## The shape of a session that works

A first session has six moves, in this order.

1. **Status.** Which Blender, which version, which process.
2. **Read the scene.** What's already there.
3. **Build one thing.**
4. **Read it back.** From a separate call.
5. **Look.** A render, returned as a picture.
6. **Save.**

Then the next thing. The loop from Chapter 1 is steps 3 and 4. Steps 5 and 6 are what Blender adds: a person will judge this work by eye, and none of it exists on disk until you save.

## Step 1: status

The status tool is `bl_status`. It's the first call of every session. Its reply carries the Blender version, the port, and the process id of the Blender that answered.

**Several Blenders: switch with `port`, and know the probe timeout.** If several Blenders with the add-on are running, the status reply lists the others. `bl_status(port=N)` probes the Blender listening on that port and switches the session to it only if it answers as a MifBlender. If nothing answers, the call is refused, names the port and the reason, and the session stays where it was. `bl_status(pid=N)` does the same by process id, and a `pid` and `port` that disagree are refused. Switch only when asked to; after a switch, the reply's process id is again the proof of which Blender you reached. The probe waits 5 seconds by default. On a loaded machine, with several Blenders open or a render running, a healthy Blender can be slow to answer, and the status call then reports nothing answering. A Blender that is still starting or still loading a large file does the same. Retry, or raise the wait with the `MIF_BLENDER_PROBE_TIMEOUT` environment variable (seconds) in the server's environment, before concluding the Blender is gone. It affects only `bl_status`; other calls keep their own 180-second wait.

Each status reply probes every other running MifBlender to fill its row, so on a machine running many it is long and slow. Call it to start, to switch and to confirm a process id. Don't poll it. The switch lives in the tool server. When the server restarts or reconnects, the session is back on the configured port (8792 unless `MIF_BLENDER_PORT` says otherwise), so call `bl_status(port=N)` again before anything else.

When you start a Blender with no window for jobs of your own, give it its own settings folder: make the folder first, then set `BLENDER_USER_CONFIG` to it before Blender starts. All six tested builds read their settings from it and leave your own settings folder untouched. Only the settings move: on 5.3.0, scripts and extensions still come from your user folder.

Ask the agent to paste the raw reply. You're checking two things: that the version is one you expect, and that the process id matches the panel in the Blender on your screen.

**A background Blender serves every connection.** A Blender with no window listens on all its open connections at once and answers one request at a time. A finished session's server that still holds its socket no longer takes the only slot while everything else is refused, and `ping` reports the connections (`open`, `notAuthenticated`, `cap`). A connection that opens and sends nothing gets 30 seconds for its first frame. At most 4 connections that haven't sent a token are read and 32 are kept, and one more is answered `code: "busy"`. The server also checks a kept-alive socket before it sends, so the first call after a Blender restart reconnects instead of failing.

**A call that timed out is replayed, not run twice.** Every Blender call from the server carries a `requestId`, and the add-on keeps each id with its reply for 600 seconds. Send the identical call again after a timeout and you get the first run's reply with `replayed: true`, or `requestRunning` while it is still going. The same id with other parameters is refused as `requestIdConflict`. A timeout answers `outcomeUnknown` and names the id, and `bl_request_status` asks Blender what became of that call: still running, done (and whether it worked), or unknown. The add-on answers it while Blender's main thread is still busy, and it changes nothing and pushes no undo step. The standalone server answers it too. A timeout isn't a "no" (Chapter 3), so ask before you send the call again.

## Step 2: read the scene

`bl_scene_info` and `bl_list_objects` tell you what's in the file. One fact about them will surprise you the first time you work in a file with more than one scene.

**The counts are for the whole file.** The scene report gives the *current scene's* name next to object counts for *every scene in the file*. The list tool and the clear tool, `bl_clear_scene`, cover every object in the file too, including objects that a deleted scene left behind. Removing a scene unlinks its objects. It doesn't delete them.

With one scene, none of this matters. With several, read the per-scene count the report also carries, filter rows on whether they're in the current view layer, and delete by name.

**Name only what a list showed you.** In one user's error report, 268 calls failed on a wrong idea of the scene, not on a wrong argument. The common ones: a bone, vertex group, action or animation track named from memory when the rig used other names; an Euler rotation sent to a bone that stores a quaternion; a box or sphere placed by guess that held no vertex. Each was refused with nothing changed, and the name refusals listed the names that do exist. Three habits prevent them:

- **List before you name.** Objects with `bl_list_objects`, bones with `bl_list_bones`, shape keys with `bl_list_shape_keys`, vertex groups with `bl_list_vertex_groups`, actions with `bl_list_actions`. The three per-object lists take the object in `object_name`. The object list's `pattern` is one glob, matched without regard to case: a `|` in it is read as a character, so "Lamp*|Shade*" matches nothing and answers a count of 0. Two names are two calls.
- **Know which space a coordinate is in.** The selection tool's box (`bl_transform_selection`, `box_min` and `box_max`) is read in its `space`, local by default. The regions of the vertex-group list and the stretch report are world boxes on the rest mesh. Place a box from a vertex you read with `bl_vertex_info` (its `evaluated` switch gives the deformed position), not from a guess.
- **Tell near-identical copies apart.** The report's files held several versions of one mesh under similar names. Vertex indices read on one version went to another (index 6,177 on a mesh of 5,665 vertices), a list of 722 positions went to a mesh of 23,378, and some calls named one mesh as both source and target. Before a call that takes indices or a whole vertex list, read the target's vertex count with `bl_object_info`, by the exact name.

> **What goes wrong: "detail" that dropped a field**
>
> Asking the scene report for more detail once *removed* a field: the one that says whether an object is in the view layer at all. The detailed rows were built by a different piece of code that didn't know about view layers. A caller that added the detail switch to a working call lost the very field it was filtering on. It's fixed.
>
> **The habit:** when you change how you ask, check that the fields you depend on are still in the reply.

## Step 3: build one thing

Start with a primitive: `bl_create_primitive`. Three rules apply to it and to every other tool that creates something.

**Use the name the reply returns.** Blender never refuses a taken name. It adds `.001`. The reply says so in a field. Re-running a build step blindly makes duplicates, and duplicates render and export like the originals.

**Rotations are radians.** On every create call and on the transform tool, `bl_transform_object`. A value past a full turn (about 6.28) is almost always degrees: `bl_create_primitive` refuses it and gives the radians it would be, and the transform tool writes it but names it in `degreesWarning`. A small angle in degrees, 20 for 20 degrees, is under a full turn and goes through as radians without a word, wrong by a factor of about 57.

**A transform is in the parent's space.** The transform tool sets location, rotation and scale relative to the object's parent. The "before" and "after" in its reply are read from the world. For an object with no parent those are the same thing. For a child they aren't.

Before the first use of any tool, the agent asks what it accepts. In MifBlender that's `bl_describe_op`, and the argument that names the tool to describe is `op`. That one call replaces a round of guessing. In one user's error report, 845 calls were refused for an unknown or wrong argument, most written from memory, and 370 named a tool that doesn't exist or wasn't loaded. The commonest single slip was calling the tool search with `query` (86 calls). Its argument is `keyword`; current versions also take `query` as another name for it.

**Two spellings of one argument.** `bl_describe_op` lists the add-on's own names, written in camelCase (`listOnly`). A tool called directly takes its own snake_case names (`list_only`) and refuses the other spelling. Through `mif_call`, an add-on name is renamed to the tool's and reported in `argsRenamed`. The tool's own spelling is in the parameters `find_tools` lists. Use the describe reply for what an argument means, its units and its refusals. A tool's listed description is short. Its traps are in `mif_help`, reached through `mif_call` like any held-back tool: `mif_call('mif_help', {'tool': 'bl_save_file'})`.

**A search count is a count of matches.** `find_tools` answers `matched`, the number of tools in any pack whose name or description holds your words, and `count`, the rows it returned under `limit`. Neither is how many tools an area has: one word matches tools all over the surface. Take a total from the pack listing, or say "matches". When a reply carries a "MifBridge version check" note, the add-on Blender loaded and the tool server come from different releases. The note names the ops and parameters one side lacks and how to update. Act on it before you blame a tool.

**A tool you can't see is called by name.** The free MifBlender server loads three tools at first: the search (`find_tools`), the call-by-name tool (`mif_call`) and the script tool. Every other tool, the describe call and undo included, goes through `mif_call`: `mif_call('bl_describe_op', {'op': 'create_primitive'})`. Called directly, a held-back tool comes back "No such tool", which 104 calls in the report did.

**Read the refusal, then fix the call.** A refusal names the argument it didn't take. Updated versions say more: through `mif_call`, a wrong type or a missing argument is refused before the call, with the parameter, the type it takes and an example, and a guessed name that isn't a tool, such as `bl_get_object_info`, gets the closest real tools, here `bl_object_info`. When a reply carries `argsRenamed` or `argsWrapped`, the tool read an argument under its own name or as a one-item list. Use the tool's form next time.

**When something keeps failing, ask for the error report.** `bl_error_report` writes one JSON file on your computer, beside the call journal, and names it in its reply. Nothing is sent. It reads the journal, so it works after a crash. It holds the failed calls of the last 30 days (`days` changes that), grouped by operation and by the shape of the error with counts, how often each operation ran, the calls Blender was inside when it died, and the versions. Folder paths, your user and computer names, email addresses and anything that looks like a token are replaced. Argument values, object and material names among them, stay out unless you pass `include_args`. Its `thisSession` list holds only refusals that came back from Blender. A call `mif_call` refused before sending it, for a wrong argument name, is in neither the report nor the journal. Read the file before you attach it to an issue: it is what others will see.

## Step 4: read it back

`bl_object_info` is the object report. Read it after every create and every change. Two of its fields need care.

**Size.** The report's main size is the *evaluated* size: what the object is after its modifiers, shape keys and scale. The local bounds and the vertex counts beside it are the *base mesh*, before any of that. Copies drawn by geometry nodes or particles are in neither; the report counts them separately. Chapter 5 has a figure for this, because it matters in every modeling task.

**Rotation.** The report's Euler rotation reads one of Blender's three ways of storing a rotation. An object that stores its rotation as a quaternion, which is what an imported glTF file gives you, can be turned on screen and still read zero there. The transform tool's reply (`bl_transform_object`) gives the rotation mode and the world rotation, and its `after.rotationInForce` reads the property that mode actually uses.

**Asking for fewer fields.** The reply control `_select` keeps only the fields you name. A name it didn't find is listed in `selectMissing`. If that list says `error`, the call succeeded: a success has no error to return. Updated versions never list `ok` or `error` there. The report's own extraction counted 58 such successes as failures.

## Step 5: look

Add a light and a camera, then render one small still and have it returned as a picture.

**Aim the camera with "look at".** A camera points down its own negative Z axis. Working out the angles by hand is where first sessions go wrong, so the camera tools take a target point and derive the rotation. Don't check the aim by comparing angles afterward: Blender may hand back an equivalent angle a full turn away. The aim tool, `bl_aim_object`, reports its own error. A new camera becomes the scene's camera unless you pass `make_active` false, so a second camera made for a check changes what the next render shows.

**Check the camera's far limit.** A camera left at its default far clip of 100 meters renders an empty frame in a scene bigger than that. It looks like a broken render. It's one camera setting.

**Render small, and look.** `bl_render_still` can return the image to the model as a picture, at a cost of about 800 tokens. A file path in a reply shows the agent nothing.

**Then put the settings back.** A still render writes its resolution, sample count, output path and frame into the scene, and they stay there after the render. A small test still leaves the scene small.

> **What goes wrong: the lighting that "wasn't there"**
>
> A person looked at Blender and saw a flat gray scene with no shadows, and asked when the lighting and materials would be done. The scene already had 59 materials and 44 lights. The viewport was in solid shading, which draws a fixed studio look and ignores every material and light by design.
>
> Neither the person nor the agent could tell from the picture alone.
>
> **The habit:** when Blender work "looks like it didn't happen", read the viewport's shading mode before building anything else. When an agent hands you a lighting pass, have it say which mode to look in.

## Step 6: save

`bl_save_file`. Save after every stage that you'd be unhappy to lose.

Two things to know. First, a save discards datablocks nothing uses, so assign a material before you save, not after. Second, a save through the tool writes a *copy* by default. The file lands on disk, and the session stays on the file it had, so the next plain save still goes there, over the original. That matters later too: some simulation caches only work beside a saved file. To make the saved file the session's own, pass `repoint_session` true, or `copy` false, which is Blender's own word for the same choice. A pair that contradicts itself is refused. The reply's `sessionFilepath` and `copyNote` say where the session points now. Earlier versions had no `copy` switch, and 59 calls in the report were refused for sending it.

**Two refusals that protect you.** A save onto an existing file, the session's own file included, is refused unless `overwrite` is on, and opening a file over unsaved changes is refused unless `discard_unsaved` is on. In the report these stopped 47 calls, 36 saves and 11 opens, that would have lost work. Check the path before you turn either switch on. When a save over a file needs someone's say-so, a shared scene file for one, don't add `overwrite` and don't wait with the work only in memory: save to a new path meanwhile. That writes a copy and leaves the session on its own file.

A save also tells you what it won't keep. `bl_save_file` names, in `notWrittenWarning`, the materials, images, node groups, actions and worlds that have no users, and `keep_unused` (true, or a list of types) gives each a fake user before the write; `keptUnused` names them. `bl_set_fake_user` does the same by hand for any kind of datablock, by name or pattern, and reports what the next save would still drop. Before the .blend goes to another machine, read the save's `externalFilesWarning`. It names images and other files the .blend reads from absolute paths, which open missing anywhere else. `bl_manage_external_data` with `action` PACK_ALL puts them inside the file, and MAKE_RELATIVE points them beside it.

**Opening a file.** `bl_open_file` takes `filepath`, `discard_unsaved` and `run_scripts`, nothing else. It opens in the Blender the session points at, so pick that one with `bl_status(port=N)` first. Its reply carries the session's `filepath`, `opened`, `isDirty` and a count per kind of datablock (`counts`), which is your proof the right file loaded. An open throws away everything since the last save. Objects you deleted and didn't save are back, so a build that deletes stale objects without saving deletes them again after every open. Before any step that reopens a file, read the save's own reply: a save that failed followed by a reopen loses the work. And a refused open leaves the old scene loaded, so read the reply, or the `blendFile` in a status reply, before you trust the next render as that file.

**The tools write only where you allow.** Every tool that writes a file, a save, an export, a render, a bake's images, writes only into the open file's folder, the system's temp folder or Blender's own temp folder, or a folder you've listed. Anything else is refused, with nothing written. The refusal names the folders it checked and the settings file that lists more: `write_roots.json`, in the `.mifbridge` folder of your home folder, holding a list of folders. It's read on every call, so a folder you add works on the next call with no restart. An unsaved file has no folder of its own, so its first save goes to the temp folder or to a folder you've listed. The rule exists because an agent steered by text it read could otherwise write anywhere your account can. The script tool isn't held to it: its own switch is the gate there (Chapter 1).

**Handing the file to a person.** When someone should look at the work in Blender itself, `bl_open_for_review` opens a saved .blend in a new Blender window. It sets every 3D view's far clip from the size of the scene, frames the view, captures the window, and checks that the view isn't empty before it says ready. It returns that Blender's process id and the capture. It was built after a hand-over showed an empty view three times: the far clip went onto a screen the person wasn't looking at, and a model larger than the default clip vanished as they zoomed out. A view that's still clipped or nearly empty is refused, with the window left open and its process id named. Look at the capture before you tell anyone the file is ready.

## Taking it back: undo, batch and delete

**Undo.** `bl_undo` steps back one bridge call at a time. A refused call is one step. A whole batch is one step. It reaches no further than Blender's undo limit, 32 steps by default. Files already exported, rendered or saved stay as they are. Reads aren't steps: the list and info tools push none. A script is a step, even one that only measured, and so is a still render, because only the named read tools and the tools that only write a file are exempt. So count every write, script and render since the change you mean before you send `bl_undo` with `steps`, or undo back to a call by its number in the call log (`to_call`).

`bl_undo_settings` reads or sets the number of undo steps and the memory limit (`steps`, `memory_limit_mb`), each checked against the build's own range before either is written. It is runtime state: the preferences' dirty flag is put back, so the call alone never makes Blender save them on quit, and it pushes no undo step.

**What a session costs.** `bl_memory_report` gives Blender's own allocator total, the process's, undo's and the heaviest image buffers and mesh attributes, each figure with its source. `bl_performance_profile` times each object's re-evaluation and a range of frame changes, and puts the frame back. A trailing Subdivision Surface is subdivided only when its mesh is read, so the read is in the time. `bl_set_preferences` reads and sets the view, edit, inputs and system preferences, or an add-on's own, for this session only: the dirty flag is put back, so nothing is saved. It refuses script folders, auto-run, online access, Global Undo and MifBlender's own switches. Every value is checked against its property's type and hard range before the first write. `bl_list_addons` lists add-ons and extension repositories without going online.

**Batch.** `bl_batch` sends several calls at once. Each entry names its tool in `op`, as the add-on op or the tool's own name, and gives its arguments either inside `params` or beside `op` (the flat form). An entry with both, or with no `op`, is refused, and the whole batch is checked before any entry runs. The add-on's own socket still reads `params` only. A flat entry sent straight to it, as some scripts do, runs its tool with no arguments at all, and older versions of the tool did the same. A batch that fails partway keeps what it already applied. Re-running it makes duplicates. One undo takes the batch back. `results: "errors"` cuts every entry that succeeded down to its index, op and ok, read-back and all. Use it for writes you'll read back on their own, never for a batch of checks, whose findings are the read-back it drops. A reply longer than 24,000 characters is cut the same way, each succeeded entry to its plain fields, and says so in `resultsCut`. When a check's full findings matter, run it on its own.

**Reading a failed batch.** A batch answers `ok: false` when any entry failed, with lists of what was applied, failed and skipped, and one row per entry in `results`. With `continue_on_error` off, the entries after a failure aren't started, and `stoppedBecause` names the one that failed. In the report, 147 calls were lost to that cascade. Updated versions also put an `error` on a failed batch, naming the first failed entry. Earlier ones had no `error` at all, so a check for `error` alone read a failed batch as a success. Read `ok` and the rows, not only `error`.

**A batch has a dry run.** Asked for a dry run, `bl_batch` plans every entry against the file as it is, writes nothing, and answers each change with its value before, plus a preview id (`previewId`). A second call that sends only that id commits them all. The commit reads every change back, and on a mismatch it rolls every entry back, the last one first. So a previewed batch applies every entry or none. The dry run refuses a batch that holds an entry with no preview, or two entries that change one target. The id lasts ten minutes by default, and a commit is refused if the file has changed since the preview. A commit sends the id and nothing else: anything beside it is refused, and the preview stays usable. This was tested on all five builds.

**Delete.** `bl_delete_object` removes one object, or every name in `objects`. The object's data keeps its name until something purges it, so a rebuild under the same name comes back with `.001`. The delete's own `purge_orphans` frees unused object data (meshes, curves, lights, cameras, armatures) across the whole file, not only what this call orphaned. The materials, images, node groups and actions it leaves unused are kept and named. A list delete is all or nothing. Every name is looked up first, and one missing name refuses the call with nothing deleted. The refusal names the first missing object and a `Present:` list cut at 25 names, so it can't tell you which of your other names exist. List first, or delete one at a time.

**Purge what you mean, and no more.** `bl_purge_orphans` needs `confirm: true`. With `dry_run` it lists what would go as `type:name` entries (`meshes:Shade`) and answers a preview id. `only` takes a list of those names and frees just them. One of them that still has a user or a fake user, or isn't there, refuses the whole call. Without `only` it takes every unused datablock in the file, a material made a moment ago and not yet assigned included. A `recursive` purge can't be previewed: its later passes take what the first pass freed, which no preview can list.

**Keep the approved version in the file.** Before a revision round, copy what was approved with `bl_duplicate_object` (`names` for the copies, `hide: "original"`) and work on the copies. The approved objects stay in the same file, untouched, to compare against in every render. A copy goes into its source's collections unless you name one in `collection`, so move a copy out of a collection that gets delivered (`bl_link_objects` with `move` true). It also keeps its source's hidden state. Show and hide versions with `bl_set_object_visibility`. Its switches are different things: `hide_render` keeps an object out of renders, `hidden_in_view_layer` is the eye icon, and `hide_viewport` takes it out of the viewport altogether. Blender doesn't evaluate a viewport-hidden object, so a tool that reads one gets nothing: a weight transfer from a viewport-hidden source weighted no vertex. Hide a helper that something else reads from the render only. Collections have switches of their own (`bl_set_collection_visibility`), and `bl_list_collections` shows which of them are per view layer and which are global.

**Many objects at once need a preview.** A call that would change more than 25 objects (the default cap) isn't run. It answers the targets and a `previewId`, as a batch does, and `{previewId}` alone runs exactly that request once. The commit is refused if a target is gone or a mesh changed since. This covers `bl_join_objects`, `bl_separate_mesh`, `bl_delete_object` and a `bl_clear_scene` of the whole scene, which lists every object, every datablock the purge will take and the file's counts before and after. Every preview answer ends by saying how to raise the cap: the user sets the file's cap with the project-mode tool's `change_cap` (0 turns it off). A capped reply leads with `ok`, `endpoint` and `error`, so a cut-short log keeps them.

> **What goes wrong: a clear that left the stage standing**
>
> A scene was cleared and rebuilt in one session. The rebuild inherited things from the scene before it: the compositor's node tree and its links, the collections, the view layers. Clearing the scene (`bl_clear_scene`) removes objects. It doesn't remove those. A request to create a collection was refused because one with that name already existed.
>
> **The habit:** a clear is not a new file. For a clean start, open a new file. For a rebuild in place, list collections and view layers first and decide what to keep.

## A worked example: a desk lamp, with checkpoints

This is a made-up plan. It shows how to turn "make me a desk lamp" into steps with something to check after each.

| Step | The agent does | The checkpoint you read |
|---|---|---|
| 1 | Status and scene report | Version and process id; object count before |
| 2 | A base: a short cylinder | Object report: name as returned, size in meters |
| 3 | An arm: a thin cylinder, turned 20 degrees | The rotation in the reply is about 0.349, not 20 |
| 4 | A shade: a cone, parented to the arm | Size and world position of the shade |
| 5 | One material per part, assigned | Each part's material slot is filled |
| 6 | A key light, a camera aimed at the lamp | Aim error; the far clip covers the scene |
| 7 | A small still, returned as a picture | You and the agent both look |
| 8 | Save | The file's path and size |

At step 3 the checkpoint catches the degrees mistake before anything is built on it. At step 5 the checkpoint is a filled slot, so the save at step 8 doesn't throw the materials away. At step 7 a person looks. An agent can report a hundred correct numbers about a lamp that looks wrong.

## Proving what the session did

`bl_call_log` lists the calls Blender actually ran, newest first: the tool, its argument names with short values, ok or the error, and the milliseconds. By default it is the last 64 calls from memory. `writes_only` keeps the calls that changed the scene and adds what changed, whether it was verified, and what `bl_undo` would take back. `disk` reads the journal file instead, which also covers earlier sessions and shows a call that started and never finished, the one a crashed Blender died in. Show it when someone asks whether the work really went through the typed tools, at the end of a build, and after a crash or a surprise: count the typed calls against the Python-script calls, and never claim the typed tools were used without the log. A script's code is never stored, only its size.

## A prompt that works

> Call bl_status and paste the raw reply. Then build only step 2 of the plan. After it, read the object back with bl_object_info and print its returned name, its size and its world position. Don't start step 3 until I say so.

## Checklist: first scene

- [ ] The first call was status (`bl_status`), and the process id matched the panel.
- [ ] Every created object is referred to by the name the reply returned.
- [ ] Every rotation the agent sent was in radians.
- [ ] Every write was followed by a separate read.
- [ ] The camera was aimed with "look at", and its far clip covers the scene.
- [ ] A still was rendered and returned as a picture, and someone looked at it.
- [ ] Materials were assigned before the save.
- [ ] The file was saved, and the reply named a file on disk and, in `sessionFilepath`, the file the session now works in.
- [ ] At the end, `bl_call_log` was read, and the typed and Python call counts were shown.
