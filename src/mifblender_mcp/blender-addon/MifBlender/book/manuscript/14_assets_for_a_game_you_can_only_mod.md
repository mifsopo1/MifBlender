# Chapter 14. Assets for a game you can only mod

## What you'll be able to do after this chapter

- Say what's different about making an asset for a game whose source project you don't have.
- Match what an existing game expects: scale and axes, material slot names, skeleton, levels of detail and collision.
- Check an import in the target editor by counting, not by looking at a success message.
- Prepare a mesh for UEFN, a platform editor that takes no plugins, against its published limits.

The Blender work in this chapter uses MifBlender only. Reading a game's content in Unreal Editor, sending a model there and checking the import with tools need MifBridge. The UEFN connection is a preview feature of MifBridge. Each section says which it needs.

A word on scope. This chapter is about the *asset*. It doesn't cover packaging a mod, loading it in a released game, or whether a game's terms allow it. None of those has a recorded measurement behind it, so they aren't here. Check the game's own rules before you make anything for it.

## What "cooked" changes

A game you have the source project for holds each asset with its source data: the original mesh, the original image. A released game's content is *cooked*. The source data is gone, and what's left is the form the game runs.

That has three practical results, each measured.

**There may be nothing to rebuild from.** On one released game, every one of 30 skeletal meshes sampled was cooked, and none held an imported model. A tool that splits a mesh into new mesh assets can't work on that content at all. There's nothing to build from. A cooked static mesh likewise doesn't fill in the source-model data, and in the one engine version whose source was read, one mesh-copying function reads that data without checking.

**A read can end the editor.** Exporting a cooked texture from Unreal Editor crashed the editor outright: a cooked texture has no source data, and the exporter hits an internal check where it should have returned "no". On another engine version, a cooked package loaded only with a project setting that allows cooked content in the editor, and a write to an object in it then took the editor down. The postmortem for a third crash, a read-only call that ended the editor on the first cooked skeletal mesh it touched, says it plainly: every safety habit is built around writes, and none of them helps with a read that kills the process. The only protection is knowing which reads are safe.

**Material data isn't all there.** A material loaded from a cooked package has its editor-only data present but empty, and one kind of static setting doesn't survive cooking at all. Reading it on cooked content gave a wrong answer and not an error, until MifBridge's parameter listing was changed to leave that setting out on cooked content and say so.

So the first rule of this chapter:

> **On cooked content, read carefully and write nowhere near it.** Work on your own new assets. Treat the game's assets as reference to measure, with reads you know are safe.

## The round trip loses things, quietly

The obvious way to change a game's mesh is to export it, edit it in Blender and import it again. On one such trip with three wall meshes, this is what was lost, with no error anywhere:

- **Materials.** The import made placeholder materials that showed gray in the game.
- **Slot order.** Slot lists didn't line up by position. Ten slots came back as six, nine as three, ten as five.
- **Collision.** One generated hull replaced the original's 29, 67 and 101.
- **Levels of detail.** Five dropped to one.

![A loop from the game's mesh in the editor, to Blender, and back as a new asset, with a list of what was measured lost on one trip: materials, slot order, collision hulls and levels of detail.](../assets/diagrams/17_what_survives_a_round_trip.svg)

*Figure: What one round trip lost. Every loss was found by counting afterward.*

The rest of this chapter is how to put each of those back, and how to count them.

## Matching scale and axes

Chapter 13 has the mapping: a point at (x, y, z) meters in Blender lands at (100x, -100y, 100z) units in Unreal. Going the other way, a mesh exported from Unreal lands in Blender with Y negated too. A tree spanning -113.40 to 81.16 units on Y in Unreal spanned -81.16 to 113.40 in Blender.

Three things make a scripted import differ from what you expect:

- **A scripted import uses the options the import dialog last saved in that project.** Not the engine's defaults. Collision, vertex colors, combined meshes and more arrive as the last person to click the dialog left them. Give MifBridge's import tool, `import_asset`, its mesh options and it resets the static-mesh and texture options to the defaults, applies the ones you give and reads them back before importing.
- **Engine 5.5 to 5.8 send FBX through a different importer by default**, and that importer's default is to build one high-detail mesh format for every imported static mesh unless told otherwise. On 5.3 and 5.4 both defaults are off. A choice the user saved in the project overrides either default.
- **Placement gets baked into vertices** unless the file was written in local space.

Measure the game's own piece first. Read its bounding box in the editor, and build to that size in Blender, in meters, divided by 100.

## Matching material slots

A static mesh in Unreal gets one material slot for each named material on the Blender mesh, and the slot keeps the Blender material's *name* across the FBX. So slots can be matched by name.

Do match them by name. Position is unreliable in three ways:

- **A re-import keeps the old slots.** Meshes that had been imported once with a single slot came back with that stale slot still there, beside the new ones. A stale slot has to be filled or it shows the engine's default material.
- **On a re-import, Unreal keeps its existing slot order** and maps the incoming parts into it. Slot 3 in the engine isn't slot 3 in your file.
- **A slot has two names.** One is a label. The other is the name the slot was imported under, and that one is the truth about which Blender material it holds. After a re-import of four props, the two names disagreed on 24 slots. A scheme that renamed slots by position had caused exactly that damage. Repairing each label from its imported name fixed all of them.

In Blender, the same rule has a mirror image. If a build keeps its materials in a list and stores positions in that list, the list must only ever grow at the end. Insert a name in the middle and every material on every mesh silently moves. And every overlay needs a slot of its own: a slot name doesn't tell you what the geometry uses it for.

For a mod, that means: name your Blender materials exactly as the game's slots are named, one material per slot, and after the import read each slot's imported name back.

## Matching a skeleton

A character or a creature part has to fit the game's skeleton. These are the measured facts to build on.

**What Unreal makes of a Blender rig.** An FBX from Blender that carries an armature and skinning arrives as a skeletal mesh, with a skeleton asset created beside it. MifBridge's import tool has no switch to force that either way. The importer decides. Blender's armature *object* becomes a bone: a rig of ten bones arrived as eleven, with the armature's name as the root. In one editor built on the same engine, the import also turned every "." in a bone name into "_".

So a bone called `hand.L` in Blender may not be `hand.L` after import, and your root isn't the root. Name bones the way the game's skeleton names them, and account for the extra root.

**What the import leaves unsaved.** A scripted skeletal import returns only the mesh. The skeleton it made, and any animation, are separate assets it doesn't return. Code that saves "what the import returned" leaves them unsaved, and the saved mesh then points at a skeleton that isn't on disk.

**What's off by default.** Shape keys import as morph targets only with an option that's off by default. A physics asset is rebuilt whenever one option is on, and the import still "succeeds" when building it fails. An automatically reduced level of detail keeps no morph data unless a second option is set.

**Bringing the game's animation into Blender.** An animation exported from Unreal as FBX and imported into Blender comes in as one armature, named after the top bone, with one action holding every bone. Unreal's key number k plays at Blender frame k + 1. The importer sets the scene's frame rate to the clip's. Each bone's head matches Unreal's own pose, with Y negated and meters for centimeters. Blender's FBX importer is what adds that one frame, by default.

**Playing one clip on a different mesh of the same skeleton.** Here the two programs disagree, and a Blender preview can be wrong while the game is right. Unreal plays a clip's bone rotations as absolute values on every mesh of a skeleton, and, with the hip bone set to scaled retargeting as it was on the skeleton measured, scales the hip's travel by the mesh's proportions against the skeleton's. Blender keeps an imported clip relative to the clip file's own rest pose. Attached as-is to another armature, clips were 43 to 75 meters off Unreal's poses. Baked with absolute rotations, the mesh's own offsets and the hip scaled, every bone came within 2 to 4 centimeters on every clip and every mesh tried: 31 clips and six meshes of one skeleton. The retarget tool below does that bake, in its `UNREAL` mode. It takes the clip from an armature or straight from a clip FBX, and can hold its bake against bone positions you give it for a few frames, such as positions read from the engine.

**Moving a clip onto a rig with other bone names.** The tool is `bl_retarget_action`. It moves an action from one armature onto another that has other bone names and another rest pose, bakes it to a new action, and reports an error in degrees for each bone. Its `map` decides which bone follows which.

- **Automatic matching** is the default (`AUTO`). Each name is normalized, and names that come out equal pair up. Normalizing drops common rig prefixes, among them `mixamorig:`, `DEF-`, `ORG-`, `MCH-` and `Bip01`. It reads a side from a token such as `.L`, `_l` or `Left`, and keeps left and right apart. It lowercases the name and removes everything but letters and digits. Then it applies synonyms: pelvis and hip are hips, upperarm is arm, upleg is thigh, shin is calf, clavicle is shoulder. If two source bones normalize the same, the first wins. The reply lists the target bones and the source bones that found no partner.
- **An explicit map** is a table from each target bone to its source bone. Only the pairs you name are mapped.
- **`assign` set to false** puts the target's old action back, and keeps the new action in the file with a fake user.
- **Refusals, with nothing changed:** an unknown mode; source and target the same armature; an armature that isn't in object mode; no action; a map pair that names a missing bone; no bone matched by name; a frame range that isn't two whole frames in order; a root bone that isn't mapped, unless the source's root is named too.

In its default mode, each mapped bone takes the source bone's change in world rotation from its own rest, applied to the target bone's rest. So a clip made on an A-pose rig plays on a T-pose rig. Unmapped target bones keep their rest, which means a bone that matched nothing just stays still. Read the two unmatched lists before you trust the clip. The automatic rules, an explicit map, `assign` false and the refusals are each held by a test that passes on all five builds.

**Clips from outside sources can hide one-frame faults.** On one skeleton's set of 31 clips, 18 had a frame where the whole pose jumped. A clip can look fine at speed and pop when stepped through. Check clips frame to frame before you blame your own work. The seam scan in Chapter 8, `bl_pose_seams`, finds those frames and can fade them out.

## Matching levels of detail and collision

**Levels of detail.** Chapter 13's group form carries hand-made levels in one FBX. One import route merges that group into the first level by default. In UEFN, a file with three levels of 2,760, 1,380 and 690 triangles came in with a first level of 4,830 triangles: all three added together. With the "combine" option off, it came in as one mesh with three levels at the right counts.

**Collision.** By default an imported mesh gets one automatic hull around the whole thing. For a building, that's one solid block: nothing can walk under it or onto it. Hulls you model yourself travel in the file, named after the mesh with a prefix. Whether they *arrive* depends on the route:

- On one newer engine build, in one project, a scripted import through the default route brought in ten meshes with none of the hulls their files carried. A fresh import of the same files through the older FBX route made them all, one to three each.
- On that same build, switching off "generate collision automatically" switched off *all* collision on a new mesh, the file's own hulls included. On an older build the same switch kept them. With the switch on, the newer build kept the file's hulls in every other case tried. Leave it on for a file that carries hulls.
- **On that build, a scripted re-import kept the asset's existing hulls**, even when the file carried a different set. An asset with one hull, re-imported from a file with two, still had one. A changed hull layout needs a fresh import.

**High-detail meshes.** If the engine's high-detail mesh format is on, the first level's triangle count that the engine reports is the simplified fallback, not the real mesh. A tree of 145,034 triangles read as 1,069. The setting survives a re-import.

**Check the levels and the hulls before you send them.** Chapter 13's asset audits do it in Blender: `bl_lod_chain_report` for the levels, `bl_collision_hull_check` for the hulls and the mesh each one names, and `bl_convex_decompose` for a solid that one hull would fill. A skinned piece's levels stay on its armature there, one file each.

## Checking the import

Don't accept "imported" as the result. Count.

| Check | What to read in the target editor | Compare with |
|---|---|---|
| Size | The asset's bounding box | The file's box, times 100, Y negated |
| Triangles | The triangle count of each level | The file's counts |
| Levels | How many, and each one's count | What you built |
| Slots | Each slot's imported name | Your Blender material names |
| Collision | The number of hulls | The hulls in the file |
| Skeleton | Bone count and names | The game's skeleton |
| Tangents | The import log's warnings | None expected |
| Saved | Every asset the import made, not only the one it returned | On disk |

With MifBridge, the send tool, `mif_send_to_unreal`, does the size and triangle comparison for you, and the Unreal-side tools read the rest. Without it, you read those values in the editor by hand. Either way the table is the same.

## UEFN

UEFN is the editor for making islands on one large game platform. It loads no third-party editor plugin. Blender reaches it only as a *file*, and what a piece will cost there is decided before the import. So the check happens in Blender.

`bl_uefn_check` is in the free package. It judges meshes against the limits Epic publishes, exports, and then reads the written file back. Each check carries the title and address of the page the limit came from.

The published limits it uses, as read in November 2026. They will change, so read the pages yourself before you rely on them.

| Limit | What the page says |
|---|---|
| Publishing memory | An island over 300 MiB can't be published. The figure comes from the project's cooked data. |
| Textures | A texture with no mipmaps fails validation. Power-of-two sizes, 2k or less. |
| Vertices | A static mesh whose first level has over 30,000 vertices gets a warning. |
| Levels of detail | A mesh of 500 vertices or more with a single level is reported. Three levels, each half the one before. |
| Collision | 10 collision meshes or fewer. |
| Grid and axes | 1 centimeter to 1 unit. Z up. |
| UVs | At least one UV set. |
| File names | For one kind of package: paths of 140 characters or less, English letters, digits and underscores only. |

How the check works, and where it's honest about its limits:

- **No second exporter.** FBX goes through the same mesh export as Chapter 13, `bl_export_mesh`, with its measured axes. Generated levels come from the same level-of-detail tool, `bl_build_lod_chain`.
- **Vertices are an estimate of the engine's count.** Epic says the engine's count is the one that matters, and hard edges and UV seams split vertices. The check counts one vertex per distinct combination of position, corner normal, UV and color. On a glTF file, that estimate equals the file's vertex count exactly: a flat-shaded sphere of 1,986 vertices in Blender is 8,064.
- **Memory is the check's own estimate, and it says so.** The editor computes its real figure from cooked data for the whole island, which only that editor has.
- **A fail stops the export. A warning doesn't**, unless you ask for strict.
- **The read-back parses the written file**, not the scene. It reports what an importer will find, node scales included.
- **A hull you name is carried, not judged.** A `UCX_` hull named in the objects is written with its mesh, and the reply lists it under `hullsNamed`. It isn't checked or counted as a mesh of its own.
- **One limit can't be checked outside the editor**, and the check lists it under "not checked": a mesh that needs more than 2 GB to cook.
- **Skin-weight sizes are read from engine source and weren't measured on an import.**

One fix it makes for you: Blender's FBX exporter embeds a normal map image as it is. Blender and Unreal read the green channel of a normal map in opposite directions, so a map embedded as-is arrives inverted. The check writes a green-flipped copy.

**Where devices go, as a list.** That editor takes no script from outside, so a layout planned in Blender can't place anything there by itself. From MifBlender 1.5.1, `bl_uefn_marker_manifest` writes placement markers, empties or any objects you pick, to a JSON manifest in Unreal's terms: centimeters, with Blender's Y flipped as in the FBX hand-off of Chapter 13, and each rotation as Unreal's pitch, yaw and roll. Each marker carries the device a custom property on it names. A person, or a Verse device's editable array, places devices from the list. In the test, a marker at (1, 2, 3) meters, turned 90 degrees about Blender's Z, came out at (100, -200, 300) centimeters with a yaw of -90.

It also checks the list before you place from it. Two markers closer than 1 centimeter are named as stacked: in the test, one 5 millimeters above another. A marker with negative scale is named as mirrored, because Unreal has no mirrored device. A marker that names no device is listed too. The file is read back before the reply. Load the engine checks pack (blender_engine_checks in `MIF_TOOL_PACKS`) to get it.

With MifBridge's preview connection to that editor, the import and the read-back on the other side can be driven too. That's where the "combine" finding above came from.

## A prompt that works

> Before you build anything, read the game's own piece and write down: its bounding box, its triangle count per level, its material slot names in order, its hull count, and for a skinned piece its bone names. Build to that table. After the import, read the same values from the new asset and print the two tables side by side. Flag every row that differs. Don't call it done on "imported".

## Checklist: assets for a game you can only mod

- [ ] You checked the game's rules before making anything for it.
- [ ] You know which of the game's assets are cooked, and you make no writes to them.
- [ ] Reads on cooked content are ones known to be safe; the editor was saved before trying a new kind.
- [ ] The game's own piece was measured first: box, triangles, slots, hulls, bones.
- [ ] Blender material names match the game's slot names, one material per slot.
- [ ] Bone names match the game's skeleton, allowing for the added root and for "." becoming "_".
- [ ] Levels of detail and hulls are in the file, and were counted after import.
- [ ] A changed hull layout went in as a fresh import, not a re-import.
- [ ] Every asset the import created was saved, not only the one it returned.
- [ ] For UEFN: the check, `bl_uefn_check`, ran, its fails were fixed, and its "not checked" list was read.
- [ ] For UEFN placements: the marker manifest came back clean, with nothing stacked, mirrored or missing its device.
