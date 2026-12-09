# Chapter 13. Export and hand-off

## What you'll be able to do after this chapter

- Pick an export format by what it actually carries.
- Export a mesh to FBX with axes and scale that were measured, not assumed.
- Prepare a mesh for a game engine: UVs, pivot, lightmap layer, collision, levels of detail.
- Sweep a scene for the names, scales and references that break an export.
- Check a file, its hulls and levels, or a rig, before an engine reads it.
- Set Unreal's import options by hand to match what the file holds.
- Check a model for a 3D printer in millimeters, and write it as 3MF.
- Say which parts of the hand-off are free and which need MifBridge.

The file exports, the scene audits and the print tools in this chapter use MifBlender only. The section "Sending to Unreal and checking what arrived" needs MifBridge, and says so. So does one tool in "Getting a model ready for Roblox", the one that plays a clip on a rig in Roblox Studio.

## A file can be valid and empty

Start here, because this is the failure that looks most like success.

A glTF export of one light and one camera came out as a valid file of 132 bytes with nothing in it. Blender's glTF exporter writes lights and cameras only with two options that are off by default. The export answered with a bare `ok`.

What each format carries was measured on all five tested builds, by exporting one object of each kind alone and reading the file back with something other than the exporter.

| Format | Carries | Doesn't carry |
|---|---|---|
| FBX (the mesh export tool) | Meshes, and their rigs when asked | Lights, cameras: it writes mesh objects only |
| glTF | Meshes, curves, text, surfaces, armatures, empties. Point, spot and sun lights and cameras only with two options on | Area lights, ever. Hair, volumes, lattices, probes, speakers |
| OBJ, STL, PLY | Mesh geometry only | Everything else, on every build |
| USD | Meshes, curves, hair, empties, cameras, point, sun and area lights | Spot lights and armatures before 4.2.17; text before 5.0.1; one kind of surface before 5.2.1 |
| Alembic | Meshes, curves, empties, cameras; hair from 4.2.17 | Lights, armatures, text: each comes out as an empty transform |

A round trip through each format was also measured, on Blender 4.4.0. glTF splits a vertex at every seam, so a mesh comes back with more vertices until they're welded. USD names the UV layer differently on import. STL, PLY and Alembic come back with no material slots.

**The habit:** after an export, read the *file* back. Count what's in it.

**Read it back without losing the scene.** The import tool, `bl_import_mesh`, reads an FBX or glTF file into Blender and reports what arrived. Before MifBlender 1.5.1 it cleared the scene by default: right before importing, it deleted every object in the scene it imported into, while its own description said the clear was off. One reader lost a scene that way, reading back a file they had just exported. On 1.5.0 and earlier, pass `clear_scene=false` every time. From 1.5.1 the import adds to the scene unless you pass `clear_scene=true`, and when it does clear, the reply lists every object it deleted.

**Each format has one reader.** `bl_import_mesh` takes FBX and glTF only. `bl_import_scene` reads OBJ, USD, Alembic, STL and PLY, and refuses an FBX or a glTF by name, pointing to the other tool. On a glTF, `import_animation=false` is refused: Blender's glTF importer has no animation option and always brings the actions in. Import, then delete the actions you don't want.

**Two FBX files of one scene aren't the same bytes.** Export an unchanged scene to FBX twice, two seconds apart, and the two files are the same size and differ in 2 or 3 bytes, all in the header's creation time stamp. A `.glb` of the same scene is byte-identical every time. Both held on all five builds. So a byte compare or a hash of an FBX says nothing about whether its content changed. Compare what's in the file, or compare a `.glb`.

## The mesh export tool writes FBX, on purpose

`bl_export_mesh` writes FBX only. It refuses other formats and says why: FBX carries its own axis and unit information, so the round trip can be verified. `bl_export_scene` is the tool for glTF, USD, Alembic and the mesh-only formats. It writes Collada (`.dae`) only on a build that still has Blender's Collada exporter: of the tested builds, 3.6.23, 4.2.17 and 4.4.0. X3D (`.x3d`) needs Blender's X3D add-on, bundled up to 4.1 and an extension you install from 4.2. Without it, the export is refused with a sentence that says so.

**A long export can outlast the call.** A call waits 180 seconds for Blender by default. An export holds Blender's main thread, so a call past that comes back with `outcomeUnknown` and isn't retried: the export may still finish. In one user's error report, 66 glTF exports of several clips timed out this way, and 102 status calls timed out as well. Until that changes, export one clip per call. Before a retry, look for the file on disk and its time, and ask `bl_request_status` with the request id the reply gives.

**Give a long export its own wait.** `bl_export_scene` takes `timeout_seconds`, the time this one call may take, instead of the 180-second default. The add-on waits that long for the job, and the server's read waits up to 5 seconds longer, so a reply that carries the request id usually arrives first. Set it above the longest export you expect. If the call still times out, the reply names a request id (`mcpbl-...`), and `bl_request_status(request_id=...)` answers `running`, `done` (with whether the result was ok) or `unknown`; `include_result` adds the kept reply. Read the state, then the file on disk, before any retry.

**A rig's clips to glTF.** Export with `animation` on and pass the glTF exporter's own options, such as its animation mode, in `exporter_options`. Each name is checked against that exporter before anything is written. Then hold the file to the glTF rules with `bl_gltf_validate` (below) before anything uses it.

**What an export names it could not write.** Named objects export as the selection, and an object hidden in the view layer can't be selected, so a glTF of one hidden mesh was 132 bytes and answered ok. Each hidden object you name is now a HIDDEN row in `notCarried`, a call where none can be written is refused, `include_hidden` unhides them for the write and puts every flag back, and `meshesInFile` counts what a glTF holds. `notCarried` also gains a MATERIAL row for each material whose look a node chain makes, or whose emissive image sits under Emission Strength 0, with baking it as the way on.

**Hair goes out as Alembic, into a folder that exists.** `bl_export_groom` writes a `.abc` file. Blender's Alembic exporter reports done when it can't open the file, so a path into a folder that didn't exist wrote nothing, and the tool said "reported done and wrote nothing". Updated versions make the folder first. On earlier ones, make it yourself.

You pass no axis settings to the mesh export. It pins them, and the two axis values aren't the exporter's defaults.

Three things it does that you need to know:

- **It bakes every enabled modifier into the file.** That's FBX's default. The scene export to glTF does the opposite: no modifiers unless you ask.
- **Applying modifiers drops shape keys.** Any enabled modifier, other than the armature of a rig that's being exported too, makes Blender's exporter write no shape keys at all, silently. The tool names the meshes that lost them.
- **A rig travels through its mesh.** Give the tool the mesh and ask for meshes and armatures.

To hand textures over inside the file, export with `embed_textures` on and `path_mode` set to COPY. The tool refuses `embed_textures` with any other path mode, because Blender then writes no image into the file. An image that feeds only a Displacement node, such as a height map, isn't embedded even then: the reply lists it in `imagesNotEmbedded`, and it has to travel beside the file.

## Where a point lands in Unreal

An FBX from the mesh export tool, `bl_export_mesh`, lands in Unreal Engine with Blender's +Y as Unreal's -Y. X and Z keep their sign. One meter becomes 100 Unreal units. So a point at (x, y, z) meters lands at (100x, -100y, 100z).

![Blender's axes and Unreal's axes from above: X keeps its direction, Y is negated, and a point at 2, 3, 1 meters lands at 200, minus 300, 100 units.](../assets/diagrams/13_blender_to_unreal_axes.svg)

*Figure: Where a Blender point lands in Unreal.*

That Y flip isn't a setting. It's the difference between a right-handed and a left-handed system. The same mesh exported with two different axis settings landed in the same place.

> **What goes wrong: a symmetric shape can't show a flip**
>
> This pipeline was first "verified" by importing a tower that was the same on both sides of Y, and comparing bounding boxes. The flip moved nothing, so it went unnoticed. It was found later, when a stair landing built at +285 on Y turned up in the engine at -285. A bounding box can detect two axes swapped. It can't detect one axis flipped.
>
> **The habit:** a test shape for axes must be lopsided on every axis.

The same care applies to any other target. One note recorded a claim about which way a model must face for another engine's importer. It was withdrawn, because it was an inference about that importer and not a measurement. What stands is what's in the FBX file. Roblox's mapping has since been measured on an uploaded file, and it's in the Roblox section below, and Godot's in its own. For any target this book hasn't measured, export a lopsided shape, import it there, and read it back.

More facts about the FBX file itself:

- **The scale is on the node, not in the vertices.** The file's vertices stay in Blender units, under a root node scaled by 100. A reader that sizes a mesh from its vertices alone is off by 100.
- **A vertex color's bytes depend on how you wrote it.** Data meant for a game engine in a color attribute must be written through the attribute's color-space-aware field, or 0.5 doesn't arrive as 0.5. Unreal reads the number in the file with no color-space change.
- **Every color attribute goes in, in the mesh's order, at 8 bits.** On the way back in, the first one is made the active and the rendered one, whatever the source rendered. A mesh holding an old point color attribute ahead of a newer baked one came back with the old one first, so the bake was no longer what drew. Values above 1.0 came back as exactly 1.0, with no word from the export. Remove a stale attribute on a copy before export (`bl_remove_mesh_attributes`), keep a bake inside 0 to 1, and judge from the read-back.

## Where an object stood becomes part of the asset

By default, Unreal's FBX import bakes each object's world position into its vertices. So where an object stood in Blender becomes part of the mesh, and the asset's pivot ends up at the scene's origin. Turning that import option off is worse: the unit conversion rides on the same step, and one tree came in 3 centimeters tall.

The answer is on the Blender side. The local-space option of the mesh export tool, `bl_export_mesh`, writes the file around the first object's own origin, and then puts every object back where it was.

## Sweeping the scene before export

From MifBlender 1.5.1, six read-only audits look over a whole scene, or one collection, for what an exporter or an engine trips on. Each counts what it finds and names the objects. None changes anything. Load the scene tools pack (blender_scene_tools in `MIF_TOOL_PACKS`) to get them.

- **Names.** `bl_scene_name_collision_report` finds names equal but for case, `.001` copies beside their original, one name on an object, a material and an image, characters other than letters, digits, underscore and hyphen, mesh data named apart from its object, and names at Blender's length limit. Blender cuts a long name to 63 bytes before 5.0 and to 255 bytes from 5.0, with no error. In the test, a 300-character name was created without complaint and came back cut to the limit, on every tested build. A name at the limit was probably cut. Datablocks linked from another file are skipped and counted.
- **Scale.** `bl_scene_scale_audit` counts negative scale (a mirrored object, with its normals inside out on export), non-uniform, zero and unapplied scale, and the shear a rotated child inherits from a parent stretched along one axis. Given a size range in meters, it also names objects outside it, which catches a model built in the wrong units: in the test, a 500-meter object was named against a range of 0.01 to 100.
- **Transforms.** `bl_scene_transform_audit` counts unapplied rotation, delta transforms (offsets the transform fields don't show), pivots outside their own geometry, parent inverses, matrices that aren't finite, and objects far from the origin, with the spacing of 32-bit positions there. An object 20 kilometers out sits on a grid of 2^-9, about 2 millimeters.
- **Dependencies.** `bl_scene_dependency_report` lists what each object depends on: its parent, its constraint, modifier and driver targets, an instanced collection. It names every reference that dangles, every target that is in no collection of the scene, and loops among them. Asked about one object, it also says what uses that object, which is what breaks if you delete it.
- **Unused.** `bl_scene_unused_report` lists material slots no face uses, empty slots, vertex groups with no weight above zero, modifiers switched off in both the viewport and the render, empty collections, and data kept only by a fake user.
- **Totals.** `bl_scene_stats` counts vertices, faces and triangles twice: as drawn, after modifiers, and as stored, each mesh once. In the test, a cube beside a cube under one level of subdivision drew 60 triangles and stored 24. Instances are counted, but they aren't in the triangles.

**A modifier that lost its object does nothing, and says nothing.** A modifier that needs an object, such as an Armature modifier with no armature, is evaluated as if it weren't there. In the test, the mesh's evaluated vertices and box were exactly its base mesh's, and nothing reported an error. The dependency report names it.

**Two ways of parenting leave two different local transforms.** Blender's own Parent command (Ctrl+P, then Object) stores an inverse of the parent's transform on the child, so the child's local transform is not its offset from the parent. `bl_set_parent` leaves that inverse at identity, so the local transform is the offset, which is what an exporter writes. In the test, the child parented by Blender's command carried an inverse translation, and the one parented by `bl_set_parent` carried none. The transform audit names every child that carries one.

Two tools fix what the sweep finds, in bulk. `bl_link_collection` links a collection under another, unlinks it, moves it from every parent to one, or orders a parent's children, and keeps each view layer's exclude and visibility flags through the change. It refuses a loop, and it refuses to unlink a collection from its only parent, which would leave it in no scene. `bl_set_object_properties` writes object settings such as the pass index or the object color on many objects at once, by names, a pattern or a collection. It checks every value first and writes all or nothing, and it refuses a setting another tool owns, such as the transform or the parent, naming that tool.

The scene audit suite has a passing record on every tested build, 5.3.0 included.

## Getting a mesh ready for a game

`bl_recipe_game_ready` does the standard pass in one call. Its full form sets, for one mesh:

- **A pivot by kind.** A floor piece pivots at a bottom corner, a wall at the bottom of its face, a prop at the bottom center. A modular piece snaps by its pivot, so the pivot goes where the piece's kind says, not where Blender left it.
- **A lightmap UV layer, last.** The color UVs stay active and first.
- **Collision.** A box for a wall or floor. Convex hulls for a prop.
- **A name** in the engine's usual style.

Then it runs the conventions check (`bl_mesh_quality`), which reports each convention as followed or not, with a number. A convention isn't a defect, and those notes are kept apart from the quality check's concerns.

**A pass for one engine.** Give the recipe a `target`, one of `unreal`, `unity`, `roblox`, `uefn` or `mobile`, and it first reduces the mesh to that engine's triangle budget, before the UVs are laid. The reply's `target` block names the budget and where it came from, the engine's limit if one is cited, the texture size and level ratios to use next, and the engine's own check. The defaults are 20,000 triangles for Unreal, Unity and UEFN, 10,000 for Roblox and 5,000 for mobile; textures of 2048 for the first three and 1024 for Roblox and mobile; level ratios of 0.8, 0.7, 0.6 and 0.45 for Unreal and 0.5 and 0.25 for the others, and none for Roblox, which makes its own. Only Roblox's 20,000-triangle mesh limit and UEFN's limits are cited from the engines' pages. Every other number is a default. `triangle_budget` sets your own, and one above a cited limit is refused.

Details that matter:

**Every mesh needs a UV layer before export.** With none, Unreal can't build tangents and warns about it on import.

**One hull around a wall with a doorway fills the doorway.** The collision tool, `bl_create_collision_hull`, can make one hull per loose part, or a plain box. A hull attaches to its mesh by name.

**Hand-made levels of detail travel as a group.** `bl_build_lod_chain` makes the lower levels, and they reach Unreal through an FBX group: an empty object with a marker property, with the levels as its children in order. Nothing else may be parented under the first level, because a level's whole subtree counts as that level. It reduces the mesh as drawn, after modifiers. A mesh in a collection excluded from the view layer isn't drawn, so every level came back at the first level's triangle count, with ok and a `ratioAchieved` of 1.0. Keep the collection included while you build, and read `ratioAchieved` on every level.

**A skinned mesh's levels stay on its armature.** For a mesh with an Armature modifier or an armature parent, `bl_build_lod_chain` makes no group, which would take the mesh off its rig. It leaves `<name>_LOD1`, `<name>_LOD2` and so on beside the mesh, parented and deformed as the mesh is. Each level is reduced from the rest shape and takes its vertex group weights and shape keys from the nearest point on the first level. Each row of the reply gives `poseDeviation`, the level's largest distance from the first level's surface in the pose the rig holds now. With `file`, each level goes to its own FBX with the armature, because Unreal imports a skeletal mesh's levels one file each. A skinned mesh parented to anything but its armature is refused.

**Check the hulls and the levels before they leave.** From MifBlender 1.5.1, two read-only audits judge what a mesh carries into an engine. Load the asset audits pack (blender_asset_audits in `MIF_TOOL_PACKS`).

- **Hulls.** `bl_collision_hull_check` holds each `UCX_`, `UBX_`, `USP_` or `UCP_` mesh to what an engine expects: closed, convex, within a vertex limit (255 by default), a box that really is a box, a sphere that is round, a name that matches a real mesh, and every vertex of that mesh inside one of its hulls. A sound hull can still be the wrong size. In the test, a half-size hull on a wall passed as a hull and left all 8 of the wall's vertices outside it, by half a meter. An open hull named no mesh, and a box hull that was a tetrahedron was named as no box.
- **Levels.** `bl_lod_chain_report` reads each chain, a LodGroup empty's children or meshes named with `_LOD` and a number, and gives the triangles per level and each level's share of the one before. It names a skipped level, a level that keeps more than 75% of the one before (by default), and a level whose materials, UV maps, place or rig differ from the first. In the test, a hand-made chain whose second level was a plain copy, whose third was missing, whose UV map was renamed on one level, and whose last had moved, with another material and no UV map, was named on each count. The chain `bl_build_lod_chain` made came back clean. It reads a skinned chain's `<name>_LOD1` levels beside their armature too.

**One connected solid, several hulls.** The collision tool makes one hull, or one per loose part. A single L-shaped or ring-shaped solid still gets one hull that fills its hollow. `bl_convex_decompose` cuts a closed mesh into convex pieces and makes one `UCX_` hull per piece, until the hulls hold little more than the solid: it stops when the excess, the hulls' volume over the solid's as a share of the solid's, is 5% or less by default, or at the hull limit, 8 by default. The hulls never overlap. In the test, an L-shaped prism took 2 hulls, a square frame came under 1% excess, and a cube stayed one hull. It refuses an open mesh, and checks every hull name before it makes any. Run it with `dry_run` first to see the plan. It's in the mesh measures pack (blender_mesh_measure).

**Seeing the levels switch in Blender.** `bl_object_lod_switch` gives each level visibility drivers on its distance from the camera, so exactly one level shows at any distance, in the viewport and the render. You give the switch distances, one fewer than the levels. Each driver is a simple expression, so it runs with Python scripts off. In the test, with switches at 3 and 8 meters, a camera at 5 showed the second level, at 10 the third, and at 1 the first. It's for judging the switch distances by eye. Exporters still write every level, and the engine switches its own. It's in the rig controls pack (blender_rig_controls).

**A socket is an empty with a prefix.** An empty named with the socket prefix, parented to the first exported mesh and written by the mesh export in local space with empties included, imports into Unreal as a socket on the static mesh, at its place relative to that mesh under the mapping above. The prefix is dropped from the name.

**A kit shares one module, and never breaks it.** Pieces of a modular kit snap together only if every side is a whole number of one module, with the same snap grid in the engine. The kit builder, `bl_build_kit_piece`, counts sides in modules, 100 cm unless you set another, and its reply says whether a piece is on the module or a fitted filler. For pieces you build yourself, give the game-ready recipe the kit's module in centimeters, and its conventions check measures the sides against it. Give the pieces one shared material, and match their texel density with `bl_uv_set_texel_density` rather than by eye. Then run the kit audit from Chapter 5 over the set.

**A material's look doesn't travel as nodes.** The texture export, `bl_export_material_textures`, carries images, never node chains. A procedural material goes out as flat values plus a list of what wasn't carried. Bake it first (Chapter 6).

## Lights

Lights have to be carried separately, and they don't convert cleanly.

- A light has no mesh for the import to bake a position into, so its position needs the conversion from the figure above applied by hand.
- A Blender area light shines along its local -Z. The matching Unreal light shines along its +X.
- Brightness has no exact conversion between the two programs' units. State it as an estimate. Color maps exactly.
- Don't convert an aim by adding a constant to one angle. That's right only for an unrotated light, which is the case every test scene has. One such conversion, scored over 20,000 random orientations, was wrong on all 20,000. Build the direction and let the target engine's own math produce the rotation, then score it over thousands of random cases.

For glTF, Blender 5.2.1's exporter, in its standard lighting mode, converts a point or spot light's watts to candela, and a sun's strength to lux, with fixed factors.

## Checking a file before an engine reads it

"Read the file back" is the habit from the start of this chapter. From MifBlender 1.5.1, four checks do it for one format or one engine each. Load the engine checks pack (blender_engine_checks in `MIF_TOOL_PACKS`).

- **What survives a format.** `bl_io_roundtrip_check` exports the objects you name, imports the file back into this scene, and compares each copy with its source: size and center, triangles, UV layers, the materials in slot order, shape keys, vertex groups and bones. Then it deletes everything the import added and says whether the cleanup was complete. It doesn't compare vertex counts, because formats split vertices at seams. In the test, a cube with a material and a shape key kept all of it through FBX, lost the shape key through OBJ, and lost the UV layer, the material and the shape key through STL. Run it once per format you're about to rely on.
- **A glTF file against the rules.** `bl_gltf_validate` reads a `.gltf` or `.glb` file's bytes, never the scene, and holds them to glTF 2.0's rules: the header, every index in range, buffers and views that fit, a position block with its bounds, unit-length normals, weights that sum to 1. Each finding names its rule. A file that doesn't parse comes back as not valid, with the reason. In the test, a cube from the scene export was valid, and planted files failed on missing or wrong position bounds, a material index past the end, a buffer view past its buffer and a wrong header length. Its reply lists what it doesn't check. It also checks animation samplers and sparse accessors, and `check_data`, on by default, reads the accessors' data too: bounds, indices, normals and weights.
- **A USD stage without importing it.** `bl_usd_stage_report` opens a stage with the USD library Blender bundles and reports its up axis, its meters per unit, its default prim, its meshes, its size in meters, and every texture, layer or reference that doesn't resolve. Nothing enters the scene. Read the meters per unit first. A stage that doesn't state it reads as 0.01, USD's fallback, so a model built in meters arrives a hundred times too small. A stage with no default prim composes nothing when another stage references it. The test planted both, and both were named.
- **A rig for Unity's Humanoid avatar.** `bl_unity_humanoid_check` maps the armature's bones to Unity's human bones, by name or by a map you give, and checks the 15 that Unity requires, that each sits under its human parent, and that the rest pose is a T-pose (each upper arm within 10 degrees of the side axis and each upper leg within 10 of straight down, by default). In the test, a rig with no left hand, a foot parented to the hips and an arm 45 degrees down was named on each. It doesn't check fingers or Unity's own muscle limits. It reads Blender only, so it needs nothing but MifBlender.

The engine checks suite has a passing record on every tested build, 5.3.0 included.

## Carrying data, placement and motion as data

A .blend could carry a mesh, but a note, a palette, a pose, a clip or a set dressing left Blender only as a .blend or an FBX. These tools carry them as data.

- `bl_list_exr_layers` reads an OpenEXR header without loading the image: parts, `Layer.Pass.Channel` layers and passes, pixel types, compression and windows.
- `bl_palette_edit` creates and edits palettes, or fills one with an image's commonest colors, in the palette's own color space: display sRGB before Blender 5.0, scene linear from it.
- `bl_pose_json` writes a pose's channels to JSON and back, optionally flipped. `bl_action_json` writes every curve's keys with interpolation and handles, and reads them back into a new action.
- `bl_mark_asset` takes `author`, `copyright`, `license` and `remove_tags`.
- Text blocks and fake users are under "Keeping the file" below.

Some hand-offs aren't a model. They're where things stand, or how a mesh moves. From MifBlender 1.5.1:

- **A layout as JSON.** `bl_layout_json` writes placed objects to a JSON file: each one's world matrix, the mesh it shares or the collection it instances, its collections and its simple custom properties. Read back, the layout places each row again as a linked copy of data already in the file, and reads each world matrix back. It carries no geometry, so append the meshes first. A row whose mesh isn't there refuses the whole call, unless you ask it to place the rest and list what it skipped. It writes Blender's own frame and meters. For Unreal's units, use the marker manifest in Chapter 14. It's in the engine checks pack.
- **A point cache.** `bl_export_mesh_cache` writes a mesh's evaluated motion, every frame's vertex positions after modifiers, to a PC2 or MDD file. It plays the file back through a Mesh Cache modifier at its first, middle and last sample and compares it with what it wrote. The vertex count must stay the same over the range. In the test, both files were exactly the size their headers and samples add up to, and both played back.
- **An Alembic or USD cache coming in.** `bl_set_cache_file` opens a cache file, or edits one, and lists the object paths inside it and what reads it. The trap it answers: Blender's own way of opening a cache file leaves its scale at 0, where its Alembic importer sets 1, and an object on a transform cache at scale 0 collapses. A new cache takes the importer's values for whatever you didn't give, and the reply says which.
- **A terrain as a heightmap.** `bl_heightmap_from_mesh` casts straight down onto a terrain mesh on a grid and writes a 16-bit `.r16` heightmap for an Unreal landscape, at the same mapping `bl_mesh_from_heightmap` reads one back. You give the grid's `cell_size` and the meters per height step, `height_scale`. Grid points the mesh doesn't cover and heights past the 16-bit range are counted in the reply, not hidden.

The two cache tools are in the lattices, text, particles and caches pack (blender_curve_cache).

## Importing into Unreal by hand

You don't need MifBridge to bring a file into Unreal. You need Unreal's FBX import options to agree with what the file holds. What the mesh export writes, and the choice in Unreal 5.8's import options that matches it:

- **Smoothing and tangents are in the file.** The mesh export writes smoothing per face and writes tangents. Import the normals and tangents from the file rather than having Unreal compute them.
- **The scale is already in the file.** Import at a uniform scale of 1.0. The mapping above already turned meters into Unreal units.
- **Several meshes, several assets.** Unreal's import can combine every mesh in a file into one asset. For kit pieces, or anything you'll place piece by piece, leave combining off.
- **Collision you made in Blender.** If the file carries hulls named `UCX_` plus the mesh's name and a number, made by `bl_create_collision_hull`, switch off the option that generates missing collision. A hull attaches only when its name matches its mesh's name exactly.
- **A skinned character.** Choose the existing skeleton it's meant for, import normals and tangents, and import animations only when the file has them. Its levels of detail, if `bl_build_lod_chain` wrote them, are one file each: import them in the skeletal mesh's own editor.

On a character, the usual failures are scale that was never applied, bone roll, a forward axis someone overrode (the export pins Z up and Y forward, so leave the axis settings alone), extra leaf bones (the export leaves them out unless asked), and smoothing.

## Getting a model ready for Godot

Godot needs no plugin and no MifBridge: the file is the hand-off. `bl_export_mesh` with `profile` set to `godot` writes FBX for Godot 4.3's importer and later: Y up, -Z forward, the transform baked, meters. A `UCX_` hull goes into the file as `<name>-convcolonly`, which Godot makes a convex collider, and the levels past the first are left out, because Godot makes its own. `bl_export_scene` with `profile` `godot` writes glTF, Godot's recommended format, and a name hint such as `Wall_col` gives that mesh a collider. `bl_mesh_quality` with the Godot profile drops the `SM_`, `UCX_` and lightmap-layer rules and names a Godot hint it finds in a name. `bl_export_material_textures` refuses the Godot profile by name and points to the scene export.

Measured by importing the files in Godot 4.3 and 4.7.2 with default settings: both files land with Blender's (x, y, z) at Godot's (x, z, -y), so a 1 by 2 by 3 meter box arrives 1 by 3 by 2, standing at the origin, its front facing Godot's +Z. The `-convcolonly` hull became a convex collider with no mesh. Godot made tangents on import, read no `_LOD` names (which is why the FBX profile leaves those levels out), and took a second UV layer as UV2.

## Printing a model

A model built for a screen fails a printer in other places: an open or self-crossing solid, walls a nozzle can't lay down, overhangs with nothing under them, no real size, parts bigger than the bed. MifBlender's print tools measure each of these on the mesh and name the faces or points that fail. Load the print pack (blender_print in `MIF_TOOL_PACKS`) to get them.

**Every length is in millimeters, taken from the scene's unit scale.** One Blender unit is the scene's unit scale times 1,000 millimeters, and every reply says what it took a unit to be (`mmPerUnit`). In a scene in meters, a model 0.2 units across is 200 mm. At a unit scale of 0.001, one unit is one millimeter. Positions you pass, such as where a screw post starts, are millimeters from the world origin along the world axes. Set the scene's units first, and read `mmPerUnit` in the first reply.

**The checks read the mesh as authored. The 3MF file gets the mesh after modifiers.** The print measures read the base mesh in world space, so their face indices are the ones the selection and material tools take, and a mesh with modifiers is flagged as measured without them. The 3MF export writes the evaluated mesh. Apply the modifiers before you measure what will print. The tools that hollow, cut or add to a model refuse one with modifiers.

Work in this order:

1. **Will a slicer take it?** `bl_mesh_quality` with `print_ready=true` adds a `printReady` block that answers `sliceable`. It's true only when none of these is found: open edges, non-manifold edges, bow-tie vertices, wire edges, loose vertices, flipped normals, inside-out parts, faces that cross each other, degenerate faces, and closed parts under 1 cubic millimeter. Each finding is a count with the first elements and the call that fixes it, and every part is listed with its volume and size in millimeters. In the test, an open box named its 4 open edges, two cubes pushed through each other counted crossing faces, and a cube wound inward came back as one inside-out part.
2. **Size.** `bl_print_scale` reads the real size in millimeters, or scales the model to sizes you give, or to a measured distance between two points, such as a wheelbase. With the default uniform scale, the smallest factor is used, so every size you gave is met or under.
3. **Walls.** `bl_print_wall_thickness` finds walls thinner than a threshold, 1.2 mm by default (three lines of a 0.4 mm nozzle), grouped into regions with their area and thinnest point. It casts a ray inward from each face. Your slicer's line width and wall count are the authority, so pass its figure. A slab's top and bottom are two regions, because they share no edge. Faces with no far side, on an open or one-sided piece, are listed as not measured. A wall within 1 micrometer of the threshold passes: a wall built exactly 1.2 mm thick measured 1.19999 mm in float and was once flagged thin.
4. **Overhangs and orientation.** `bl_print_overhangs` finds the faces that point down more steeply than the support angle (45 degrees from vertical by default) for a build direction, grouped into islands with their area and height. A vertical wall is 0 degrees and a flat ceiling 90. The slicer's own threshold is the authority here too. `bl_print_orient` scores candidate directions by support area, then by contact with the bed, then by height, and with `apply` turns the model onto the bed and measures it again. In the test, a mushroom shape standing upright had 900 mm² of overhang under its cap. The best direction was upside down, at 100 mm², and the support measured after the turn matched the prediction.
5. **Too big for the bed.** `bl_print_split` cuts a closed mesh into equal slices that fit a build volume less a margin, caps each part so it stays a closed solid, and adds dowel pins and holes across each cut so the parts line up. In the test, a 300 mm bar in a 220 mm volume came out as two closed 150 mm parts, with 4 mm pins in 4 mm holes at the default fit, press. It refuses a split into more than 64 parts, which usually means the units are wrong.
6. **Hollows, posts and openings.** `bl_print_shell` hollows a closed mesh to a wall thickness, with drain holes at its lowest points for resin printing, and measures the walls again. `bl_print_mounts` adds screw posts inside a shell, each run until it meets the wall, with a pilot hole. `bl_print_openings` cuts a door, hood or lid off a closed body with a gap, with an optional pin hinge, and measures how far the part swings each way before it meets the body. Each refuses an open mesh or one with modifiers, and reports whether the result is watertight.

**Fits are named, on the diameter.** The dowel pins of `bl_print_split` and the seam and hinge of `bl_print_openings` take a `fit`: press, slide or loose, which is 0, 0.2 or 0.4 mm of clearance on the diameter, the hole's diameter less the pin's, for FDM PLA. The tools halve it for each side of the geometry. The pins default to press, so a dowel stays put (the old default was 0.4 mm on the diameter). The openings default to slide, because a hinge must turn and a lid must come off (the old default was 0.6 mm), and press is refused on a hinge. A pin's or hinge's `clearanceMm` and an opening's `gap_mm` stay as per-side overrides; a fit that disagrees with one is refused, as is an unknown fit name. Every reply names the fit and reads the clearance back off the hole and pin it built. A cutter's seam is offset face by face, and polygon holes and bores are sized at their flats, so a turned pin gets the whole clearance. Only press has been measured on a print: pegs and holes printed in PLA at the same diameter press-fit tight at 3, 5 and 8 mm. Slide and loose are starting points. A hinge printed in place, its pin inside its bore, may need loose or more to come free, and that hasn't been measured either.

**Will it move once printed?** `bl_print_motion` sweeps an assembly's moving parts through their range without moving anything: a hinge by `pivot` in degrees, a slide by `slide` in millimeters, from the pose the part is in now. Each part comes back with its first collision, its smallest gap, the first step where the gap is under the fit's clearance, which would bind or fuse in print, and `locked` when it can't start to move. `allClear` is false on any of them. Give a hinge's `skipRadiusMm` so the pin and knuckles, which touch by design, aren't counted.

**Writing the file.** The scene export, `bl_export_scene`, writes 3MF. Blender has no 3MF exporter of its own, so MifBlender writes the file itself: millimeters, one object per mesh with its transform baked in, and the triangle and vertex counts read back from the written file. A 3MF holds meshes only, and the reply names anything it left out. For STL, `stl_ascii` chooses a text or a binary file.

The print suite has a passing record on every tested build, 5.3.0 included. The tools measure the mesh. Your slicer and your printer decide what prints.

What one printer showed. These come from one test print on one FDM printer, in PLA. The printer, the nozzle and the slicer weren't recorded, so treat each number as one machine's, and let a test print on your own printer replace them:

- **A 45-degree overhang held.** On a printed fan of overhangs, 50 and 60 degrees drooped, and 45 and below printed clean. That matches the overhang check's default. Still pass your slicer's support angle.
- **Walls down to 0.4 mm printed.** The wall check's 1.2 mm default is conservative on that machine. Whether the thinnest walls are solid wasn't checked yet.
- **The same nominal size is a press fit.** A peg and a hole drawn at the same diameter went together tight. That's the measured press fit above. A part that slides or comes out needs slide or loose, or a clearance you've measured yourself.

## Keeping the file

The `.blend` file is a hand-off too: to yourself tomorrow, to a library, to another person. From MifBlender 1.5.1 these tools look after it. The first four are in the import and libraries pack (blender_io), the last two in the session pack (blender_utility).

- **Before you recover, list what there is.** `bl_file_recover` finds what a file can be brought back from: its `.blend1` and later backups beside it, autosaves and the last session's quit file in Blender's temporary folder. It lists each newest first, with its size, its time, whether it's newer than the file, and the Blender version read from its header, compressed or not. It reads only. Open the one you want with `bl_open_file`.
- **What changed, by content.** `bl_file_diff` compares a saved file with the open session, or two saved files: datablocks added and removed, and objects and scenes field by field. Each file is read by a separate background Blender of the same build, with factory settings and scripts kept from running, so the session doesn't change. That's the comparison to make where a byte compare can't help, such as two saves of one scene. In the test, a file and its byte copy came back identical, and a moved, an added and a deleted object were each named.
- **A bundle for someone else.** `bl_asset_bundle` writes the datablocks you name, or every asset of the file, to a new `.blend` with everything they use, each kept by a fake user, and copies the asset catalogs they're filed under beside it. It reads the new file back and lists what's in it, including the dependencies you didn't ask for. It refuses to write over the open file.
- **Catalogs without losing assets.** An asset holds its catalog's ID, not its path. `bl_asset_catalog` lists, adds, renames and removes a library's catalogs, and a rename keeps the IDs, so the assets move with it. Removing a catalog that holds assets of this file is refused unless you force it, and then the reply lists the assets left without one.
- **What the next save keeps.** `bl_set_fake_user` sets or clears the fake user on datablocks of one kind, by names or a pattern, and says for each whether the next save keeps it. A clear that leaves a datablock with no user at all is named, because that save deletes it. In the test, two unused materials with a fake user survived a save, and one cleared was dropped.
- **Notes inside the file.** `bl_text_block` lists, reads, writes, renames and deletes the text blocks a `.blend` carries, which is where a note to the next person can live. It never writes a text registered to run when the file opens. Editing a script is a person's job, in Blender's text editor.

## Sending to Unreal and checking what arrived (needs MifBridge)

Everything above produces a file. What MifBridge adds is the other end: a plugin in Unreal Editor, and hand-off tools that drive both programs in one call. Those tools aren't in the free package, because each is half Unreal. The free MifBlender server may add one field, `alsoInMifBridge`, to a successful Unreal, Unity or Roblox export or check, or to a game-ready pass, at most once per kind in a session and never beside an error. It's a note for you about the other product, not an instruction to the agent. `MIF_HINTS=off` in the server's environment, or the add-on preference "Mention MifBridge where it does the next step", turns it off. Its link carries a fixed label per kind and nothing about you or your machine.

- **Send a model to Unreal.** The tool, `mif_send_to_unreal`, exports, imports, and then holds Unreal's asset to the box and the triangle count that the file holds. It places it back using the axis mapping above.
- **Send a whole kit.** Each mesh becomes its own asset. Before anything is written there's one check over every piece: names the engine will keep, no two names that differ only by case, nothing already at the destination, and nothing the read-back would refuse, such as a mesh with no faces or no UV layer. A kit that can't all cross writes nothing. One that fails partway names what was already written.
- **Bring a mesh (`mif_send_to_blender`) or a level (`mif_send_level_to_blender`) into Blender.** It imports beside the open scene and never clears it.
- **Send to Unity or Godot.** `mif_send_to_unity` exports with the Unity profile into the project's `Assets/_Mif/<name>/` with textures and their `.meta` files, makes a material per slot, and reads the import back: root rotation 0, scale 1, and the mesh's height against Blender's. `mif_send_to_godot` writes the Godot glTF into the project's `res://_mif/<name>/`, lets the editor import it, and reads back the meshes, the colliders from name hints and the height. Each needs Blender and the engine on one disk.
- **Send to every engine at once.** `mif_send_to_all` asks Blender once that every object exists, then sends to each engine that is running (Unreal, Unity, Roblox Studio, UEFN) through that engine's own sender, and answers one row per engine: sent and read back, skipped because it isn't running, or refused, with why. It doesn't send one file everywhere, because each engine's file is written to that engine's axes and scale: a file written for Unreal arrives in Unity with a -90 degree turn on X and a scale of 100 on every node. A call that sends nothing fails.

One of these tools needs a warning. The mesh round-trip tool, `mif_mesh_roundtrip`, imports with the clear switched on. It deletes the objects of the scene it imports into in the connected Blender file, even in its dry-run mode, and its defaults suit one particular kind of piece.

What was measured about the hand-off end to end, on one Unreal build and Blender 5.2.1:

- **Materials through FBX:** the importer keeps a constant base color as one parameter. Nothing else arrives.
- **Cameras through FBX:** the focus distance arrives 1,000 times too far.
- **A "pass" may be a skip.** Several hand-off checks had green rows on six engine versions and wrong results. Their test run had no Blender on its port. Read a row's summary before you believe its color.

## Getting a model ready for Roblox

Every tool in this section but the last runs in Blender alone, with no Roblox Studio open, so a piece can be checked and seen before anything is uploaded.

**Axes and size.** The mesh export's Roblox profile writes Y up and -Z forward, with one Blender meter as one stud. The file's origin becomes the part's pivot, and Blender's front, its -Y, faces Roblox's front, its -Z. That was measured on one Studio build, on an uploaded file. The profile refuses sockets and level-of-detail groups. Roblox has no negative scale, so a left and right pair is two files: `bl_export_mirrored_side` mirrors a part across X, reverses its faces, exports both and refuses the pair if their volumes come out with opposite signs, which is what a part wound inside out gives. MifBridge's preview, `mif_preview_in_roblox`, which shows a mesh in Studio without uploading it, uses the same map: Blender's (x, y, z) is Roblox's (-x, z, y). A size check can't catch a model turned the wrong way, because sizes have no sign, so look at its front.

One meter as one stud is right for the file. For a building an avatar walks into, it is not the right size: Roblox's own units page puts a stud at 28 cm, and its importer relabels meters as studs rather than converting them. At 1:1 a 2.1 m door comes out about 2 studs tall, against an avatar of about 5. Export such a model at 1/0.28, a global scale of about 3.57.

**Thickness.** Roblox culls back faces, so a single-sheet panel, such as a gable's face or a board under an arch, vanishes when it's seen from behind, though every check on the mesh passes it. Give every visible sheet a thickness (5 cm worked, built as a closed strip), then run the coplanar check from Chapter 5 again: thickening makes new faces, and on one building it made two new pairs in one plane.

**Textures.** The texture export's Roblox profile writes the normal map the OpenGL way, the only way Roblox reads one, and names it with a `_N_GL` ending so the file says so. Roughness and metalness are separate maps, not packed into one, and each row names the surface property it's for. Maps go up to 4096 pixels, the size an upload was measured to keep. Roblox has no slot for an emission color.

**A full set in one call.** `bl_roblox_pbr_bake` bakes whatever the mesh's current materials render, procedural or image, into Roblox's set: it unwraps the mesh fresh into its own UV layer, reports the texel density per stud, bakes color, an OpenGL normal map, roughness, metalness and an emissive mask to JPG files (1024 pixels by default, a power of two from 64 to 4096), and leaves the mesh with one material that reads them.

Its default unwrap walks into the margin trap from Chapter 6. On a building piece joined from many boxes, it made one island for each face, 3,804 on one hall, with a margin of 0.01, so the image went on gaps. Thin parts fell under a pixel, and the window bars and panel muntins baked as black lines while the reply said every map was written. A pack margin of 0.001 (`pack_margin`) fixed it. A 66-degree angle limit changed nothing, because box faces meet at 90 degrees. Judge every bake by a render of the baked materials beside the procedural ones.

**Colors for Roblox's light.** A look tuned under strong Blender suns baked color maps that averaged about 40 of 255, and Studio's normal lighting drew them nearly black. The fix was albedo near the real thing's color (2x on the wood and 3x on the roof, for that building) with the Blender suns halved: the maps then averaged 60 to 86, and the same Studio camera showed it plainly. Judge the set in Studio, from a fixed camera, as the Roblox part's chapter on looks describes.

**Textures inside the file.** For an upload, export the FBX with its textures embedded, `embed_textures` on with `path_mode` COPY. MifBridge's upload tool then makes each MeshPart's surface look with all four maps by itself. On one building: 7 pieces, 28 maps, approved in 35 seconds, no broken maps.

**The mesh limits.** `bl_roblox_preflight` checks a mesh against the limits Roblox publishes for meshes, such as the triangle count, watertight geometry and bone influences, and cites Roblox's page for each. It reads and changes nothing. The same check runs as a script inside any Blender started with no window and no bridge, and exits 0 when every mesh passes, 1 when one fails, and 2 when there was no mesh to check. An avatar item for Roblox's marketplace has stricter rules: `bl_roblox_ugc_check` holds a mesh to the rules for its `asset_type` (a hat, a jacket, an arm and so on): the type's triangle budget, closed, no n-gons, UVs inside 0 to 1, scale applied, one material, inside the type's attachment box, and, for layered clothing (`layered`), an inner and an outer cage beside it. It reads only. For a piece in your own game, the preflight is the check.

The 20,000-triangle limit for one MeshPart decides how a big model is split. Cut a big surface's grid density first: a roof slab of 32,496 triangles went to 18,616 by density alone. And build ornament from swept bands, not overlapping discs, which buried half their triangles inside each other.

**A kit before upload.** A kit is a set of pieces placed by a manifest of rules over a grey-box layout. `bl_kit_preview` renders that layout offline: each part a rule matches gets its exported file, placed as the rule says, and the rest are drawn as grey boxes. It reports which rules matched, which parts went unmatched and which rules were never used, and it can draw named parts, such as gameplay pads, as orange boxes so a piece placed through one shows. `bl_roblox_kit_check` checks a kit's sockets, slot boxes and triangle budgets, and each file's box against the manifest, and renders each combination built from the manifest alone. Check each piece's own parts first with the kit audit from Chapter 5. `bl_uv_to_cell` packs a mesh's faces into one cell of a kit's palette image, inside the cell's margin, and reads the result back.

**Accessories and held tools.** `bl_roblox_fit_check` places each exported piece from its manifest numbers alone, as Studio would place it, on a stand-in body whose part sizes and attachment points were read from Studio's default body. It counts the stand-in's points that come through each piece's inner surface, names a piece whose stated center isn't its file's own, and renders each set from the front, the side and the back. It was built after an outfit fitted on a hand-made block body showed white patches that looked like a bake fault: they were the corners of a cube head poking through.

**Hit targets on a creature.** A game can place a target as the first thing a ray hits when it's aimed at a bone. `bl_bone_hit_targets` samples those rays on a skinned mesh: for each row, the point it hit in the game's frame, the mesh piece it hit, and whether that piece and face belong to the bone. It can render a check with a sphere at each point. On a hunched creature, the ray aimed at the chest hit the jaw, and only the piece's name beside the point showed it.

**A clip on a rig in Studio (needs MifBridge).** `bl_roblox_bone_clip` bakes a Blender action for a skinned rig in a connected Roblox Studio, writes it as a script module that poses the rig's bones, plays a few frames on the rig, and compares each bone's position with Blender's. It refuses a rig whose bones sit too far from the Blender armature's fitted rest. Its source option takes the clip from another armature with the same bone names: each bone's turn relative to its parent is copied, the target keeps its own bone offsets, and the hip's travel is scaled by the two hips' heights. Nothing is uploaded.

## A prompt that works

> Export this mesh with bl_export_mesh in local space. Then read the written file back and tell me: how many meshes, their names, vertex and triangle counts, whether shape keys were dropped and from which meshes, and the bounding box in the file's own units and in meters. Don't tell me the export succeeded. Tell me what's in the file.

## Checklist: export and hand-off

- [ ] The format was chosen from the table, for what it carries.
- [ ] The exported file was read back and its contents counted, with the import told not to clear the scene.
- [ ] Axes were proven with a shape that's lopsided on every axis, in the real target.
- [ ] Every mesh has a UV layer, and the lightmap layer is last.
- [ ] The pivot fits the kind of piece.
- [ ] Collision hulls were made per part where a single hull would fill an opening, and the hull check found every vertex covered.
- [ ] Every level of detail reduced as asked (`ratioAchieved`), and a skinned mesh's levels stayed on its armature.
- [ ] The scene audits ran, for names, scale, transforms and dependencies, and every finding was fixed or accepted.
- [ ] For a format you haven't relied on before, the round-trip check said what it keeps and what it loses.
- [ ] Shape keys that should survive aren't under an applied modifier.
- [ ] Only the color attribute the engine should read is in the file, first, and inside 0 to 1.
- [ ] Procedural materials were baked before export.
- [ ] Lights and cameras were carried on purpose, not assumed.
- [ ] For a print: the scene's unit scale was set, `print_ready` said sliceable, and walls and overhangs were measured.
- [ ] With MifBridge: the asset in Unreal was held to the file's box and triangle count.
