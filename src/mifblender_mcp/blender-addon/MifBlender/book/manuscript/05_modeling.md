# Chapter 5. Modeling

## What you'll be able to do after this chapter

- Tell, before you start, whether a modeling job is one an agent does well.
- Read a mesh correctly: base mesh, evaluated mesh and instances.
- Cut with booleans and round with bevels without leaving debris or a mesh that passes through itself.
- Hold every mesh to a "game ready" check and work its fixes in the right order.
- Work on part of a mesh by index, and know which edits change the indices.
- Place, mirror and rescale objects by measurement, and edit curves in meters.

Everything in this chapter uses MifBlender only.

## What an agent models well

One split predicts the quality of agent modeling better than anything else.

**Hard-surface work with dimensions that can be checked comes out well.** Decks, pipes, cladding, fittings, vehicle bodywork once it has a proper cage, anything with a profile, a count or a measurement. There is a right answer, and a tool can verify it.

**Organic, art-directed work comes out badly unless someone looks.** Terrain shapes, plants, anything judged by eye. An agent can't see its own output without rendering it and looking, and under pressure it skips the look.

So for organic subjects: render and look before anyone says anything about quality, and state the bar up front so that a miss is visible and not arguable. Prefer subjects whose correctness is structural, such as real equipment dimensions, over subjects that need taste. And when a job can be scaled down to one test piece first, do that.

## Three meshes in one object

Most wrong numbers in a modeling session come from reading the wrong one of three things.

![Three boxes: the base mesh you edit, the evaluated mesh after modifiers that renders and exports, and instances drawn on top that are in neither mesh, with the reads that see each.](../assets/diagrams/10_base_and_evaluated.svg)

*Figure: Base mesh, evaluated mesh and instances. Ask which one a number came from.*

- **The base mesh** is the vertices you edit.
- **The evaluated mesh** is the base mesh after modifiers, shape keys and any rig. It's what renders and exports.
- **Instances** are copies drawn by geometry nodes or particles. They're in neither mesh.

The reads follow this split. The mesh statistics tool, `bl_mesh_stats`, reports the base mesh at the top, and the evaluated result in its own block, which is empty when there are no modifiers and no shape keys. Read the evaluated block when it's there, and the base otherwise. The vertex read, `bl_vertex_info`, gives each vertex twice: `co` in the object's own space and `world` in world space. With the evaluated switch on, its indices are the modifier result's own and don't match the base mesh.

Blender's own size property isn't a safe measurement of the evaluated mesh on every build. For a modifier stack that evaluates to no vertices it reads the base mesh's box on Blender 4.2.17 and later, and with a subdivision modifier last in the stack it reads the cage on 5.0.1 and 5.2.1. The evaluated vertices read the right size on all five tested builds, which is what the object report, `bl_object_info`, now measures.

Every evaluated read is blind to instances. In one measurement, a ray cast against the object's own evaluated mesh, a closest-point query (`bl_closest_point_on_mesh`), an overlap test (`bl_objects_overlap`) and the placement audit (`bl_audit_placement`) all looked straight through a set of instanced cubes, while a ray cast against the whole scene hit them. Converting such an object to a mesh in place destroys geometry-nodes instances and particle systems, so the convert tool, `bl_convert_object`, now refuses unless you tell it to keep the original or to drop them.

> **What goes wrong: eleven parts that "touched nothing"**
>
> A check for floating parts fed each vertex's `co` to a world-space query. For any object whose origin isn't at the world origin, that asks about a point near the world origin and not about the vertex. The call succeeded. The check reported 11 parts as touching nothing within 50 millimeters. Re-run with `world`, four of them were 1.6 to 9.5 millimeters from the panel they sat on, and two weren't floating at all.
>
> The wrong answer looked like a finding, not an error, so it cost a round of fixes before anything contradicted it.
>
> **The habit:** use `world` for anything spatial. `co` is only right for an object whose origin sits at the world origin.

## Building blocks: primitives and modifiers

Most hard-surface models start as primitives with a modifier stack. Three facts about the stack:

- **Settings are named per modifier type**: a short curated list for each type, or any writable property of the modifier by its Blender identifier. A refusal lists the names that type accepts. On the modifier tools the object goes in `object_name` and the modifier's own name in `modifier`.
- **Blender can decline a reorder without an error.** Its own move operator doesn't raise when it won't move a modifier: one kind measured stayed above another when asked to go to the bottom. `bl_set_modifier` reads the stack before and after, and refuses a move Blender declined. Read the stack back all the same (`bl_list_modifiers`).
- **No modifier can be applied into a mesh that has shape keys.** Blender refuses, on all five tested builds. The ways through are to capture the result as a new shape key, or to apply the shape keys first.

**Primitive kinds are one word.** `bl_create_primitive` takes its shape in `kind`, spelled `uvsphere` or `icosphere`. Updated versions also read `uv_sphere` or `UV_SPHERE` that way and say so in `kindReadAs`; earlier ones refuse them.

**Spellings the edit tools hold to.** The selection tool's `component_type` is VERTEX, EDGE or FACE, not VERT. The delete tool's `elements` is VERTS, EDGES, FACES or ONLY_FACES, not VERTICES. Writing a whole mesh from a file (`bl_set_mesh_vertices` with `file`) takes no `space`, because the file says its own; `space` goes with `vertices`. 22 calls in one user's error report sent both. Chapter 4 has the habit that prevents all three: describe the tool first.

**Audit the order, and measure the cost.** From MifBlender 1.5.1, two tools read a stack without changing it.

- **`bl_modifier_order_audit` finds orders that change the result.** A Hook, Mesh Deform, Surface Deform or Laplacian Deform below a modifier that makes geometry acts on the new mesh, not the cage: a hook on one corner of a cube below a level-1 Subdivision Surface moved 1 vertex of 26, and 25 of them when it was moved above. A Triangulate above a subdivision changes the topology: a cube came out at 38 vertices at level 1, not 26. A cloth or soft body above the deform it should follow breaks. An Armature or Lattice below a subdivision deforms every generated vertex, which works and costs time. A Weighted Normal above a modifier that changes the topology loses its work: on Blender 5.2.1 a Subdivision Surface below it left the mesh with no custom normals, where 3.6.23 to 5.0.1 interpolate them. Each finding names the move that fixes it, and a modifier switched off in both the viewport and the render is skipped. Load the asset audits pack (blender_asset_audits in `MIF_TOOL_PACKS`) to get it.
- **`bl_modifier_cost` says what each modifier adds and costs.** It copies the object, turns the copy's modifiers on one at a time from the top, and counts and times each step. The object itself is never written. The counts are exact: a cube under Subdivision Surface level 2 was 98 vertices and 96 faces, and an Array of 3 under that 294 and 288. The milliseconds are this machine's, so compare steps within one reply, not across machines. A modifier hidden in the viewport is listed and not measured, unless you ask for it. It's in the mesh operations pack (blender_mesh_ops).

Two small shape traps. A subdivided cylinder comes out scalloped, with a ridge for every original column, at 16 sides and at 32. A sphere stretched to length subdivides smooth. And a box given a size of zero on one axis becomes a single flat face that still carries a material. It's invisible edge-on and flickers against whatever it lies on.

**Measured geometry goes in as data.** When a part is measured rather than modeled, such as a roof slab read off a reference or a profile read off a drawing, build it with `bl_create_mesh`: vertices and faces from the script, a list of material slots, and a material index for each face. A roof's tiles, its underside and its fascia can then be one mesh with three materials.

Before computing a mesh in a script, look for the tool that builds it: a lathe, an outline, a curve with a bevel, a modifier, a remesh. A furry ear's layer was computed vertex by vertex for a whole day and read as stiff slabs every round. Made with Blender's own curve, modifier and remesh tools, the same layer was the first version its owner called a step up. Hand-built geometry is for what Blender can't express.

Three things to read on `bl_create_mesh`. Its faces are flat unless `smooth` is true, whatever modifier the object carries; `bl_set_shading` with `smooth` and `auto_smooth_angle`, in degrees, shades it smooth and keeps the creases. Every closed loose part is checked by signed volume, and `insideOutParts` lists the ones that face in; `recalc_normals` turns them out, and leaves open parts as they were wound. And a big mesh goes in through `file`, a .json or an .npz: a plain .npz of vertices and faces carries no UVs, so unwrap the result, while the file `bl_read_mesh_data` writes carries its UV layers.

**Rebuilding and reshaping in place.** A part changed round after round is changed in one of two ways.

- **New faces: rebuild.** `bl_create_mesh` with the same `name` and `replace_data` true swaps the mesh and keeps the object: its modifiers, parent, constraints, collections, transform and material slots. Vertex groups and shape keys carry over only when the vertex count is unchanged, and the reply lists what was dropped. Nothing else carries over, and the reply doesn't say so: a color attribute a material reads is gone, and the part renders flat. Put such attributes back after every rebuild: `bl_transfer_mesh_data` with `data` COLOR copies them from the old mesh or the surface the part sits on. A linked duplicate keeps the old mesh, and `oldMeshKeptBecause` says so: `bl_remap_datablock` with `kind` MESH, `source` the old mesh, `target` the new one and `remove` true moves every user across in one call. Renaming one of the copies renames the mesh they share too, because `bl_rename_object` renames the data with the object unless `rename_data` is false.
- **Same faces: move the vertices.** `bl_read_mesh_data` writes the mesh to a .json or .npz (in the .npz, faces are `faceSizes` plus one flat `faceIndices` list, not a `faces` key), a script moves the vertices, and `bl_set_mesh_vertices` with `file` writes them back in vertex order. The object, its modifiers, groups, UVs and materials stay. It refuses a file of another topology, down to the corners of each face. Send it with `dry_run` first: `moved` 0 proves the live mesh is the one you read. After the write, read `moved` against what the script meant to move, and `readBackMaxError`. Keep each round's file, and any round can be put back with the same call.

Four habits for geometry built from formulas, each learned on one building:

- **Put grid vertices on every fold.** A surface made as the lower of two height functions on a regular grid folds across grid cells and comes out jagged along the crease. Move one row of vertices onto the crease, and use the same row index in every column. When the fold sat on row 11 in one column and row 12 in the next, the quads between them straddled it, and the surface cut through the bar that sat on the fold. A bar along a fold takes its lower edges from the two surfaces it sits on, not a flat bottom, or it floats over both. The game-ready check passed every version of this. Only a close render showed it.
- **Run a smooth curve through measured points.** Straight segments between points read off a reference made a row of arches look angular and turned a porch arch into a triangle. A monotone cubic through the same points read as an arch. Read the points densely: a second reading, every 0.25 m on a 3x zoom, changed the porch curve's character entirely. And before rendering a curve that has to meet a surface, tabulate one against the other. A curve picked by feel stood off its roof like a beam, twice.
- **Model depth as layers, not outlines.** Detail built as one extruded outline on one plane reads as a flat cut-out, however accurate the outline. Depth comes from layers set back from each other: stepped boards, a panel recessed behind its frame, battens over planks, raised bosses on carving. Judge it under a key light that rakes across the surface. On one building this was the largest gap between the model and its references.
- **End trim where its surface ends.** Trim built from separate strips ends wherever its loop ends, and near a swept corner those ends stand proud of the surface. Run it the whole way round, or stop it where the surface it follows still exists. A part that is open at the back, such as a boss on a wall, must not keep the missing cap's center vertex. The game-ready check reports that vertex as loose geometry.

**Ornament is swept, not beaded.** Scrolls built as chains of beads read as outlines, because every bead catches its own highlight, and cutting beads to save triangles turned the scrolls into rings. Swept bands with a recessed eye read as scrolls, and cost fewer triangles than discs that overlap: on one building, half the triangles of the overlapping discs were buried inside each other.

**Modifier calls say more than they used to.** In `bl_add_modifier` the object goes in `object_name`, and `modifier` is the new modifier's own name (the type in title case when you leave it out); a `modifier` that isn't a string is refused. The reply carries the evaluated mesh's bounds before and after (`boundsBefore`, `boundsAfter`, `boundsRatio`) and a `boundsWarning` when the diagonal grew past twice or shrank below half: a Displace of strength 10 on a 2 m cube grew it 3.89 times. Array, Screw and Mirror grow by design and answer `boundsNote` instead. A Subdivision Surface estimates the faces it will evaluate to (about 1 KB a face) and is refused past `memory_budget_gb` or the memory free less a reserve, with `memoryEstimate` and `processMemoryGB` in the reply. Level 1 on a 204 thousand quad sculpt once took a 6 GB worker past its watchdog. To put one modifier, or a whole stack, on several objects, send `copy_from` {object, modifier} (or `all` true) with `to` [objects] and no `object_name`, `type` or `settings`: every writable setting is copied in the source's order.

`bl_add_hook` puts a new hook first on every build, because Blender 5.2 added it above an existing Subdivision Surface and the move from the end sent the subdivision up.

## Booleans

A boolean (`bl_boolean_op`) is the fastest way to cut a window, and the easiest way to wreck a mesh without an error. Give every boolean the cleanup option.

**The solver's names differ by version.** Blender 3.6.23, 4.2.17 and 4.4.0 offer a fast and an exact solver. On 5.0.1 the fast one was renamed and a third was added. A hardcoded name from one version raises on another. The tool reads the names from the running build.

**The exact solver can keep parts of the cutter.** A difference cut correctly and then kept the part of the cutter that lay entirely outside the target, welded in and wearing the target's material. The call reported success.

There's an exact test for it. A difference can only remove material. So no vertex can end up outside the box the target had before the cut. Read the bounds before, read them after, and anything outside came from the cutter.

**The cutter must pass all the way through.** A cutter that stops inside a closed shell doesn't make a hole. It carves a recess, and the recess's back wall becomes new surface in the target's material. On one vehicle, 63% of a door window was filled by a flat plane exactly at the depth where the cutter ended. It read as tinted glass for weeks. The bounds test can't see this one: the wall is well inside the body. Make the cutter span past the target on both sides, and confirm by firing rays through the opening.

![Three cross-sections: a cutter that stops inside a shell and leaves its back wall behind, a cutter that passes through both walls, and the bounds check that finds cutter debris outside the target.](../assets/diagrams/11_cutter_passes_through.svg)

*Figure: Two boolean failures that answer `ok`, and the checks that find them.*

**The input must not pass through itself.** Four wall boxes that overlapped at the corners were joined into one object and then cut. The result had 14 vertices where four boxes have 32. Two walls were effectively gone. The bounding box was still exactly right. Rays fired from inside the room passed straight through two sides while every size check passed. With the walls made to meet and not overlap, the same cut gave the expected result.

A bounding box can't detect that kind of damage. Geometry assembled this way needs a test that probes the solid: a ray cast, a volume, an enclosure test.

**Don't expect the cut to be tidied by a dissolve.** After an exact cut with plain boxes, a limited dissolve merged no faces: the solver had already left the fewest faces the outline allows. The many-sided faces around a hole are there because a Blender face can't have a hole in it. The cleanup option splits them into quads and leaves the triangle count unchanged.

## Bevels

Finish hard-surface props with the finishing option of the bevel tool, `bl_bevel_edges`. It bevels the edges that are sharp enough to need it, hardens the normals, and leaves the flat faces shading flat.

Two things to read in every bevel reply:

- **The width that was applied.** With its overlap clamp on, which is the tool's default, Blender caps a bevel at a limit, and above that limit the result is identical whatever width you ask for.
- **Whether the mesh now passes through itself.** Once the width reaches the size of the feature, a bevel can push faces through each other. Blender's clamp stops that on 3.6.23 and 4.2.17. It doesn't on 4.4.0, 5.0.1 or 5.2.1. The reply counts the face pairs that cross.

**A custom bevel profile is given as points.** From MifBlender 1.5.1, `bl_edit_curve_profile` shapes the custom profile of a Bevel modifier, or of a curve's or text's bevel, from points with handles, and reads it back sampled along its length. There is no preset to ask for: setting a profile's preset from Python changes its label and not one point, because Blender applies a preset only from its panel. A curve has no profile until its bevel mode is the profile mode, so its first edit has to switch it on (`use`). The reply says whether the evaluated mesh changed.

> **What goes wrong: bevels can't become bodywork**
>
> A vehicle was box-modeled with heavy bevels. It plateaued at "reads as the right object" and couldn't get further, at 39,630 triangles with 25-millimeter bevels. A bevel makes facets: a chain of flat strips. A car body is a surface that curves everywhere. More segments only make smaller facets.
>
> What got there was a subdivision cage. A cage is not the shape. It's a control mesh whose smoothed result is the shape, and smoothing pulls the surface inside the cage at every outward corner. So the cage is modeled baggy and simple, and the smoothing shrinks it onto the form. A sharp line is made by a second loop placed close to the first, and the distance between them is the radius: 5 millimeters apart is a pressed crease, 25 is a body radius.
>
> Four rules came out of it. Every face a quad. No booleans into a cage; cut openings with loops and delete the faces inside. End loops cleanly, and keep the points where many edges meet in flat areas. Let the edges follow the form and not the world's axes.
>
> **The habit:** subdivide what is pressed and bevel what is fabricated. And judge a curved surface by its highlights under a reflective material, not by its outline.

## Working on part of a mesh

Most edits start from a set of elements already in hand: these faces, their outline, the same faces on the other side. From MifBlender 1.5.1, the selection pack answers those sets as indices. Load it (blender_selection in `MIF_TOOL_PACKS`), with the mesh operations pack (blender_mesh_ops) and the mesh measures pack (blender_mesh_measure) for the edits and measures below.

**The finders select nothing.** `bl_select_linked` (each seed's island, with the walk over faces stopped at seams, sharp edges, material changes or UV splits), `bl_select_similar` (elements like the ones given, by one measure such as face area, edge length, normal or the same plane), `bl_select_grow_shrink` (rings of neighbors), `bl_select_boundary_loop` (a region's outline, as ordered loops with their length), `bl_select_shortest_path`, `bl_select_mirror`, `bl_select_by_vertex_group`, `bl_select_random` and `bl_select_by_attribute` each take indices or a rule and answer indices. They write nothing and leave Blender's own selection as it was. The indices are the base mesh's, which are the ones the tools that write take: hand the answer to a material assignment, a delete or a seam.

So "find the faces like this one, then delete them" is two calls. An agent that reports something as "selected" after a finder has misread the reply.

Four replies are worth reading closely:

- **A twin that isn't there.** `bl_select_mirror` works in the object's own space and names every element that has no twin within its tolerance. An unmatched element means the mesh isn't symmetric there. Find that out before you mirror weights, shape keys or UVs across it.
- **A path across islands.** `bl_select_shortest_path` answers `found` false when the two ends are on separate islands. Ties go to the lower index, so the same mesh gives the same path every time, and its edges hand straight to the seam tool.
- **A random share is exact.** `bl_select_random` draws exactly the ratio times the pool, with Python's seeded sampler, so a seed gives the same indices on every build. It's a scatter you can repeat.
- **A group a modifier fills isn't seen.** `bl_select_by_vertex_group` reads the weights stored on the mesh's vertices, so a group that a modifier writes is empty to it until the modifier is applied. By default any assigned vertex counts, a weight of 0 included, as Blender's own Select does.

**Hidden isn't deleted.** `bl_hide_mesh_elements` hides vertices, edges or faces in edit and sculpt mode only, by index, by sculpt face set or by sculpt mask. Renders and exports still draw them. In the test, a grid with one face hidden still wrote all 32 of its triangles to an STL file. Hide parts to keep them out of reach while you edit or sculpt. Delete what mustn't ship.

**Two writers change the indices.** `bl_duplicate_mesh_elements` copies elements into the same mesh at a world offset, and answers the copy's indices, which come after the mesh's own. `bl_sort_mesh_elements` reorders vertices, edges or faces along an axis, by distance, by material, at random or reversed, and UVs, weights and shape keys travel with their elements. Sort for an engine that reads vertex order, a build effect that follows face order, or a file that compares cleanly. After a sort, every index an earlier call gave is stale. Find the set again.

**Replacing a region.** Delete the region's faces, join the new part in with `bl_join_objects`, then `bl_join_boundary_loops` bridges, fuses or sews the two open loops. `match` RESAMPLE splits the shorter loop's edges until the counts agree, and a loop can be picked by `{index}` from `bl_mesh_quality`'s `boundary_loops`.

### Edits by index

**Four edits from Blender's Face and Edge menus.** `bl_poke_faces` puts a vertex at each face's center and fans it to the corners: a cube poked whole is 14 vertices, 36 edges and 24 faces. `bl_rotate_edges` turns an edge between two faces to the other diagonal, with every count unchanged. `bl_beautify_faces` turns the edges of a triangulated region toward more even triangles. Its angle method turns an edge only where the surface across it folds less, so on a flat region it turns nothing: in the test, a flat pair of slivers went from a smallest angle of 5.7 degrees to 11.4 under the default method, and didn't change under the angle method. `bl_make_faces_planar` moves the corners of warped faces onto their planes, and reports how far the worst corner stood off, before and after. The last two answer `changed` false and write nothing when there was nothing to do.

**Four edits on vertices.**

- **`bl_bevel_vertices` cuts corners off.** Read which distance the offset is. By default it's the distance along each edge: a 2-unit cube's corner cut at 0.5 became a triangle 0.5 along each of its three edges. Measured as a depth from the old corner instead, the same 0.5 landed the cut 0.866 along each edge. `bl_bevel_edges` is the one that rounds edges.
- **`bl_slide_vertices` slides along the mesh's own edges**, by a share of each edge's length, toward a direction or a named neighbor. Every rail is read before anything moves, so two neighbors slid at each other by half meet in the middle. A vertex with no edge leading the way stays, and the reply names it.
- **`bl_randomize_vertices` jitters by seed.** The same seed on the same mesh gives the same positions. Its draw is the tool's own, so its numbers differ from Blender's Randomize operator for the same seed.
- **`bl_flatten_vertices` puts chosen vertices onto one plane**, their best fit in world space or one with a normal you give, and reports their distance off it before and after. `bl_make_faces_planar` flattens each face onto its own plane. This flattens a whole region onto one.

**Snapping can merge vertices.** `bl_snap_vertices_to_grid` rounds vertices to a grid step per axis, in the mesh's own space or in world space. Two vertices can land on one point, and the reply counts them: in the test, six vertices on a 0.1 grid moved five and put two on one point. Weld them afterward, with `bl_merge_vertices` or the cleanup tool's merge.

**A knife that deletes nothing.** `bl_mesh_intersect` cuts the line where a mesh's faces cross into both of them and keeps every side. By default the cut is welded into one connected surface. Blender's own default keeps each side's cut vertices apart, and the tool does that if you ask. To cut two objects into each other, join them into one mesh first. When a side has to go, that's `bl_boolean_op`. A mesh where nothing crosses answers `changed` false and isn't written.

None of these edits works on a mesh with shape keys. Each refuses one, because the keys would pull the base back.

### Measuring a mesh

A measure written onto the mesh can be found again by value, and read by a material or a node group.

- **`bl_mesh_measure_attribute` writes one measure per element**: the edges at each vertex, the sides of each face, edge length, face area, the angle across each edge (positive convex, negative concave), mean or Gaussian curvature, or the distance along the surface from seed vertices. A closed mesh's angle defects add up to 2π times its Euler characteristic whatever its shape, and on an icosphere they added up to 4π. That's a check on the measure itself.
- **`bl_select_by_attribute` finds elements by value.** After a measure, a vertex with other than 4 edges is a pole, and an edge angle under -45 degrees is a concave edge. An edge or face matches when every one of its vertices does.
- **`bl_island_ids_attribute` numbers the connected pieces** into an integer attribute, in the order of each piece's lowest index, so the same mesh always numbers the same way. A geometry-nodes Named Attribute or a shader Attribute node reads it by name: a color per piece.
- **`bl_mesh_diff` compares two meshes.** With equal vertex counts it matches vertices by index and gives each one's move. Always, it measures the nearest-point distance both ways. A cube with one corner raised 0.5 came back as 1 vertex moved 0.5. Compare in the meshes' own space unless the placement is the question: a cube moved 3 along X was identical in its own space and 8 vertices moved in world space.

**Faces sealed inside a solid.** `bl_remove_interior_faces` deletes the faces that no ray from outside reaches, with the edges and vertices only they used. Run it with `dry_run` first, which counts them. In the test, a box sealed inside a box lost its 6 inner faces, 8 vertices and 12 edges. With the outer box's lid opened, only the inner box's floor stayed hidden. It finds a face by sight, so a part left whole inside another, touching nothing, is found too. A face behind a gap no ray threads can read as hidden, and more rays find narrow gaps. Only the object's own faces block a ray.

The selection and mesh operation suites have a passing record on every tested build, 5.3.0 included.

**Three more mesh tools.** `bl_spin_mesh` takes `advance`, which turns a spin into a screw. `bl_set_texture_space` freezes, sets or copies the box that Generated coordinates use, and `bl_convex_decompose` cuts a closed mesh into convex pieces with a `UCX_` hull each. `bl_mesh_filter` takes `distance` (inflate by an exact distance) and `radius` (sphere to a given radius), and `bl_clean_mesh` takes `validate` (Blender's own mesh validation, reported) and `dedupe_slots` (for the two slots of one material a dedupe leaves).

**Finding elements by a description.** `bl_select_faces` takes the trait ENCLOSED (every edge shared by more than two faces: a wall left inside a solid) and `sides {min, max}`. `bl_select_edges` with the trait LOOSE lists isolated vertices.

**Small rules that save a call.** These come from builds that guessed and were refused. `bl_describe_op` now gives each accepted key its type, unit and default, and a node type's enum items; `paramsUndocumented` names the keys it can't describe.
- A modifier's name is `modifier`, and the new name in `bl_rename_object` is `to`; the old call that read `name` as the new name is refused.
- `bl_transform_object` turns about a `pivot` ("origin", "bounds" or a world point) and keeps it put (`pivotHeld` measures it). `bl_create_primitive` points +Z along `align_z` (with `align_up` for the roll), and `bl_aim_object` takes `direction`.
- `bl_object_info` reports world bounds from the evaluated vertices, their union over `objects`, and bounds in a part's own `frame`, so proportions compare across turned parts. `bl_ray_cast` casts in a `frame` too, so a tilted part is cast along its own length; hits stay world and add `frameLocation` and `frameNormal`.
- `bl_set_mesh_attribute` has UPSERT (create or write; the reply's `did` says which) and REMOVE, and reads values from a `.npy` or `.npz` file in one pass, where 350 thousand colors as JSON took minutes.
- `bl_set_shading` refuses an `auto_smooth_angle` that reads as radians (a value under 3.2 with a fractional part) unless `unit` says "rad" or "deg".
- `bl_join_objects` joins a whole `collection` or every name a `pattern` matches, keeps the target's modifier stack and names the sources' modifiers it drops, and answers `faceRanges`, each part's run of faces in the joined mesh. `visible: true` clears an inherited `hide_render`.
- `bl_duplicate_object` reads `rotation` in radians and `offset` in meters, keeps the turn it was asked for in a hidden collection, and says when a copy kept its source's `hide_render`.
- `bl_inset_faces` refuses an inset that folds a face over itself unless `allow_folds` is true. `bl_bisect_plane` fills a non-convex cap by triangulating inside its outline (`nonConvexCaps`).

## The game-ready check

Before an agent tells you a mesh is done, it runs `bl_mesh_quality` with the game-ready switch on, on every mesh it built. The check answers with reasons, and most reasons name their fix.

What it holds a mesh to, among other things:

- **A triangle budget by size.** With no budget given, the limit is 2,642 triangles for a small mesh (under a meter on its longest side), 7,780 for a medium one (up to 3 meters) and 36,014 for a large one. Those are the 90th percentile of a set of measured game meshes. Give a budget of your own inside the switch, `game_ready: {triangleBudget: N}`. Sent beside it, `triangleBudget` is refused as an unknown parameter.
- **No floating parts.** Small pieces that touch nothing. The rule works on groups of touching parts and scales with the mesh's size, after an earlier version missed two braces hanging 100 millimeters from a frame. A part meant to stand apart, such as a halo, takes `allowFloating` once you've looked.
- **No sliver faces.** A face can be far over the "zero area" limit and still be a needle.
- **Usable tangents.** Faces whose UVs collapse to a point would get nearly zero tangents in Unreal.
- **No wasted faces.** Faces no ray from outside reaches, buried under plates or pressed against another part, fail the check when they are half the triangles, and so do triangles that are 90% flat with no painted colors. The reason offers choices, not a fix.

Three rules for working the fixes:

1. **Re-run the check after each fix.** One fix can bring back a reason another fix cleared. A dissolve sent to reduce triangles brought back many-sided faces that a triangulate had just removed.
2. **Where a reason offers choices and no single fix, look, then pick.** Sent blindly against a budget nobody chose, the triangle fixes left a median of 31% of the triangles on a set of real meshes and took more than 1% of the surface from some of them.
3. **Read the counts, not only the concerns.** The check measures more than it complains about. Open edges, in particular, are never listed as a concern. A hole shows only as a count. And with no UV layer there's no UV verdict at all. To read the holes as data, turn on `boundary_loops`; its `bone` option measures each loop along a bone and is refused without it. Inside-out is judged on closed parts only. An open sheet, such as a decal, a card or a shell laid over a closed part, has no inside, so the check can't say it faces the wrong way. Blender draws both sides and the render looks right; an engine that culls back faces doesn't draw it. Compare such a sheet's normals with the side it's seen from.
4. **Re-run it after splitting a piece by material.** Splitting a joined ornament into one mesh per material can strand a part that touched only the other material. A medallion's back disc sat 8 cm in front of its panel, touching only its ring, and the ring went to the other mesh. The check flagged the disc as floating, in both copies of the ornament.

The check earns its place on hand-built work too. On one building of 114 meshes, built by script, it found four real defects that no render showed: a roof slab's side strips wound inward (528 edges), a mirrored board inside out, a box whose top sat below its bottom, and zero-height strips on two panels.

This check was pointed at the tools themselves. Of 119 direct outputs of MifBlender's own geometry tools, 52 failed it before those tools were fixed: a cylinder's and a cone's many-sided caps, every boolean, text and more. That's worth knowing for two reasons. The check is strict enough to fail a default cylinder. And a tool's output isn't game ready just because a tool made it.

**A part inside the joined mesh.** `bl_delete_mesh_elements` removes faces hidden inside one joined mesh. `occluded_by {self: true}` casts each face against the mesh's other loose parts, and `inside_of` deletes faces whose center and vertices lie inside a closed shell, by ray parity, so a face sunk deeper than a reach goes and a visible face near a neighbor stays. A joined low of a mech hid 42 percent of its triangles in its own parts.

**Character meshes.** `bl_mesh_quality` with `triangle_density` ranks a whole character's parts by rendered triangles (Subdivision at its render level) and flags a part far above the median. Each non-manifold edge comes back with its faces and location, and doubled faces are their own game-ready reason, with the delete call that removes them. It also counts zero-length edges, which Blender's QuadriFlow refuses. `bl_clean_mesh` triangulate with "ngons" splits only the n-gons, `fill_as` shapes what a hole fill adds, and triangulate never reuses an edge across a cap (it once turned 26 edges non-manifold on a capped mesh).

**Weld an import first, then reduce.** An imported mesh carries duplicate vertices along its seams, invisible in the viewport. On a 13,815-triangle glTF import, `bl_clean_mesh` with `merge_distance` 1e-6 removed 7,339 of 15,231 vertices and took 1,766 connected shells to 84. `bl_merge_vertices` welds only the `vertices` or `pairs` you list. `bl_decimate_mesh` COLLAPSE keeps a share of the faces (`ratio`) or solves for a count (`target_tris`), and answers what it did, `trisAfter` and `ratioAchieved` beside the ratio asked for, since a collapse can't hit a count exactly. `dry_run` previews it.

**Remeshing refuses by name.** A QuadriFlow that is cancelled, fails, or finishes and leaves the mesh as it was (Blender 3.6) is one refusal naming open edges, near-duplicate vertices and zero-area faces. `prepare` welds near-duplicates first, the DECIMATE fallback keeps a collapse only within `max_deviation`, and VOXEL takes `allow_open`, `keep_largest` and `target_faces` (the closest of a bracketed run is kept). Fine voxel remeshes leave edges under 1e-4 that QuadriFlow refuses; they are collapsed first (`zeroLengthEdgesCollapsed`), and QuadriFlow takes an open mesh with `preserve_boundary`, refusing a result with new holes unless `cap_holes` fills them or `allow_new_holes` keeps them. `exclude_group` cuts a vertex group's faces out before the solve so the budget goes to the rest (a flat underground cap had taken 28 percent of a stump's faces), and `boundary_cleanup` drops slivers on open edges and puts each rim loop on a best-fit plane.

## Contact, overlap and placement

"Do these two parts touch?" has three wrong answers and one right one.

- **Vertex-to-vertex distance is wrong.** A cylinder has vertices only at its two ends. A two-meter post has none in between, so a distance test against its side is off by hundreds of millimeters.
- **Any distance test misses solids that pass through each other.** Two boxes can overlap deeply while every vertex of each is far from the other's surface.
- **A bounding-box test says two objects touch when they don't.**
- **The overlap tool, `bl_objects_overlap`, is the right one**, with the closest-point tool, `bl_closest_point_on_mesh`, for near misses. One verdict from it needs a second look: "touching" means the surfaces meet and no shared volume was found, which is what two flat faces in one plane give. A shutter cut 3 centimeters into a window frame used to read "touching" too, because no vertex or face center of either part lay inside the other. Before it answers "touching" now, the tool samples a grid over the space the two boxes share, and that cut reads as intersecting. Two boxes flush face to face still read "touching".

Read `verdict` or `overlapping` in the overlap tool's reply; there's no `overlap` key, and a filter on one reads every pair as clean. Its inside test is ray parity, which has two blind spots. A prop standing in a room shell, whose faces look in, is inside the shell by parity. And an open mesh can disagree with its own normals, which the reply names in `windingWarning`; an open mesh needs no normals fix for that, so read its `boundary_loops` first.

**Where two meshes cross.** `bl_mesh_crossing_report` answers where, not only whether: the crossing as loops of world points, each with its length and how deep the deeper side reaches. `bl_push_out_of` pushes a mesh out of another to a clearance, 5 mm by default, with a dry run. A shell that sits close over another, hair on a scalp or a garment on a body, is checked with the first and fixed with the second. Two meshes apart answer `crossing` false, which is also what a call aimed at the wrong pair gives. Read `trianglePairsTested` with it, and run the check once on a pair you know crosses before trusting a clean answer.

The placement audit, `bl_audit_placement`, checks a whole scene for parts out of bounds, floating, sunken or overlapping. It runs only the tests you switch on. Its overlaps are bounding-box candidates, to be confirmed with the overlap tool.

A scan of boxes can pass a part that hangs in the air. On one building, a corner bracket hung loose under a swept eave and the scan passed it. It was found by rendering the spot the reviewer pointed at.

**Faces in one plane.** Two faces that lie in one plane flicker in every engine, and none of the checks above reports them. `bl_coplanar_overlaps` does. Run it after the overlap tool. On one building it named 192 face pairs: an arch's end on a ridge bar's face, a cap's top inside the roof, step blocks all built up from the ground, corner beams of equal height, and window bars on the window's face. The fix is 2 mm or more between the two faces, or one face buried inside the other part. The tool takes the meshes to check in `objects`, and refuses without them, so a check of the whole scene names every mesh. Run it again after each change: giving two thin panels a thickness made two new pairs, and the check named both.

Two nearly parallel faces a few centimeters apart have a trap of their own: whichever is outside wins. A roof slab's edge sat 1.5 cm outside a gable board and painted the board with roof tiles in the side view. A face meant to show has to be the outermost one. Check it with a render along its normal.

**When a render shows what the checks call clean, cast a ray.** `bl_ray_cast` with `all_hits` on returns every surface along the ray, each with its object and face, and `rays` casts a batch of up to 10,000 in one call, one reply row per ray. Three uses, from one building:

- **Two hits on one object, a centimeter apart, is a fold.** A roof grid's column formula multiplied by a coordinate where it meant that coordinate's sign, so every column past the gable folded back over the front slope. The mesh check passed it, because each layer of the fold is a good surface on its own. A ray through the dark marks hit the roof twice, 1.4 cm apart.
- **"Something is covering it" is settled by rays from the camera's direction, before anything moves.** A board was moved twice by guesswork. One ray named the roof slab in front of it, and a grid of 20 rays then proved nothing else covered it.
- **Fix the part the ray names, not the one you expect.** A wedge at the top of a hip looked like the verge boards, and tapering them changed nothing. A ray through the pixel named the cap beside them, which stood 0.2 m above the slope.

## Placing and arranging objects

From MifBlender 1.5.1, the scene tools pack (blender_scene_tools in `MIF_TOOL_PACKS`) places objects by their measured geometry, and re-measures every placement it makes.

**Placing by geometry.** `bl_object_drop_to_floor` moves each object straight down, or up, until its lowest point rests on a floor height or on the top of a mesh below it. A sunken object rises. It doesn't turn an object onto a slope: in the test, a box dropped onto a slope rested on its high corner. `bl_object_align` lines objects up by the bounds of their evaluated geometry in world space, at the minimum, center or maximum, or spaces them so the gaps between neighbors are equal. `bl_object_select_by_rule` selects objects by type, name, collection, material, modifier, parent or nearness, and reads the selection back. Nearness by origin and nearness by bounds give different answers: a box whose origin is at a corner didn't match a point near its center by origin, and did by bounds.

**Standing an object on a surface.** `bl_orient_to_surface` finds where a line through each object's origin meets a mesh, turns the object by the smallest rotation that puts its chosen axis on the surface's normal, and moves it there. Its heading changes as little as it can. In the test, an empty 3 above a plane tilted 30 degrees landed on it with its Z on the normal, and one beside the plane was missed and left where it was.

**Many copies.** `bl_object_array` places copies in a line, a grid or a circle: fence posts, a ring of chairs. Each copy is its own object, sharing the original's data by default, and keeps the original's parent, modifiers and materials but not its children. `bl_object_scatter` scatters copies over a mesh's surface, no two closer than a distance you give, with a seed that repeats. Each copy's origin lands on the surface, so a rock whose origin is at its center sits half sunk. Set the source's origin to its base first (`bl_set_origin`). When fewer fit than you asked for, it places what fits and says so: thirty copies wanted 3 meters apart on a 10 by 10 meter plane couldn't all fit.

**Mirroring without negative scale.** A scale of -1 mirrors an object and leaves its normals inside out on export. `bl_mirror_object` mirrors across a world plane, in place or as copies, by flipping one local axis and reversing the mesh's faces, so the transform keeps a positive determinant. Every vertex is checked against the reflection. In the test, a 2-unit cube turned 30 degrees and mirrored across X landed where the reflection puts it, with its signed volume still +8. A copy of a light named with `_L` became `_R`. It refuses an animated transform, which the next frame would write back, and constraints, which you apply first with `bl_apply_visual_transform`.

**Onto a grid.** `bl_snap_objects_to_grid` rounds each object's origin, or the minimum corner or center of its bounds, onto a grid, and can round its rotation to an angle step first. At a step of 0.5, an origin at (0.26, 1.74, -0.49) went to (0.5, 1.5, -0.5). An object that rotates by quaternion or axis-angle keeps its rotation, and the reply lists it.

**A scene built at the wrong size.** `bl_rescale_scene` scales a whole scene about a pivot: each object with no parent moves and scales, and so do its location and scale keys. Camera clip distances and focus scale with it, and point, spot and area light power goes up by the factor squared, so a surface at the scaled distance gets the light it had. Point and spot radius go up by the factor, because an object's scale doesn't reach them. A sun is kept. Mesh data isn't touched. In the test, doubling a scene turned a 100 W point light into 400 W and a clip range of 0.1 to 100 into 0.2 to 200. Read what it lists as not scaled: simulations and particles, rigid bodies and gravity, and constraints that hold a distance. Run it with `dry_run` first.

**Settings for a person at the screen.** `bl_set_cursor` places the 3D cursor and chooses the transform pivot. `bl_set_tool_settings` sets snapping, proportional editing, the mesh select mode, auto-keying and the transform orientation. Both read back every value. No typed tool reads either one: each tool takes its positions as arguments. They decide what Blender's own tools do for whoever works in the viewport next.

**Transforms, constraints and collections.** `bl_apply_visual_transform` writes where the constraints and parent put objects or pose bones into their own transform, optionally removing the constraints, and `bl_remove_constraint` takes `keep_result` (Blender's Apply: nothing moves). `bl_set_constraint` takes a matrix setting as rows, so a Child Of's inverse can be cleared. `bl_link_collection` links, unlinks, moves and orders existing collections, keeping each view layer's flags. `bl_set_object_properties` writes Object settings on many objects at once, and `bl_set_object_visibility` takes `objects`, a `pattern` or a `collection` and changes many in one call, checking every flag on every object before the first write.

Constraints are refused when they can't work. A Shrinkwrap whose target isn't a mesh reads valid in Blender and does nothing, and with an empty target the owner sat at the world origin. `bl_add_constraint` now removes it and names MESH and the kind given. Follow Path, Clamp To and Spline IK need a curve target and are refused the same way. A constraint added with no target is unchanged, and Action is exempt because it reads invalid until its action is set.

## Building to reference images

Matching a model to a set of reference images, say a front, a side and a three-quarter view, is a job of its own. One building, matched to generated views, taught these. Each was paid for by getting it wrong first.

1. **Take the scale from parts a person uses**, a door or a stair riser, not from the size of the image.
2. **Build in modules**, such as foundation, walls, roof and ornament, and check each against the references before stacking the next. A pass over the whole model got the totals close and every join wrong.
3. **Generated "orthographic" views are not orthographic.** The front view showed the side receding, and the side view showed the front row at an angle. Confirm each part's depth in the three-quarter view before placing it.
4. **Solve the reference's camera before comparing perspective views.** `bl_solve_camera_from_reference` finds the camera that makes a mesh's silhouette match a reference picture. A three-quarter camera placed by hand was wrong twice: on the wrong side, then too far round. Give the solver a reference mask without the ground shadow, which pulls the fit a little closer. On one solve, a transparent render through the solved camera scored the same silhouette overlap the solve reported, 0.866.
5. **Decide which view wins before you start.** Views disagree. On this building the side view lacked a whole arched gable. Say which view lost rather than averaging. When the disagreement changes the building's shape, ask whoever owns the design: the front view put the ridge at 8.7 m and the side view put a gable's apex at 9.33 m. Keeping both made each gable a tower over the ridge. Lowering the gables was the wrong answer. The design needed the roof's top raised to the peaks, so the gables and the arch met one ridge line.
6. **When a measurement fits neither view, re-read both.** Don't split the difference. A gable's foot that fitted neither view at 6.2 fitted both at 6.65. And where ornament crosses an outline, read the clean side: a curve fitted to the half with scrolls lying on it came out about 0.3 m too high.
7. **Zoom the reference before modeling a repeated element.** Its shape decides the read. Tile ends modeled as round discs rendered as a row of beads. A closer crop showed rectangular blocks with thin joints.
8. **Judge form in clay.** `bl_render_viewport` with solid shading and a single color renders the shape with nothing on it. Texture and color hide a wrong surface: a roof's hipped ends were nearly level shelves through a dozen rounds of textured renders, and the first clay render showed it.
9. **After moving a surface, re-render in clay everything on or near it.** Raising a roof's top left two rolls from the old ridge end poking out of the slopes, and an ornament's tails lying along the steeper edge as loose pegs.
10. **A silhouette score can't see depth or joins.** `bl_compare_to_reference` measures the outline. Compare shaded crops at the junctions as well. And judge a score against what makes the outline: slimming the eaves to match the three-quarter view dropped two corner scores from 0.95 to 0.79, because the reference's outline there is fanned rafters, which the earlier version had faked with a thick roof. Chapter 12 has the settings the score needs.

## Where roofs meet

Roofs are where a building made from height functions goes wrong first. Six rules from one hip-and-gable roof, each checked with the coplanar check and clay renders:

- **A hip is a line you choose, not a crossing you find.** Two slopes, each measured from its own view, met on a hip that bowed 0.71 m off straight in plan, and the ridge bar built on it wandered. Straightening the bar alone would have left it floating. Pick the hip straight in plan, then shape one surface to meet the other on it.
- **Join two roofs with a smooth maximum.** `(a + b + sqrt((a - b)^2 + k^2)) / 2` ties a porch or dormer roof into a main roof with a rounded join and no seam. It adds up to k/2 where the two heights are equal, and about k^2 / 4|a - b| elsewhere, so a surface meant to hide under the other has to sit lower by more than that. Set 3 cm under, it landed in the main roof's plane, and the coplanar check found 1,138 cm² of it. At 8 cm under it was hidden.
- **Bring a porch roof's tips flush with the main eave**, and lower it only in its middle. Lowered evenly, its tips passed half a meter under the main eave and left a slit. Every patch on the main roof that tried to close the slit showed, as a twist, as teeth or as steps.
- **Keep an eave's thickness into its corner.** Thinning a slab to a point at the corner curls the corner into a thin hook. Taper only the last few tenths of a meter.
- **Carry an arch a little past its tip and bend it down into the roof.** Cut off at its measured half-width, the arch ended as a square block standing on the roof. Extending a curve uncovers faces its old ends hid: two layers of boards that shared a back face flickered until the inner layer stopped 2 cm short.
- **Round a roof's edge down where it meets another roof**, by a few centimeters over its last 0.3 m, so its side face tucks under. Left square, the edge stood 5 cm above the main roof, and its dark side face showed as a V where the two met.

A modular piece needs one more check: its own parts against each other. A shutter cut into its window frame, or an end post that two neighboring tiles both carry, passes every check that looks at one mesh at a time. The kit audit, `bl_kit_audit`, tests every pair of a piece's parts whose boxes meet, by geometry and not by boxes, and every pair of faces that overlap in one plane. Each part carries a tag, and a pair fails unless an allow list names its two tags with a reason. Given the tile's length, it also audits a copy one tile along, so an end drawn twice fails. It can split one joined mesh into its loose parts first, and it can write its answer to a report file. It was tested on all five builds.

## The builders

MifBlender has tools that build whole things: rocks (`bl_build_rock`), trees (`bl_build_tree`), ground plants (`bl_build_plant`), modular building pieces (`bl_build_kit_piece`) and simple wooden props (`bl_build_prop`). Each was shaped by the same lesson: it's judged by its render, not by its counts.

- The first tree builder answered every number right and rendered as a sparse sapling. Its leaves faced straight up, which is edge-on to a camera at eye level.
- A rock's flat fracture planes read as a cut gem until they were bent. A grid of equal joints read as a brick wall.
- A wall piece reads as architecture only once its edges are rounded and its trim stands proud. A window rendered black specks where two trim pieces shared a face plane.
- Boards joined by their coordinates alone don't stay joined. Of 3,327 parts across a set of wooden builds, 479 touched nothing, and the quality check of the time passed most of the builds holding one. A butted board's end has to run a few millimeters past its neighbor's face.

A full tree is also a budget lesson. Cut to two levels of branching and 4,000 leaves, a broadleaf tree was still 65,560 triangles against the large budget of 36,014. A default tree with real leaf geometry can't pass the default budget.

**Trees, plants and rocks at a game's budget.** Real leaf geometry can't fit a game budget: the default broadleaf is 747,610 triangles, a conifer 1,328,008 and a meter of hedge 174,051, against the 36,014 (large) and 7,780 (medium) that the game-ready check holds them to. `bl_build_tree` with `output: "gameReady"` makes leaf cards instead: quads that each carry a cluster of the tree's own leaves, baked by `bl_bake_texture_set` to base color, normal and alpha in `texture_folder`, standing where the same clusters would; a bark without twigs cut to 45 percent of the budget; and LODs from `bl_build_lod_chain` (`lods`, default 0.5 and 0.25). `triangle_budget` overrides the size-class budget. On `bl_build_plant` it makes slice cards, upright quads across the plant and one lying flat, each baked from the blades and leaves in its own slab (`slices`, default 4, turf 12). The default output is unchanged, and `bl_mesh_quality` still reports the dense trees over budget. A stump has no leaves to card, so `output: "gameReady"` and its keys are refused by name beside `stump`.

`bl_build_rock` with `output: "gameReady"` rebuilds the dense rock (30,000 triangles for a boulder or slab, 120,000 for a cliff) at the budget, and for a cliff builds the dense rock beside it and bakes it on in the same Blender: base color, normal and roughness, through the lightmap UV layer, into `<name>_Baked`, with LODs 0.5 and 0.25. A slab or boulder isn't baked by default, because its baked normal texels faced into the stone and rendered streaked; `bake: true` bakes either. `noise_amplitude` (cm) and `noise_frequency` (waves per meter) set the low undulation the surface is displaced by; each defaults to the kind's own, and the reply reads both back.

**A stump.** `bl_build_tree` with `stump` makes one closed manifold mesh: trunk rings that rise into a buttress lobe at each root, a flat ground-plane cap below z 0, and a sawn, notched-with-hinge or broken cut on a wood slot. `roots.style` ARCH makes each root a closed tube that leaves the trunk at `archHeight`, rises and dives below the ground cap, with air under its middle.

**Shapes the other builders can't make.**
- `bl_build_lathe` revolves a profile about any `direction` or `bone`, welds a looped profile (`closed_profile`), walls an open profile itself with `thickness`, and takes a material per segment: a profile point `[r, h, material]` paints the segment from that point on.
- `bl_mesh_from_outline` fills a 2D outline, holes included, as a flat panel with UVs, or with `height` as a closed slab with top, side and bottom slots; `plane` XZ is a front view.
- `bl_trace_image_to_strokes` traces a black-and-white picture (a logo, a sketch, a scan) into a new Grease Pencil object with Blender's own trace. `threshold` is the black and white cut, 0.5 by default. On Blender 4.3 and later, `convert_to` MESH converts a copy and keeps the strokes; before 4.3 it is refused, and `thickness` and `resolution` work only there.
- `bl_sdf_union` fuses capsule chains, spheres and boxes with a smooth minimum into one closed mesh, so roots fillet into a trunk where a hard union leaves a crease. Where two parts nearly touch, the reply notes a pinched vertex, and `bl_remesh_mesh` VOXEL at the same voxel size makes the mesh manifold.
- `bl_conform_sheet` bends a flat panel round an axis (BEND) or wraps it onto a body (WRAP), keeping its UVs and thickness; mode PROJECT casts it along its own normal with smoothing, because WRAP's nearest point tore a panel over a V-shaped valley at the crease.
- `bl_split_plates` splits a closed part along its length into overlapping plates with a lip, every cut capped so each piece is closed. `cap_material` and `cap_uv` dress the caps, and the lip follows a curved part (`lip.from` SECTION).
- `bl_cell_pattern` cuts a flat groove on every cell border of a dense mesh and tilts each cell like a shingle, along one direction, a skeleton, a curve or a flow field, and can bake a color per cell.
- `bl_displace_by_rule` has a BARK rule that cracks the surface as plates along a direction or a skeleton, and a WOOD_END_GRAIN rule that cuts growth rings and radial checks.
- `bl_loft_garment` compares each bone ring with its limb's section further along the bone and refuses past `max_width_ratio` (default 2); `limb_clip` holds each ray to a multiple of the limb's own, and LOOP clips a ring to the loop that holds its bone. A thigh ring at a 45 degree crease took 1.11 m unchecked and 0.316 m with LOOP, against the leg's 0.314. An end ring takes `rim` (roll, flare, thickness) to curl a lip or wall the garment into a closed shell. Garments can take several targets, cast by first or outermost crossing, with `DRAPE` and `TAUT` profiles for a skirt and a capelet, and `opening`, `thickness`, `crease_hem` and a per-angle hem for open, solidified panels. `last {foot, ...}` builds a boot's last, sole, block heel and shaft. `bl_offset_edges` with output BAND or TUBE makes a trim band or piping along a hem, opening or cuff as a new object instead of carving.
- `bl_build_decal` makes a floating high-poly decal (hazard stripes, a barcode label, a roundel, stencil text, aged or peeled) shrink-wrapped onto a dense mesh, and answers the `bakeSources` to give `bl_bake_texture_set`. It is opaque and never joined to the low.

**Rails, signs, stairs and corners.** `bl_build_railing` puts posts, rails and balusters along a path, round or square. Its defaults are the building codes' numbers (a 106.68 cm guard, no gap passing a 10.16 cm sphere, a 4.5 cm round top rail, posts at most 182.88 cm apart), and the reply measures each bay against them and warns past them. `bl_build_sign` makes a sign face with an inset or raised plate on a wall, post or arm. `bl_build_stairs` builds a straight flight on the module grid with a solid side or two stringers, treads with a nosing, and a ramp hull; each riser is at most 18 cm, and the reply's `walkable` block measures riser and slope against the engine character's limits and warns past them. `bl_build_kit_piece` with `kind: corner` builds an L of two wall legs as one closed slab, outer or inner, with the plinth mitred on one 45 degree plane so the joint has no gap. All four carry UV0 in meters, the lightmap layer last and `UCX_` hulls.

**Roads.** `bl_build_road` builds a race road along points, a curve or a drawn sketch: eased corners, rounded crests, banking from radius and speed, curbs, shoulders, barriers, markings and jumps, as LOD'd chunks with `UCX_` hulls. `join` meets an existing road at a T or Y: the new road ends where its whole cross-section clears the host's shoulder, the host is rebuilt with a mouth, and a junction mesh fills it with a circular corner each side, so the step at the seam is zero. `sketch` takes a Grease Pencil stroke, an annotation, a curve, a mesh outline or two edge lines. A closed outline becomes a road along its middle, and the reply says how far the road strays from the drawing. With `smoothing {fit: true}` and a Bezier curve, the road takes the drawn handles and curvature instead of re-rounding every corner, and `smoothing.spiral` is honored. `dressing` adds lighting columns, chevrons where `bl_road_report` advises them, overhead gantries, and a start line with grid boxes, one mesh per kind shared as linked duplicates; a station off the road is refused before anything is made. `decals` lays wear along the racing line, skid marks before each corner, patches, tar, cracks and standing water as thin strips over the asphalt. `jumps` takes `{"kind": "gap", "drop": m}`, which lowers the road past the lip and climbs back by a sag and a crest.

`bl_road_report` judges all of it by cited thresholds: the step and gap at both seams of a join (at most 5 mm), each corner's radius, and sight distance round the inside of every corner, with the sight line cast against the wall, guardrail and tire hulls. `bl_coplanar_overlaps` now groups pairs by their span along the normal and judges them at every corner of the overlap, because a decal layer 2 cm over a banked road read as 224 overlaps.

## Geometry along a path

Rails, fences, cable runs and rows of posts follow a path. MifBlender's mesh-editing tools work on existing topology, not on a path. When a path-following build goes through the script tool, `run_python`, the math is on whoever writes the script. Two mistakes are worth avoiding by default:

1. **Offset along the path's own side direction, never along a fixed world direction.** A world-space copy of a curved path only stays parallel where the path is straight. Take the tangent at each point, cross it with an up vector, and offset along that.
2. **Space repeated objects by distance traveled, never by point index.** A path has more sample points where it curves. Index spacing puts posts close together on bends and far apart on straights. Walk the path, add up real distance, and place one every so many meters.

From MifBlender 1.5.1, the curves pack (blender_curves_fx in `MIF_TOOL_PACKS`) does the measuring and editing of the path itself, in meters.

**Measure the path you build along.** `bl_curve_measure` gives each spline's length in meters at the resolution the curve renders at, which is the polyline a Follow Path constraint travels, not the ideal curve. A unit circle of four automatic Bezier points measures 6.2793 at resolution 12 and 6.2836 at 64, against 2π's 6.2832. Meters are world units times the scene's unit scale, and modifiers on the curve aren't in the length.

`bl_edit_curve_splines` changes a spline in place: its type, whether it's closed, and the Bezier handle type on chosen points. Its reverse does what Blender's Switch Direction does: the points run the other way, each point's two handles swap, and every tilt changes sign. That was measured against Switch Direction itself on 3.6 and 5.0.

### Editing a curve's points

The edits below read their result back in meters. They refuse a curve with shape keys, since a key holds one value per point, or one whose data another object shares. The bend check only reads.

- **More points, same shape.** `bl_curve_subdivide` splits Bezier segments exactly, so the length doesn't change: a four-point Bezier cut three times a segment was 13 points and the same length. Handles that Blender would recompute, and so move the shape, are changed to a kind it keeps, and the reply says which.
- **Longer, or joined.** `bl_curve_extend` adds points at one end, at positions you give or straight on for a length. `bl_curve_make_segment` joins two open splines across the gap between their ends, as Blender's Make Segment does. The second spline is removed, so every spline after it moves down one index.
- **Smoother.** `bl_curve_smooth` pulls point positions, radii or tilts toward their neighbors, with an open spline's ends held. Smoothing shortens a path: a zigzag fully smoothed went from 4√2 to 2 + 2√2 meters.
- **Even spacing.** `bl_curve_resample` puts points evenly along a spline, by a count or a spacing in meters. It's the tool for posts by distance traveled. A unit circle resampled to 36 points had every chord equal within 0.0001. A straight-segment result is the chords, a little shorter than the curve on a bend.
- **Fewer points.** `bl_curve_fit_bezier` fits a smooth Bezier with few points to a dense spline, within a tolerance in meters (1 cm by default), with corners kept sharp. A 91-point quarter circle fitted in at most 4 points within 1 mm. Use it on a path traced from a reference.
- **Bends a tube can take.** `bl_curve_bend_check` finds the tightest bend radius along each spline, and its sharp corners, and writes nothing. With a round bevel, the limit is the tube's own radius, because a bend tighter than that folds the tube inside out. Pass a cable's or a pipe's real bend radius when it has one.

**The shape tools refuse NURBS by name.** The subdivide, resample, fit and bend tools need the curve's shape, and Blender gives Python no way to evaluate a NURBS spline. Convert the spline to Bezier first with `bl_edit_curve_splines`, or edit it as NURBS with `bl_edit_nurbs`, which sets point weights and positions, orders and knot flags, and reads the evaluated shape back. A weight above 1 pulls the shape toward its point: on a three-point curve, a middle weight of 5 lifted the midpoint from 0.5 to 0.833 of the point's height. Blender holds an order to at most the point count, and the reply lists an order it clamped.

### Flat outlines

Two tools treat a flat curve as an area, and make a new curve beside the source.

- **`bl_curve_offset_2d` grows or shrinks an outline** by a distance, with round, mitered or beveled corners: a wall's inner face from its outer one, a border round a sign. An inward offset that pinches a shape in two gives two splines, and one past the shape's inradius gives none and is refused. In the test, a dumbbell offset inward came apart into its two squares.
- **`bl_curve_boolean_2d` combines two outlines** by union, difference or intersection, and measures every area. A spline inside another is a hole, as Blender fills a flat curve. Two 2-by-2 squares overlapping by 1 by 1 gave a union of 7, a difference of 3 and an intersection of 1.

**Splines out of a curve.** `bl_separate_curve` moves chosen splines into a new curve object, which is how a text converted to a curve is taken apart: "III" converted is three splines, one per letter.

`bl_gp_to_curve` turns Grease Pencil strokes into a curve, one spline per stroke, and `bl_point_cloud_points` fills a point cloud with points, a mesh's vertices or a surface sample.

**The rest of a curve's data.** `bl_set_curve` takes the path settings: `path_duration`, `eval_time`, `use_path_follow`, `use_path_clamp`, `use_stretch`, `use_deform_bounds` and `use_radius`. `bl_edit_curve_mapping` edits a modifier's falloff, a particle clump, roughness or twist curve, the view-transform curves or the shutter, and samples them back. For hair curves, `bl_groom_stroke` with LENGTH takes `length`, the world meters every stroked strand is set to, and REMOVE takes strands out by region with a dry run listing the highest; `bl_points_inside` with `cameras` keeps only the outside points a camera sees, by height band.

## Lattices, metaballs and text

Three kinds of object have their own edits. From MifBlender 1.5.1 each is read back after the change.

- **A lattice keeps its shape when resized.** `bl_edit_lattice` changes a lattice's resolution, interpolation, outside setting or vertex group, or puts every point back at rest. Blender resamples the old deformation onto the new grid: a 2-by-2-by-2 lattice with one corner moved, resized to 3 by 2 by 2, still had that corner off by the same distance, and a second point beside it moved too. The reply names the objects the lattice deforms.
- **A metaball is a family of elements.** `bl_set_metaball` changes elements by index, adds and removes them, and sets the resolution and threshold. It reads back the surface they polygonize to, and advises a finer resolution when the smallest element is under 4 cells across. In the test, two balls of radius 1 at x 0 and x 3 made two blobs spanning x -1 to 4. With the second ball moved to x 1, the surface was more than 1.5 shorter along x.
- **Text format after text.** `bl_set_text_format` sets per-character bold, italic, underline, small caps, material and kerning, and the text frames, spacing and shear. Setting a new body with `bl_set_text` clears every character's formatting, so set the words first and the format after. Bold with no bold font loaded draws as plain text, because the bold face defaults to the regular one. The reply's `styledWithoutFace` says so.

Load the lattice, text and caches pack (blender_curve_cache in `MIF_TOOL_PACKS`) for the lattice, text and spline-separating tools. The metaball tool is in the sculpt pack.

## Far from the origin

Mesh coordinates in Blender are 32-bit numbers. At 240 meters from the origin, carrying a vertex into world space and back moves it by about 15 micrometers. On Blender 5.2.1, a world-space move of -0.1 landed at -0.600006 where -0.6 was meant. The mesh-edit tools were then changed to work from the object's own origin, and the same move lands exactly. An error that size is harmless for a prop and visible in a tight tolerance check. Build near the origin and place afterward.

## Sculpting, briefly

MifBlender has sculpt tools: strokes along a path (`bl_sculpt_stroke`), whole-mesh filters (`bl_mesh_filter`), masks (`bl_sculpt_mask`), remesh (`bl_remesh_mesh`) and multi-resolution levels (`bl_subdivide_multires`). Three measured facts set expectations.

- **Memory.** One multi-resolution level on a mesh of about 419 thousand vertices took Blender from about 1 GB to more than 16 GB. Quads are cheap to subdivide this way. Faces that aren't quads cost far more.
- **Stroke spacing.** Dabs placed farther apart than the brush radius leave a row of dents, not a groove.
- **The mask protects what it covers.** A filter leaves fully masked vertices where they are. Clear the mask before a filter meant for the whole mesh.

## Shaping a model to a drawing

A model that has to match a drawing (a front and side sheet, a painting, a reviewer's red pen over a render) is judged by numbers, not by eye. Judged by eye, the same chin and mouth change can be asked for ten times and still not land: each pass looks closer to the person making it and isn't. Four tools turn the drawing into numbers and the correction into a move. The last, `bl_warp_to_reference`, is new in this release, 1.5.3.

1. **Solve the views first.** `bl_solve_camera_from_reference` finds the camera whose view of the mesh matches each picture's silhouette, and with `apply` it sets that camera. A model sheet's front and side are square to the axes and level, so pin them: `direction` front or right and `search_degrees` [0, 0], which leaves only the scale and the shift to find. Left free on a rounded head, the side view's tilt is barely fixed by its outline. The solve's refinement stays inside `search_degrees`.
2. **Score after every change.** `bl_compare_to_reference` gives the silhouette IoU of a render through that camera against the picture. Give it a `regions` box round the part being worked on: a whole head scores 0.999 in front whether its chin is right or not.
3. **Find the part a mark covers.** A reviewer's mark on a render goes through `bl_map_review_marks`, which names the object, material and vertex group under it. A change aimed by eye has gone to the part beside the mark.
4. **Move it with `bl_warp_to_reference`.** Each point pairs a source (a vertex, a vertex group, a 3D point, or a `mark` pixel in a solved view) with a target (a `pixel` in one view, `pixels` in two views, or a 3D `target`). A pixel in one view moves the point across the plane facing that camera and keeps its depth. Pixels in two views place it in depth too. The surface follows inside `radius` and doesn't move beyond it, `symmetry` "X" moves the other side the same way, and `dry_run` reports the result first. All views in one call are held to the scene's one render resolution, so views whose pictures differ in aspect are refused. A model sheet's panels are usually cropped to different sizes: warp one view per call, with the resolution set to that picture's aspect (`set_resolution` on the solve).
5. **Stop when the numbers stop improving.** Read `maxPxAfter` against `maxTargetResidualPx`. The residual is how far the solved cameras disagree about where the point is. No move can do better, so when the two are equal the remaining error is in the cameras, not the mesh. Re-solve, or move the point by one view.

**A worked head.** On a generated head (an ellipsoid with a jaw, symmetric across X), a drawing put the chin 10 mm lower and 6 mm forward and the mouth corners 4 mm out and 3 mm up. Both views were solved from the drawing with `search_degrees` [0, 0] and scored 0.9992 front and 0.975 side. One `bl_warp_to_reference` call with the chin and the right mouth corner, each by its pixel in both views, `radius` 0.05 and `symmetry` "X", gave these numbers.

| | Before | After |
|---|---|---|
| Worst point, px | 16.1 | 1.51 (the cameras' own residual) |
| Worst point, mm from its target | 9.8 | 0.0 |
| Jaw region IoU, side | 0.903 | 0.963 |
| Jaw region IoU, front | 0.9993 | 0.9993 |
| Vertices beyond the radius moved | | 0 of 5,470 |
| Mirror pairs, largest mismatch | | 0.00024 mm |

The left mouth corner moved as the mirror of the right one. The chin sits on the mirror plane, so its target was placed on that plane. The front view's IoU didn't move at all, because a chin moving down and forward hardly changes a head's outline from the front. That's the reason to score a region, and to have a side view.

Before this, the side solve was run with only its elevation pinned and came back 13 degrees tilted. Through that camera and the front one, the mouth corner's two pixels pointed at places 10 px apart, and the warp said so (`viewsDisagree`) instead of pretending to land it.

> **What goes wrong: the score sees the outline, not the form**
>
> `bl_compare_to_reference`'s silhouette IoU asks only whether the subject fills the same pixels. Color, light and everything inside the outline are outside it. So a model can match its drawing's outline while its depth, lift and surface are wrong, and chasing the number makes that worse. On a furry ear, depth warps that raised the side and top IoU from 0.674 to 0.746 made the ear, in its owner's words, "way too curved and ugly". A shading score did the same to its surface detail: it rose from 0.16 to 0.43 over five passes while the surface went from smooth to crumpled.
>
> **The habit:** once the score stops improving, judge whole pictures. Put lit and clay renders beside the drawing in every view, a three-quarter view from above among them, and check volume in a side view or in cross-sections. Keep a round because it reads better there; let the score break ties.

**A mouth needs its loops first.** A warp moves vertices. It can't add the loops a mouth has to bend along, so build the flow before shaping it. This holds for animal and human heads alike.

- **Rings round the mouth.** Two or three loops run round the lips, like an O. The inner ring is the lip line. The outer rings carry the lip's roll and the skin round it, so a smile or an open jaw bends along them and doesn't tear across them.
- **The corner is where rings meet.** The corner of the mouth holds the upper and lower rings together. Give it a vertex of its own, and point a `bl_warp_to_reference` mouth-corner point at that vertex.
- **A loop from the nose to the chin.** One loop runs from beside the nose, round the outside of the mouth rings, down to the chin (the nasolabial and jaw line). On an animal muzzle the same loop runs down the side of the muzzle to the lower jaw.
- **The chin is loops across the jaw.** A few loops across the lower jaw, below the mouth rings, let the chin move down and forward without dragging the lower lip.

Pass `bl_retopo_edge_flow` a whole ring, not a single vertex, to set it onto the surface. Read `bl_retopo_ring_report`'s loop ends before shaping: a pole or a triangle at the mouth corner breaks the ring.

**A character's face.** `bl_set_custom_normals` builds the smoothed proxy itself, with the well pulled to the plane of its fading ring, and can keep the transfer live as a Data Transfer modifier. `bl_snap_to_surface` and `bl_set_mesh_vertices` carry riders (lashes, lid lines) along with the skin they lie on. `bl_fill_eye_well` pulls the recessed ring between an eye and its socket rim forward to the face plane from stored rest positions, so a re-run doesn't compound. `bl_map_review_marks` casts a reviewer's red marks through the camera and lists the objects, materials and vertex groups under them.

### Detail, retopology and the interactive brush

From MifBlender 1.5.1 the sculpt pack also works on detail and on the clean mesh drawn over a sculpt.

**Two sculpt operations are computed on the mesh.** Blender's own Detail Flood Fill crashed a windowless Blender on 3.6.23, 4.4.0 and 5.0.1, and its Line Project takes its line from a view a windowless Blender doesn't have. So `bl_sculpt_detail_flood_fill` brings a whole mesh to one detail size itself: it triangulates, splits edges longer than the size and collapses short ones, and never collapses an open edge, so the outline holds. `bl_sculpt_line_project` flattens every vertex on one side of a plane you give onto it, scaled by the sculpt mask, so a vertex masked at 0.5 goes half way. Both take `dry_run`.

**The brush a person sculpts with.** `bl_sculpt_brush_settings` reads or sets Blender's own interactive brush: which brush, radius, strength, direction, falloff, and the dynamic-topology detail. It doesn't change `bl_sculpt_stroke`, whose brushes take their own radius and strength. Three version facts: from 4.3, brushes are assets, and none exists until sculpt mode has been entered once, so pass the object and the tool enters it. From 5.0, Blender stores the brush's diameter, so the radius you give is written doubled there. And choosing a brush by name on 4.4.0 is refused, because Blender's brush activation answers cancelled in a windowless Blender.

`bl_sculpt_stroke` takes `path_curve` (a stroke along a curve) and `texture` (an image weighting each dab), and `bl_set_face_sets` takes EXPAND, GROW, SHRINK, FROM_NORMALS and FROM_SHARP_EDGES.

**Retopology, measured.** A clean quad mesh over a sculpt is judged by its loops and its density, and both can be read.

- **`bl_retopo_ring_report` lists every edge loop and ring**, closed or open, and why each open one stops: a pole, a boundary, a triangle or a many-sided face. In the test, one quad in a grid split into two triangles made 8 loop ends at a triangle. A loop that should run round a limb and stops says where the fault is.
- **`bl_retopo_density_map` measures how dense the mesh is where**: each vertex's mean edge length, which is what Blender's Sample Detail reads, by point, by band along an axis, and against a target edge length. Written as an attribute, it shows as a map in a material. Its on-target band, half to twice the target, is a design choice. Pass your own.
- **`bl_retopo_quad_from_strokes` fills between drawn strokes** with a quad grid: two strokes as rails, or four as the sides of a patch, every point snapped onto the sculpt's surface. Added to an existing retopology mesh, it welds the vertices it shares. In the test, a patch drawn round a square above a unit sphere landed with every vertex at radius 1 and no quad folded, and a second patch beside it welded its 11 shared vertices. Read `foldedQuads` in every reply.

**A loop that follows the form.** A loop cut across a curved quad surface lies flat across the curve. `bl_retopo_edge_flow` moves each vertex of an edge loop onto the smooth curve through the rings on either side: rings that lie on a circle put the vertex back on the circle, and a straight, evenly spaced ring puts it on the line. Pass the whole loop, since the loop's own edges tell the tool which way is across. Poles, boundary vertices and other vertices it can't set are skipped and counted by reason. Run it with `dry_run` first to see the size of the move.

## A prompt that works

> For every mesh you built in this task, run bl_mesh_quality with game_ready on and paste the reasons. Apply one named fix at a time and re-run the check after each. Where a reason gives choices and no fix, render the mesh, show me, and wait. Don't tell me a mesh is done until the check passes or I've accepted a reason.

## Checklist: modeling

- [ ] For organic or art-directed pieces, the bar was written down first and a render was looked at.
- [ ] Every number about a mesh says which it is: base, evaluated or instances.
- [ ] Spatial checks used world coordinates.
- [ ] Every boolean had cleanup on, its cutter passed through, and the bounds were compared before and after.
- [ ] Every bevel's applied width and crossing-face count were read.
- [ ] The game-ready check, `bl_mesh_quality`, ran on every mesh, and was re-run after each fix.
- [ ] The coplanar check, `bl_coplanar_overlaps`, ran on every mesh after the overlap tool, and again after each change.
- [ ] Every mark a render showed and the checks didn't was settled with a ray cast, and the part the ray named was the one fixed.
- [ ] Form was judged in a clay render, not only in a textured one.
- [ ] A model matched to a drawing was judged in whole pictures in every view, with its silhouette score as a tie-breaker.
- [ ] Contact was judged with the overlap tool, `bl_objects_overlap`, not with distances.
- [ ] Index sets were found again after any sort, and nothing meant to be gone was only hidden.
- [ ] Mirrored objects were mirrored with `bl_mirror_object`, not with a negative scale.
- [ ] Stacks with two or more modifiers passed the order audit, `bl_modifier_order_audit`, or each finding was accepted.
- [ ] Builder output was judged by a render.
- [ ] An imported mesh was welded (`bl_clean_mesh` with `merge_distance`) before it was cut, pushed or remeshed.
