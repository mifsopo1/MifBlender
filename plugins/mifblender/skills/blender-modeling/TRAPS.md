# Traps: Modeling in Blender, through MifBlender

The server's rules for the packs the `blender-modeling` skill uses (`mif_help('<pack>')` gives the same). Read a pack's section before you first use its tools.

## blender_modeling

- Before you answer, run bl_mesh_quality game_ready=true on every mesh you built; send each reason's fix as given, and where it has choices instead, look, then pick. Finish hard-surface props with bl_bevel_edges finish=true. Give every bl_boolean_op cleanup=true.
- bl_create_primitive, bl_create_curve, bl_create_text, bl_create_empty and bl_create_lattice never refuse a taken name: the new object becomes Name.001 (nameWasSuffixed: true). Use the name the reply returns, and don't re-run a build step blindly - duplicates render and export.
- bl_mesh_stats' `base` and top-level bboxWorld are the unmodified mesh (no modifiers, armature pose or shape keys); what renders is under `evaluated`, which is null when it has no modifiers and no shape key past the basis. Read evaluated when present, else base.
- After a bl_boolean_op difference, compare topologyAfter's boundsLocal with topologyBefore's: a difference can only shrink the target, so a bigger box means cutter faces outside the target were kept (seen with EXACT on 5.0) - under a success reply, in the target's material.
- bl_audit_placement runs only the tests you switch on - bounds for containment, floor for floating/sunken, check_overlaps=True for collisions - so a bare call returns all-zero totals having tested nothing. Its overlaps are bounding-box candidates; confirm with bl_objects_overlap.
- bl_set_shading's auto_smooth_angle: up to 4.0 it sets the mesh's auto smooth; from 4.1 it adds a Smooth by Angle modifier (it exports; bl_list_modifiers shows it) or, if that operator cancels (headless 4.2/4.4), marks sharp edges with no modifier. autoSmoothVia says which.

## blender_mesh_edit

- Read bl_bevel_edges' offsetAppliedBU - clamp_overlap (default on) can cap the offset - and selfIntersectingFacePairs: from Blender 4.4 clamping no longer stops a big bevel crossing itself. preserve_x=True flattens the bevel at the X ends; use it for tiles only.
- bl_uv_unwrap with no uv_layer unwraps into the ACTIVE UV layer and replaces whatever layout is there - replace only guards a layer you name. To keep existing UVs pass a new uv_layer name; judge a layout with bl_uv_info (texel density, bounds), not by which unwrap ran last.
- bl_vertex_info returns only the first 200 vertices unless you pass limit (max 20000) or indices - check verticesTruncated before acting on the rows. Each row's `co` is object-local and `world` is world space; with evaluated=True the indices are the modifier result's own.
- Judge contact with bl_objects_overlap - any distance test misses solids that interpenetrate - and use bl_closest_point_on_mesh for near misses, never vertex-to-vertex distance. A TOUCHING verdict means coplanar faces OR a thin real intersection the sampling missed.
- bl_mesh_quality's `concerns` never lists open edges - a hole shows only in checks.boundaryEdges.count - and it judges the base mesh, not the modifier result. Read `checks` and `notMeasured` (no UV layer means no UV verdict at all) before calling a mesh clean.

## blender_nodes

- bl_create_node_group leaves Group Input and Group Output unlinked, and an unlinked Group Output does not pass geometry through: the object it drives evaluates to empty and vanishes. Link into Group Output before bl_assign_node_group; bl_list_group_nodes reports outputReachable.
- bl_link_group_nodes into an input that already has a link REPLACES it with no error, and the tree's link count does not change; the displaced link comes back in replacedLinks so it can be restored. Only multi-input sockets such as Join Geometry keep both links.
- A Math node's inputs are all named 'Value' and a name reaches only the first: use 'Value_001' / 'Value_002' for operands two and three in inputs and sockets, or a second bl_link_group_nodes to 'Value' replaces the first. bl_list_group_nodes values:true lists identifiers.
- A Bump node added with bl_add_group_node keeps this build's default Distance: 1.0 up to 4.4 but 0.001 from 5.0, which renders almost flat. Always set it - inputs {"Distance": ...} when adding, or bl_set_node_property inputs on an existing Bump.
- bl_assign_node_group does not fail when an input does: a name the group does not expose, or a value that will not convert, is listed in inputsRefused while the call succeeds and the modifier stays. Read inputsRefused and inputsApplied after every assign with inputs.
- Change a geometry-node modifier's inputs by calling bl_assign_node_group again with inputs by name (updating the same modifier). A keyframe path needs the stored identifier: take it from bl_list_group_nodes' interface rows - it varies by build (Input_0 on 3.6, Socket_2 on 4.4).
- The compositor changes the render only while render.use_compositing is on (bl_set_compositing use_compositing); from Blender 5.0 scene.use_nodes stays on whatever is written (useNodesFixed). Judge by bl_compositor_info's compositorAffectsRender and blockers, not by the tree.
- Curves and points a geometry-nodes group generates carry no material - the object's slots do not reach them, so they render default grey while every call reports ok (measured on 4.4). Add a Set Material node inside the group with bl_add_group_node.
- Set geometry-nodes modifier inputs with bl_assign_node_group rather than by hand in run_python or bl_run_python: on 5.2 they live in mod.properties.inputs[identifier]['value'] and mod[identifier] raises, and on every build the write needs obj.update_tag() to reach the result.

## blender_sculpt

- The sculpt mask protects what it covers: bl_mesh_filter leaves a vertex masked at 1 where it is unless use_mask=false. Read it with bl_sculpt_mask mode READ, and CLEAR it before a filter meant for the whole mesh. A mesh never masked reads 0 everywhere.
- bl_mask_extract needs a mask first - bl_sculpt_mask FROM_VERTEX_GROUP, EXPAND or FROM_CAVITY. It runs Blender's own extract or slice under the build's name; the shell's thickness is its Solidify modifier's, which thickness sets.
- Run bl_symmetrize_mesh mode REPORT before a mirror: unmatched above 0 means mirrored weights, keys and bones will pick wrong partners. SNAP with a threshold fixes near pairs in place; SYMMETRIZE NEGATIVE_X copies the -X half onto +X and adds center vertices.
- Pass bl_retopo_edge_flow a whole loop - a lone vertex has four cross edges and is skipped; read verticesSet and skipped. Read bl_retopo_ring_report's loop ends first: nonQuad marks a triangle or n-gon in the flow, pole a 3- or 5-valence vertex.
- bl_set_face_sets GROW takes every face sharing a vertex with the set, not only an edge: one step from a cube's top takes all four sides. FROM_NORMALS joins faces across edges up to angle (default 60), so a cube is 6 sets at 60 and 1 at 100.
- bl_remesh_mesh VOXEL target_faces derives the size, but the count steps with the voxel grid: a 2-unit cube gave 486 or 726 faces, never 600. Read settings.attempts and withinTolerance; the run closest to the target is the one kept.
- bl_sculpt_brush_settings radius is a radius on every build - 5.0+ stores the diameter, written doubled. From 4.3 no sculpt brush exists until sculpt mode is entered, and direction and a brush choice need sculpt mode: pass object. Choosing one is refused on 4.4.
- bl_sculpt_detail_flood_fill runs on the mesh, not Blender's operator (it crashed headless 3.6, 4.4 and 5.0). Masked edges stay, so a full mask splits nothing - read edgesOverDetail after; boundary edges split but never collapse.
- bl_retopo_quad_from_strokes takes 2 strokes as rails or 4 as the sides in order, each starting where the last ended (one drawn the other way is turned round). Read strokesReversed and cornerGaps; with object, a shared side's points weld to its vertices - 11 on a 10-quad side.
- Match a drawing by numbers (book: Shaping a model to a drawing): solve each view, pinned on a model sheet; score a region with bl_compare_to_reference; move points with bl_warp_to_reference; stop when maxPxAfter reaches maxTargetResidualPx. Build mouth loops before shaping.

## blender_print

- Print sizes are millimetres: one Blender unit is the scene's unit scale x 1000 mm, so 0.04 in a metre scene is 40 mm. Read mmPerUnit in each reply, and size a model with bl_print_scale (fit_mm, or between two points with distance_mm) rather than by eye.
- Run bl_mesh_quality print_ready before the other print tools: an open or inside-out mesh has no walls, so bl_print_wall_thickness counts its faces as unmeasured, not passed. Thin faces group by shared edges - a slab's top and bottom are two regions.
- Score support before printing: bl_print_overhangs gives the area past the angle, bl_print_orient the direction with the least, and apply puts that face on the bed with matchesPrediction to check.
- Put a bl_print_openings hinge on the outer edge, as a real one: an axis inside the solid lets the part turn about 5 degrees before it meets the body. Read swingDegrees, one way and the other, before calling a door done.
- bl_print_split cuts equal slices that fit the volume less margin_mm and keeps every part closed; check allFit and allWatertight. For text or binary STL pass stl_ascii to bl_export_scene; a .3mf carries millimetres and one object per mesh.
- Mating parts take fit, on the diameter for PLA: press 0.0 mm held tight in print; slide 0.2 and loose 0.4 are starting points to test. bl_print_split pins default to press, bl_print_openings to slide (press is refused on a hinge); fit diameterMm is measured off the hole and pin.

## blender_mesh_ops

- bl_poke_faces gives a face of n corners 1 vertex and n edges and makes it n triangles: a cube poked whole is 14 vertices, 36 edges, 24 faces. Omit faces to poke every face; offset moves each centre along its face's normal.
- bl_rotate_edges turns only an edge with exactly two faces and keeps every count; a square's diagonal 0-2 becomes 1-3. Find the edge with bl_select_edges, and read rotated for the new edge index - the old index is gone.
- bl_beautify_faces takes triangles only: triangulate first with bl_clean_mesh. method AREA evens a flat region (a sliver pair's smallest angle 5.7 -> 11.4 degrees); ANGLE turns only where the surface folds, and on a flat region turns nothing.
- bl_make_faces_planar moves corners, so neighbouring faces change shape too. Read maxDeviationAfter and stillNonPlanar; raise iterations when faces that share corners stay over tolerance. Flattening one set of vertices onto one plane is bl_relax_loop mode FLATTEN.
- bl_bevel_vertices cuts a corner off: offset is the distance along each edge, so a cube corner at 0.5 becomes a triangle 0.5 along its three edges (8 -> 10 vertices, 6 -> 7 faces). offset_type DEPTH measures to the new face instead (0.866 along each edge for 0.5).
- bl_slide_vertices reads every rail before it moves anything, so two neighbours slid at each other by 0.5 meet at the middle. With toward, each vertex takes its edge that leads most that way; one with none stays and is listed in notMoved.
- bl_mesh_intersect cuts crossing faces into each other and deletes nothing: two quads crossing on a line go 8 -> 10 vertices and 2 -> 4 faces, the cut welded (separate NONE). Read changed: false means nothing crossed and nothing was written. To keep one side, use bl_boolean_op.
- bl_island_ids_attribute numbers pieces 0, 1, 2 in the order of each piece's lowest index, as an INT attribute; FACE joins faces through shared edges, so faces meeting at one vertex are two pieces. Read it back with bl_set_mesh_attribute action READ.
- bl_mesh_diff matches vertices by index only when the counts agree (byIndex); nearest compares by position always, and its hausdorff is the largest gap either way. Use space WORLD to count a moved object as changed; LOCAL ignores placement.
- bl_modifier_cost evaluates the stack top down on a copy: Subdivision Surface 2 on a cube is 98 vertices, an Array of 3 below it 294. Counts are exact, ms are this machine's wall clock; a modifier off in the viewport adds nothing unless include_hidden.

## blender_selection

- bl_select_linked, bl_select_similar and the other finders only answer indices - nothing is selected or written. Pass them to the tool that acts (bl_assign_material_to_faces, bl_mark_seams). bl_sort_mesh_elements renumbers the mesh, so find indices again after a sort.
- bl_select_linked with domain FACE and delimit SEAM, MATERIAL or UV stops at those edges: a 4 x 4 grid split by material at its middle column gives 8 faces from one seed, and all 16 with no delimit.
- Get edge indices from bl_select_shortest_path (its edges) or bl_select_boundary_loop (a face region's outline, as ordered loops), then mark or bevel them. A path's ties go to the lower index, so the same mesh gives the same path.
- bl_select_mirror works in the object's own axes and names every element with no twin (unmatched): use it to find where a mesh is not symmetric before mirroring weights or shape keys.
- bl_hide_mesh_elements only hides in edit and sculpt mode - renders and exports still draw hidden faces. A hidden face also hides the edges and vertices only it uses: one corner face of a grid hides 1 vertex and 2 edges.

## blender_mesh_measure

- bl_mesh_measure_attribute writes a measure and bl_select_by_attribute turns it into indices: VALENCE not 4 gives a quad mesh's poles, DIHEDRAL with max -45 its concave edges. On a closed mesh totalAngleDefect is 2 pi x eulerCharacteristic: 4 pi on a sphere.
- bl_set_texture_space auto false freezes the box Generated coordinates use, so a later edit stops sliding a procedural texture. size is a half-width, and a flat mesh's automatic box is 1 deep on its flat axis; read generatedRange after.
- bl_remove_interior_faces finds faces by sight, not topology: a box sealed inside another loses its 6 faces, and with the outer lid open only the inner floor stays hidden. Run dry_run first and read interiorFaces.
- bl_convex_decompose needs a closed mesh: an L prism of volume 3 becomes 2 hulls of 1 and 2, where bl_create_collision_hull's one hull holds 3.5. Read excessShare against tolerance; a ring needs several cuts before one helps.
- bl_snap_vertices_to_grid can land two vertices on one point - 1.02 and 0.98 on a 0.1 grid both go to 1.0 - and counts them in newlyCoincident; weld them with bl_merge_vertices or bl_clean_mesh merge_distance.

## blender_scene_tools

- bl_object_align and bl_object_drop_to_floor measure the evaluated geometry in world space (an empty is its origin) and move location only: a box dropped onto a slope rests on its high corner, not rotated onto it. Read aligned, resting and residual in the reply.
- Blender cuts a datablock name at 63 bytes before 5.0 and 255 from 5.0, with no error. bl_scene_name_collision_report lists names at that limit, names equal but for case, .001 suffixes and one name on an object, a material and an image.
- A rotated child of a non-uniformly scaled parent is sheared - its world axes are no longer square (cosine 0.6 at 45 degrees under a 2x stretch), which no location, rotation and scale can hold. bl_scene_scale_audit counts it with negative, zero and uneven scales.
- A modifier or constraint that lost its object evaluates as if it were not there, with no error: run bl_scene_dependency_report before an export for those dangling references and targets in no collection. bl_scene_unused_report lists slots no face uses.
- bl_set_parent leaves the parent inverse identity, so the child's local transform is its offset from the parent; a parent made in the viewport keeps one. bl_scene_transform_audit counts those, deltas, pivots outside the geometry and unapplied mesh rotation.
- bl_object_scatter puts each copy's origin on the surface, so set the source's origin to its base first (bl_set_origin). min_distance holds between origins - read measuredMinDistance - and the same seed gives the same places; bl_object_array's count includes the original.
- bl_apply_visual_transform writes where constraints put an object into its own transform; a kept Child Of acts again (an empty at (1, 2, 3) goes to (2, 4, 6)), so pass remove_constraints. bl_remove_constraint keep_result applies one constraint and nothing moves.
- bl_mirror_object flips one local axis and reverses a mesh's faces instead of a negative scale: the determinant stays +1 and the signed volume keeps its sign. Constraints and animated transforms are refused - apply them first with bl_apply_visual_transform.
- bl_rescale_scene scales root objects about the pivot (children follow), their location and scale keys, camera clip and focus, and point, spot and area power by the factor squared. Light radius, simulations and gravity are not scaled: read notScaled.
- bl_link_collection orders a parent's children by unlinking and relinking them, keeping each view layer's exclude and holdout flags; an UNLINK from a collection's only parent is refused. bl_snap_objects_to_grid by BOUNDS_MIN puts a kit piece's corner on the grid.

## blender_curves_fx

- A curve's length is the polyline it renders at resolution_u: bl_curve_measure reads a four-point unit circle as 6.2793 at 12 and 6.2836 at 64, against 6.2832. Pass a higher resolution to measure closer, and read lengthM in metres, not units.
- bl_edit_curve_splines reverse is Blender's Switch Direction: points reverse, each Bezier point's handles swap and every tilt is negated. A Follow Path then runs the other way; bl_set_curve writes the curve's settings, this its splines.
- Settled is a speed, not a position: the settle tools stop once the fastest point stays under settle_speed for settle_frames. Read settled and lastSpeed from bl_rigid_body_settle or bl_cloth_settle; a world with a baked cache is refused - free it with bl_bake_physics clear first.
- Before simulating, run bl_rigid_body_overlap_report: bodies that start inside each other are thrown apart on the first frames. TOUCHING is resting contact and fine; INTERSECTING or INSIDE pairs need moving, or a bl_rigid_body_settle drop from clear positions.
- bl_curve_subdivide keeps a Bezier curve's shape exactly (de Casteljau). Its handles become ALIGNED, since AUTO ones would be recomputed and move it. bl_curve_measure lengths then differ by float32 noise, about 1e-5 m on 4.5 m at resolution 1024.
- A NURBS point's weight pulls the shape toward it: on a 3-point order-3 endpoint curve, middle weight 5 lifts the midpoint from 0.5 to 0.833 of the point's height (2.5 / 3). Set them with bl_edit_nurbs; bl_curve_resample, bl_curve_fit_bezier and bl_curve_bend_check refuse NURBS.
- A bevelled curve folds into itself where it bends tighter than its tube's radius. bl_curve_bend_check uses that radius as the default limit: a unit circle of four AUTO points bends at about 0.99 m, so a bl_set_curve bevel of 1.5 m fails and 0.1 m passes.
- bl_curve_offset_2d trims the offset wherever it comes nearer the source than the distance: a 2 x 2 square at -1.2 collapses and is refused, and a dumbbell at -0.3 loses its 0.4 bar and splits in two. A closed spline grows with a positive distance; an open one moves left.
- bl_curve_boolean_2d regions are even-odd: a spline inside another is a hole, written clockwise. Check the areas: UNION plus INTERSECTION is areaA + areaB (7 + 1 for two 2 x 2 squares overlapping 1 x 1). An INTERSECTION of shapes that do not meet is refused, not empty.
- bl_point_cloud_points APPEND keeps a cloud's points and radii (3 at 0.2 stay 0.2 beside a new 0.5); REPLACE keeps only the new. Python cannot size a cloud before 5.2, so new data is made by an applied Points node and swapped in: read maxPositionError and readBack.

## blender_curve_cache

- A body change through bl_set_text clears every character's formatting, so set the words first and bl_set_text_format after. Bold and italic draw in font_bold and font_italic, which default to the regular face: styledWithoutFace names the styles that will look plain.
- Groomed hair follows its own strands, not the surface: disconnect it with bl_particle_hair_connect connect false before moving the emitter's vertices, then connect - rootDistance goes back to 0. Hair never groomed is regrown from the surface each frame either way.
- A Bevel or curve profile has no working preset from a tool: setting preset changes the label and not one point, so give bl_edit_curve_profile the shape as points. A curve has no profile until its bevel mode is PROFILE - pass use true on the first edit.
- A cache opened by bl_set_cache_file file gets scale 1, velocity '.velocities' and unit SECOND, which Blender's own open left at 0, '' and FRAME - read importerDefaultsApplied. Its objectPaths are the object_path values bl_add_modifier MESH_SEQUENCE_CACHE takes.
- bl_export_mesh_cache, bl_bake_sim_to_shape_keys and bl_gp_from_mesh_animation step every frame of the range: another object's live simulation (a boid emitter) is refused unless allow_simulation. Each reads its result back - check playbackMatches or maxPointError.

## blender_graphs

- Copy a node graph in two calls: bl_list_group_nodes spec=true, then bl_build_node_graph with group (a new group) or tree plus replace=true (a material, world, light or the compositor). Read matchesSpec and differences: sockets go by index, so a spec from another build can differ.
- bl_node_group_input_usage calls an input DEAD when only a branch that reaches no output reads it, or a nested group that ignores its own input; a modifier value on a DEAD or UNREAD input is setButIgnored - the value changes nothing.
- bl_arrange_nodes puts the output node's column on the right, where the output was, and each node one column left of the furthest node it feeds; frames stay put. Heights are estimated: node dimensions read 0 in a background Blender until the editor draws them.
- bl_scatter_on_surface density is points per square unit of the surface's own space: 5 on a 4 x 4 plane expects 80. Blender's bundled Scatter on Surface exists only from 5.0; this works from 3.6. distance_min switches to Poisson spacing.
- bl_inspect_node_output reads a field output with socket or domain (POINT, FACE...) on the geometry reaching the Group Output. A compositor node is read with tree scene:compositor: one render, linear RGBA. A Viewer node's image is a 256 x 256 placeholder in a background render.
- bl_modifier_to_geometry_nodes keeps its new group only when the evaluated mesh matches the modifiers' vertex for vertex and face for face, else takes it all back. Before Blender 4.4 the Subdivision Surface node has no limit-surface switch: turn use_limit_surface off to convert.
- A script that links a closure leaves the Evaluate Closure with no items, and an item named unlike the closure's reads its default with no error - a cube lifted 0, not 6. bl_sync_node_signature (Blender 5.0+) copies the items and keeps links by name.
- bl_node_graph_cost links a copy's Group Output to each node on the geometry chain in turn: ms is that step's own share. A field node is timed with the node reading it, a zone's inside with its output. Compare times within one reply, never across machines.
- bl_diff_node_graphs matches nodes by name: settings, socket values by index, links, interface. Pass spec to compare a tree with a saved bl_list_group_nodes spec; a copy made by bl_build_node_graph reads identical.
- bl_material_to_principled rewrites a Diffuse, Glossy, Glass, Emission, Transparent or Mix / Add Shader surface as one Principled BSDF, no bake: Mix(Transparent, X) by f is alpha f, Mix(Diffuse, Glossy) by a mask is metallic from the mask. Renders match before and after.
