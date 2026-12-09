MifBlender 1.5.4.

741 tools (1.5.3 had 737), tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **The assistant reads the book without asking.** `bl_book` searches the Blender book that ships in the add-on
  (`MifBlender/book/`) and returns the few sections that best match a topic, with chapter, section and line. It is local
  and plain: no network, no embeddings. The assistant is told to call it before the first step of a kind of work new to
  the session (modelling, materials and baking, rigging, animation, lighting, geometry nodes, physics, rendering,
  export). Turn it off with the add-on preference *Use the book* or `MIF_BOOK=off`; with no Blender running it searches
  the copy inside the package.
- **Seven per-area skills.** The Claude Code plugin and the PyPI package carry one skill per kind of work (modeling,
  materials and baking, rigging, animation, lighting and rendering, physics, export and hand-off), each with that
  area's tools, the verification rules and the book chapter to read first. The plugin also carries the book's chapters.
  Any other MCP client reads the same text with `mif_help('blender-modeling')`.
- **`bl_pick_pixel`: which object, face and material a camera sees at a pixel.** It also gives the world point, the
  normal and the distance, and honours lens shift, sensor fit and orthographic cameras.
- **The collapsed viewport strip can be opened.** After the idle time the HUD shrinks to a one-line strip; clicking it now
  opens the HUD, the sidebar tab has an Expand HUD button, and the strip says "click to open".
- **More tools and options from use.** `bl_set_object_mode`; `bl_ray_cast` visibility from a camera to targets;
  `bl_clean_mesh` loose face islands and duplicate faces; `bl_fill_mesh_loop` mode `CENTER`; `bl_decimate_mesh` symmetry
  and non-manifold counts; `bl_compose_maps` format and quality; `bl_batch_rename` from the object's name; `bl_batch`
  from a file; self-intersection counts in `bl_mesh_quality`; `list_objects` render visibility; shadow-terminator offsets;
  and a game-ready verdict at the end of every mesh-building reply.
- **The README says what is known on each system.** Windows is tested on Blender 3.6 to 5.3, macOS was tested by a
  contributor, and Linux has been run headless by a user; official Linux support comes next release.

Fixed:

- **A bake into a just-excluded collection is refused again.** The check trusted a lazily rebuilt object list.
- **`create_force_field` and similar ops** no longer fail with "ViewLayer.update() returned a result with an exception
  set" on Blender before 5.0.
- **The game-ready verdict a build op already gave is kept**, with its budget and pass flag, instead of being replaced.
- **`save_file` to the session's own path** saves the session instead of answering `copy` true.
- **`export_mesh` with `bakeAnim`** no longer answers ok over a rig with no animation; the reply reads the curves back
  from the written file. A viewport-hidden mesh is refused before anything is written.
- **`bl_set_render_settings`** reports the exposure it wrote; **`bl_render_still`** reads a pixel region against the
  resolution it renders at, and its clay-with-wire view draws a wire on every mesh in the frame.
- **Smooth modifiers** say when they moved no vertex, and `bl_smooth_vertices` `laplacian` uses its own pass.
- **`set_curve` `fillMode`** is checked against the curve's own dimensions, so a 2D outline can be filled.
- **`bl_assign_action`** warns when NLA strips still drive channels the action does not key, and can isolate them.
- **`bl_warp_to_reference`** takes views whose pictures have different aspects.
- **`bl_objects_overlap`** says when ray parity has no answer for an open mesh.
- **A transport error says whether Blender died**, and a headless Blender answers `ping` and `request_status` while an
  operation runs.
- **`request_status`** takes `requestId` as well as `request_id`; `bl_duplicate_object` takes `object`.
