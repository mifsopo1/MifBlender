MifBlender 1.5.1.

724 tools (1.5.0 had 469), tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **3D printing.** Check a model and get it ready for a printer, in millimetres: whether it will slice, wall
  thickness, overhangs, the best way up, real size, hollow shells, splitting into parts with dowel pins, mounts and
  openings, and a 3MF or STL file.
- **Print fits by name.** Dowel pins, seams and hinges take a fit - press, slide or loose - instead of a clearance in
  millimetres.
- **Roads.** `bl_build_road` lays a race road along a curve, and `bl_road_report` measures it.
- **Render on another PC.** `bl_render_seats` checks the render machines you list, and `bl_render_offload` renders an
  animation's frames on them and brings the frames back.
- **Many more tools** for modelling, mesh editing, UVs, materials, rigging, animation, curves, geometry nodes, sculpting,
  scenes, files and video.
- **Blender 5.3 support.** The supported range is now Blender 3.6 to 5.3.
- **macOS support: process memory and child-process tracking via the system library, and Blender.app resolved for
  review windows - contributed by Hudsoonvid.** The memory limits on background jobs and simulations now work on a
  Mac, and `bl_open_for_review` accepts Blender.app. Setup also finds a Blender installed through Steam,
  `--blender` takes a Blender.app, and on a Mac the server finds a Homebrew ffmpeg for GIF and WebP previews. On Linux
  and macOS a child process left open for you now starts in a session of its own, so a Ctrl+C in the terminal that
  started Blender does not end it.
  macOS: tested by the contributor on Apple Silicon with Blender 5.3; not tested by us.
  On a Mac: install uv (`brew install uv`), quit Blender, then run `uvx mifblender-mcp setup` in Terminal.

Fixed:

- **bl_import_mesh no longer clears the scene unless clear_scene is true.** Reading back an exported file used to delete
  everything else in the scene.
- **A baked material glows like its source.** A material built from an emission bake kept an Emission Strength of 0.
- **A DIFFUSE color bake warns that it is not the albedo**, and names BASE_COLOR, the pass for an albedo map.
- **Weathering preset "stylized"**: edge wear with no grime and no color variation, for flat stylized colors.
- **Checking on a bake no longer fills the undo history.**
- **No more false "server out of date" warning** from bl_status, and a call that timed out can be looked up with
  `bl_request_status`.

The book: Building Games With AI Agents: The MifBridge Field Manual is free (CC BY-NC-ND 4.0) and covers MifBlender.
Its update 2, for MifBlender 1.5.1, lands with this release:
https://github.com/mifsopo1/MifBridge-Field-Manual/releases/latest

Known issue on Blender 5.3.0: in our test runs, one long Blender session running every MifBlender operation in turn
crashed Blender inside its own rigid-body code when the frame changed. Each operation passed on its own, MifBlender's
suites pass on 5.3.0, and 1.5.0 does the same. It is being looked into.

The add-on zip is attached below as `MifBlender-1.5.1.zip`. To install or upgrade with uv: `uvx mifblender-mcp setup`
(or `--upgrade`).
