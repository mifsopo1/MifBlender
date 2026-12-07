MifBlender 1.5.3.

737 tools (1.5.2 had 735), tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **The Blender book comes with the add-on.** The add-on's folder now holds the book as plain Markdown at
  `MifBlender/book/`; start at `book/README.md`. Your assistant can read it offline, with no download.
- **Move a mesh to match a drawing.** `bl_warp_to_reference` moves a mesh so marked points land where a reference
  picture puts them: a vertex, a vertex group, a 3D point or a mark on a solved view, pulled to a pixel in one view,
  pixels in two views, or a 3D point. It reports each point's error before and after, in pixels and in millimetres,
  and how far vertices outside the falloff moved. `dryRun` shows the result without changing the mesh.
- **Where do points land in a camera's image?** `bl_camera_project_points` gives the frame position, the pixel and the
  depth of world points, says whether each is in frame, and names the first object standing in the way. It is read-only.
- **A gallery.** The repository README now has a gallery page with the game-ready remakes, shaded and as wireframe.

Fixed:

- **Camera solving stays inside its window.** `bl_solve_camera_from_reference` kept searching past the
  `searchDegrees` window you gave it, so the answer could land outside the range you asked for. It now stays inside
  the window.
- **Setup picks the right Blender.** A Blender version such as 5.2.2 was read as three separate numbers, and the add-on
  could be installed into Blender 5.0 twice. Versions are now read as versions.
- **A readable warning in the panel.** The line that says another Blender MCP is running was cut in the middle at
  sidebar width; it is now short enough to read whole and says which of the two cases it found.
- **`describe_endpoint` answers for Blender names.** Asking it about a `bl_` tool or a bare add-on op now reaches the
  Blender description instead of an Unreal lookup.
