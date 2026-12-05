MifBlender 1.5.2.

735 tools (1.5.1 had 724), tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **Check a render before it runs.** `bl_render_preflight` looks at a scene for every way a render can run and come
  out wrong without saying so: the camera, the output folder, the compositor switches, the passes the compositor reads,
  missing images and the render device. It changes nothing.
- **Compositor recipes.** `bl_compositor_recipe` puts a named chain on the scene compositor - denoise, glare, a grade
  with a 1D LUT, lens distortion, a file output, or several in order - switches the compositor on, and renders one
  small frame with and without the chain so you can see that it changed the picture.
- **Where two meshes cross.** `bl_mesh_crossing_report` gives the intersection of two meshes as loops of points, each
  with its length and how deep it goes. Instances count as geometry.
- **Rigging and skinning.** `bl_weights_smooth` smooths a skin's weights along its edges and normalises them;
  `bl_limit_weights` keeps each bone's weights inside a capsule round the bone; `bl_rig_deform_test` takes a sweep
  that turns each bone through a range of angles and measures what the mesh does.
- **Multires.** `bl_multires_manage` adds levels, applies the base, reshapes from another mesh or rebuilds lower
  levels from a dense one, and reports the levels and the largest displacement before and after.
- **Moving parts for 3D printing.** `bl_print_motion` sweeps hinges and slides through their range and reports the
  first collision and the gap at each step against the fit, without moving anything.
- **Cloth hems.** `bl_hem_fold_report` measures a garment's hem: folds per metre, how far they go in and out, and
  whether it reads as cloth, flat, crumpled or banded.
- **Faces.** `bl_fill_eye_well` brings the skin between an eye and its socket rim forward to the face.
- **Review marks.** `bl_map_review_marks` reads coloured marks a reviewer drew on a render and says which objects,
  materials and vertex groups they cover.
- **Error reports you keep.** `bl_error_report` writes an anonymised report of failed calls to a local file; nothing
  is sent anywhere.
- **Writes read themselves back.** Tools that change the scene answer `readBack`: what they read again from Blender
  after the change, so a write that did not take shows up in the reply.

Fixed:

- **Glare on Blender 4.4.** The compositor's glare threshold now reaches the setting Blender 4.4 actually uses; before,
  a glare could be built and change nothing in the frame.
- **A GPU render that would fall back to the CPU says so.** When the scene asks Cycles for the GPU and no GPU device
  is enabled, the render is refused with the reason and the backends that do have a device, instead of rendering
  slowly on the CPU without a word. `allowCpuFallback` lets it render on the CPU anyway, and tells you.
- **Overlap checks name a lamp or camera first.** `bl_objects_overlap` and the crossing report refuse an object with
  no surface before they evaluate the scene.

The book: Building Games With AI Agents: The MifBridge Field Manual is free (CC BY-NC-ND 4.0) and covers MifBlender:
https://github.com/mifsopo1/MifBridge-Field-Manual/releases/latest
