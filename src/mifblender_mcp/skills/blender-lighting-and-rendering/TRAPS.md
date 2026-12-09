# Traps: Lighting and rendering in Blender, through MifBlender

The server's rules for the packs the `blender-lighting-and-rendering` skill uses (`mif_help('<pack>')` gives the same). Read a pack's section before you first use its tools.

## blender_lighting

- bl_light_exposure_meter uses Cycles' light: a point gives power/(4 pi) x cos/d^2, a spot the same inside its cone with no extra cosine, a sun strength x cos. On Blender 3.6 an area light gives pi/4 of 4.2's light for one power. exposureForMidGrey makes a grey card read 0.18.
- bl_camera_frame_object keeps the camera's direction and moves it to the nearest place where every vertex fits inside the margin; read allInside and marginsAfter, then bl_camera_frustum_check for what else the frame holds, cuts or clips.
- Cycles alone renders IES profiles (bl_set_light_ies) and bl_set_world use_as_light; EEVEE alone reads bl_set_light diffuse_factor/specular_factor and bl_set_light_shadow filter_radius/jitter. Replies flag this in engineHonoursIES, inertUnderThisEngine or measuredNoEffect.
- Soften a shadow by light type through bl_set_light: radius on POINT and SPOT, size/size_y on AREA, angle (radians) on SUN. bl_set_light_shadow soft_size is stored but changes no pixel on AREA or SUN lights (measuredNoEffect).
- Blender never refuses a taken name: re-running bl_create_light or bl_create_camera adds a .001 copy that also renders (a duplicate key light adds its energy to the first). Check nameWasSuffixed, and change existing ones with bl_set_light or bl_set_camera.
- Cameras and SPOT, AREA and SUN lights point down their local -Z, and rotations are radians. Aim with look_at (bl_create_camera, bl_set_camera) or bl_aim_object, which measures aimErrorRadians; do not verify aim by comparing eulers - Blender may return one 2*pi away.
- In bl_world_info, when colorLinked is true the world's light comes from colorDrivenBy (an HDRI or Sky Texture) and `color` is the unused socket value - judge by contributesLight and blockers. Passing color to bl_set_world unlinks that source for a flat colour.
- Some settings change no pixel in EEVEE or Cycles: bl_set_light_influence square and show_cone, and bl_set_light_shadow color; a sun's cascade_* settings and shadow buffer_clip_start act only under EEVEE on Blender 3.6. They are stored anyway and listed in measuredNoEffect.
- temperature (Kelvin) on bl_create_light and bl_set_light exists only where Blender's lights have it - not on 4.4 or earlier, yes on 5.0 - and is refused elsewhere; use linear RGB color there. It multiplies color, so keep color white unless you want a tint on top.
- In Cycles a lamp inside glass or any transmissive mesh lights surfaces outside it only through caustics, which render as noise the denoiser smears into crinkles; set the glass object's visible_shadow false with bl_set_object_visibility.

## blender_offload

- Run bl_render_seats before bl_render_offload: it reads each seat's Blender version, available memory and running jobs. A seat on another version refuses the whole offload, because a frame rendered there would not be this session's.
- bl_render_offload renders the SAVED file: save with bl_save_file repoint_session first. A file missing here refuses the call (pink everywhere); one that cannot be packed sends nothing and every chunk renders here. Read remoteClosed and each job's why.
- A bl_render_offload seat chunk that fails any step - its copy check, the render, a frame missing, wrong-sized or blank - is abandoned once and rendered here; the seat's frames never reach output_dir. Read summary.remoteAbandoned, and ok: false when a frame failed here too.

## blender_render

- Set a strip's speed with bl_vse_retime (length round(source frames / speed); Blender's operator lands a frame off on some builds), close gaps with bl_vse_ripple, and run bl_vse_sync_check before a cut: a movie plays a frame per scene frame, its sound in real time.
- Look at your work before you judge it: a path in a reply shows you nothing. bl_render_still with return_image true shows the render as an image, about 800 tokens. mif_view_image shows a PNG, BMP, JPG, GIF or WebP on disk: a bl_render_animation frame, a run_python render.
- Pass bl_set_render_settings engine as 'EEVEE', 'CYCLES' or 'WORKBENCH': the alias resolves to this build's identifier. A literal from another version is refused - EEVEE is BLENDER_EEVEE_NEXT on 4.2-4.5 and BLENDER_EEVEE before 4.2 and from 5.0; never derive it from the version.
- bl_render_still puts resolution, percentage, samples and file_path back after the render (settingsRestored lists them), so do not reset them; frame stays. samples goes to the active engine (samplesOn); set the engine first.
- Judge metal, chrome and glass in a Cycles render (bl_set_render_settings engine 'CYCLES'): at default settings EEVEE rendered a chrome part flat white and recessed faces near-black on a scene Cycles got right. Time one small bl_render_still before assuming Cycles is too slow.
- bl_render_animation renders the SAVED .blend in a second Blender, not this session - bl_save_file after every change. Unbaked rigid and soft bodies render frozen and unbaked cloth restarts if the range begins after its cache start: bl_bake_physics, save, then render.
- Pass gpu true to bl_render_animation for Cycles on a GPU - otherwise it uses the saved file's device setting, CPU by default. gpu true tries OPTIX, CUDA, HIP, METAL, ONEAPI; if no frames appear and bl_render_status's gpuNote names OptiX, rerun with gpu_backend 'CUDA'.
- bl_list_view_layers with_passes adds a ~60-entry pass map to every layer (~870 bytes each); on scenes with many layers pass limit. notRendering still names every layer whose use is off, whatever the limit.
- Colour management changes every pixel: the default view transform is Filmic on 3.6 and AgX from 4.2 (a bl_create_scene scene on 4.2 starts on Filmic), and AgX renders dark albedos about two stops lighter. Pin it with bl_set_color_management before judging colour.
- bl_render_batch tiles each camera and frame into a contact sheet and refuses frames that step a live simulation (bake with bl_bake_physics first). Before a long render, bl_render_time_estimate fits two timed renders; a frame over 150 s belongs in bl_render_animation.
