# Chapter 12. Rendering and compositing

## What you'll be able to do after this chapter

- Pick a render engine by measuring one frame, not by assuming.
- Render a still and an animation, and prove that files were written.
- Use a graphics card for a Cycles animation, and know what the defaults leave on the processor.
- Switch the compositor on in a way that actually changes the render, on any tested build.
- Check a sequencer cut for gaps and drift, edit it as a whole, and carry it out as an EDL or a subtitle file.

Everything in this chapter uses MifBlender only.

## Look first

A path in a reply shows the agent nothing. `bl_render_still` can return the render to the model as a picture, for about 800 tokens. A second tool, `mif_view_image`, shows a PNG file on disk, such as one frame of an animation. Make "render it small and look" the last step of every visual task. It's cheap, and nothing else replaces it.

## Choosing an engine

Blender has three engines you'll meet: EEVEE (fast, approximate), Cycles (a path tracer) and a quick preview engine.

**Ask for the engine by its plain name.** Pass "EEVEE", "CYCLES" or "WORKBENCH" to `bl_set_render_settings`. The tool turns that into the identifier the running build uses. Don't write the identifier yourself, and never work it out from the version number. EEVEE's identifier is one string on Blender 3.6.23, a different string on 4.2.17 and 4.4.0, and the first string again on 5.0.1 and 5.2.1.

![Five boxes, one per tested build, showing the EEVEE identifier: one name on 3.6.23, a second name on 4.2.17 and 4.4.0, and the first name again on 5.0.1 and 5.2.1.](../assets/diagrams/14_eevee_identifier.svg)

*Figure: A name that changed and changed back. A check on only the oldest and newest builds passes.*

This is the nastier kind of version bug. Code that hardcodes the first name works on the oldest build you test and on the newest, and fails only in the middle.

**Time one frame before you choose.** A whole series of clips was rendered in EEVEE on the assumption that a path tracer costs minutes a frame. Nobody had measured. On that machine, Cycles rendered a 103,000-triangle vehicle with chrome, glass and an image-lit environment, at 1500 by 900 with denoising, in 16 seconds. That is one machine and one scene. The lesson is to measure yours.

**EEVEE can give the wrong answer, not only a rougher one.** On that same scene, EEVEE rendered faces inside the wheel wells nearly black and a chrome bumper flat white. Time went into adjusting materials that were already correct. Judge metal, chrome and glass in Cycles.

**EEVEE drops shadows when its shadow pool fills.** On Blender 5.0.1, a scene of about 70 lights overflowed it. Blender printed "Shadow buffer full" to its own console, the render reply said nothing, and lights shone through a solid body. Raising `shadow_pool_size` to 1024 in `bl_set_render_settings`'s `eevee` group fixed it. The group refuses a setting the build lacks and lists the real ones, so read that refusal rather than guessing a name from an older build.

**The preview engine doesn't draw lights or armatures.** On Blender 5.2.1 a frame of only those came out empty and fully transparent.

## Measuring before the long render

From MifBlender 1.5.1, two tools answer "how long" and "how many samples" with numbers before you commit to a render. Load the checks pack (blender_checks in `MIF_TOOL_PACKS`) to get them.

**Time it small first.** `bl_render_time_estimate` renders the current frame twice, small, and fits a straight line to the two times: a fixed overhead plus a cost per pixel per sample. A 4 by 4 one-sample render, after a warm-up render that pays the one-off costs, gives the overhead. A probe a quarter of the target's width and height by default, at the target's samples, gives the cost. From those it answers seconds per frame and for the whole range, for the scene's own size and samples or for ones you pass. The scene isn't changed, and the probe files are removed. The model is a design choice, and the reply says so: content that changes over the frames, adaptive sampling, denoising and caches built once aren't in it. Treat the answer as a floor for a range whose later frames are heavier. The reply also says when one frame would run past the 150 seconds one call may take, which means the render belongs in `bl_render_animation`. If the probe measured no more work than the 4 by 4 render, the reply says so; raise the probe's share.

**Measure the noise, then decide on samples.** `bl_render_noise_report` estimates the noise in a rendered image, overall and on a grid of tiles (4 by 4 by default), noisiest tile first, and changes nothing. It reads luminance with a standard fast estimate of Gaussian noise. In the test, a flat image read 0, and an image with noise of 0.05 added read 0.05 within 15 percent, the same from its PNG. The trap is that edges and fine texture read as noise too. A busy frame scores worse than a plain one at the same samples. So compare like with like: one frame at two sample counts, or the tiles of one flat surface. A single tile far above the median, which the reply gives as `maxOverMedian`, says where a denoiser or more samples are needed, rather than more samples everywhere.

## Stills

A still render has two habits attached.

**A still puts its one-render settings back.** The resolution, percentage, samples and output path you pass to `bl_render_still` are for that render only. Afterwards they're put back, and the reply's `settingsRestored` names each one with the value it was put back to. An older add-on left them in the scene, so a small test still left the scene small and its output path in place for the next render. On an add-on whose reply has no `settingsRestored`, put them back yourself. The sample count goes to whichever engine is active at that moment, so set the engine first.

**"Finished" isn't a file.** Blender's render returns finished whether or not a file appeared. The render tools check the disk and report whether a file was written. Read that field.

**Many views in one call, for review.** From MifBlender 1.5.1, two tools make a set of pictures to look at together.

- **`bl_render_batch` renders every camera you name at every frame you name**, one file each, and can tile them into a contact sheet, one row per camera by default. Each render is a normal still render, measured on disk, and the scene's camera and frame are put back after. It takes up to 64 renders a call, and starts no new render after 120 seconds by default. A frame that would step a live simulation is refused unless you allow it: bake first (Chapter 11). Without overwrite, a file already there is refused, so a second batch into the same folder needs a new prefix or the switch. Its `sheet` is a file path, not a switch. In the test, two cameras at two frames made four files and a sheet whose rows showed each camera's own view.
- **`bl_capture_views` renders a subject from front, side and top** (any of Blender's six numpad views), each through a temporary orthographic camera framed on its box, one PNG a view, and removes the cameras after. A view's frame is the box's larger side in that view times one plus twice the margin: a 2-meter cube at the default margin of 0.05 is framed 2.2 meters across. Name the views in capitals: FRONT, RIGHT, TOP. It renders through `bl_render_viewport`, so it works in a Blender with no window too. Other objects inside the frame render as well, so hide what isn't the subject. It's in the utility pack (blender_utility in `MIF_TOOL_PACKS`).

## Animations

An animation can't be rendered inside one call. It can't finish inside the add-on's 150-second limit for one job. So `bl_render_animation` starts a second Blender on the saved file and returns. `bl_render_status` reports progress.

Everything follows from "the saved file":

- **Save after every change**, or the render shows the old scene.
- **Bake simulations first.** Chapter 11.
- **The render uses the scene's frame range**, not the preview range.

### Using the graphics card

**By default, Cycles animations rendered on the processor.** The second Blender starts with your saved preferences, and Cycles' device defaults to the processor. One preview ran at about 22 seconds a frame with nothing selecting a device, and about 3 seconds a frame once the render tool's graphics-card switch was on.

**The denoiser has its own device.** In one measurement on Blender 4.4.0, with Cycles on the graphics card, the default denoiser still ran on the processor and cost about seven seconds on a 1080p frame, four times the render itself. A denoiser that runs on the card removed that cost.

**Two more settings were worth 4.5 times.** Keeping render data between frames, and denoising on the card, made one out-of-process Cycles animation 4.5 times faster with the same frames. Blender 3.6.23 has no setting for denoising on the card.

**The same trap catches a still in a fresh Blender.** A Blender started with factory settings has no Cycles compute device chosen. Setting the scene's device to the graphics card then renders on the processor anyway, with no error and no warning. One face frame that took 2.4 seconds on the card took several minutes on three processor threads after the bridge was restarted, because the device had been chosen only in a one-off script. Choose the device type and enable the devices in the same call that renders, every time a Blender starts, and read back which device was used. From MifBlender 1.5.2, `bl_render_still` refuses that render before it starts, unless `allow_cpu_fallback` is true, and every Cycles reply's `device` says where it rendered. In one measurement the same frame took 69.27 seconds on the processor and 1.10 on the card. `compute_backend` on the same call chooses the device, and the choice stays for the rest of the session.

If no frames appear with the card switched on, the status tool's note may name the backend that failed, and the render tool can be told to use another.

**Rendering several clips at once has a ceiling, and it may not be the graphics card.** On one machine, three 1080p jobs at once each ran about three times slower, so nothing was gained. The card never reached full load. The processor did. Scene evaluation and image encoding were the limit. That's one machine. Measure before you run jobs side by side.

`compute_backend` takes CPU on `bl_render_still` and `bl_bake_texture_set`; Blender's own enum spells the CPU `NONE`, and CPU is an alias of it, with the reply's `device` saying CPU.

### Video files

- **A video renders silent by default.** A new scene has no audio codec set. Name one, and the scene's sound is carried at the scene's volume.
- **From Blender 5.0.1, choosing a video format has a second step.** The output has a media type, and a video format is refused while the media type is still "image". Blender 3.6.23, 4.2.17 and 4.4.0 take the video format directly. The settings tool, `bl_set_render_settings`, asks the running build.
- **A number past its limit is clamped, not refused.** An audio bitrate of 999,999 was stored as 384, or as 2,048 on 5.2.1. The settings tool reports the value kept. Compare it with what you asked for.

## Review renders

**The review set.** The standard review is clay, wire and final per view. `bl_render_still` takes `mode` clay, wire or clay+wire, which override the materials for one render and draw the wire with a wireframe copy of each mesh; `silhouette`, which renders every object one flat color on a flat background (`bl_render_viewport` takes it too, with a color per collection); and `preview`, which takes Bevel and AO nodes out of the shading for a draft (1.7 s down to 0.7 s on a weathered cube at 400 px). `solo_light` renders one light alone, and `cast_check` measures a gray sphere under the world and lights before the final and warns past a threshold: a blue world read hue 226 at strength 0.22. Every one puts the scene back, and `bl_set_render_settings` takes a `display` group for Workbench's light, color type and anti-aliasing. `mode` also takes the debug renders `normals`, `flat`, `materialId`, `objectId` and `uvChecker`. When a change seems to do nothing in one view, an `objectId` render from that camera shows which object really covers the spot. Two gaps in the wire: clay+wire draws no wire on collection instances, so render a real copy of an instanced prop for its wire shot, and a Workbench render has no wire overlay of its own, so `bl_render_viewport` with WIREFRAME shading in a Blender with no window draws the edges through a temporary Wireframe modifier and lists any frame of one flat color in `blankFrames`.

**Saving before a render.** `bl_render_animation` refuses a session that was never saved or has unsaved changes, and names the step: `bl_save_file` with `repoint_session: true`. A save without it writes a copy and leaves the session unsaved.

## Running Blender with no window

MifBlender can serve a Blender that has no window, for work nobody watches. Start it from a terminal:

```
blender -b --python-expr "import MifBlender; MifBlender.serve_forever()"
```

That Blender has no event loop, so the server takes over its main thread, and the command doesn't return until the server stops. From MifBlender 1.5.0 it takes its token from `MIF_BLENDER_TOKEN` in its environment, or else from the per-install token file, the same one a windowed Blender uses (Chapter 2). Set the variable once for both the server and Blender when a script launches them. In 1.4.0 a Blender started this way still used the old shared default token.

What works and what doesn't:

- **Modeling, baking, rendering and export work.** They don't need a viewport, and MifBlender's own test suites run this way.
- **The viewport tools refuse.** There's no viewport to place, and `bl_set_viewport_view` says so and changes nothing.
- **A playblast falls back.** `bl_render_viewport` makes a matching Workbench render instead, and its reply names which route ran.
- **A person still judges the look.** A Blender with no window has nobody watching it. Render stills and look at them, as at any other time.

### Rendering on another machine

Two tools render a saved scene on computers you set up yourself, called render seats. You list them in a seat config you write: each seat's address, its SSH user and the key file on this computer, the Blender program there (with the version filled in from this session's, so one entry serves every build kept there), a work folder, how many jobs it takes, and the memory it must keep free. The config lives at `~/.mifbridge/render_seats.json` unless `MIF_RENDER_SEATS` or the call names another. A seat is reached with ssh and scp and your own key, never a password prompt. Only Windows seats are built so far. Blender's own connection never leaves this computer, and its token is never sent. Load the offload pack (blender_offload in `MIF_TOOL_PACKS`) to get them.

- **`bl_render_seats` probes, and changes nothing.** For each seat it reports whether it answers, its Blender version against this session's, its available memory, the Blender jobs running there, and whether it's usable. It says where a render would go now. A seat that doesn't answer is listed with its error, so one call reads every seat.
- **`bl_render_offload` renders.** It cuts the frames into chunks, 10 frames each by default. A chunk renders here when this computer has the memory free (12 GB by default) and the machine-wide render slot is free. Otherwise it goes to a seat with memory and a job slot free. If nothing is free it waits, 10 minutes by default, then renders here and says so. Before anything goes out, this session's Blender packs every external file into a copy, and the seat's Blender opens the copy and checks that every file resolves. Every frame is checked for count, size, and not being blank before it's kept. A chunk that fails on a seat is abandoned once and rendered here, never retried there. The reply says where each chunk ran and why.
- **It refuses with nothing rendered or sent** when a seat runs another Blender version, a seat doesn't answer, the scene has unsaved changes, an external file is missing on this computer (it would render pink anywhere), or the output is a movie format, which can't be cut into chunks.
- **`bl_render_farm_job` writes a job file and submits nothing.** For a render farm you run some other way, it writes the frame chunks, each chunk's Blender command line, the output, and the external files a farm machine would miss, and reads the file back. It takes no address and contacts nothing. It's in the import pack (blender_io), not the offload pack.

Measured: four 64 by 48 frames, in two chunks, rendered on a seat over a home network in 24.9 seconds for the call, pixel-identical to the same frames rendered here. That's one small test scene on one seat. The tool is a port of a one-off router script that ran one setup's production renders for a day: 547 routing decisions, 258 of them to the second computer, 248 of those finished there and 8 fell back to rendering here.

Four traps:

- **The same Blender version on both ends.** A seat on another version is refused, not tried. Keep the build you render with installed on every seat.
- **A linked library may not pack.** On Blender 3.6.23 a linked library couldn't be packed, so nothing went to a seat and every chunk rendered here. On 5.0.1 it packed. The reply's `remoteClosed` says why the seats were closed.
- **Windows "free" memory isn't available memory.** Windows counts memory held as cache apart from free memory, though a new program can be given it. The tools read the available figure. On one 8 GB seat the two read 2.60 GB available and 2.70 GB free, and they drift apart as the cache changes. Read the available figure when you set a seat's memory floor.
- **An empty frame isn't one flat value.** Blender dithers 8-bit output by default, so a blank frame of one color reads a spread of one or two levels. A check that wants every pixel equal will pass a blank frame as a real one.

## Color management

Color management decides how scene values become the picture. It changes every pixel.

- **The default view transform differs by build**: one on 3.6.23, another from 4.2.17 on. The newer one renders dark colors about two stops lighter.
- **A new scene on 4.2.17 can start on the old default** even though the file's first scene uses the new one.
- **The lists of valid values read empty without a window.** In a windowless Blender, the color-management lists report a single placeholder while the property itself holds a real value. A tool that checks a value against that list refuses everything.

Pin it with `bl_set_color_management` before anyone judges a color, and before any comparison between two renders.

## View layers and passes

A view layer decides what a render includes and which separate images ("passes") it writes. MifBlender can create (`bl_create_view_layer`), list (`bl_list_view_layers`) and change (`bl_set_view_layer`) view layers.

Two details. "Indirect only", which hides an object from the camera while it still lights and shadows the scene, isn't a property of an object. Blender keeps it on a collection, per view layer. And listing view layers with their passes is a large reply, about 870 bytes for each layer. Pass a limit.

A collection that isn't linked into the scene, or an object in no collection, is invisible everywhere while every field on it reads perfectly. And "hidden" in Blender is four different properties in two places, two of them per view layer. The eye in Blender's outliner is a per-view-layer hide, separate from the object's own viewport-hide flag. An object hidden that way makes some operators refuse with a message about selection. The object report, `bl_object_info`, carries both.

**Read what an EXR holds without opening it.** A multilayer EXR carries every pass of every view layer in one file, and a viewer that shows only the first layer makes the rest look missing. From MifBlender 1.5.1, `bl_list_exr_layers` reads only the file's header and lists each part's channels and pixel types, the layers and passes the channel names make (a channel named ViewLayer.Depth.Z is the Depth pass of the layer ViewLayer), the compression and the pixel windows. Nothing is loaded. In the test, a multilayer header with a half-float color pass and a full-float depth pass, 64 by 32, came back as one layer, two passes and five channels, and a two-part file gave the same layers from its part names. A render result that was never saved has no file to read. Save it as a multilayer EXR first.

## The compositor

The compositor processes a render after it's made: glare, color grading, combining passes.

**It lives in a different place on newer builds.** On Blender 3.6.23, 4.2.17 and 4.4.0 the compositor is a node tree owned by the scene, behind a switch that's off by default. On 5.0.1 it moved. The add-on's whole compositor family was once written, committed and passing its offline checks, and was dead on 5.0: the first real call against a running Blender 5.0 answered with an error about a missing property. It was found by calling the running add-on, not by reading the code.

**One switch decides whether it affects the render.** That's the render's "use compositing" setting, on every build. From Blender 5.0.1, the scene's older "use nodes" switch is fixed on: writing "off" reads back "on".

**On Blender 5.3 the compositor is a stack.** 5.3 keeps a list of compositor effects, each with its own node group, run in order, and marks the single scene node group for removal in 6.0. `bl_set_compositing` takes `effects`, the whole stack in run order, and `active_effect`, and refuses both below 5.3. The two-render proof below still holds.

So don't judge the compositor by looking at its node tree. `bl_compositor_info` says whether the compositor affects the render and lists what blocks it.

**Nodes change between versions too.** On Blender 5.2.1 the glare node takes its type from an input socket, not from a node property. A render-layers node's list of layers is filled in at run time, so the list read off the node's class is only a placeholder, and checking a value against it refuses every real layer.

`bl_build_pass_composite` builds a tree that puts a render's passes back together, and removes what it built if it fails partway.

**Change a mask in place.** A mask limits a compositor effect to part of the frame. `bl_create_mask` makes a new one. From MifBlender 1.5.1, `bl_edit_mask` lists and edits one that exists: layers added, removed or renamed, with their invert, alpha and blend, splines added from points or a circle or square, points replaced, feather, closed and fill, each change read back. Coordinates run 0 to 1 across the frame from the bottom left, so a square of size 0.2 at the center has its corners at 0.4 and 0.6. A layer whose points are keyed refuses any change to its structure, such as removing a spline or changing a spline's point count, because its keys are stored by index and would move onto other points. Make a keyed mask again instead.

> **What goes wrong: a compositor that silently did nothing**
>
> On Blender 5 the tool that switches compositing on, `bl_set_compositing`, wired a link that was invalid on that version. Nothing reported an error, and the compositor report listed no blockers. The render came out exactly as it would have with no compositor.
>
> **The habit:** prove the compositor with two renders. One with it on, one with it off, same frame, compared pixel for pixel. If they're identical, it isn't running.

**More compositor and line tools.** `bl_add_group_node` takes `library`, a bundled or library group of the tree's own kind (the compositing essentials on 5.0 and later), and `bl_set_compositing` takes `device` and `precision` (4.2 and later). `bl_comp_apply_to_image` runs a compositor node group on an image (Chapter 6). `bl_set_lineart` sets Line Art's usage and masks on objects, materials and collections, and `bl_set_linestyle_modifiers` sets a Freestyle line style's color, alpha, thickness and geometry modifiers, caps and dashes. `bl_set_viewport_shading` takes `overlay`, the viewport overlay's own settings; it is refused in a background Blender.

## Drawn lines

Blender draws outlines two ways: Line Art, a Grease Pencil modifier that traces the scene's edges, and Freestyle, which draws strokes into the render by line sets and line styles. From MifBlender 1.5.1, two tools set what each reads. Load the motion pack (blender_motion in `MIF_TOOL_PACKS`) to get them.

- **`bl_set_lineart` reads or sets the Line Art settings on one object, material or collection**: whether it's drawn, only occludes, or is left out; its crease override; its intersection priority; and its mask bits. Those settings live on the things being drawn, not on the modifier, which is why a Line Art modifier that draws too much is fixed on the objects. With no settings passed, it only reads. Each value is written by its own declared type, and if a later value is refused, the earlier ones are put back. The names are the same from 3.6 to 5.2.
- **`bl_set_linestyle_modifiers` shapes a Freestyle line style**: color, alpha, thickness and geometry modifiers added, edited or removed, and the style's caps, chaining and dashes. A color modifier can take a ramp of stops. The modifier types are read off the running build, so ask for one by name and let the tool refuse one the build lacks. Everything is checked before the first change, and a refusal partway removes what the call added. `bl_set_freestyle` makes the line sets and their styles first.

## Cutting in the sequencer

Blender's sequencer edits strips of picture and sound on numbered channels into one cut. From MifBlender 1.5.1, the tools below check a cut, edit it as a whole, and carry it out to other programs as standard files. Each reads its result back. Unless you name a scene, they use the scene `bl_add_strip` would, which from Blender 5.0 is the workspace's sequencer scene.

**Audit the timeline before you render it.** `bl_vse_gap_report` reads a timeline for frames with no picture, gaps on each channel, strips that run past the scene's range, media files missing from disk, and muted strips, and changes nothing. A sound strip is never counted as picture, so a stretch covered only by music is still reported as having no picture. In the test it found a 10-frame hole at frames 21 to 30, a strip running 10 frames past the end, a muted strip, and an image whose file had been deleted.

**Ripple edits move everything after.** `bl_vse_ripple` deletes a strip and closes its time, closes the gaps, or inserts empty frames, and moves every later strip together, across the whole timeline by default or one channel at a time. Blender, given a strip moved onto an occupied frame, shuffles it to another channel. The tool orders its moves so that never happens, reads every strip's channel and range back, and puts every move back if one strip isn't where the plan put it. Keys on a strip's own properties, such as its fades, move with it. Three behaviors to expect:

- A delete closes only the frames no other strip still covers. In the test, a strip at 21 to 40 was deleted while a strip on another channel covered 30 to 50, and only 21 to 29 closed.
- An inserted gap doesn't cut a strip that plays across the insert point. The reply names it. Split it first with `bl_edit_strip`.
- An effect strip follows its inputs. A move that would shift one input of an effect and not the other is refused, and so is a locked strip that would move.

**A speed change is exact, and from Blender 4.2 only.** `bl_vse_retime` plays a movie, image, scene or sound strip faster or slower as a whole, by a speed or by the frames it should fill, or resets it. Blender's own operator doesn't land on the same length on every build: 10 frames at half speed came out 21 frames on 4.2.17, 19 on 4.4.0 and 20 on 5.0.1 and 5.2.1. The tool runs it again, scaled by what it gave, until the length is the source's frames over the speed, and reads the length back off the strip. In the test, 10 frames at 0.5 became 20, and at 2 became 5. Writing retiming keys directly would be simpler, and it was tried: adding one crashes Blender 4.4.0 and 5.0.1 on a strip with no keys yet, and moving the last key collapsed a 4.4.0 sound strip to nothing in one run and crashed Blender in another. So the tool never writes a retiming key. Blender 3.6 has no retiming, and the tool refuses it there by name. Retime a strip before you trim it, and reset a retimed strip before you retime it again; it refuses both orders.

**Picture and sound drift apart when the rates differ.** A movie strip plays one of its frames per scene frame whatever its own rate, while a sound strip plays in real time. `bl_vse_sync_check` pairs each movie with the sound strip that reads the same file and reports the offset and the length difference in frames, movies with no sound strip, and movies and scene strips at another frame rate. It changes nothing. One frame of difference is allowed by default, because an encoded sound track often runs a frame long. In the test, a sound strip nudged 3 frames off its movie was caught, and a 24 fps movie in a 30 fps scene held 24 frames against 30 frames of its sound. `bl_set_sequencer` takes the cache levels and the proxy folder, and the render tools no longer refuse a sequencer scene with no camera, which Blender renders.

**Carrying a cut out as an EDL.** `bl_vse_export_edl` writes the cut as a CMX 3600 edit decision list, the plain-text form editing programs read to rebuild a timeline from the source files: one picture channel and up to two sound channels, with source and record timecode for each strip, non-drop-frame, the scene's first frame at 01:00:00:00 by default. It parses the file back. An EDL carries cuts only. Transitions, effects, titles, color cards, metas, muted strips and retimed strips have no event, and the reply lists each as not carried, so a retimed shot has to be rebuilt at the other end. A strip running past the scene's range is clipped. In the test, two image shots, one trimmed by 2 frames, and a 2-second sound at 24 fps made three events with exact timecode, and a color card was listed as not carried. It's in the import pack (blender_io in `MIF_TOOL_PACKS`).

### Subtitles and dialogue

Three tools handle subtitles and dialogue. Load the subtitles pack (blender_subtitles in `MIF_TOOL_PACKS`) to get them.

- **Out.** `bl_vse_export_subtitles` writes the sequencer's text strips as an .srt or .vtt file, by the extension, one cue per strip, timed from the scene's first frame to the millisecond, and reads it back. At 24 fps in a scene that starts at frame 1, a strip on frames 25 to 48 is the cue from 1.000 to 2.000 seconds. Muted, empty and out-of-range strips are skipped and named, a strip past the end is clipped, and cues on screen at the same time are listed as overlaps.
- **In.** `bl_vse_import_subtitles` reads an .srt or .vtt file into text strips, one per cue at its own frames, by default on the channel above the picture so the titles draw over it. A cue that overlaps another goes up one channel, so read the channels used. Styling tags are removed and counted, and a two-line cue keeps its line break. In the test, a cue from 0.5 to 1.5 seconds, read in at an offset of frame 200 at 24 fps, landed on frames 212 to 236. If Blender refuses one strip, every strip the call made is removed.
- **Music under dialogue.** `bl_vse_audio_ducking` keys a music strip's volume down under the dialogue strips, by 12 dB by default (the level times about 0.251), with ramps down before each line and back up after it, and evaluates the curve at every line against the level it worked out. Lines closer together than the two ramps are merged, so the music stays down between them. The trap is fades. Ducking writes the strip's volume keys, so a music strip that already has volume keys, such as a fade in, is refused. With replace on, its keys are deleted first, fades included.

## Comparing against a reference

`bl_compare_to_reference` compares a render with a reference image. Use it as a measurement to go with a look, not in place of one. Pin the view transform and the exposure first, or you're comparing color management.

With `rows`, it compares silhouettes row by row and keys a gradient backdrop per row.

Compare the whole silhouettes in a view before trusting a part's score in it. A reference camera that framed the model 24 px higher than the art made one part's overlap read 0.18 where it was about 0.45 once the silhouettes were aligned, and every earlier number from that view carried the error.

A silhouette score also needs to know where the subject ends. Render with a transparent film and save as RGBA, or give it a mask: `reference_mask` for the reference, or `subject_key` to key its background off by color. Given an opaque render, the tool refuses and says which of these it needs. Chapter 5, "Building to reference images", covers what the score can and can't see.

A mask file is read by its alpha, or, with no transparency, as luminance above 0.5. So a render colored one flat color per part isn't a mask: a dark color such as pure blue drops out as a hole. Make it white on black first. A mask file outranks a background key, so when a pale subject sits on a light background and keys away, pass the clean mask you cropped it with.

## A prompt that works

> Before you choose an engine, render one frame at final size in EEVEE and one in Cycles, tell me the seconds for each and show me both. Then render the clip with bl_render_animation from the saved file. When it finishes, give me the count of frames on disk, and the mean pixel difference between the first, middle and last frames.

## Checklist: rendering and compositing

- [ ] The engine was set by its plain name, and one frame was timed in each candidate engine.
- [ ] After test stills, the reply's `settingsRestored` was read, or on an older add-on the settings were put back by hand.
- [ ] The file was saved after the last change and before the animation render.
- [ ] The render range is the scene's range.
- [ ] A Cycles animation was told to use the graphics card, and the denoiser's device was checked.
- [ ] The reply said a file was written, and the frame count on disk matches the range.
- [ ] A video has an audio codec if it should have sound.
- [ ] An edit's timeline was audited with `bl_vse_gap_report` and `bl_vse_sync_check`: no frame without a picture, no missing media, picture and sound in step.
- [ ] The view transform is pinned.
- [ ] The compositor was proven with an on-and-off pair of renders.
- [ ] On a Cycles still, the reply's `device` says the frame rendered on the device you meant.
