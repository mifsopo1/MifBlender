# Chapter 9. Lights, cameras and the world

## What you'll be able to do after this chapter

- Light a scene with typed calls and know which settings each engine actually reads.
- Aim a camera without doing angle math, and catch the empty frame before you render a clip.
- Measure the light on a subject, and the frame a camera holds, before the first render.
- Set up the world so it lights the scene the way you meant.
- Tell a real lighting problem from a viewport that isn't showing you the lights.

Everything in this chapter uses MifBlender only.

## Lights

`bl_create_light` and `bl_set_light` make and change lights. There are four kinds: point, spot, sun and area.

**A setting for the wrong kind of light is refused.** Blender itself wouldn't complain. The setting simply doesn't exist on that kind of light, and the write would vanish. The tools refuse it by name.

**How you soften a shadow depends on the kind of light.** A radius on a point or a spot. A size on an area light. An angle, in radians, on a sun. One shadow setting that sounds general is stored on every light and changes no pixel on an area light or a sun. The reply lists such settings under "measured no effect". Scaling a point or spot light's object doesn't change its radius: on 3.6, 4.2, 5.0, 5.2 and 5.3, in Cycles and EEVEE, a light object scaled 3 times cast the same shadow, and a radius 3 times larger changed it. An area light's size does follow its object's scale.

**Some settings belong to one engine.**

| Setting | EEVEE | Cycles |
|---|---|---|
| A photometric profile on a light | no | yes |
| Using the world as a light source | no | yes |
| A light's separate diffuse and specular strength | yes | no |
| Shadow filter radius and jitter | yes | no |

A clip that films three photometric profiles under EEVEE shows three identical plain cones, and every call still answers `ok`. The tool's reply says whether the current engine honors the profile. Read it.

A few settings change no pixel in either engine on any tested build: a spot's "square" and "show cone" options, and a shadow's color. They're stored anyway.

**Color temperature exists only on newer builds.** Lights gained a temperature in kelvin after Blender 4.4.0. The tool takes it on 5.0.1 and refuses it on 4.4.0 and earlier, where you use a color instead. Temperature multiplies the color, so keep the color white unless you want a tint on top.

**Light linking is version-bound too.** Linking a light to particular objects isn't in Blender 3.6.23, so the tool, `bl_set_light_linking`, refuses it there by name. It works on the four newer tested builds, with one catch: on 4.2.17, EEVEE ignores it. On 4.4.0, 5.0.1 and 5.2.1, EEVEE honors it.

**Read the links before you trust them.** From MifBlender 1.5.1, `bl_light_linking_report` reads which lights reach which objects and which objects cast each light's shadow, and changes nothing. It follows Cycles' rule, measured on 4.2.17 and 5.2.1: a light with no receiver collection, or an empty one, lights everything; one with an included member lights only what's included; one with only excluded members lights everything else. It names lights that light nothing and objects no light reaches, which the world may still light. In the test, an object excluded by both lights came back as lit by no light. On 3.6 it refuses by name, as the linking tool does.

> **What goes wrong: a second key light**
>
> A build step that creates the key light was run twice. Blender didn't refuse the taken name. It made a copy with a suffix. Both lights render, and a duplicate key light adds its energy to the first. The scene was simply too bright, and nothing in any reply said "error".
>
> **The habit:** read the "name was suffixed" field on every create, cameras included: `bl_create_camera` suffixes a taken name the same way. Change a light that exists with the tool that changes lights, and a camera with `bl_set_camera`.

> **What goes wrong: a lamp inside its glass**
>
> A point light was placed inside a glass lamp housing. In Cycles, the light reached the surfaces around the lamp only by paths that bend through the glass. Those render as noise, and the denoiser smeared the noise into crinkles on the lamp-lit surfaces. Turning off the glass object's visibility to shadow rays fixed it.
>
> **The habit:** when a light sits inside a transparent shell, tell the shell not to cast shadows.

**Aim a light like a camera.** `bl_create_light` and `bl_set_light` aim with `look_at` (refused beside `rotation`), and the reply's `aimErrorDegrees` is measured off the world matrix after the write.

**Where a highlight lands.** An eye's catch light was placed by reflecting the camera ray by hand. `bl_highlight_point` answers the point and normal where a light's mirror highlight lands on a mesh for a camera (within 0.003 m of the analytic point on a sphere), or, given a surface point, the light position that puts it there, with `apply` to move and aim the light. `bl_render_still` with `solo_light` renders that light alone.

### Measuring light before you render

A render tells you a scene is too bright. It doesn't tell you which light did it. From MifBlender 1.5.1, the lighting pack has tools that put numbers on light before the first render. None of them writes anything except the exposure solver.

**Meter a point.** `bl_light_exposure_meter` gives the light that each lamp, and a plain one-color world, put on one point, with occlusion, in watts per square meter and in lux, and the exposure that makes an 18% gray card at that point read 0.18. Its formulas were checked against Cycles renders of a white plane on 3.6.23, 4.2.17, 5.0.1 and 5.2.1: a 1000 W point light 2 meters away gives 1000 / (4π) / 4 watts per square meter, and 20 degrees off the axis that falls by the cube of the cosine. An image or sky world isn't measured, and is left out of the totals. The reply names what it doesn't model, such as a light's own node tree or light linking. From Blender 5.0 it reads a light's exposure and normalize settings too.

**On Blender 3.6, an area light gives less light for the same power.** Measured against Cycles renders, every area light shape on 3.6.23 put π/4 of what 4.2.17 and later put on a surface, for the same power: a 1-meter square light 2 meters away gave 18.38 watts per square meter against 23.37. So a light rig moved between a 3.6 file and a newer build changes brightness with no setting changed. The meter applies the factor on 3.6.

**Budget the rig.** `bl_light_power_budget` lists each light's emitted power, its share, and how many stops it sits below the key. Suns are measured per square meter and the rest in watts, so suns are budgeted as a class of their own. It flags a light under 2% of its class, which is probably doing nothing you'd see, and adds meshes whose material emits a constant. Given a point, it meters each light there, so the stops from the brightest light are the key-to-fill ratio on the subject. In the test, a 100 W and a 25 W light came out as the key and a fill 2 stops under it.

**Power isn't energy from Blender 5.0.** A 5.0 light has an exposure, which multiplies its power by 2 to that number, and a normalize switch, which when off multiplies by the size of its emitting surface. In the test, exposure 1 doubled a 10 W light to 20 W, and normalize off on a 0.5-meter area light quartered 40 W to 10. The budget and the meter both read them, and say so in `powerFrom`. Blender 3.6 to 4.4 have neither setting. `bl_create_light` and `bl_set_light` take `exposure` and `normalize` on 5.0 and later.

**A spot's cone doesn't concentrate its power.** Inside its cone, a spot puts on a surface what a point light of the same power puts there, with no extra factor for a narrow cone. Size a spot's power from its distance, not from its cone.

**Solve the exposure from a render.** `bl_solve_exposure` renders the scene camera small (64 pixels wide by default), measures the mean of the frame or a box in it, and sets the exposure that puts that mean on a target, 0.18 by default. It reads the linear values before exposure and the view transform, so the answer is exact whatever exposure is set now. Every render setting it touched is put back. In the test, a camera that saw only a 0.5 world wrote an exposure of log2(0.18 / 0.5), -1.474. It doesn't change the view transform. Under AgX or Filmic a linear 0.18 shows as their mid gray. At few samples, Cycles' noise moves the mean a little.

### Shaping light in Cycles

Two tools change what a light is. Both were measured in Cycles.

- **A gobo.** `bl_light_gobo` projects an image through a spot light, sized so the image's width spans the cone or an angle you give, and turned about the beam. It's built as a node chain on the light. EEVEE ignores a light's node tree, and in EEVEE the light rendered with no pattern on every tested build. The reply's `engineHonoursGobo` says whether the current engine will show it.
- **A light you can see.** `bl_light_emissive_mesh` replaces an area light, or a point light with a radius, with a plane, disk or sphere that emits the same power, and hides the light from the render. A lamp panel that shows in reflections and in the frame is the usual reason. Measured in Cycles, the plane put the same light on a white card as the area light it replaced, and a sphere came within 2% of its point light. On 3.6 the panel matches what 3.6's dimmer area light gave. A light's IES profile or gobo isn't carried over, and the reply says so.

## Cameras

**A camera faces its own negative Z axis.** So do spot, area and sun lights. Aiming by hand gets this wrong first. The camera tools take a "look at" point and derive the rotation, and `bl_aim_object` aims anything and reports the error that's left.

**Don't verify an aim by comparing angles.** An angle and the same angle plus a full turn are the same direction, and Blender returns whichever it likes. In one check the tool's formula gave 4.25 and Blender returned -2.03. They are the same direction. Compare directions, or use the reported aim error.

**A new camera takes over the scene.** `bl_create_camera` makes the new camera the scene camera unless `make_active` is false, and the reply's `previousSceneCamera` names the one it replaced. In a shared file, make a judging camera with `make_active` false. Switch cameras with `bl_set_camera` and `make_active`, or render one still through another camera with `bl_render_still`'s `camera`, which puts the scene camera back afterwards.

**Rotation is in radians, and degrees aren't refused.** A hand-typed rotation such as [170, 0, 2.5] is read as radians, and the camera points somewhere else under `ok: true`. Aim with `look_at`, or read `rotationEuler` back after a typed rotation.

**A viewport's lens isn't a camera's lens.** Blender's 3D view measures its lens against a 72 mm sensor, twice a camera's default of 36. A camera copied from a view, with the view's lens of 50, rendered a crop of what the view showed. At 25 mm on the 36 mm sensor, it matched the view. Halve the view's lens when you turn a view into a camera. Measured on Blender 5.0.1.

**Pixels per meter on an orthographic camera.** At the default sensor fit, the ortho scale spans the wider side of the frame. That side's pixel count over the ortho scale is pixels per meter, which turns a pixel offset between a render and a reference into a move in the world.

**Set both clip distances.** A camera's default far clip is 100 meters. In a scene larger than that, the frame renders empty, and it looks like a broken render. Pass the near and far clip as named values in the same call that places the camera.

**A panoramic camera needs its own setup.** It can be created like any camera, and it has a separate tool, `bl_set_camera_panorama`, for its panorama settings.

Text labels in a scene deserve one note. A label's rendered width isn't what a simple model predicts. Measured on rendered frames, the obvious model was 38% out. If text has to fit a space in the frame, render it and measure.

### Framing by measurement

"Is it in the shot?" has an answer you can compute, and from MifBlender 1.5.1 the lighting pack computes it. Each of these reads the frame from Blender's own camera frame, with the render's aspect, sensor fit and lens shift applied, so a framing holds on every build.

**Frame the objects.** `bl_camera_frame_object` moves a camera so the objects you name fit its frame with a margin on every side (5% by default), keeping its view direction or along a new one. An orthographic camera gets the scale that fits instead. The result is measured again. In the test, a 2-meter cube framed with a margin of 0.1 came back with its tightest margin at exactly 0.1. Given a frame range in `frames`, it fits every sampled frame at once: a cube that moved 4 meters over 10 frames stayed inside at all 10. It refuses a camera with an enabled constraint, which would set the transform back, and warns when the camera has an action that would. Its `dry_run` answers the plan and moves nothing.

**Ask what the camera holds.** `bl_camera_frustum_check` says where each object sits in a camera's view: inside, cut by which edge or clip plane, outside, behind the camera, or wholly nearer than clip start or past clip end. That catches the empty frame before a clip is rendered. In the test, a box 200 meters out came back past clip end, the case the default far clip of 100 meters makes. Its coverage figure is the object's box on the frame, not its silhouette. It writes nothing.

**Inside the frame isn't seen.** The frustum check doesn't count one object hiding another. `bl_camera_occlusion_report` does: it casts rays from the camera to points spread over a subject and gives the share it sees, the share its own far side hides, and each object hiding the rest. In the test, a wall in front of half a subject hid about half of it and was named as the only occluder, and with the wall hidden the subject was fully seen.

**Put the subject on a third.** `bl_camera_subject_framing` pans and tilts a camera, with no roll, so a point on the subject lands on a third of the frame, the center, or a frame point you give. The point defaults to the middle of the subject's box, and [0.5, 0.5, 0.9] of the box is a person's eyes. An orthographic camera slides instead. The reply gives the error in pixels and the headroom. In the test, the subject landed within a pixel of the top-left third.

### Moving the camera

- **An orbit.** `bl_camera_rig_orbit` parents the camera to a pivot at the target and keys the pivot through whole turns, linear, so the speed doesn't ease in and out. By default the end key goes one frame past the range, so a looping turntable doesn't show the same frame twice. In the test, every sampled frame stood the same distance from the target, aimed within 0.01 degrees. It refuses a camera that is already parented, constrained or animated.
- **A handheld shake.** `bl_camera_shake` puts noise on the camera's rotation, and its location if you ask, and measures it: the noise is scaled until the peak you get is the peak you asked for, so 2 degrees of shake is 2 degrees, with roll at half. In the test, the measured peaks were 2 degrees of tilt and pan and 1 of roll. A camera rotating by quaternion is refused, and `clear` takes the shake off.

### Matching a camera to a photograph

To put a model into a photo, the camera has to match the one that took it. `bl_camera_match_vanishing` works that out from lines in the picture that run along the world axes, such as the edges of a building: two axes' vanishing points give the lens and the rotation, and the origin's pixel with a distance or a known length gives the position. Give two segments for each of at least two axes. A third axis's lines check the answer, and the reply gives its error in degrees. With `apply` it sets the camera and reprojects the vanishing points through it, so you can read how far they land from where you drew them. In the test, a 35 mm camera's own picture of the world axes was solved back to a 35 mm lens and the camera's position. It assumes the picture's center is the lens center, so a cropped photo won't match. Load the rig controls pack (blender_rig_controls in `MIF_TOOL_PACKS`) to get it.

When the picture is of the model itself, such as a panel of a reference sheet, solve one camera per picture from the model's silhouette with `bl_solve_camera_from_reference`. Chapter 5 shows it under "Shaping a model to a drawing".

## The world

The world is the scene's background and, in Cycles, a light source.

**A strength of 1.0 is daylight.** A world at strength 1.0 with a mid-gray color is overcast daylight. It washes out a dark interior. A dim room wants a strength of about 0.02 to 0.1.

**A world with its nodes switched off ignores its whole node tree.**

**The color field can be a decoy.** When an image or a sky texture is plugged into the world's color, the color value itself is unused. An early version of the world report, `bl_world_info`, called a sky-lit world dark, because that unused value was black. The report now says what drives the color and whether the world contributes light. Passing a plain color to the world tool, `bl_set_world`, unplugs that source and gives you a flat color.

**Create a world once, and set it on every run.** `bl_create_world` refuses a name that already exists. So a script that creates its world on every run keeps whatever strength the first run set. Set the strength and color with `bl_set_world` each time. A restarted Blender rendered one background at sRGB 155, against the 116 its look had been tuned under.

**A procedural sky goes on through the node tools.** The node tools from Chapter 10 take the world as a tree, so a sky texture can be added and linked with typed calls. Its sun-rotation value is measured from the world's +Y axis toward +X.

**The world also sets how far an occlusion bake looks.** Chapter 6 covered that.

**What the world shows to each ray.** `bl_set_world` takes `ray_visibility`, one ray at a time: camera off is black in Cycles and ignored by EEVEE.

### Building the world with typed calls

From MifBlender 1.5.1, the lighting pack builds the usual worlds in one call each, and reads each back. Each of the four below wires its nodes into the world's Background (or its Volume) and labels them, so a rerun replaces its own nodes instead of stacking a second set. The sky and the gradient refuse a world whose surface is driven by something other than a Background, rather than rewiring it.

- **A physical sky.** `bl_world_sky_texture` lights the world with a Sky Texture, its sun set from an elevation and a rotation in degrees, or copied from a Sun light. The sky types are the build's own, and they changed at 5.0: up to 4.4 there are two analytic skies and one physical sky; from 5.0 the physical sky is replaced by single-scattering and multiple-scattering skies, and the two analytic skies stay. The reply lists the types on the running build. A type the build lacks is refused with the build's list, and so is a setting the chosen type doesn't read, such as turbidity on a physical sky. The dust density setting is called aerosol density from 5.0, and 5.0 starts a new sky node at 15 degrees of elevation and 100 meters of altitude. EEVEE and Cycles rendered every sky type on every tested build.
- **A gradient sky.** `bl_world_gradient` puts zenith, horizon and ground colors on a ramp of the view direction's height, for a clean studio or stylized sky with no image.
- **A graded HDRI.** `bl_world_hdri_adjust` grades the image that lights the world: exposure in stops, saturation, hue, gamma and a tint, as nodes between the image and the Background. Gamma is applied first. It answers the world's average light before and after, so a grade that halves the light says so. `clear` wires the image back as it was. It refuses a world with no image driving it.
- **Fog.** `bl_world_fog_volume` fills the scene with a volume on the world, at a density of 0.02 per unit by default. A world volume has no edge, so Cycles marches it along every ray, which is slow. EEVEE draws it only between its volumetric start and end distances, and the reply gives both, so fog that stops short in EEVEE is explained there. A light's own share of the fog is separate: `bl_set_light_influence` sets its `volume_factor`, which decides whether a lamp draws a beam in it.

**Measure the world as light.** `bl_world_ambient_probe` adds up what a world puts on a surface facing each of the six axis directions, from a plain color, an image or the gradient, with the grade applied. It also gives the world's dominant direction and how much of its light comes from the brightest 1% of the sky: near 1 is a sun. In the test, a sky of 1 over a black ground gave π on a surface facing up, half that facing sideways, and almost nothing facing down. Its formulas were checked against Cycles to within 1 to 2% on 3.6 to 5.2. A Sky Texture isn't measured, and the reply says so. It doesn't model occlusion.

**Take the sun out of an HDRI.** An image's sun is a few bright pixels, and it lights and shadows poorly as part of the world. With `sun`, the probe finds it and answers a matching Sun light: its strength, color, angle and rotation, ready for `bl_create_light`. In the test, a dark image with one small bright patch gave a sun pointing at the patch, carrying the patch's light. A world with no peak at least 4 times its median brightness has no sun, and the reply says so.

## Reading the result

**Render it.** `bl_render_still`, with the picture returned.

**Know what the viewport is showing.** Solid shading ignores lamps. A correctly lit scene looks gray in it. Only rendered shading shows what will render. `bl_set_viewport_shading` sets the mode. A 3D view clips too, and its clip range is saved with each screen, in scene units, ending at 1,000 by default. In a file built in centimeters that's 10 meters, and a creature about 70 meters long showed only in part. No typed tool sets a view's clip range: set Clip Start and End in the view's sidebar, on every 3D view the person will open.

**The quick engine doesn't draw lights.** On Blender 5.2.1, a render made in Blender's fast "workbench" engine of a scene that holds only lights, or only an armature, is an empty, fully transparent frame. That engine draws neither. A render taken to show a light rig shows nothing.

**Pin color management first.** Every judgment about brightness and color depends on the view transform.

**Ask the scene why a render will be dark.** `bl_render_info` lists `blockers`: no scene camera, no world, every light hidden from the render or at zero power. Run it before judging renders of a file you didn't build. `bl_list_lights` gives every light with its power and whether it's hidden from the render. List them before tuning a material in an assembled file, where a second rig may have come in with the parts.

**Find a shadow's caster by switching it off.** Set one object's `visible_shadow` false with `bl_set_object_visibility`, render the same view, and compare. The object still renders and still bounces light, so the difference is its shadow alone. `visible_camera` false does the same for the object itself. Set the flag back: a render with a flag changed is a diagnosis, not a result.

> **What goes wrong: a viewport call that killed Blender**
>
> In a Blender running without a window, one call that refreshes a 3D view crashed the program outright. It wasn't a Python error that could be caught. Blender died mid-answer and the caller saw a closed connection. The call reached into drawing code that a windowless session hasn't set up, until a render has been made. The fix worked out the viewpoint with arithmetic and never made the call.
>
> **The habit:** a crash is a possible result of a *read*. When Blender dies, read the crash report and the call log before the next run, because the next crash overwrites the report.

**Why a pixel is black, and how much of the frame a group fills.** `bl_render_pixel_probe` casts the camera ray through a pixel (or up to 16) and answers the object and evaluated face it hit, the shading normal against the geometric one, a backface hit, the ambient occlusion about each normal with the nearest occluder and its distance, the material's Principled inputs, and a diagnosis in words. `bl_silhouette_stats` takes groups of parts (names, a pattern or a collection) and a camera or view direction, and answers each group's projected area, its area left visible after occlusion and its share of the whole silhouette, in pixels at a stated resolution. Two unit cubes, one half behind the other, read 0.668 and 0.332.

## Lights and cameras don't travel with meshes

One fact belongs here even though export is Chapter 13. The mesh export tool, `bl_export_mesh`, writes mesh objects only. One scene sent 363 of its 408 objects that way. The 45 left behind were 44 lights and the camera. The scene arrived in the game engine with full geometry and no light sources, and was completely black. Nothing errored.

A glTF export has the same shape of gap. It writes lights and cameras only when two options are switched on, and both are off by default. A file holding one light and one camera came out valid and empty, at 132 bytes.

The same holds for a look. A change that makes a render match reference art, but lives in a light, the world, the exposure or an object's render flags such as `visible_shadow`, never reaches the engine the model is delivered to. Before keeping such a round, name where the change lives: mesh, material and applied modifiers ship, scene settings don't. Then render it again under a fixed, neutral rig.

## A prompt that works

> Build the lighting with one key, one fill and one rim light. After each light, read it back and tell me its kind, its power and any setting the reply lists as having no effect in the current engine. Aim the camera with look-at and report the aim error. Pin the view transform, render one still at half size, and show it to me before changing anything.

## Checklist: lights, cameras and the world

- [ ] Every light's name is the one the reply returned, and nothing was created twice.
- [ ] The light power budget, `bl_light_power_budget`, was read before any material was tuned for brightness.
- [ ] Shadows were softened with the setting that fits the kind of light.
- [ ] Settings that the current engine ignores were read from the reply, not assumed.
- [ ] The camera was aimed with "look at", and both clip distances were set.
- [ ] The frustum check, `bl_camera_frustum_check`, found every object meant to be seen inside the frame.
- [ ] The world's strength suits the scene, and the world report, `bl_world_info`, says what drives its color.
- [ ] The view transform was pinned before anything was judged.
- [ ] The result was judged from a render, not from a solid-shaded viewport.
- [ ] A camera copied from a viewport was given half the view's lens (the view measures against a 72 mm sensor).
