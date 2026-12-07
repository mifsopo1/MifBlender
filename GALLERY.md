# MifBlender gallery

Models and scenes built by an AI driving [MifBlender](README.md). The subway station is at the top of the README.

## Smash Cut: a game's models, from a game jam

[Smash Cut](https://mifshowcase.store/smashcut) is a monster game made in four days for a game jam, with Claude Code
agents as the build team. Every monster, vehicle, building and prop in it was built in Blender through MifBlender:
2.15 million logged calls, and no 3D, image or texture generator. Most shapes were written as Python and placed in the
scene with `create_mesh`; MifBlender then remeshed, unwrapped, shaded, baked, rigged, keyed, rendered and exported them.
The monsters were modelled against concept sheets made with an AI image generator, used as reference only.

All six monsters are shown as game-ready models: one hero-budget mesh of 34-36k triangles that passes MifBlender's game-ready check,
with LODs and 4K maps, rigged to the same 35-bone skeleton and its 31 animations. Each is remade from the jam build, whose
surface detail is baked into the new maps. Under each one, a same-camera wireframe pair shows the jam mesh beside the
game-ready one.

### Pangoliath

<p align="center">
  <img src="assets/gallery/pangoliath_game_ready.jpg" alt="Pangoliath, a scaled anteater-like monster with long claws, shaded in Cycles" width="60%">
</p>

**Pangoliath:** 34,000 triangles in one closed shell, game-ready check passed, LODs at 17k, 8.5k and 4k, and 4K albedo,
normal, ORM and emissive maps. Made from the 248,728-triangle jam model of 1,660 parts with voxel `remesh_mesh` and
`decimate_mesh`, new UVs, weights copied over with `transfer_weights`, and the plates and scales baked into the maps
with `bake_texture_set`. 6% of its faces are hidden inside the body, where the jam mesh hid 59%.

<p align="center">
  <img src="assets/gallery/pangoliath_wire_before_after.jpg" alt="Pangoliath in wireframe from the same camera: before, the jam mesh of 248,728 triangles in 1,660 parts; after, 34,000 triangles in one shell with baked maps" width="100%">
</p>

### Rust Bucket

<p align="center">
  <img src="assets/gallery/rustbucket_game_ready.jpg" alt="The Rust Bucket, a scrap mech of rusted plates, drums and rams, shaded in Cycles" width="60%">
</p>

**Rust Bucket:** 35,138 triangles, game-ready check passed, LODs at 17k, 8.4k and 4k, on the jam model's own UVs and 4K
maps. The 268,356-triangle jam mech is rigid plates skinned whole to their bones, so it was remade per bone: faces sealed
inside other parts cut with `delete_mesh_elements`, flat detail dissolved and the rest decimated.

<p align="center">
  <img src="assets/gallery/rustbucket_wire_before_after.jpg" alt="The Rust Bucket mech in wireframe from the same camera: before, the jam mesh of 268,356 triangles in 2,090 parts; after, 35,138 triangles that pass the game-ready check" width="100%">
</p>

### Frost Titan

<p align="center">
  <img src="assets/gallery/frosttitan_game_ready.jpg" alt="The Frost Titan, a shaggy grey ice beast with blue crystal armour, shaded in Cycles" width="60%">
</p>

**Frost Titan:** 34,000 triangles in one closed shell, game-ready check passed, LODs at 17k, 8.5k and 4k, 4K maps.
The jam model (243,611 triangles) is 16,177 separate fur cards, icicles and crystals and hid 32% of its faces; the
remake hides 2.6% and carries the fur and ice in its baked maps.

<p align="center">
  <img src="assets/gallery/frosttitan_wire_before_after.jpg" alt="The Frost Titan in wireframe from the same camera: before, the jam mesh of 243,611 triangles in 16,177 parts of fur cards and crystals; after, 34,000 triangles in one shell with baked maps" width="100%">
</p>

### Sonic Surge

<p align="center">
  <img src="assets/gallery/sonicsurge_game_ready.jpg" alt="Sonic Surge, a blue and white armoured storm robot with violet coils, shaded in Cycles" width="60%">
</p>

**Sonic Surge:** 35,909 triangles, game-ready check passed, LODs at 17.7k, 8.8k and 4.3k, on the jam model's own UVs
and 4K maps. Remade from the 225,368-triangle jam robot of 1,146 parts the same way as the Rust Bucket: 35,047 sealed
faces cut, flat detail dissolved, the rest decimated.

<p align="center">
  <img src="assets/gallery/sonicsurge_wire_before_after.jpg" alt="Sonic Surge in wireframe from the same camera: before, the jam mesh of 225,368 triangles in 1,146 parts; after, 35,909 triangles that pass the game-ready check" width="100%">
</p>

### Voltor

<p align="center">
  <img src="assets/gallery/voltor_game_ready.jpg" alt="Voltor, a lean blue electric monster with ringed horns, glowing lines and a long tail, shaded in Cycles" width="60%">
</p>

**Voltor:** 34,000 triangles in one closed shell, game-ready check passed, LODs at 17k, 8.5k and 4k, 4K maps. Remade from
the 228,626-triangle jam model of 109 parts; the horns, fingers and tail tip keep their shape, and the glowing lines are
baked into the emissive map.

<p align="center">
  <img src="assets/gallery/voltor_wire_before_after.jpg" alt="Voltor in wireframe from the same camera: before, the jam mesh of 228,626 triangles in 109 parts; after, 34,000 triangles in one shell with baked maps" width="100%">
</p>

### Magmahemoth

<p align="center">
  <img src="assets/gallery/magmahemoth_game_ready.jpg" alt="Magmahemoth, a hulking lava monster of dark rock plates over glowing orange cracks, shaded in Cycles" width="60%">
</p>

**Magmahemoth:** 34,000 triangles in one closed shell, game-ready check passed, LODs at 17k, 8.5k and 4k, 4K maps.
Remade from the 203,214-triangle jam model of 216 parts (five of them inside out); the vents, claws and plate relief
stay, and the lava cracks are baked into the emissive map.

<p align="center">
  <img src="assets/gallery/magmahemoth_wire_before_after.jpg" alt="Magmahemoth in wireframe from the same camera: before, the jam mesh of 203,214 triangles in 216 parts; after, 34,000 triangles in one shell with baked maps" width="100%">
</p>

### Vehicles, buildings and a tree

Each strip below shows the final render, the wireframe and the clay view.

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/jam/jam_tank_strip.jpg" alt="A fictional battle tank in final, wireframe and clay views" width="100%">
</p>

**A fictional tank:** 10,500 triangles, 4 materials, a turret and barrel on named sockets, a breakable version and a
wreck. The camouflage, chipped edges, rain runs and mud are one 4K bake.

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/jam/jam_taxi_strip.jpg" alt="A brand-free taxi in final, wireframe and clay views" width="100%">
</p>

**A brand-free taxi:** 13,900 triangles, 6 materials. A body lofted through smooth profile curves with real wheel arches,
three baked paint variants and a burnt-out wreck.

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/jam/jam_donutshop_strip.jpg" alt="A donut shop with a giant donut on the roof, in final, wireframe and clay views" width="100%">
</p>

**A donut shop:** 18,024 triangles in 86 breakable pieces. The 8 m sprinkled donut on the roof is its own rolling prop.

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/jam/jam_banktower_strip.jpg" alt="A 160 m art deco bank tower in final, wireframe and clay views" width="100%">
</p>

**A bank tower:** 160 m tall, 119,044 triangles in 1,863 separate pieces so it can come down piece by piece: a stone
podium with a colonnade, stone piers between glass bays, two setbacks and a stepped crown.

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/jam/jam_streettree_strip.jpg" alt="A London plane street tree in final, wireframe and clay views" width="100%">
</p>

**A street tree:** a London plane grown with MifBlender's own `build_tree`, 30,199 triangles with three lower LODs down to
1,840, bark and leaf cards, and wind weights in the vertex colours. The bark is a node graph baked to maps, and the leaf
cards are drawn from each species' leaf outline.

## The crab walker

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/crab_walk.gif" alt="The crab walker's walk cycle" width="100%">
</p>

The crab walker: 515 pieces, an interior, a rig and a walk cycle, built with these tools in a long, guided session.

| The form, in clay | The topology |
|:---:|:---:|
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/crab_clay.jpg" alt="Clay render of the crab walker"> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/crab_wire.jpg" alt="Wireframe close-up of a crab walker leg"> |

| The cabin | Every angle |
|:---:|:---:|
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/crab_interior.jpg" alt="The crab walker's lit wooden cabin"> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/crab_turntable.jpg" alt="Eight views around the crab walker"> |

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/crab_rig.jpg" alt="The crab walker's game rig in wireframe through one walk cycle" width="100%">
</p>

**What it cost: $58.35** for one long session that built the model, rig, walk, bakes, video and packaging, run by Claude Opus
5.5 through Claude Code (prices below).

| Part | Cost | Why |
|---|---:|---|
| Cache reads | $27.23 | 136.15M tokens. One long session rereads more each step as it grows. |
| Cache writes | $22.62 | 4.52M tokens, all at the 5 minute rate. Saving each step, plus whole rewrites after a few waits that outlasted the 5 minute cache. |
| Output | $8.50 | 424,813 tokens: the scripts, the tool calls and the reasoning. |

## From images to a model

The creature was built from one six-view character sheet in eight staged sessions, from blockout to a rigged walk. Each
session started fresh, with only the saved file and a running journal to go on, and every round was checked against the sheet
with `bl_compare_to_reference`.

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/creature_walk.gif" alt="The creature's walk cycle from a three-quarter camera and from the side" width="100%">
</p>

The finished model: 910,104 vertices with a painted tone on each vertex, and a 77-bone rig with IK on the arms and legs. In the
walk loop, rendered in Cycles, the planted feet slide at most 1.9 mm per frame, the last frame matches the first exactly, and the
claws stay within 0.008 mm of the fingers.

| Reference and model | The face |
|:---:|:---:|
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/creature_pair.jpg" alt="The creature from the front, beside its reference sheet"> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/creature_head.jpg" alt="Close-up of the creature's head beside its reference"> |

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/creature_views.jpg" alt="The finished creature from eight angles" width="100%">
</p>

**What it cost: $91.72** for eight staged sessions that built the model, paint, 77-bone rig and walk, run by Claude Opus 5.5
through Claude Code.

| Part | Cost | Why |
|---|---:|---|
| Output | $44.30 | 2.22M tokens: the model's own writing, meaning the scripts that built each part, the tool calls and its reasoning at high effort. The biggest share, because output is the most expensive token. |
| Cache writes | $30.98 | 3.38M tokens at the 1 hour rate ($27.04) and 0.79M at the 5 minute rate ($3.94): saving each new step so the next one can reread it cheaply. The first six stages used the 1 hour rate and turned out not to need it; the last two used the cheaper 5 minute cache. |
| Cache reads | $16.11 | 80.57M tokens: every step rereads the whole session so far, tools, notes and render images included. Millions of tokens, but at a tenth of the input price. |
| Uncached input | $0.32 | |

**Prices:** both builds ran on Claude Opus 5.5, through Claude Code. Costs are at API list price, from Claude Code's own price
table: input $4, output $20, cache read $0.20, cache write $5 (5 minute) or $8 (1 hour), per million tokens. On a Claude
subscription plan, the same work uses the plan's allowance instead of extra money.

**What the build taught:**

- **A good score is not a good look.** The outline matched the sheet at .88 to .90 while the body still read as a balloon. Numbers
  catch the shape, and someone still has to look at the picture.
- **Stop when the rounds stop helping.** When the scores had been flat for half an hour, more rounds bought nothing, so the work
  moved to the next stage.
- **Reference views can disagree.** On a painted sheet, the 3/4 views did not match the front, side and back, so the build held to those three.
- **Honest numbers can fall.** Real fingers scored lower than the mitts they replaced, because the mitts had covered the painting by
  accident. Silhouette fit after the surface stage: front .85, side .89, back .84.
- **A dense mesh needs another way to weight.** Blender's heat weighting failed on a mesh this size, so the weights were computed
  from capsules around each bone instead.

## An anime character from a turnaround sheet

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/kyouki_vs_ai3d.gif" alt="Kyouki built with MifBlender on the left, an AI image-to-3D model from the same reference on the right, both turning" width="100%">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/kyouki_vs_ai3d_wire.gif" alt="The same comparison with each model's wireframe drawn over it" width="100%">
</p>
<p align="center"><sub>Left: built in Blender by an AI driving MifBlender, in staged passes from a turnaround sheet, with every garment its
own piece and real strand hair (the head and hands start from a licensed base mesh). Right: a one-shot AI image-to-3D model
from the same views.</sub></p>

Kyouki was built from a four-view turnaround sheet in staged passes, each checked in gray clay against the sheet before
any color: a Blender Human Base Mesh body fitted to the sheet's measurements, a licensed base mesh for the head and hands
refitted to it (the eye sockets reshaped and filled), an outfit measured from the body with every garment and trim as its
own piece, 78,460 hair strands, and a simple rig for a looping wave with the coat and hair swaying.

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/kyouki_wave.gif" alt="Kyouki waving as she turns, over a landscape" width="60%">
</p>

| Reference and model | The face |
|:---:|:---:|
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/kyouki_pair.jpg" alt="Kyouki from four sides, under the reference sheet's four views"> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/kyouki_face.jpg" alt="Kyouki's face beside the reference portrait"> |

**Beside an AI image-to-3D service.** The same four reference views went to an image-to-3D service, and both models were
turned in the same studio, with the same camera and light. From a distance the service reads the outfit well. Up close its
face and hair are painted into one texture on a single fused mesh, so nothing can be moved, rigged or recolored on its own;
the MifBlender build is separate parts with a modeled face and real strands, and it is the one that can wave. Both spins,
shaded and wireframe, are just above.

**What the build taught:**

- **Clay first.** Color hid form problems for two days; four-view clay sheets with the reference overlaid caught them.
- **Change the method, not the numbers, when a review says wrong twice for the same reason.** The face (three methods)
  and the hair (solid locks, then mesh ribbons, then strands) each needed a new approach, not more tuning.
- **Smoothed normals hide shading, not shape.** A dent round the eyes survived a normal fix and only went when the skin
  itself was filled forward, with the lashes carried along.
- **Strands need resolution.** Hair made of 22-point strands read as facets; resampled to 3.5 mm steps and smoothed, it
  read as hair.
- **Count triangles per part.** The wireframe comparison showed the boots were 43% of the character's triangles; reduced
  to about a ninth, within 0.2 mm of the old surface, nothing changed on screen.

## One prompt, one model

<p align="center">
  <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/robot_one_prompt.gif" alt="A boxy robot on tank treads, shown as wireframe, then clay, then the final Cycles render" width="75%">
</p>
<p align="center"><sub>One prompt, "Model a cute boxy robot with antenna, round eyes and tank treads, lit for a nice render.":
39 tool calls in under five minutes, ending in a Cycles render. Shown here as wireframe, clay and final.</sub></p>

Each of these was built from the one prompt under it:

| | |
|:---:|:---:|
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/prompt_robot.jpg" alt="A boxy robot on tank treads"><br><sub>"Model a cute boxy robot with antenna, round eyes and tank treads, lit for a nice render."</sub> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/prompt_bonsai.jpg" alt="A bonsai tree in a shallow pot"><br><sub>"Model a bonsai tree in a shallow ceramic pot with a few small rocks, lit for a nice render."</sub> |
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/prompt_lowpoly_car.jpg" alt="A low-poly cartoon car"><br><sub>"Model a low-poly cartoon car with round wheels, headlights and a little spoiler, lit for a nice render."</sub> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/prompt_teapot.jpg" alt="A teapot and cup on a wooden tray"><br><sub>"Model a cute ceramic teapot with a cup and saucer on a small wooden tray, lit for a nice render."</sub> |
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/prompt_castle_tower.jpg" alt="A stone castle tower with a flag"><br><sub>"Model a stone castle tower with battlements, arrow slits and a flag on top, lit for a nice render."</sub> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/prompt_chest.jpg" alt="An open treasure chest spilling gold coins"><br><sub>"Model a wooden treasure chest with iron bands, its lid open, and gold coins spilling out, lit for a nice render."</sub> |

## Simulation, shading and scale

Scripted scenes, each built entirely from typed calls:

| | | |
|:---:|:---:|:---:|
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/scene_newyork.jpg" alt="Manhattan as a scale model"><br><sub>Manhattan as a scale model</sub> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/scene_liquid.jpg" alt="Liquid poured over a head"><br><sub>A baked liquid sim</sub> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/scene_pile.jpg" alt="125 toys poured into a crate"><br><sub>125 rigid bodies</sub> |
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/scene_robotarm.jpg" alt="A robot arm carrying a block"><br><sub>IK with a baked carry</sub> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/scene_facepaint.jpg" alt="27 cubies painted face by face"><br><sub>27 cubies, painted face by face</sub> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/scene_staircase.jpg" alt="A spiral stair"><br><sub>A spiral stair from one tread</sub> |
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/scene_geodesic.jpg" alt="A geodesic lit from inside"><br><sub>A geodesic lit from inside</sub> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/scene_fur.jpg" alt="A furred sphere"><br><sub>30,000 hairs from one call</sub> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/scene_passes.jpg" alt="One render shown as beauty, normals and mist"><br><sub>Render passes</sub> |

## Game props

| Clean to worn, from one setting | Topology you can check |
|:---:|:---:|
| <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/props_wear.jpg" alt="A table, crate, chair and barrel, clean and worn"> | <img src="https://raw.githubusercontent.com/mifsopo1/MifBlender/v1.5.3/assets/props_wire.jpg" alt="Five game props in clay and wireframe"> |
