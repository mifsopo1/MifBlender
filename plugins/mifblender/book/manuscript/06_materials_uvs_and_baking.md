# Chapter 6. Materials, UVs and baking

## What you'll be able to do after this chapter

- Build a material from typed calls and know which settings each render engine reads.
- Use procedural textures without the three defaults that ruin them.
- Unwrap a mesh on purpose, and check the layout by measurement.
- Bake a material to image maps that a game engine can use, and catch a bake that wrote nothing.
- Tidy and audit a UV layout after the unwrap, and fix a baked image's margin, noise and mip levels by measurement.
- Check a material set's values, image roles, UV reads and weight before anything renders.
- Tell which toon and stylized tricks work in which render engine, and prove it with a render.

Everything in this chapter uses MifBlender only.

## How a material is put together

A material in Blender is a small node graph. Its colors and its roughness live on the inputs of a shader node. The material tools set those inputs by name, wire textures into them, and report what they wired. For a custom graph you add the node tools from Chapter 10.

Three things decide whether a material renders the way its numbers say.

**Which engine reads the setting.** Blender has two main render engines, EEVEE and Cycles, and they don't read all the same settings.

- From Blender 4.2.17 on, the old blend-mode setting is a lossy stand-in for a newer one: four values go in and only two come out. The tool, `bl_set_material_settings`, reports what was stored. Both settings belong to EEVEE. Cycles takes transparency from the shader's own inputs.
- An alpha of 0.2 on a material left opaque renders solid.
- The displacement setting has a "both" option. In EEVEE it renders exactly like plain displacement. Only Cycles adds the bump on top.

**How the picture is toned.** Color management changes every pixel. The default view transform is one thing on Blender 3.6.23 and another from 4.2.17 on, and the newer one renders dark colors about two stops lighter than you chose them. Pin the view transform before anyone judges a color.

**What the surface has to reflect.** A fully metallic surface has no diffuse color at all. Its base color is its reflection color. With nothing around it to reflect, it comes out nearly black.

The opposite happens too. A dark metal seen edge-on reflects the world. A dark iron crest at metallic 0.55 rendered light gray, because its grazing top faces mirrored a plain gray world. For dark iron in a plain-world preview, keep metallic low and roughness high. What worked was metallic 0 with a fine, low-contrast noise. Large blotches read as concrete.

**Which numbers the color takes.** The Principled base color takes linear values, not the sRGB numbers a color picker or a photo shows. Typed in as linear, sRGB numbers come out far too pale. An sRGB value of 0.5 is about 0.21 linear. On one building this cost a whole look pass.

**One shader instead of six.** An old or downloaded material is often built from single-purpose shaders: Diffuse, Glossy, Glass, Emission and Transparent, joined by Mix and Add Shader nodes. From MifBlender 1.5.1, `bl_material_to_principled` rewrites such a surface as one Principled BSDF with the same inputs, without a bake. A mix factor that's a constant folds into the values. A factor driven by a texture becomes a Mix node on the inputs that differ, so a Diffuse and a Glossy mixed by a mask becomes metallic straight from the mask. Texture chains are relinked, not baked. Run it with its dry run first: it reports the mapping and writes nothing. What has no Principled input is named in the reply's notes, and a surface it can't map, such as a Toon or Hair shader or an Add Shader of two reflecting shaders, is refused with the material unchanged. In the test, a Diffuse 0.5 and an Emission 0.5 each rendered the same center pixel before and after. A material that ends up with alpha still draws in EEVEE through its blend settings, which the tool leaves as they were.

> **What goes wrong: four rounds on a pattern that should not exist**
>
> Painted metal, plated metal and molded plastic have no pattern in their base color. Not a faint one. None. What varies on them is the light: a fine difference in roughness where a panel has been wiped, and dirt where a hand or a boot puts it.
>
> One rack of painted equipment looked cloudy. Four rounds went into narrowing a two-color mix. None could work, because the target was one color, and a mix can only become a narrower mix. A handful of reference photographs settled it at a glance. The fix was one flat color.
>
> Two more things followed. Roughness reads far harder on a metal than on paint: the same swing that's a subtle sheen on enamel is glitter on steel. And a pipeline that guards against accidental flatness will reject deliberate flatness: the bake step refused all the flattened materials as "not usable", on the idea that a procedural always varies.
>
> **The habit:** if narrowing a setting again and again keeps not fixing a look, ask whether the thing should exist at all.

**Material calls, 1.5.** A few calls were widened because builds kept hand-writing the missing step.
- `bl_assign_material_to_faces` takes a `material` by name: the first slot that holds it, or a slot appended when none does (`slotAdded`). `slot` and `material` together, neither, or a name that isn't a material are refused before any slot is added. `bl_set_material_slots` gives a fresh object its first materials without `allow_resize`, because an object with no slots has no index to re-map; every other count change is still refused.
- `bl_create_material` and `bl_set_material_properties` take `base_color_from_attribute`: one Attribute node reads the named color attribute and feeds Base Color, and the reply names the meshes that lack it (they read black). It is refused beside `base_color` or `weathering`. With `reuse: true`, new colors are written to the chain's held constants under a weathering chain (`resolvedInputs` names the node).
- `bl_set_material_properties` sets the coat's `coat_roughness`, `coat_ior` and `coat_tint` (Blender 4.0 and later; 3.6 takes Clearcoat Roughness and refuses the other two by name), and a dict given to `clearcoat` is refused naming them.
- Every material reply carries `surfaceRenderMethod` beside `blendMethod`, because from 4.2 opaque, clipped and hashed all read HASHED, and `exportsDoubleSided`: the glTF exporter takes double-sided from backface culling, which a new material leaves off, and the note names `bl_set_material_settings` `backface_culling` as the route. `bl_set_material_settings` also takes `pass_index`.
- `bl_set_material_texture` takes `rotation` as a number about Z or `[x, y, z]` in degrees, and replacing an image removes the old Image Texture node and any Normal Map, Mapping or UV node that fed only it (`replacedNodesRemoved`); one still feeding something stays (`replacedNodesKept`).
- `bl_import_pbr_texture_set` wires a downloaded folder of PBR maps into one material in one call. Each map is found by the words in its file name (basecolor, normal, roughness, ao and the rest), only base color and emission are read as sRGB, and the reply names every file it skipped and why. `ao_to` chooses where the occlusion map goes.
- `bl_create_material` with `copy_from` makes a new material from an existing one, so a darker tone of the same shader is one call. `bl_list_materials` and `bl_describe_material` read materials back. A material's reply counts its `users`: a change reaches every object that holds the material, not only the one you're looking at.
- An image swapped into an existing texture node (`node_name`) keeps the new file's own color space, which for most files is sRGB, unless you pass `colorspace`. Pass Non-Color for normal, roughness, metallic and occlusion maps on every swap, then read the material back: the texture audit, `bl_material_texture_audit`, names a roughness map left in sRGB.
- `bl_project_image_decal` keeps every decal on a material. A decal is its UV layer: another `uv_map` adds a decal with its own nodes and mask, composited over the earlier ones in call order, and the same `uv_map` re-runs that decal in place. A mask another decal already reads is refused. Before this, the second decal re-pointed the first one's nodes and the first vanished while both calls answered ok.

## Procedural textures and their three defaults

`bl_add_procedural_texture` adds a pattern (noise, cells, bricks and so on) and wires it to an input. Three defaults will bite you.

**Scale.** The tool's scale reaches the mapping's X and Y. The pattern node keeps its own scale of 5 on top. So a scale of `s` draws 5 times `s` features per unit across, and one number leaves Z alone, which stretches the pattern on a vertical face. Pass three numbers, and set the node's own scale to 1 if you want your number to mean what it says.

**Bump height.** Asked for surface relief with no height, the tool writes a bump distance of 1.0 on every build. In object space that's up to a whole unit of height per unit of pattern, which is far too deep for grain or mortar. Pass a distance in millimeters to centimeters. Blender's own default for that same input is 1.0 on 3.6.23, 4.2.17 and 4.4.0 and 0.001 on 5.0.1 and 5.2.1, so a node added by hand behaves differently by version.

**The range of noise.** Blender's noise isn't spread from 0 to 1. It clusters around 0.5. Measured at high detail, its output had a mean of 0.4998 and never left 0.262 to 0.731. Two consequences:

- A color-ramp stop at 0.85, meant as "the top 15%", is never reached. The mask is empty and nothing errors. Keep stops inside the band noise actually covers.
- A plain mix driven by raw noise lands on the midpoint of its two colors and stays there.

**Rotation is one turn for the whole material.** The tool's `rotation` is in degrees: one number turns the mapping about Z, and `[x, y, z]` turns it about each axis as the Mapping node does. Either way it's one turn for every face the material covers, so it can't turn a pattern differently on two faces. A roof whose slopes run two ways needs a second material for the faces that run the other way, or UVs.

**A pattern varies only across its bands.** A wave or brick pattern in object space changes only along the axis its bands cross. On a face the bands don't cross, it renders flat or as artifacts: a side gable's boards showed wavy stripes until they got a material of their own, with bands running across that face. Choose the band axis for each face direction, or use UVs.

Two more facts about patterns, both learned by getting them wrong. Cracks made by thresholding noise come out as closed loops, because a threshold traces contour lines. Real cracks branch and meet, which is what the boundaries of a cell pattern do. And wood needs noise that's fine across the board and very coarse along it. Ordinary noise reads as stone whatever colors you give it.

**A pattern on Generated coordinates slides when the shape changes.** Generated coordinates are measured in the object's texture space, a box that by default follows the data's bounds. Edit the mesh, or let a modifier grow it, and the box moves with it, so the pattern slides and stretches. From MifBlender 1.5.1, `bl_set_texture_space` freezes the box where the automatic one is now, sets it by hand, or copies another object's. Its reply gives the range of Generated coordinates over the vertices and counts the vertices outside 0 to 1, where a texture repeats or clamps. Two facts from the test: a flat plane's automatic box is 1 deep on its flat axis, and a box half the cube's size put all 8 corners outside 0 to 1. The box belongs to the data, so every object sharing the mesh gets it, and the reply names them.

## UVs

A UV layout says which part of an image lands on which face. Four rules.

**An unwrap replaces what's there.** `bl_uv_unwrap` with no layer named unwraps into the active layer and replaces its layout. To keep existing UVs, name a new layer. The opposite trap is in Blender itself: a newly created UV layer isn't made active, so a lightmap pass can silently repack the color UVs it meant to leave alone.

**Judge a layout by measuring it.** `bl_uv_info` reports texel density and bounds. Don't judge a layout by which unwrap ran last.

**Texel density has a formula.** In pixels per meter it's the square root of (UV area times image width times image height, divided by world area). A two-meter cube set to 256 pixels per meter needs 150% of a 1024 image and 37.5% of a 2048 one. Scaling each island about its own center by the right factor gives every island the same density.

**A per-piece unwrap gives each piece a different density.** Unwrapping fills the image. So a four-meter wall and a one-meter wall, each unwrapped alone, get different texel sizes. The box method of the unwrap tool projects in meters, so pieces of a set match.

**A round object wants a projection, not a solver.** A can, a bottle or a planet unwraps cleanly by projection. `bl_uv_unwrap` has four projection methods: `CYLINDER` and `SPHERE` about an axis, `CAMERA` through a camera's frame, and `RESET`, which puts every face on the whole tile. They write straight to the layer, without the UV editor, so they run in a windowless Blender on every tested build. A cylinder or sphere projection shifts the face that crosses the seam one tile along U, so its corners run past 1 instead of wrapping back across the layout: in the test, eight faces round a tube spanned U 0.0625 to 1.0625. The projections can't be combined with a pack, the hidden-faces option or the seam rules, and the tool refuses that. Their settings go in `projection {axis, center, camera, scaleToBounds}`, and a sphere's pole corners take their face's mean U.

**Faces nobody sees can give their space back.** A building made of closed slabs, as a watertight check wants, spends much of its texture on faces inside the walls and under the floor. The unwrap tool's hidden-faces option finds them: faces whose every ray hits the mesh or a named occluder, faces that point into a named interior box, and faces that point down at the base. After the unwrap and before the pack, it shrinks each one to a small fraction of the layout (0.03 across by default), so the pack gives the space to what shows. The reply names the faces by the test that caught them, and gives the visible faces' texel density packed without and with the shrink. On a closed test cottage of 20 by 16 meters at 1024 pixels, that went from about 15.6 to 25.0 pixels per meter. A call that turns on none of the three tests is refused, with nothing changed. It was tested on all five builds.

The visibility test can shrink faces a viewer sees. A face whose every ray hits other geometry isn't hidden when open air lies between. On a building split into pieces, with the other pieces named as occluders, it shrank a roof's eave soffit and fascia whose rays crossed open air to the deck: 3,735 faces, 220 square meters a player sees. Tested against the piece alone, it flagged a sill and a wall core seen through lattice windows. The shrunk faces baked as pale or black lines. The down-facing test alone flagged only bases that were truly covered, such as a slab's underside inside the walls. So after a hidden-faces unwrap, prove it: cast rays from where a viewer can stand, never from inside a solid, at many points on each shrunk face and not only its center.

Two smaller traps. A layout unwrapped for a square image has stretched texels on a 2-to-1 image, until one axis is scaled to match. And packing thousands of small islands with Blender's default margin method spends the image on gaps: 5,000 small rectangles filled 0.24% of the image at one margin and 24.5% at a margin twenty times smaller.

A texture node can also name a UV layer. If it names one the mesh doesn't have, it isn't refused and it doesn't fall back to the active layer. It renders a fixed fallback. The tool's own check only covers meshes already using the material, so assign the material before you wire a named layer.

### After the unwrap: moving, pinning and auditing a layout

From MifBlender 1.5.1, a set of tools works on a layout after the unwrap. Each writes straight to the UV layer, with no UV editor, and reads its result back off the layer. Load the UV pack (blender_uv in `MIF_TOOL_PACKS`) to get them.

**Four tools move whole islands.** None changes an island's size or shape, so a tiling texture reads each island the same after the move.

- **Mirrored halves.** `bl_uv_mirror_islands` copies a symmetric mesh's UVs from one half onto the other, face by mirrored face, and names the faces that have no mirror face, which is where the mesh isn't symmetric. With an offset of one tile, the copy sits beside the original, so a baker that reads only the 0-1 tile sees one half. A mirrored copy always reads with its winding reversed.
- **Lined up.** `bl_uv_align` puts islands on one edge or center line, or spreads them so the gaps between neighbors are equal. In the test, three islands went onto v -1 and were spread to two equal gaps of 1.25.
- **Off the tile.** `bl_uv_out_of_bounds` finds islands outside a tile or straddling its border, with their UDIM number, and with its wrap moves them back by whole tiles. That puts an island back where a lightmap or a bake reads it. An island that straddles a border still straddles after the move: in the test, one from U 0.8 to 1.3 went to -0.2 to 0.3. It needs a pack or a scale, not a move.
- **Onto UDIM tiles.** `bl_uv_udim_tiles` reports which tiles a layout uses, how much of each it covers and which materials sit there, and moves islands onto chosen tiles by island, face or material slot. Every row is checked before anything moves. It's the opposite job to the wrap above: that one gathers islands onto one tile, this one spreads them over several.

**Pins hold some unwraps and not others.** `bl_uv_pin_islands` pins whole islands, or every corner of chosen vertices, so the next unwrap lays the rest out around them. The angle-based, conformal and minimum-stretch unwraps and the relax tool, `bl_uv_relax`, keep pinned UVs where they are. The smart and lightmap unwraps cut their own islands and aren't held by pins. In the test, a relax after pinning left the four pinned corners exactly where they were and moved the rest.

**Pixel art wants its edges on texel lines.** `bl_uv_snap_to_pixels` snaps UVs onto a texture's texel grid, to the texel corners or to their centers, so a texel is never half one island and half the background. Snapping each corner on its own can crush a face thinner than a texel to no UV area, and a bake then gives it no texel. The reply counts those faces. In the test, a face 0.004 wide inside one texel column of a 64-texel image collapsed. Snap the island whole, which moves it by one offset and keeps its shape, or scale it up first.

**Two audits measure a layout exactly.** Neither writes to the layer.

- `bl_uv_overlap_report` clips every pair of UV triangles against each other, so each figure is the area two islands really share, not a box estimate. It also finds islands folded onto themselves. The UV report, `bl_uv_info`, counts pairs that only touch along an edge as overlapping too, because light bleeds across a shared edge on a lightmap. This one says which faces overlap and by how much, and answers `lightmapClean` when there's no pair and no fold. In the test, two squares overlapping by 0.25 by 0.25 shared 0.0625, and a pair touching along an edge shared nothing. Look for folds before anyone paints or bakes: a thin part folded onto itself in one island paints both sides at once, and `bl_uv_info`, which counts pairs of islands, doesn't see it.
- `bl_uv_stretch_attribute` writes each face's stretch, by area or by angle, into a face attribute, and lists the faces past a threshold. As an attribute, the stretch can be drawn by a material's Attribute node and seen in a render, where a per-island figure can't show which face is bad. In the test, two 1 by 1 faces given UVs 0.25 and 0.5 wide in one island read area stretches of 1/3 and 1/4.

**A layout as a picture.** `bl_export_uv_layout` writes a mesh's UV layout to a PNG, faces filled and edges drawn, for whoever paints the texture, and needs no window. The reply measures the layout as well: `fill`, the share of the tile the faces cover, and `overlapShare`, roughly how much of the UV area is stacked. A face outside the 0 to 1 square isn't drawn.

Both UV test suites have a passing record on every tested build, 5.3.0 included.

> **What goes wrong: the page that printed sideways**
>
> A flat sheet was unwrapped with the automatic method, and a render from one angle looked right, so it was written down as "effectively planar". It wasn't usable for printed content. The face landed as a small island at an arbitrary offset. A second rule fell out of the same prop: a page's long axis decided which way the texture ran, so a portrait page drawn into a square image came out a quarter turn wrong. And both faces of a leaf shared one projection, so the right-hand page read backwards.
>
> **The habit:** when content has to land in an exact place, write the UVs from the geometry. Don't trust an automatic unwrap and one render.

**Choosing islands by a rule.** `bl_uv_transform_islands` takes `where`: `occludedBy` or `insideOf` (the tests `bl_delete_mesh_elements` runs, `self` included) or `bl_select_faces` criteria, with `minShare` (default 0.5). Every island at least that share of whose faces the rule matches is moved, turned or scaled, so the hidden parts of a joined mesh go off the tile without listing their faces. A rule that matches nothing is refused.

**Seams for organic shapes.** `bl_uv_unwrap`'s seam rules take `tube`, `lathe` and `creature`: a tree of the cheapest cuts through the least-seen surface (by view directions and occlusion, with `hide` for a belly or a back) that opens the part into one disc. `bl_unwrap_organic` runs one with a minimum-stretch unwrap and measures it against SMART on a copy: on a seven-chain creature, one island against SMART's 36, with its seams at 0.23 exposure against the mesh's 0.39. `limbs` gives each limb an island of its own, which on that creature dropped the stretch below SMART's (area 0.080 against 0.085). On Blender 5.3 the minimum-stretch solve can collapse an island, so the tool redoes it with ANGLE and says so (`methodFallback`).

**Packing.** `bl_uv_pack` with `stack_identical` copies one loose part's UVs onto every part that is the same piece and packs them on one place (30 identical cubes: fill 0.47 to 0.65). `margin_px` with `texture_size` is the margin in pixels. It takes `hidden_faces`, so a layout made another way can be packed with its hidden faces shrunk first: on a 4 by 4 by 0.5 m platform the underside held 40 percent of a plain pack's UV area, and with `downFacing` the visible faces went from 126.28 to 199.04 px/m at 1024 while the underside kept 0.06 percent. Every reply counts `zeroAreaUvFaces`, and every pack answers its fill and density. `bl_uv_unwrap` with `repack` runs the same options in the same call, and a repack that `bl_uv_pack` refuses undoes the unwrap. `bl_set_uv_layer` takes `duplicate` (the start of a lightmap channel) and `remove` by name. `objects` packs several meshes into one layout, each keeping its own object, so parts that share one texture need no join. `stack_mirrored` lays a part and its mirror image on one place, and `merge_small_islands` lays every island under a share of the mesh's area on one place, so small greebles share texels.

## Baking

The texture export, `bl_export_material_textures`, carries images, never node chains. A procedural material reaches Unreal as constants, with none of its pattern, unless it's baked to images first. Baking is where "finished" lies most often.

**A bake can succeed and write nothing.** Blender's bake returns finished, writes nothing and reports no error when there's no image for it to bake into. The bake tool, `bl_bake_texture`, fills its target with a marker color first, and refuses if the marker is still there afterward.

**Base color is not the diffuse pass.** The diffuse color pass is base color times (1 minus metallic). A fully metallic cube bakes black. Worn paint's bare metal edges, the very thing edge wear adds, bake black with it. Ask for the base color type, which routes the color through a temporary emission and works for metal too. The diffuse pass is darker than base color on a surface that isn't metal, too. Measured on Blender 4.4.0, a base color of 0.8 baked 0.768 as diffuse on a plain surface and 0 on a metal, where the base color type baked 0.8 on both. From MifBlender 1.5.1 a diffuse color bake still runs, because it's the right pass for a lightmap or the lit color, but the reply carries a warning that names the base color type, `BASE_COLOR`.

**A baked glow needs its strength back.** A Cycles emission bake writes the emission color times its strength. A source of color 0.5, 0.25, 0.125 at strength 0.5 baked 0.25, 0.125, 0.0625. So the map already holds the strength, and the baked material should emit at strength 1, not at the source's strength, or the glow is applied twice. An 8-bit file clips at 1, so a source brighter than strength 1 can't fit in the map as it is. Before MifBlender 1.5.1, the material that `bl_bake_texture_set` built from the maps left its emission strength at 0, so every part that glowed in the source rendered dark. From 1.5.1 it reads the strength from the materials that emit. When none is over 1, the material gets 1. When one is, the bake divides every source's strength by the largest for the emission map, puts the strengths back after, and gives the material that largest strength. The reply says which it did.

**An occlusion bake looks as far as the world says.** The distance comes from the scene's world settings, 10 by default, not from the bake. An enclosed cavity bakes nearly black at that default. The bake tool can set the distance for one bake and put it back.

**Two passes need almost no samples.** Roughness and normal read one shader value per texel. More samples only cost time. At a large size, 24 samples ran past the add-on's 150-second limit, and 2 finished clean.

**A data map on a color image is wrong.** A normal map written to an image that's treated as color has a tone curve applied to it. It looks right and is wrong in every engine. The tool refuses to write a data map when the file's color setup offers no non-color option for the image.

**A normal map's green channel has a direction, and Blender's isn't Unreal's.** By default the bake tool writes a tangent-space normal map the OpenGL way, with green up. With its green-channel option set to `DIRECTX` it writes green down, and the reply's `greenChannel` field says which one was written. That held on all five builds: on a test surface, green read 0.36 where the surface rose toward +V and 0.64 where it fell, and the two numbers swapped with DirectX. Blender reads normal maps green up. Unreal reads them green down. So a default bake goes to Unreal flipped: bake it with the DirectX setting, or send it through the texture export, `bl_export_material_textures`, which reads the map's convention from the material and flips it to the target's. An earlier note in this project said a default bake needed no flip for Unreal. That note is withdrawn. Its check compared two maps that were both green up, so it showed that they agreed and nothing about what Unreal reads. How Unreal reads either file wasn't measured in the new test.

To find out which way a material's normal map already is, ask `bl_normal_map_convention`. It follows each channel from the normal map node back to the image file. Green inverted on the way in (one minus green) means the file is DirectX. All three channels straight in means OpenGL. It also reads what the file's name claims, such as a `_DX` or `_GL` ending, and warns when the name and the node chain disagree. A chain that does more than invert green, or holds a node it doesn't follow, comes back with no convention and a note saying why. The texture export uses the same reading: it flips a map only when the file's convention differs from the target's, and after resizing a normal map it sets every texel's vector back to length 1, since averaging shortens them.

**A flag from an old bake can break a new one.** Blender fills every bake setting you don't pass from the file's saved settings. A file last used for a high-to-low bake keeps that mode on, and a later bake of one object then refuses with a message about selection. That happened through the bake tool on Blender 5.2.1, and the tool now switches that mode off itself.

**A hidden source bakes flat on older builds.** On 3.6.23 and 4.2.17, a high-detail source that's hidden from render contributes nothing to a high-to-low bake, and the normal map comes out flat. On 4.4.0, 5.0.1 and 5.2.1 it bakes anyway. Show the source for the bake and hide it again after.

**A file rewritten after the bake leaves the session stale.** If something rewrites a baked image on disk, the image already loaded in the session still holds the old pixels, and a material wired from that file uses the copy in memory. Reload the image (`bl_reload_image`) after writing it. It refuses a packed image, since a reload would read the packed copy and not the file, and in a file saved with its images packed that's every image. Write the new map to a path of its own and point the material at it with `bl_set_material_texture`.

For a full set of maps, `bl_bake_texture_set` bakes several from one setup in a second Blender and is polled for status, so it isn't held to the main-thread limit. It can also build the baked material and assign it. Give it a `height` as well as a `width`. Each map is a `bl_bake_texture` call, whose height defaults to 512, so a width of 4096 alone bakes 4096 by 512.

**Bake sets, 1.5.** `bl_bake_texture_set` was widened by the problems of real bakes, and each rule below is a refusal that used to be a quiet failure.
- **Hidden objects are refused before the bake starts.** A low in a collection hidden from render once started a job whose every map failed a minute later while its status read ok. `bl_bake_texture` and `bl_bake_texture_set` now check every object the second Blender uses, naming the object and the collection, before the session copy: a low or high must render and show, and a cage, which the bake only looks up by name, must be in the view layer. Each cause names its own fix: `hideViewport` false, `hiddenInViewLayer` false, `bl_set_collection_visibility`, or `exclude` false. An object made in the same call is no longer refused as excluded. A failed map makes a finished job answer `ok: false`, with `mapsDone` and `mapsFailed`.
- **Pairs.** `pieces` and `explode` pass to every map. `match: LOOSE_PARTS` splits low and high into loose parts and pairs each low part with the high parts inside its box, and `match: NAME` pairs `x_low` with `x_high`; the reply lists the pairs and what was left unmatched. A piece's idle result is judged by its own UV islands, so one idle piece no longer discards the whole image. Pieces take their own `extrusion` and `max_ray_distance`, and an image bake goes into an existing image and keeps what other calls wrote.
- **Coverage.** Each map row has `islandCoverage` (the islands no texel was written to, with their share) and a warning, and a NORMAL row has `normalCheck`: invalid texels, blobs, ray misses and a flat-shaded target, with `fix_normals` running the blob fix. A NORMAL bake onto flat faces is warned about before it runs, and `smooth_target` shades them smooth first. On Blender 5.3 a bake writes one ring of texels past each island and grows its margin from that ring: 578 texels for an island of 512, and a neighbor's ring filled a one-texel gap. `coverage: TEXEL_CENTRE` clears it.
- **AO sees its sources.** `ao_against: SOURCES` (the default for AO with a source or pieces) hides every other geometry object, `include` keeps named neighbors, and SCENE keeps them all. A floor or neighbor no longer darkens whole islands.
- **The baked material.** With `pack_orm` on, it reads the packed ORM through a Separate Color node. An ALPHA map is wired from the color, not the alpha channel, so a cut-out card cuts out again. `assign_baked` leaves one slot (`single_slot: false` keeps them).
- **Cost.** It queues for the heavy-job slot (`wait: true` or seconds), a refused start leaves nothing in the temp folder, and an in-process bake writes progress per map to a file another process can read. `compute_backend` takes CPU.
- `bl_bake_texture` takes `type: VERTEX_COLOR`, `normal_space` OBJECT and WORLD, `pass_filter` for DIFFUSE and GLOSSY, and `check_islands`.
- `bl_bake_modifier_texture` samples a Displace modifier's legacy texture, at the coordinates the modifier uses, into a color attribute or a UV image, and reads back the correlation with the displacement.
- `bl_compose_maps` layers cavity, edge, height, noise or image masks onto a baked set, each with a blend into the base color and a roughness and metallic it pulls toward, writes the result in `composed/`, and measures the base color's detail at three scales. It writes PNG whatever extension the input had, so a delivery capped by file size needs a re-save afterward. `bl_add_procedural_texture` takes a `layer {blend, factor}` over the last pattern.

**Poll a long bake without losing your undo history.** On MifBlender 1.5.0 and earlier, every status poll of `bl_bake_texture_set` pushed an undo step. Blender keeps 32 steps by default, so a long bake polled every few seconds filled them with empty steps and pushed your real edits off the end. From 1.5.1 a poll pushes no step. The one poll that sees the job finish and builds the baked material keeps its step, so an undo still takes that material back. On 1.5.0, poll less often, or save before a long bake.

### Working on a bake's images

A bake is rarely the last step. The map's margin is too thin for its mip levels, a low-sample bake is grainy, or the engine wants a mask, a mip chain or the color on the vertices. From MifBlender 1.5.1 the bake pack does that work, and each tool measures what it changed. Load it (blender_bake in `MIF_TOOL_PACKS`) for baking: the bake tool, `bl_bake_texture`, is in this pack as well as in the materials pack.

- **Grow the margin again.** `bl_bake_dilate_margin` spreads a map's colors past its UV islands by a number of texels, which is Blender's own bake margin run again. Reach for it when a map was painted, composed, resized or baked with no margin, before mip levels bleed the background into the seams. The inside is never touched: in the test, a 16 by 16 island on a 32 by 32 image grown 2 texels became 20 by 20, with the 624 texels beyond left as they were.
- **Take the grain out of a low-sample bake.** `bl_bake_denoise_image` runs a baked occlusion, shadow or lighting map through the compositor's Denoise node into a new image, and measures the noise before and after over the mesh's UV islands only. Texels outside the islands are kept as they were, because the background and the margin aren't the map. It refuses an answer whose mean is a tenth or more off the source's, since a denoise must keep the map's level. In the test, a 1-sample occlusion bake came out with its noise lowered and its mean kept, on every tested build.
- **Any compositor group on an image.** `bl_comp_apply_to_image` runs an image through a compositor node group, a grade, a blur, a glare, and keeps the result as a new image. On Blender 5.0 and later, the node tool `bl_add_group_node` can bring in the compositing groups Blender bundles, such as Sepia and Vignette. Before 5.0 there are none to bring. In the test, a group holding one Invert turned a float (0.2, 0.4, 0.6) into (0.8, 0.6, 0.4).
- **A mip chain that keeps what a plain average loses.** `bl_bake_mip_chain` makes every level as an image, each texel the mean of four in linear light, so each level keeps the image's mean. A normal map's vectors are set back to unit length at each level, because an average shortens them and the small levels go flat. For a cut-out map, foliage or a fence, an alpha cutoff keeps the share of texels that pass the alpha test, where a plain average thins the cut-out at a distance. Both sides must be powers of two.
- **A gradient mask.** `bl_bake_gradient_mask` bakes a linear or radial gradient over a mesh into an image through its UVs, or into a color attribute: dust from above, damp at the base, a fade from a point. In object space it moves with the mesh. In the test, a wall moved 1 meter up read the same in object space and clamped in world space. Texels outside every island are left empty, so grow the margin after.

The denoise and the compositor tool run through a scratch compositor in a scene of their own, removed after. An earlier version of the denoise refused Blender 3.6 to 4.4 after one black render on 4.4.0. It now runs from 3.6, and the first compositor call of a session renders a known 4 by 4 image through the same path and refuses by name if it doesn't come back.

**Edit an image as an image.** These change pixels or settings without a material, and read the result back:

- `bl_image_adjust` sets levels and gamma, hue, saturation and value, invert, threshold, blur and sharpen. It works on the values as the image stores them, which for an 8-bit sRGB image are the encoded ones, as an image editor's levels are. A gamma of 2 on (0.25, 0.5, 0.75) gave their square roots in the test. Its wrap option makes blur and sharpen wrap across the edges of a tiling texture.
- `bl_image_transform` flips, turns by 90 degrees, crops, offsets with wrap-around or repeats an image. Pixels are moved, never resampled, and the reply names the source pixel each corner of the result came from.
- `bl_image_make_seamless` makes a texture tile, by blending in a copy moved half its size or by a mirrored sheet twice the size, and measures the seam before and after. In the test, a ramp whose step across the wrap was 63 times its step inside tiled after the blend, and the mirrored sheet's wrap step was 0.
- `bl_image_set_tiles` adds, fills, removes and labels the UDIM tiles of an image, or makes a generated image tiled. `bl_set_image_properties` changes an image's color space, alpha mode, file, generated size and fill, and fake user, each checked before the first write. A change to a generated image's settings makes Blender regenerate every pixel, so it's refused on an image painted in memory unless you allow it to throw those edits away. A relink to a file Blender can't read puts the old path back.
- `bl_load_image` loads an image file as a datablock of its own, with no material, kept by a fake user. Before it, an image could arrive only through a material, so it lived only as long as that material, and clearing the scene purged it with the material. In the test, after the clear, an image loaded with its fake user stayed and one loaded without it was purged.
- `bl_create_texture` takes `reuse`, which edits an existing legacy texture in place. `bl_image_stats` takes `role: "normal"` for the normal-map check, and `object` with `uv_layer`, or a `mask`, limits every share and mean to the texels the UVs cover (`uvCoverage` reports the share), so a 2048 map with a fill of 0.59 isn't flagged for the black outside its islands.

**Edits live in memory until they're saved.** An image edited in place, a new tile and a mip level each stay in the session, and the reply says the image is dirty. Write it with `bl_save_image`, which is in the materials pack, before anything reopens the file. An EXR takes a `codec`, ZIP by default. A UDIM image needs `<UDIM>` in the file name, such as `//tex/body.<UDIM>.png`, and is written one file per tile, listed in the reply.

### Making a bake tile

A straight bake of a procedural doesn't tile. Blender's noise isn't periodic. Noise and cell patterns tile when they're sampled in four dimensions, with each UV axis mapped onto a circle. Brick, wave and checker patterns can't use that trick and don't need it: give them plain UVs with a whole number of cells. A brick pattern with an offset bond and two brick colors can't wrap at the offset rows: a cell straddles the edge and its two halves get different colors.

### Wear without a dense mesh

The material tool, `bl_set_material_properties`, can add weathering through its `weathering` option: edge wear and grime. The edge mask comes from a node that reads the angle between the beveled and the real normal, so it needs no extra geometry. On an 8-vertex cube, the baked color changed only along the edges. Grime uses an occlusion node set to look only at the object itself, which finds cavities and nothing on a convex shape.

One limit: the edge-mask node is a Cycles node. Cycles and every bake show the wear. EEVEE doesn't.

**Weathering sizes itself.** Without a given width, `weathering` takes edge width 0.02 times the object's size, at most 0.35 times its thinnest loose part, grime distance 0.2 times the size and breakup scale 4 over the size; `weathering.resolved` names each value and its source. On a 0.4 m box with an 8 mm plate, the baked bare metal fell from 7.5 to 0.7 percent of the texels. `rust` and `scratches` are new layers, and a second call re-tunes the chain in place, keeping every node name and every link you made into it (`externalLinksKept`).

**Brick, in level courses.** A 2D pattern reads X and Y of its coordinates, so on a wall it lay as vertical stripes. `bl_add_procedural_texture` with `projection: "box"` gives each face the two coordinates across it, so walls, floors and roofs get level courses in one call. The Brick Texture's scalar output is "Fac" on 3.6, 4.2 and 4.4 and "Factor" on 5.0 and 5.2; the tool picks the right one and names the real outputs when you ask for the other.

**Grime smudges flat colors.** The weathering defaults aim at a worn, realistic look. On stylized art with flat colors, the grime leaves smudges even at a tiny amount, because its mask still saturates in a deep inside corner. Measured on Blender 4.4.0, on a slab with a box standing on it: grime at 0.03 alone made 22.5% of the covered texels more than 5% darker. With grime off and no color variation, 0.09% were. From MifBlender 1.5.1, the weathering option takes a preset, `stylized`: edge wear with grime off and color variation 0. A key you give beside the preset wins, and the reply says where each value came from. On 1.5.0, switch grime off and set color variation to 0 yourself.

## Vertex colors

Vertex colors carry masks and data to a game engine. Two facts. On a mesh with no color attributes, the first one created takes both the "active" and the "render" slot, whatever flags you pass. And a vertex-color mask is only as fine as the mesh under it: on a bare three-meter wall, a 60-centimeter dirt band ramped over the whole face, because there were no vertices in between.

When a mask has to be sharper than the mesh, there's a way around it. Store each vertex's signed distance to the edge you want, and let the shader decide which side each pixel is on. The edge is then solved per pixel. A plain per-vertex mask on the same mesh stair-stepped. The cost: the look needs that shader, so a game export has to bake it.

**Masks by rule.** `bl_set_vertex_color_by_rule` has a rule `fromMaterial`, set by `from_material {slot, falloff}`, that writes 1 on a slot's faces, 0 off them and a smoothstep across their border, so a color border baked from a mix is a line, not steps: on 0.01 m edges the 0.1 to 0.9 border went from 0.016 m to 0.061 m at falloff 0.1. The rules `noise {scale, seed, amount, octaves}` (a fractal breakup term to multiply a mask by), `facing {direction, range}`, and `distanceTo` (`distance_to {object, range}`, to a mesh's surface, an armature's bones, a curve or edge skeleton, or an empty) build moss, wood and peel masks without outside code, and `attribute_type` FLOAT_COLOR or FLOAT writes an unquantized attribute on points.

**A texture onto the vertices.** For an engine, a level of detail or a mask that reads vertex color only, `bl_bake_texture_to_vertex_color` samples an image at each face corner's UV into a color attribute. A color attribute stores linear color, so an 8-bit sRGB image is decoded on the way and the attribute renders as the image does: in the test, a texel baked from linear 0.5 read 0.50 again. Keep the default per-corner storage across a UV seam, so each side keeps its own sample. Per-vertex storage averages them, and the reply counts the vertices where it did. The other direction, an attribute baked into an image, is the bake tool's vertex-color type.

**Palettes moved color space.** A palette is the swatch set Blender paints from. Its colors are display sRGB on Blender 3.6.23, 4.2.17 and 4.4.0 and scene linear on 5.0.1 and 5.2.1, measured on each. So the same numbers make a different swatch on the newer builds. `bl_palette_edit` lists, creates and edits palettes, writes the colors you give as given, and names the build's space in every reply as `colorSpace`. Its fill from an image converts the image's values into the palette's space. In the test, an image of 6 red and 2 blue pixels gave swatches of share 0.75 and 0.25 in the build's own space. To read an image's dominant colors without making a palette, `bl_image_palette` gives them with each one's share, from a seeded clustering, so the same image gives the same colors.

## Toon and stylized looks: the engine decides

A toon look is built from tricks, and several of them work in one render engine only. Nothing errors when you use one in the other. The render just comes out wrong, or plain.

**The usual light-to-shadow ramp is EEVEE-only.** The common recipe turns the shaded light into a color with Shader to RGB and runs it through a color ramp with constant steps (`bl_set_color_ramp`, interpolation `CONSTANT`). Shader to RGB works in EEVEE and not in Cycles. For a stylized look rendered in Cycles, one substitute held: take the dot product of the surface normal, turned into camera space, with a fixed light direction, and run that through a smooth range map into the base color. It needs the key light to keep its direction relative to the camera, as a studio rig that turns with the camera does. Measure the sign with two renders rather than assume it: in one setup, a key in front of the face lit the front at a camera-space z of -0.74, and the other sign shaded the whole front. Keeping the ramp on the base color, not on emission, leaves cast shadows physical.

**A panoramic camera is a Cycles feature.** On another engine its settings are stored and ignored, and the render comes back flat. The panorama tool, `bl_set_camera_panorama`, answers whether the current engine will use them. Read that field before you render.

**Edited normals don't stop real shadows.** A toon face often gets custom normals that point outward from a point behind the head, so the jaw doesn't fall into the cel shadow. On one character the face stayed lit, and a hard diagonal shadow still ran from the eye to the chin. Turning the sun's shadow off removed it, which proved the head was shadowing itself. The fix was to stop the head casting shadows and paint the shadows under the bangs and the chin as masks in the face and neck materials. The same normal trick has a cost: it removes every cue that the face is three-dimensional. Against a reference rendered in 3D, it read as a flat face with no nose or eye sockets. Use it when the target is flat 2D.

**An outline shell can throw spikes.** An inverted-hull outline is a Solidify modifier with flipped normals. With even thickness on, it threw long spikes where many thin triangles meet at a point, at the poles of a lofted head and at hair tips. With even thickness off they were gone. A line drawn by Grease Pencil's Line Art can be baked into plain strokes with `bl_bake_grease_pencil`.

**The habit:** before you trust a stylized trick, render it once in the engine and on the Blender build you'll deliver from, and look. A trick that works in the viewport, or in the other engine, proves nothing about this one.

## One look across many files

Several files can share one look if the look lives in one place. Keep the shared materials, or one palette texture, in a single .blend. Mark them as assets (`bl_mark_asset`), register that folder as an asset library (`bl_set_asset_library`), and bring them into each file with `bl_append_from_file`. An append copies, so each file can be edited on its own. A link references the source instead: it can't be edited where it lands, and the source file has to stay where it is.

## Judging a material

- **Look at a render, not at the reply.**
- **Render the material alone, too.** From MifBlender 1.5.1, `bl_material_preview_render` renders one material on a sphere, cube or plane in a scene of its own, in Cycles under a uniform world with the Standard view, and reads the pixels back. The file's own scenes and datablocks are left as they were, and the reply says so. Under the Standard view a pixel is the linear result through the sRGB curve, so a number can be checked: in the test, an emission of 0.5 read 187.5 of 255 at the center.
- **Check the numbers before the render.** The material checks below read and write nothing. Load the checks pack (blender_checks in `MIF_TOOL_PACKS`) to get them. Each finding has its measure, its limit and its fix, and each check refuses a file with nothing to check, because an empty check isn't a pass.
  - `bl_material_pbr_check` holds each material's Principled values, and the pixels of an image wired straight into the base color or metallic input, to the usual physically based ranges, in 8-bit sRGB. By default it fails a non-metal darker than 30 (about charcoal) or brighter than 240 (about fresh snow) and a metal darker than 180, and it flags a metallic value between 0.1 and 0.9 as a blend rather than a material. Those ranges are a design choice. Pass your own. An input driven by a node chain is listed as not judged, never as passed. In the test, a near-black and a white non-metal, a half metal and a dark metal each failed by name, and an image wired straight into the normal input failed.
  - `bl_material_texture_audit` follows every image node to the input that decides what it is. A roughness or normal map left in a color space fails, because mid gray 0.5 then reads 0.21. It also names a normal map wired in with no Normal Map node, one image output feeding both a color and a data input, missing files, sizes that aren't a power of two or are over a limit (4096 by default, a design choice), and images no material reads.
  - `bl_material_uv_usage` checks the UV maps materials read against each mesh using them. A map named in the material that the mesh lacks fails, and so does a mesh with no UV map. A read that names no map takes the mesh's active render map, which isn't always the one selected for editing, and the check says which one it took.
  - `bl_material_complexity_report` weighs each material: nodes with nested groups expanded, nodes with no path to the output, the longest chain, and the images' memory once decoded, which is width times height times channels, not the size on disk. It flags what's over limits you set, and fails a material whose surface output is unlinked. In the test, three 64 by 64 byte images counted 3 times 16,384 bytes.
- **Judge metal, chrome and glass in Cycles.** At default settings EEVEE rendered a chrome part flat white and recessed faces nearly black, on a scene Cycles got right. Time went into adjusting materials that were already correct.
- **Brushed metal in EEVEE needs a grain.** EEVEE ignores the Principled Anisotropic input: on Blender 5.0.1 a metal sphere rendered the same pixels at 0 and at 0.9. In EEVEE the brushing has to come from a fine bump or roughness stretched along the grain.
- **Give metal something to reflect.**
- **Pin the view transform first.**
- **Judge an accent against the background as well as its neighbors.** A light accent close to the background's gray disappeared in a flat-lit preview.
- **Keep look-dev materials matte, and set albedo to the real color.** Under a gray world, wood with the default specular washed toward orange-gray. Specular around 0.2 on wood and tile fixed it. Colors tuned under strong lights bake dark: one building's color maps averaged about 40 of 255 and drew nearly black under a game engine's normal lighting. Set albedo near the real thing's color, keep the preview lights moderate, and judge the result in the engine it's going to.
- **Read the reply's own keys.** `bl_describe_material` reports the Principled values under `principled` and the node types under `nodeTypes`. Asked for a top-level `baseColor`, it reads as empty, and an empty answer is not "nothing there".
- **A refusal can be evidence.** `bl_set_material_properties` refuses to write a value onto an input that a node drives, because a connected input ignores its own value. The refusal proves the texture is wired. A look-dev script that sets a base color and then textures that input must drop the color on its second run, or the rerun stops at that call.

## A prompt that works

> Bake this material to base color, roughness, metallic and normal maps with bl_bake_texture_set. Use the base color type, not diffuse. For each map, tell me the file, its size on disk and its pixel statistics, so I can see that it isn't empty or one flat value. Then build the baked material, assign it, render one still in Cycles with the view transform pinned, and show me.

## Checklist: materials, UVs and baking

- [ ] The view transform was pinned before any color was judged.
- [ ] Every procedural texture was given a scale on three axes and a bump distance.
- [ ] Ramp stops sit inside the range noise actually covers.
- [ ] Every unwrap named its layer, and the layout was measured with the UV report, `bl_uv_info`.
- [ ] Pieces that sit side by side have the same texel density.
- [ ] Every bake's file was checked: it exists, it isn't the marker color, it isn't one flat value.
- [ ] Base color was baked as base color, not as the diffuse pass.
- [ ] A baked material that glows was rendered once, and glows as its source did.
- [ ] A stylized trick was checked by a render in the engine it's delivered in.
- [ ] Data maps were not written to color images, and the texture audit, `bl_material_texture_audit`, found no data map in a color space, and the UV check, `bl_material_uv_usage`, found no missing map.
- [ ] For a lightmap or a bake, `bl_uv_overlap_report` said lightmapClean and `bl_uv_out_of_bounds` found no island off the tile.
- [ ] A baked map's margin was grown before its mip levels were made, and every edited image was saved.
- [ ] Metals were judged in Cycles with something to reflect.
- [ ] After a hidden-faces unwrap, rays cast from where a viewer stands reached no shrunk face.
