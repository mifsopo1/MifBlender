# Traps: Materials, UVs and baking in Blender, through MifBlender

The server's rules for the packs the `blender-materials-and-baking` skill uses (`mif_help('<pack>')` gives the same). Read a pack's section before you first use its tools.

## blender_materials

- bl_add_procedural_texture defaults to Generated coordinates (0-1 over each object's bounds); space 'Object' gives object units. scale multiplies the node's own Scale (default 5) - add settings {"Scale": 1}. One number scales X and Y only; pass [x, y, z] or it stretches in Z.
- bl_add_procedural_texture input 'normal' builds a Bump node; with no distance it writes 1.0 on every build (Blender 5.0+ defaults it to 0.001) - up to a full unit of height per unit of pattern value, too deep for grain, mortar or pores. Pass distance: mm to cm for fine detail.
- Blender's Noise output clusters around 0.5 (measured 0.26-0.73 at detail 6-9), not 0-1. Keep ramp stops (bl_set_color_ramp, or bl_add_procedural_texture's color_ramp) inside that band: a stop at 0.85 meant as 'top 15%' is never reached: the mask is empty, with no error.
- On 4.2+ bl_set_material_settings' blend_method stores only HASHED or BLEND: OPAQUE and CLIP come back HASHED (see `clamped`). Use surface_render_method (DITHERED or BLENDED) there. Both are EEVEE settings; Cycles takes transparency from the shader's Alpha and Transmission.
- A bl_bake_texture DIFFUSE bake reads only the diffuse lobe: metal comes out black, part-metal darker, and the call still succeeds. Route Base Color (or Metallic) into an Emission shader and bake EMIT; EMIT is saved as sRGB, so decode a data map baked that way as sRGB.
- A uv_map naming a layer the mesh lacks (bl_set_material_texture, bl_add_procedural_texture) is accepted and renders a fixed fallback, not the active one. uvMapNote checks only meshes already using the material, so assign it (bl_set_material_slots) before wiring a named UV layer.
- For smoke, fire or fog use bl_set_material_volume with surface 'disconnect': a Principled BSDF left on Surface (bl_create_material's) renders the domain as a solid box in both engines. Keep density_attribute 'density': empty fills the box in EEVEE and shows nothing in Cycles.
- bl_set_material_settings' displacement_method is read by both engines, but in EEVEE BOTH renders exactly like DISPLACEMENT (the reply's bothNote); only Cycles adds the bump on top of the displacement.
- A procedural baked with bl_bake_texture does not tile on its own. Noise and Voronoi tile when sampled in 4D on a torus (u and v each mapped to a circle, the fourth axis in W); Brick, Wave and Checker have no W and mirror under that mapping - give them plain UV with whole cells.
- Bake ROUGHNESS and NORMAL with bl_bake_texture at 1-2 samples: those passes read a shader value per texel, so more samples only cost time - at 2048 px, 24 samples overran the add-on's 150 s job timeout in a GUI Blender.

## blender_uv

- bl_uv_mirror_islands stacks the copied half on the same texels by default, and the copy reads mirrored (facesMirroredAfter). For a bake that must see each half, pass offset [1, 0] - the copy lands one tile over - and move it back after.
- bl_uv_unwrap's CYLINDER, SPHERE, CAMERA and RESET are projections written as they fall and take no pack: a CYLINDER layout reaches past u 1 where a face crosses the seam. bl_uv_pack it after for a lightmap channel.
- bl_uv_out_of_bounds wrap moves islands by whole tiles, which changes nothing on a tiling texture. A straddling island still straddles after it (after.islandsStraddling) - scale or pack it instead. Each row's udim names its UDIM tile.
- bl_uv_align moves whole islands by their bounding boxes. distribute keeps the outermost two islands and evens the gaps between, so it needs 3 islands, or 2 with gap; align and distribute go together on different axes.
- bl_uv_snap_to_pixels rounds each UV corner to the texture's texel grid, so a face under a texel across can collapse to no UV area (facesCollapsed). Pass whole true to move an island drawn to texels as one piece instead; snap CENTER puts a swatch on texel centres.
- bl_uv_info counts island pairs that only touch; bl_uv_overlap_report clips the triangles and gives the shared area and faces, folds included. A lightmap layer wants lightmapClean true there: two squares crossed by a quarter of one share 0.0625 of the tile.
- Pinned UVs (bl_uv_pin_islands) hold through bl_uv_relax and an ANGLE, CONFORMAL or MINIMUM_STRETCH unwrap; SMART and LIGHTMAP cut their own islands and ignore pins. Pin the corners to keep, relax, then CLEAR - pins stay on the layer until cleared.

## blender_bake

- A color attribute holds linear color; an 8-bit sRGB image holds encoded values. bl_bake_texture_to_vertex_color decodes them (transfer says so), so a texel baked from linear 0.5 reads 0.5 again, and bl_bake_texture VERTEX_COLOR writes it back as sRGB 0.735.
- bl_bake_dilate_margin grows a map's colors past its UV islands one texel a pass, the inside untouched: a 16 x 16 island on a 32 map grown 2 texels covers 20 x 20. Run it after painting or resizing a bake, before mip maps bleed the background into the seams.
- bl_bake_denoise_image runs on every build from 3.6; its scratch compositor is checked once a session on a known image, refused by name if that fails. Read noiseRatio and meanAfter: a denoise lowers the first and keeps the second; outside the UV islands the source's texels stay.
- A lightmap is bl_bake_texture DIFFUSE with pass_filter [DIRECT, INDIRECT] - the light without the albedo - on its own UV layer (uv_layer). [DIRECT] alone follows Lambert: a sun 60 degrees off the normal bakes 0.5 of one overhead.
- bl_comp_apply_to_image runs a compositor node group on an image in a scratch scene, 3.6-5.2: an Invert group turns float (0.2, 0.4, 0.6) into (0.8, 0.6, 0.4). The group must read its image input and feed its Group Output, or it is refused; an 8-bit sRGB image comes back encoded.
- bl_bake_mip_chain halves each side per level with a 2 x 2 box filter in linear light, so every level keeps the mean - a 64 x 64 image's 1 x 1 level is its mean. Pass normal_map for a normal map (unit vectors kept) and alpha_cutoff for a cut-out map (coverage kept).
- bl_bake_gradient_mask LINEAR is 0 at start and 1 at end: a 2 m wall with UVs (x / 2, z / 2), z 0 to 2, bakes (y + 0.5) / 64 in row y of a 64 image. space OBJECT moves the mask with the mesh; texels off the UVs stay alpha 0 for bl_bake_dilate_margin.
- bl_image_make_seamless OFFSET_BLEND blends an image with its half-offset copy toward the edges: a 64-wide ramp's step across the wrap falls from 63 times its inside step to 0.91, tiling as bl_image_stats tiling reads it. MIRROR doubles the size and tiles exactly.
- bl_image_transform and bl_image_adjust work on the stored pixels, (0, 0) bottom left, never resampled or decoded: rotate is counter-clockwise as viewed, so a 64 x 32 ramp along x turned 90 is 32 x 64 rising upward. corners names where each corner came from.
- bl_image_set_tiles fills a new UDIM tile with Blender's Fill Tile and reads Image.tiles back. Image.pixels reaches only the first tile: bl_image_stats tile 1002 on an unsaved image read tile 1001. Check a new tile's size in tiles.

## blender_checks

- bl_material_preview_render renders under the Standard view: an emission of 0.5 reads 187.5 of 255 at the centre, a matte 0.5 under a 0.5 world reads sRGB(0.25), 137. It renders in a scene of its own and reports datablocksUnchanged.
- An unnamed UV read - an Image Texture with nothing in Vector - takes the mesh's active RENDER UV map, not the one selected for editing; bl_material_uv_usage says renderNotActive, and fails a named map the mesh lacks (missingUvMap) or a mesh with no UV map.
- bl_material_pbr_check judges base color as 8-bit sRGB on its brightest channel: linear 0.5 is 187.5, linear 0.005 is 15.6 - under the default floor of 30. The ranges are parameters. Read notJudged: an input driven by a node chain is not judged, and not passed.
- Before Blender 4.2, alpha under 1 does nothing in EEVEE while the blend method is OPAQUE: bl_material_pbr_check fails it as alphaIgnored (bl_set_material_settings blend_method HASHED fixes it). From 4.2 the render method honours alpha and nothing is found.
- A roughness, metallic, normal or height map must be in a data color space (Non-Color): bl_material_texture_audit traces each image node to the socket that decides its role and fails colorSpaceForRole when it is not. bl_set_material_texture sets the space by role.
- An image wired straight into Normal, with no Normal Map node, is read as a world direction: bl_material_pbr_check and bl_material_texture_audit fail it as normalWithoutNormalMap. bl_set_material_texture with input normal puts the Normal Map node between.
