# Traps: Physics and particles in Blender, through MifBlender

The server's rules for the packs the `blender-physics` skill uses (`mif_help('<pack>')` gives the same). Read a pack's section before you first use its tools.

## blender_sim

- Run bl_cloth_intersection_report before a drape: a vertex inside a collider, or closer than the cloth's collision distance plus the collider's thickness (0.015 + 0.02 by default), is pushed off at the first step. A sheet 0.02 above a floor has every vertex closer.
- bl_fluid_domain_report sizes the grid as Mantaflow does: the longest side gets resolution_max cells, so a 2 x 1 x 0.5 domain at 32 has 0.0625 cells, 32 x 16 x 8. A flow outside the domain, a LIQUID flow in a GAS domain or a wall under 2 cells thick is listed.
- A sewing edge is a loose edge whose ends the cloth pulls together as it steps: bl_cloth_sewing adds one per vertex pair and turns sewing springs on, then bl_cloth_settle closes the seam - two panels 0.2 apart closed with gravity off.
- A disk bake is <name in hex>_<frame>_<index>.bphys in blendcache_<file> beside the saved .blend - save first. bl_sim_cache_report lists each cache's files and bytes, and two fluid domains with one cache folder, which overwrite each other's frames.
- bl_set_force_field puts a field on any object, a mesh's surface or an existing empty, and checks every value first. min_distance and max_distance switch their own gates on; read useMaxDistance in the reply, since a distance with its gate off limits nothing.
- bl_rope_chain hangs equal links along points or a curve, a POINT joint where each pair meets and the end links PASSIVE as anchors; jointGapMax reads 0 as built. 8 links over 4 m swung 40 frames and every joint held within 2 cm.
- bl_ragdoll_from_armature makes a body per bone and a Ragdoll COPY_TRANSFORMS on each bone - mute those to animate again. Bodies touching at the start with no joint get a no-collide pair, or they push apart on frame 1. Mass is split by bone length.
- bl_bake_mesh_cache writes PC2 and a Mesh Cache modifier with frame_start the first frame baked: Mesh Cache plays sample (frame - frame_start) and ignores the file's own start. The cloth stays on the stack, switched off; read playbackMatches.
- Run bl_sim_stability_check before stepping: cloth edges of no length, faces of no area, loose vertices, bodies starting inside each other, joints over 10:1 in mass. A liquid's surface at a frame is bl_convert_object keep_original; a sim to Alembic is bl_export_scene .abc.
- bl_set_particles or bl_add_particles collection.weights {member: count} sets how many of each collection member a COLLECTION system instances, in proportion, and turns use_count on: 60 particles weighted 3, 1, 0 instanced 45 and 15, none of the third.

## blender_physics

- An emitter from bl_add_particles defaults to render_type HALO, which renders nothing in EEVEE, Cycles or Workbench. Pass instance_object or instance_collection (either sets the render type) and check renderNote, or rendersNothing in bl_list_particles.
- bl_render_animation renders the saved .blend: bake with bl_bake_physics, then save. There an unbaked rigid or soft body stays frozen and unbaked cloth simulates only if the render starts at its cache start. Dynamic paint bakes only to disk beside a saved file, so save first.
- bl_bake_physics keeps any existing bake: after adding or changing bodies, joints, force fields or settings pass rebake=true, or the old frames replay and new bodies never move. allBaked ignores the range asked for - read keptExistingBake and rangeNotHeld.
- Rigid body bounce needs bounciness (bl_add_rigid_body) on both bodies - give the floor some too - and it weakens as fps x substeps rises past 240 steps/s and is gone from 480, which is 60 fps at the default 10 substeps. Lower substeps with bl_set_physics_world.
- A GAS domain renders as a solid box in EEVEE and as nothing in Cycles until it has a volume material: bl_create_material, bl_set_material_volume with surface='disconnect', then bl_set_material_slots (bl_add_fluid's volumeNote lists the calls).
- In bl_add_particles and bl_set_particles, hair_length and normal_factor are one stored value (hair_length = 4 x normal_factor): send only one. normal_factor 0 on a HAIR system is zero-length hair, which renders nothing.
- A bl_add_rigid_body_constraint joint works along its own axes: HINGE turns about local Z (vertical when unrotated, like a door), SLIDER, PISTON and MOTOR along local X. location is the pivot and rotation is in radians; check axisWorld in the reply.
- bl_add_soft_body leaves the goal on, pinning every vertex to where it started, so the body barely moves: pass use_goal=false for a free body. With goal_vertex_group each vertex's pin is its weight x goal_default, so weight-0 vertices move freely.
- Collection instancing skips members hidden from render and offsets each copy by the member's own location: keep a particle system's instance_collection objects renderable and at the world origin.
- No undo steps are recorded while the file holds a fluid domain (an undo push after a flow object changes stops the domain simulating); bl_undo reaches only steps from before it. Save with bl_save_file before fluid changes you may want to take back.
