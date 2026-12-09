# Appendix A. Glossary

Terms are defined the way this book uses them. The chapter in parentheses is where the term is explained in full.

**Action.** A named set of animation curves. From Blender 4.4.0 an action keeps its curves in slots. (Chapter 8)

**Add-on.** A program that runs inside Blender. MifBlender's add-on listens on your own machine for calls from the tool server. (Chapter 1)

**Agent.** An AI model running in an agent app, such as Claude Code or Codex, with tools it can call. In this book the agent proposes and measures. You decide. (Chapter 1)

**Armature.** Blender's object that holds bones. On import into Unreal, the armature object itself becomes a bone. (Chapters 7, 14)

**Bake (physics).** Fixing a simulation's cache so it can be played back and saved. An unbaked cache lives only in the running session. (Chapter 11)

**Bake (texture).** Rendering a material's values into image maps that another program can use. (Chapter 6)

**Base mesh.** The vertices you edit, before modifiers, shape keys and any rig. (Chapter 5)

**Batch.** Several calls sent in one (`bl_batch`). A batch that fails partway keeps what it applied. One undo takes a batch back. Its dry run writes nothing and answers a preview id, and committing that id applies every entry or rolls every one back. (Chapters 1, 4)

**Bridge.** The program between the model and Blender. In this book, MifBlender: the add-on plus the tool server. (Chapter 1)

**Build (of Blender).** One exact version, such as 5.2.1. The version table lists builds, not ranges. (Chapter 15)

**Build direction.** The way a 3D print grows, upward from the bed. Overhangs and support are judged against it. (Chapter 13)

**Cache.** The stored frames of a simulation. Its "frames stored" count is the field to trust. (Chapter 11)

**Cage.** A simple control mesh whose smoothed result is the real shape. (Chapter 5)

**Call log.** The bridge's record of every call and its result. After a crash it names the call Blender died in. (Chapters 1, 3)

**Checkpoint.** Something you run or read after a step, with a stated expected result. You don't move on until it passes. (Appendix C)

**Compositor.** Blender's stage for processing a render after it's made. (Chapter 12)

**Cooked.** The form a released game's content is in: source data removed. (Chapter 14)

**Cutter.** The object a boolean subtracts from its target. It must pass all the way through. (Chapter 5)

**Datablock.** One named piece of data in a Blender file: an object, a mesh, a material, an action. A key can't cross from one datablock into another. (Chapter 8)

**Deform bone.** A bone whose vertex group the Armature modifier reads. Weights on any other bone move nothing. (Chapter 7)

**Describe call.** The call that returns a tool's accepted arguments, `bl_describe_op`. Made before the first use of any tool. (Chapters 3, 4)

**Edit decision list.** A plain-text CMX 3600 file of a cut's events, with source and record timecode. It carries cuts, not effects. (Chapter 12)

**Error report.** A JSON file of failed calls that `bl_error_report` writes on your computer and sends nowhere. (Chapter 4)

**Evaluated mesh.** The base mesh after modifiers, shape keys and the rig. What renders and exports. (Chapter 5)

**Fake user.** A flag that keeps a datablock nothing uses, such as an action no object plays, through a save. Without it, the next save drops that datablock. (Chapter 8)

**Game-ready check.** The strict mode of the mesh quality check, `bl_mesh_quality`: triangle budget, floating parts, sliver faces, tangents and more. (Chapter 5)

**Graph spec.** A node graph written as data: its nodes, settings, links, interface and nested groups. `bl_list_group_nodes` answers it and `bl_build_node_graph` builds it. (Chapter 10)

**Hull.** A simple convex shape used for collision. It attaches to its mesh by name. (Chapters 13, 14)

**Identifier.** The internal name of a setting, an enum value or a node input. Identifiers change between Blender builds. Never write one from memory. (Chapters 10, 15)

**Index set.** A list of vertex, edge or face indices on the base mesh, as the selection finders answer it. Stale after the mesh is reordered. (Chapter 5)

**Instance.** A copy drawn by geometry nodes or particles. It's in neither the base mesh nor the evaluated mesh. (Chapters 5, 10)

**Instruction file.** The file an agent reads at the start of every session: `CLAUDE.md` for Claude Code, `AGENTS.md` for Codex. (Chapter 3)

**Lean default.** The three tools loaded when nothing else is asked for: search (`find_tools`), call-by-name (`mif_call`) and the script tool. (Chapters 1, 2)

**Level of detail.** A lower-triangle version of a mesh, shown at a distance. (Chapters 13, 14)

**Main thread.** The one line of execution in Blender that changes the scene. Every bridge call waits for it. (Chapter 1)

**Metarig.** The simple skeleton you set up before Blender's rig generator makes the full control rig. Make your edits here. (Chapter 7)

**MifBlender.** The free add-on and Blender-only tool server. (Chapters 1, 2)

**MifBridge.** The paid product: adds Unreal Engine and the hand-off tools. (Chapters 1, 13)

**Mip chain.** An image's smaller copies, each half the size of the last, that an engine draws at a distance. (Chapter 6)

**Overhang.** A face of a model for printing that points down more steeply than the support angle, so it needs support under it. (Chapter 13)

**Pack.** A named group of tools for one kind of work. (Chapter 2)

**Parent inverse.** A transform Blender's own Parent command stores on a child, so the child's local transform isn't its offset from the parent. `bl_set_parent` leaves it at identity. (Chapter 13)

**Pivot.** The point an asset is placed and rotated by. Set by the kind of piece. (Chapter 13)

**Process id.** The operating system's number for a running program. The status reply and the add-on's panel both show the Blender's process id. (Chapters 2, 3)

**Purge.** Removing datablocks nothing uses. It sweeps the whole file. (Chapters 1, 4)

**Read-back.** A separate read of the thing that was changed, after the change. (Chapter 1)

**Rigid skinning.** Weighting every vertex of a part 1.0 to one bone and to no other, so the part moves as a solid piece, as a robot's plates do. (Chapter 7)

**Ripple edit.** A sequencer edit that deletes or inserts time and moves every later strip with it. (Chapter 12)

**Rotation mode.** How an object or bone stores its rotation: Euler angles, quaternion or axis-angle. Keys must match it. (Chapters 7, 8)

**Script tool.** The tool that runs Python inside Blender, `run_python`. On by default, with no sandbox. For math and loops. (Chapters 1, 2)

**Settle speed.** The speed under which a settle tool calls rigid bodies or cloth at rest. A rest pose is judged by it, never by position. (Chapter 11)

**Shape key.** A stored alternate shape of a mesh, blended in by a value. (Chapters 7, 8)

**Slot (material).** A numbered place on a mesh that holds one material. Match slots by name, never by position. (Chapter 14)

**Status call.** The cheap first call of every session, `bl_status`. It doesn't wait in the queue. (Chapters 1, 4)

**Step rate.** Frames per second times simulation substeps per frame. Rigid body bounce fades as it rises. (Chapter 11)

**Tested.** A Blender build with a recorded run of the full test suite, on Windows. (Chapter 15)

**Texel density.** How many texture pixels cover a meter of surface. (Chapter 6)

**Texture space.** The box Generated coordinates are measured in. By default it follows the data's bounds, so a pattern slides when the shape changes. (Chapter 6)

**Tweak mode.** The NLA state in which one strip's action is the one being edited. Keys land in that action. (Chapter 8)

**Typed tool.** A tool with a name, typed arguments and a structured result. (Chapter 1)

**View transform.** The color-management step that turns scene values into the picture. Pin it before judging color. (Chapters 6, 12)

**Weight leak.** A skinned vertex that moves when a bone bends, though the bone nearest it is outside the bent chain. The deform test finds it. (Chapter 7)

**World.** The scene's background and, in Cycles, a light source. (Chapter 9)

**Zone.** A pair of geometry nodes with a region between them: a simulation, a repeat or a loop. (Chapter 10)
