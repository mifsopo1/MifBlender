# Chapter 10. Geometry nodes

## What you'll be able to do after this chapter

- Build a geometry-nodes group through typed calls: nodes, links, an interface and a modifier that uses it.
- Avoid the object that vanishes: a group whose output has nothing linked into it.
- Set and key a group's inputs on any tested Blender build.
- Use a simulation zone, and know on which builds it bakes without a window.
- Treat a graph as one thing: copy it, compare it, lay it out, clean it, weigh it, and find the inputs that do nothing.

Everything in this chapter uses MifBlender only.

## What the node tools do

A geometry-nodes group is a small program that builds or changes geometry. An object uses it through a modifier. The node tools cover the whole job:

- `bl_create_node_group` makes a group.
- `bl_add_group_node` adds a node. `bl_link_group_nodes` wires two sockets. `bl_set_node_property` sets a node's own settings.
- `bl_add_group_interface` gives the group an input or output that shows on the modifier.
- `bl_assign_node_group` puts the group on an object and sets its inputs.
- `bl_list_group_nodes` reads the group back.
- `bl_remove_node` deletes a node and returns every link that died with it, enough to rebuild them. It refuses an output node unless told otherwise, and `dissolve` keeps the link through the node.

The same tools build shader graphs and, addressed by a reserved tree name in `group`, the world's node tree and the scene's compositor: `material:<name>`, `world:<name>`, `scene:world` or `scene:compositor`. A material's graph is read with `bl_list_group_nodes` and group `material:<name>`.

## The object that vanishes

A new group comes with an input node and an output node, and nothing linked between them.

**An unlinked group output doesn't pass the geometry through.** The modifier evaluates the object to *nothing*: zero vertices. The object disappears from the viewport, from renders and from every export. Nothing errors.

This was written down the wrong way round for a while, as "passes through unchanged", which sends you looking at the opposite end of the pipeline. It was measured as zero vertices on 3.6.23, 4.2.17, 4.4.0 and 5.0.1.

Link something into the group output before you assign the group. The list tool, `bl_list_group_nodes`, reports whether the output is reachable. Two cousins of the same trap: a group node that points at no group, and a group nested inside itself, which Blender rejects silently.

## Links

**A new link into an input that already has one replaces it.** No error, and the tree's link count doesn't change. The tool, `bl_link_group_nodes`, returns the link it displaced, so you can put it back. Only inputs built to take several links, such as a join node's, keep both.

**A math node's inputs all have the same name.** A name reaches only the first. For the second and third operands use their identifiers, which the list tool, `bl_list_group_nodes`, shows. Linking to the plain name a second time replaces the first link.

> **What goes wrong: a "false" refusal on a node**
>
> A call set two properties on a math node: a valid operation and a property that doesn't exist. The reply refused and said the node had been left alone. The operation had already been changed.
>
> A sibling: a list of numbers written into a color input went through a loose conversion. A "not a number" value was stored under `ok: true`, and a list one item too long died as a raw error with a traceback.
>
> Both are fixed. Everything a call can touch is saved first and put back on a refusal, and a list is converted whole before it's written.
>
> **The habit:** after a refused node call, list the node and read its real state.

## Inputs

A group's inputs show on the modifier. Setting them is where Blender versions differ most, so let the tool do it.

**Set inputs by name through the assign tool.** Calling `bl_assign_node_group` again with inputs by name updates the same modifier.

**Read what was refused.** The assign call doesn't fail when one input does. A name the group doesn't expose, or a value that won't convert, is listed as refused while the call succeeds and the modifier stays. Read both lists, applied and refused, after every assign.

**Don't set inputs by hand in a script.** Under the name is a generated identifier. It's `Input_0` on Blender 3.6.23 and `Socket_2` on 4.4.0 for the same input. On 5.2.1 the values moved to a different place on the modifier, and the old way of writing them raises an error. And on every build, a hand-written value doesn't reach the evaluated object until the object is tagged for update.

When that move happened in 5.2, it was fixed at first in one of the three places in the add-on that touch those values. For a while you could set an input on 5.2.1 and neither key it nor read it back. A version change is rarely in one place.

**A keyframe needs the identifier.** The key path uses the stored identifier, not the name. Take it from the interface rows of the list tool, `bl_list_group_nodes`.

## What generated geometry doesn't carry

**Materials.** Curves and points that a group generates carry no material. The object's material slots don't reach them, so they render default gray while every call reports `ok`. Add a "set material" node inside the group.

**A place in the mesh.** Instances a group makes aren't part of the evaluated mesh. Chapter 5 showed every mesh read looking straight through them. An instance is drawn through a temporary object named after the object that makes it. Its data has no pointer back to the file's own data and keeps only the source mesh's name.

**An attribute, until you name it.** A group's field output becomes a named attribute on the mesh only when the modifier is given a name for it. Where that name is stored differs between 5.2.1 and the earlier builds, so again, use the tool.

## Zones

A zone is a pair of nodes with a region between them: a simulation that carries state from frame to frame, a repeat, or a loop over elements.

- **The two nodes of a zone must be paired.** Two zone nodes created separately stay unpaired. There's a call that pairs them. The simulation zone exists on all five tested builds, the repeat zone from 4.2.17, and the for-each zone from 4.4.0.
- **A zone's items are added through a method**, not assigned. Adding a state item adds its socket.

**Baking a simulation zone.** From Blender 4.2.17 on, a simulation-zone bake runs without a window and plays back from its cache. On 3.6.23 it never completes without a window.

Two traps on the way:

- **A disk bake with no folder set writes nothing.** On Blender 5.2.1 it answers finished and plays back, and no file appears beside the scene. The sign of a real bake is playback out of order: jump to frames 5, then 1, then 3, and the values match the frames. An unbaked zone only gives right answers when stepped in order.
- **A node bake fills a cloth's cache on the way.** Measured on Blender 5.2.1, it steps the scene through its range, and a cloth in the same scene stores every one of those frames, unbaked.

## Mesh attributes

Geometry nodes read named attributes on a mesh. `bl_set_mesh_attribute` writes one. It took a value for each of 910,104 vertices in about 4 to 10 seconds, without disturbing the vertex order. That makes "compute it outside, write it as an attribute, read it in the group or the shader" a practical pattern. Chapter 6 used it for a painted edge sharper than the mesh.

**Points with no mesh.** A point cloud object holds points with a radius each and no edges or faces. From MifBlender 1.5.1, `bl_point_cloud_points` fills one with points you give, with a mesh's vertices, or with points sampled at random over a mesh's surface by area from a seed, and reads them back in world space. It replaces the points or appends after them, and an append keeps the old points' radii. Python can't resize a point cloud before Blender 5.2, so the tool builds a new one of the right size through a scratch Points node and swaps it in, keeping the object's materials, modifiers and transform. In the test, three points of radius 0.2 read back exactly, and 500 points sampled over a 2 by 2 plane all landed on it.

## Working on a whole graph

The tools above work one node and one link at a time. From MifBlender 1.5.1, a second set treats a graph as one thing. They reach the same trees the node tools do: a node group, a material's, a world's or a light's tree, and the scene's compositor. Load the graphs pack (blender_graphs in `MIF_TOOL_PACKS`) to get them.

**Copy a graph as data.** The list tool, `bl_list_group_nodes`, with its spec option on, answers a graph as data: its interface, nodes, settings, socket values, links and nested groups. `bl_build_node_graph` builds that spec into a new group, or into an existing tree with replace on. So a copy is two calls. Every node type is checked against the running build first, a zone by the Blender release it arrived in, and the build is then read back against the spec. A failure part-way removes every group the call made and rebuilds a replaced tree from its own spec. In the test, a group with a nested group copied by spec came back the same spec and reused the nested group, and a node type the build lacked was refused with the file left as it was.

**Compare two graphs.** `bl_diff_node_graphs` compares two trees, or a tree and a saved spec, node by node: nodes in one only, settings, unlinked input values, links, the interface and nested groups. Keep a spec of a graph that works, and when it stops working, diff the tree against it. In the test, a changed subdivision level, a removed node, an added node and a moved link each read as one row.

**Lay it out so a person can read it.** A graph built by calls has every node where it was put, often in one pile. `bl_arrange_nodes` sets the nodes in columns by their distance from the output and leaves every link as it was. Node heights are estimated from their sockets, because Blender sizes a node only when the editor draws it, and in a Blender with no window every size reads 0. So the reply's overlap count is of the estimated boxes. In the test, a second run moved nothing.

**Clean it.** `bl_node_tree_cleanup` folds chains of reroutes into direct links, merges image nodes that read the same image the same way, and removes nodes that reach no output. The whole plan is read before the first change, and a dry run lists it and changes nothing. Run that first.

**Find the inputs that do nothing.** A group's input can show on the modifier, take a value, and change nothing. `bl_node_group_input_usage` sorts every input into used, dead (read only by a branch that reaches nothing) or never read, and flags each modifier or group node that sets one of the last two. An input passed into a nested group counts only if that group uses its own input, so an input handed to a group that ignores it is dead. In the test, a modifier's value on an unread input was flagged as set but ignored.

**Weigh it.** `bl_node_graph_cost` counts a geometry graph's working nodes with nested groups expanded, its zones and a repeat zone's iterations, dead nodes and Realize Instances nodes. Given an object, it also times the graph node by node along its geometry chain, on copies, with the counts each step adds. The times are wall-clock milliseconds on this machine. Compare them within one reply, never across machines or sessions.

**Read what a node gives.** `bl_inspect_node_output` reads a field output on a domain, and a compositor node by one render. The Viewer image is only a placeholder in a background render. And `bl_list_library_assets` with `library: DEFAULT` lists the assets the running Blender ships.

**Turn a modifier stack into one group.** `bl_modifier_to_geometry_nodes` rebuilds a run of modifiers (subdivision, triangulate, weld, edge split, boolean, mirror and array) as one node group in their place. It keeps the result only when the evaluated mesh matches the stack's vertex for vertex and face for face. Otherwise it puts everything back and gives the comparison. That check isn't a formality. An array that merges its copies merges each copy's vertices only into the copy before, and the merge node merges any pair close enough. At a merge distance of 3, that took in a 2-meter cube's own edges too, so in the test that stack was refused with the counts. Before Blender 4.4, the subdivision node has no limit-surface switch, so a subdivision with limit surface on is refused there, naming 4.4. A modifier with no node equivalent, such as a boolean with a collection operand, is refused by name. Run it with its dry run first.

**Closures and bundles need their items synced.** On Blender 5.0 and later, an Evaluate Closure or Separate Bundle node matches its items to its source only in the node editor. A link made by a script leaves the node with no items, and an item whose name differs from the closure's evaluates to its default, with no invalid link and no error. In the test, a closure meant to lift a cube by doubling X left its top at 1, because the node's output item was named Q where the closure's was Y. `bl_sync_node_signature` sets each node's items to its source's, keeping links by name, and the top then read 7. It refuses before 5.0, which has no closures.

The graph tests have a passing record on every tested build, 5.3.0 included.

## The shader side

The same tools build material graphs. One default to know: a bump node added through the node tools keeps the running build's default height, which is 1.0 up to Blender 4.4.0 and 0.001 from 5.0.1. The newer default renders almost flat. Always set it.

## A worked example: scatter stones on a ground plane

A made-up plan, with what to check after each step.

| Step | The agent does | The checkpoint |
|---|---|---|
| 1 | Create the group; list it | Output reachable: false, as expected for a new group |
| 2 | Add "distribute points on faces" and "instance on points"; link input to output through them | Output reachable: true |
| 3 | Add an interface input "Density" | The interface row shows its name and its identifier |
| 4 | Assign the group to the ground with Density set | Refused inputs: none. Applied inputs: Density |
| 5 | Add a "set material" node for the stones | The node is in the list, linked |
| 6 | Read the object report | Drawn instances: a count, not zero |
| 7 | Render a still and look | Stones are there, and not gray |

Step 6 is the one that would be missed. The mesh statistics for the ground won't change at all, because instances aren't in the mesh. Only the instance count and a render show the stones.

**The same job in one call.** From MifBlender 1.5.1, `bl_scatter_on_surface` builds this graph for you: points distributed on the faces, an object or one random child of a collection instanced on each, with density, a least spacing, alignment to the normal, random scale and turn, and a vertex group to scale the density. It works from Blender 3.6, where Blender's own bundled scatter asset exists only from 5.0. Its reply gives the count it expected from density times area beside the instances it counted on the evaluated object, so step 6 is in the reply. The material is still yours to set. In the test, a random scatter of 5 per square unit on a 4 by 4 plane landed within the spread expected around 80, every instance on the plane. Retune it with `bl_set_node_property` on the nodes the reply names.

## A prompt that works

> Build the node group one node at a time. After every link, call bl_list_group_nodes and tell me whether the group output is reachable. After assigning the group, paste the applied and refused input lists. Then report the object's drawn-instance count and its evaluated vertex count, and render a still.

## Checklist: geometry nodes

- [ ] Something is linked into the group output, and the list tool, `bl_list_group_nodes`, says it's reachable.
- [ ] After every link, the reply's "replaced" field was read.
- [ ] Inputs were set through the assign tool, `bl_assign_node_group`, and the refused list was empty.
- [ ] Key paths use identifiers taken from the list tool on this build.
- [ ] Generated geometry has a "set material" node.
- [ ] Instances were counted through the object report, `bl_object_info`, and seen in a render.
- [ ] A baked simulation zone was checked by reading frames out of order.
- [ ] No input the modifier sets is dead or unread, by `bl_node_group_input_usage`.
- [ ] On 5.0 and later, closures and bundles built by script were synced with `bl_sync_node_signature`.
