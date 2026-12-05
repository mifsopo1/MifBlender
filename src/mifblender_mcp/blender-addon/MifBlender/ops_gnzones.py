"""Geometry Nodes as a whole: a modifier stack rebuilt as one node group and proven equal, a graph's cost along its
geometry chain, two graphs compared, and closure and bundle signatures kept in step.

WHAT THIS IS FOR. ops_nodes makes zones (add_group_node zone: simulation, repeat, for-each, closure) and edits their
items (set_node_property items); ops_physics bakes a simulation zone; ops_nodes2 copies, lays out and audits a graph.
What nothing did:

  modifier_to_geometry_nodes  turn a run of modifiers (Subdivision Surface, Triangulate, Weld, Edge Split, Boolean,
                              Mirror, Array, Displace, Smooth) into ONE Geometry Nodes group in their place, then evaluate the object both
                              ways and keep the group only when every vertex and every face (centre and facing) matches
  node_graph_cost             a Nodes modifier's graph weighed (nodes with nested groups expanded, zones and their
                              iterations, dead nodes, realize nodes) and timed node by node along its geometry chain,
                              on a copy - the graph's own modifier_cost
  diff_node_graphs            two trees - or a tree and a graph spec - compared node by node: nodes only in one, types,
                              settings, socket values, links, the interface, nested groups
  sync_node_signature         an Evaluate Closure's or a Separate Bundle's items set to the closure's or bundle's that
                              reaches it. Blender syncs these only from the node editor (node.sockets_sync needs it);
                              a script that links a closure leaves the Evaluate Closure with no items, and an item whose
                              name differs from the closure's evaluates to its default, with no invalid link and no
                              error (measured on 5.0.1 and 5.2.1: a closure doubling 3 lifted a cube by 6 matched, by 0
                              with one output renamed).

THE DATA PATH. Every tree is reached through ops_nodes._tree - the ONE resolver - and specs through ops_nodes2.graph_spec
and its checker; nothing here addresses a tree any other way. The conversion reads the modifier's own RNA, builds the
nodes with bpy.data.node_groups / tree.nodes, writes a node choice where this build keeps it (a node property to 4.4,
a menu input from 5.0: Triangulate, Weld's merge mode and Subdivision Surface's smoothing moved there), and compares
the evaluated mesh (depsgraph, to_mesh) before and after with a KD-tree both ways. The cost copies the group
(tree.copy()) and the object (obj.copy(), the same mesh), relinks the COPY's Group Output to each node on the chain in
turn and times depsgraph updates of the copy; both copies are removed in a finally.

UNITS. Distances in the object's own space (the evaluated mesh before its transform), tolerance default 0.0001. Times
are wall-clock milliseconds on this machine, the median of `repeat` runs: compare within one reply, not across machines.

BLENDER VERSIONS. Closures and bundles arrived in 5.0 (NodeClosureInput, NodeEvaluateClosure, NodeCombineBundle,
NodeSeparateBundle - present on 5.0.1 and 5.2.1, absent on 3.6.23, 4.2.17, 4.4.0): sync_node_signature refuses before
that by name. The zones node_graph_cost reports are ops_nodes._ZONES' - simulation 3.6, repeat (4.2 here), for-each
(4.4 here), closure 5.0 - each looked for only where its node type exists.
"""
import math
import statistics
import time

import bpy

from .ops_common import MifOpError, get_object, reject_unknown, take, take_bool, take_float, take_int
from .ops_common import remove_objects
from . import ops_nodes as N
from . import ops_nodes2 as N2

_TAIL = "NOTHING was changed."
_TAIL_M = "NOTHING was measured."
_CONVERTIBLE = ("SUBSURF", "TRIANGULATE", "WELD", "EDGE_SPLIT", "BOOLEAN", "MIRROR", "ARRAY", "DISPLACE", "SMOOTH")
# Asked for and not converted (2026-12-02), each with why - refused by name rather than built unequal.
_NOT_CONVERTED = {
    "SOLIDIFY": "no node offsets a shell with the Solidify modifier's rim, even-thickness and crease rules - Extrude "
                "Mesh drops the faces it extrudes from, so the shell would differ",
    "WIREFRAME": "no node builds the Wireframe modifier's per-edge struts and corner joins",
}
_FLAT = ("NodeFrame", "NodeReroute", "NodeGroupInput", "NodeGroupOutput")
_LIMIT_SPINE = 200


def _live(coll, name):
    """The enabled socket of that name (3.6's Switch, Compare and Named Attribute carry one per data type)."""
    return next((s for s in coll if s.name == name and getattr(s, "enabled", True)), None)


def _new(tree, idname, x, y=0.0):
    n = tree.nodes.new(idname)
    n.location = (x, y)
    return n


def _choose(node, prop, sock_name, ident, label, tail):
    """A node choice written where this build keeps it: the node property (up to 4.4) or a menu input (5.0 on), which
    takes the item's display name."""
    if prop in node.bl_rna.properties:
        try:
            setattr(node, prop, ident)
        except TypeError as exc:
            raise MifOpError("%s.%s would not take %s on Blender %s: %s. %s"
                             % (node.bl_idname, prop, ident, bpy.app.version_string, exc, tail))
        return
    sock = _live(node.inputs, sock_name)
    if sock is None:
        raise MifOpError("%s has neither a %s setting nor a %s input on Blender %s. %s"
                         % (node.bl_idname, prop, sock_name, bpy.app.version_string, tail))
    try:
        sock.default_value = label
    except TypeError as exc:
        raise MifOpError("%s's %s input would not take '%s' on Blender %s: %s. %s"
                         % (node.bl_idname, sock_name, label, bpy.app.version_string, exc, tail))


def _enum_label(rna_owner, prop, ident):
    items = rna_owner.bl_rna.properties[prop].enum_items
    return items[ident].name if ident in items else ident


# ------------------------------------------------------------------------------------ modifier_to_geometry_nodes

MODIFIER_TO_GEOMETRY_NODES_PARAMS = ("object", "name", "modifiers", "groupName", "modifierName", "keepOriginals",
                                     "dryRun", "tolerance")


def _creases(me):
    """Whether the mesh holds any edge or vertex crease above 0 - the 4.0+ attributes, or 3.6's crease layers."""
    for nm in ("crease_edge", "crease_vert"):
        a = me.attributes.get(nm)
        if a is not None and any(d.value > 0.0 for d in a.data):
            return True
    for layer_name in ("edge_creases", "vertex_creases"):
        data = getattr(getattr(me, layer_name, None), "data", None)
        if data is None or isinstance(data, bpy.types.ID):
            continue
        if any(getattr(d, "value", 0.0) > 0.0 for d in data):
            return True
    return False


def _plan_one(obj, mod, tail):
    """What converting one modifier takes, checked against its settings before anything is made: (notes) or a refusal
    naming the setting that has no node equivalent."""
    t = mod.type
    who = "modifier '%s' (%s)" % (mod.name, t)
    notes = []
    if t in _NOT_CONVERTED:
        raise MifOpError("%s has no conversion here: %s. This converts %s. %s"
                         % (who, _NOT_CONVERTED[t], ", ".join(_CONVERTIBLE), tail))
    if t not in _CONVERTIBLE:
        raise MifOpError("%s has no conversion here - this converts %s. %s" % (who, ", ".join(_CONVERTIBLE), tail))
    if not mod.show_viewport:
        raise MifOpError("%s is off in the viewport, so converting it would change what the object shows. %s"
                         % (who, tail))
    if t == "SUBSURF":
        if mod.use_custom_normals:
            raise MifOpError("%s keeps custom normals, which the Subdivision Surface node does not. %s" % (who, tail))
        if mod.use_creases and _creases(obj.data) and bpy.app.version < (4, 0, 0):
            raise MifOpError("%s reads creases, and on Blender %s they are not attributes a node can read. %s"
                             % (who, bpy.app.version_string, tail))
        if mod.subdivision_type == "CATMULL_CLARK" and mod.use_limit_surface and bpy.app.version < (4, 4, 0):
            raise MifOpError("%s places vertices on the limit surface; the Subdivision Surface node has that switch "
                             "from Blender 4.4, and on %s it lays them on the refined cage instead (turn the "
                             "modifier's use_limit_surface off to convert). %s" % (who, bpy.app.version_string, tail))
        if mod.levels != mod.render_levels:
            notes.append("viewport level %d and render level %d: an Is Viewport switch picks one, as the modifier "
                         "does" % (mod.levels, mod.render_levels))
    elif t == "TRIANGULATE":
        if getattr(mod, "keep_custom_normals", False):
            raise MifOpError("%s keeps custom normals, which the Triangulate node does not. %s" % (who, tail))
        if mod.min_vertices != 4 and bpy.app.version >= (4, 4, 0):
            raise MifOpError("%s triangulates faces of %d or more corners; the Triangulate node has no Minimum "
                             "Vertices from Blender 4.4, and this is %s. %s"
                             % (who, mod.min_vertices, bpy.app.version_string, tail))
    elif t == "WELD":
        if mod.mode == "CONNECTED" and getattr(mod, "loose_edges", False):
            raise MifOpError("%s collapses loose edges, which Merge by Distance does not. %s" % (who, tail))
        if mod.vertex_group and mod.vertex_group not in obj.vertex_groups:
            raise MifOpError("%s names vertex group '%s', which '%s' does not have. %s"
                             % (who, mod.vertex_group, obj.name, tail))
    elif t == "BOOLEAN" and mod.operand_type == "COLLECTION":
        if mod.collection is None or not len(mod.collection.all_objects):
            raise MifOpError("%s has no operand collection or an empty one - it does nothing, and a node group would "
                             "do nothing. %s" % (who, tail))
        if obj.name in mod.collection.all_objects:
            raise MifOpError("%s cuts the object with a collection holding it. %s" % (who, tail))
        if mod.operation == "INTERSECT" and len(mod.collection.all_objects) > 1:
            raise MifOpError("%s intersects with each of %d objects in turn; the node takes the collection as one "
                             "operand (measured unequal), so a collection INTERSECT of more than one object is not "
                             "converted. %s" % (who, len(mod.collection.all_objects), tail))
        solver = _node_solver(mod.solver)
        have = _node_solvers()
        if solver not in have:
            raise MifOpError("%s uses the %s solver, and the Mesh Boolean node on Blender %s has %s. %s"
                             % (who, mod.solver, bpy.app.version_string, ", ".join(have), tail))
    elif t == "BOOLEAN":
        if mod.object is None:
            raise MifOpError("%s has no operand object - it does nothing, and a node group would do nothing. %s"
                             % (who, tail))
        if mod.object == obj:
            raise MifOpError("%s cuts the object with itself. %s" % (who, tail))
        solver = _node_solver(mod.solver)
        have = _node_solvers()
        if solver not in have:
            raise MifOpError("%s uses the %s solver, and the Mesh Boolean node on Blender %s has %s. %s"
                             % (who, mod.solver, bpy.app.version_string, ", ".join(have), tail))
    elif t == "MIRROR":
        if any(mod.use_bisect_axis):
            raise MifOpError("%s bisects, which this does not convert. %s" % (who, tail))
        if mod.mirror_object == obj:
            raise MifOpError("%s mirrors about the object itself. %s" % (who, tail))
        if not any(mod.use_axis):
            raise MifOpError("%s mirrors on no axis. %s" % (who, tail))
        if mod.use_mirror_vertex_groups and len(obj.vertex_groups):
            notes.append("vertex groups are not swapped by side (.L / .R) on the mirrored half")
        if mod.use_mirror_u or mod.use_mirror_v or mod.offset_u or mod.offset_v:
            notes.append("UVs are not mirrored or offset on the mirrored half")
    elif t == "DISPLACE":
        if mod.texture is not None:
            raise MifOpError("%s reads texture '%s'; Geometry Nodes have no node that samples a legacy texture "
                             "datablock, so it is not converted (a Displace with no texture is). %s"
                             % (who, mod.texture.name, tail))
        if mod.direction == "RGB_TO_XYZ":
            raise MifOpError("%s displaces by a texture's colour (RGB to XYZ) and has no texture; with none it is not "
                             "the uniform shift the other directions make (measured), so it is not converted. %s"
                             % (who, tail))
        if mod.direction == "CUSTOM_NORMAL":
            raise MifOpError("%s displaces along custom normals, which this does not convert. %s" % (who, tail))
        if mod.direction != "NORMAL" and mod.space == "GLOBAL":
            raise MifOpError("%s displaces along a GLOBAL axis, which moves with the object's own transform; this "
                             "converts LOCAL axes and the normal. %s" % (who, tail))
        if mod.vertex_group and mod.vertex_group not in obj.vertex_groups:
            raise MifOpError("%s names vertex group '%s', which '%s' does not have. %s"
                             % (who, mod.vertex_group, obj.name, tail))
    elif t == "SMOOTH":
        if mod.iterations > _SMOOTH_UNROLL_MAX:
            raise MifOpError("%s runs %d iterations; this builds one node chain per iteration and stops at %d. %s"
                             % (who, mod.iterations, _SMOOTH_UNROLL_MAX, tail))
        if mod.vertex_group and mod.vertex_group not in obj.vertex_groups:
            raise MifOpError("%s names vertex group '%s', which '%s' does not have. %s"
                             % (who, mod.vertex_group, obj.name, tail))
    elif t == "ARRAY":
        if mod.fit_type != "FIXED_COUNT":
            raise MifOpError("%s fits by %s; this converts a FIXED_COUNT array. %s" % (who, mod.fit_type, tail))
        if mod.use_object_offset and mod.offset_object is not None:
            if mod.count > _ARRAY_UNROLL_MAX:
                raise MifOpError("%s makes %d copies by an offset object; this builds one Transform per copy and stops "
                                 "at %d. %s" % (who, mod.count, _ARRAY_UNROLL_MAX, tail))
            if mod.use_merge_vertices:
                raise MifOpError("%s merges copies placed by an offset object; the merge is converted for relative "
                                 "and constant offsets only (each copy then is the first one moved). %s" % (who, tail))
            if mod.start_cap is not None or mod.end_cap is not None:
                raise MifOpError("%s has caps on an offset-object array, which needs the offset matrix inverted; caps "
                                 "are converted with relative and constant offsets. %s" % (who, tail))
            if mod.offset_object == obj:
                raise MifOpError("%s offsets by the object itself. %s" % (who, tail))
        if (mod.start_cap is not None or mod.end_cap is not None) and mod.use_merge_vertices:
            raise MifOpError("%s merges its caps into the copies, which this does not convert (caps without a merge "
                             "are). %s" % (who, tail))
        for cap in (mod.start_cap, mod.end_cap):
            if cap is not None and cap.type != "MESH":
                raise MifOpError("%s caps with '%s', a %s; a cap is a mesh object here. %s" % (who, cap.name,
                                                                                              cap.type, tail))
        if mod.use_merge_vertices and mod.use_merge_vertices_cap:
            raise MifOpError("%s merges its first and last copies, which this does not convert. %s" % (who, tail))
        if mod.offset_u or mod.offset_v:
            notes.append("UVs are not offset per copy")
    return notes


def _node_solver(mod_solver):
    """A Boolean modifier's solver as the Mesh Boolean node spells it (the modifier's FAST is the node's FLOAT)."""
    return {"FAST": "FLOAT"}.get(mod_solver, mod_solver)


def _node_solvers():
    p = bpy.types.GeometryNodeMeshBoolean.bl_rna.properties.get("solver")
    return [e.identifier for e in p.enum_items] if p is not None else ["EXACT"]


def _named_attr(tree, name, x, y):
    na = _new(tree, "GeometryNodeInputNamedAttribute", x, y)
    na.data_type = "FLOAT"
    _live(na.inputs, "Name").default_value = name
    return _live(na.outputs, "Attribute")


def _build_subsurf(tree, geo, mod, obj, x, tail):
    lk = tree.links.new
    node = _new(tree, "GeometryNodeSubdivisionSurface" if mod.subdivision_type == "CATMULL_CLARK"
                else "GeometryNodeSubdivideMesh", x)
    lk(geo, node.inputs["Mesh"])
    if mod.levels == mod.render_levels:
        node.inputs["Level"].default_value = mod.levels
    else:
        isv = _new(tree, "GeometryNodeIsViewport", x - 360, -220)
        sw = _new(tree, "GeometryNodeSwitch", x - 180, -220)
        sw.input_type = "INT"
        _live(sw.inputs, "False").default_value = mod.render_levels
        _live(sw.inputs, "True").default_value = mod.levels
        lk(isv.outputs[0], _live(sw.inputs, "Switch"))
        lk(_live(sw.outputs, "Output"), node.inputs["Level"])
    if mod.subdivision_type == "CATMULL_CLARK":
        if mod.use_creases and _creases(obj.data):
            lk(_named_attr(tree, "crease_edge", x - 180, -380), node.inputs["Edge Crease"])
            lk(_named_attr(tree, "crease_vert", x - 180, -520), node.inputs["Vertex Crease"])
        _choose(node, "uv_smooth", "UV Smooth", mod.uv_smooth, _enum_label(mod, "uv_smooth", mod.uv_smooth), tail)
        _choose(node, "boundary_smooth", "Boundary Smooth", mod.boundary_smooth,
                _enum_label(mod, "boundary_smooth", mod.boundary_smooth), tail)
        for sname, val in (("Limit Surface", bool(mod.use_limit_surface)), ("Quality", int(mod.quality))):
            s = _live(node.inputs, sname)
            if s is not None:
                s.default_value = val
    return node.outputs["Mesh"], [node.name]


def _build_triangulate(tree, geo, mod, obj, x, tail):
    node = _new(tree, "GeometryNodeTriangulate", x)
    tree.links.new(geo, node.inputs["Mesh"])
    _choose(node, "quad_method", "Quad Method", mod.quad_method, _enum_label(mod, "quad_method", mod.quad_method), tail)
    _choose(node, "ngon_method", "N-gon Method", mod.ngon_method, _enum_label(mod, "ngon_method", mod.ngon_method),
            tail)
    mv = _live(node.inputs, "Minimum Vertices")
    if mv is not None:
        mv.default_value = mod.min_vertices
    return node.outputs["Mesh"], [node.name]


def _build_weld(tree, geo, mod, obj, x, tail):
    lk = tree.links.new
    node = _new(tree, "GeometryNodeMergeByDistance", x)
    lk(geo, node.inputs["Geometry"])
    _choose(node, "mode", "Mode", mod.mode, _enum_label(mod, "mode", mod.mode), tail)
    _live(node.inputs, "Distance").default_value = mod.merge_threshold
    made = [node.name]
    if mod.vertex_group:
        sel = _named_attr(tree, mod.vertex_group, x - 360, -220)
        if mod.invert_vertex_group:
            nt = _new(tree, "FunctionNodeBooleanMath", x - 180, -220)
            nt.operation = "NOT"
            lk(sel, nt.inputs[0])
            sel = nt.outputs[0]
        lk(sel, node.inputs["Selection"])
    return node.outputs["Geometry"], made


def _build_edge_split(tree, geo, mod, obj, x, tail):
    lk = tree.links.new
    node = _new(tree, "GeometryNodeSplitEdges", x)
    lk(geo, node.inputs["Mesh"])
    sels = []
    if mod.use_edge_angle:
        ang = _new(tree, "GeometryNodeInputMeshEdgeAngle", x - 540, -220)
        cmp_ = _new(tree, "FunctionNodeCompare", x - 360, -220)
        cmp_.data_type = "FLOAT"
        cmp_.operation = "GREATER_THAN"
        lk(_live(ang.outputs, "Unsigned Angle"), _live(cmp_.inputs, "A"))
        _live(cmp_.inputs, "B").default_value = mod.split_angle
        sels.append(_live(cmp_.outputs, "Result"))
    if mod.use_edge_sharp:
        na = _new(tree, "GeometryNodeInputNamedAttribute", x - 360, -400)
        na.data_type = "BOOLEAN"
        _live(na.inputs, "Name").default_value = "sharp_edge"
        sels.append(_live(na.outputs, "Attribute"))
    if not sels:
        node.inputs["Selection"].default_value = False
    elif len(sels) == 1:
        lk(sels[0], node.inputs["Selection"])
    else:
        orn = _new(tree, "FunctionNodeBooleanMath", x - 180, -300)
        orn.operation = "OR"
        lk(sels[0], orn.inputs[0])
        lk(sels[1], orn.inputs[1])
        lk(orn.outputs[0], node.inputs["Selection"])
    return node.outputs["Mesh"], [node.name]


def _build_boolean(tree, geo, mod, obj, x, tail):
    lk = tree.links.new
    if mod.operand_type == "COLLECTION":
        # 2026-12-02: a collection operand - Collection Info in the object's space, every child as one operand
        info = _new(tree, "GeometryNodeCollectionInfo", x - 200, -260)
        info.transform_space = "RELATIVE"
        info.inputs["Collection"].default_value = mod.collection
        sep = _live(info.inputs, "Separate Children")
        if sep is not None:
            sep.default_value = False
        # the operand is instances; 5.3.0's Mesh Boolean ignored them unrealized (measured: the cube came out uncut)
        real = _new(tree, "GeometryNodeRealizeInstances", x - 100, -260)
        lk(info.outputs[0], real.inputs[0])
        info = real
    else:
        info = _new(tree, "GeometryNodeObjectInfo", x - 200, -260)
        info.transform_space = "RELATIVE"
        info.inputs["Object"].default_value = mod.object
    node = _new(tree, "GeometryNodeMeshBoolean", x)
    node.operation = mod.operation
    if "solver" in node.bl_rna.properties:
        node.solver = _node_solver(mod.solver)
    if mod.operation == "DIFFERENCE":
        lk(geo, node.inputs["Mesh 1"])
    else:
        lk(geo, node.inputs["Mesh 2"])
    lk(info.outputs[0], node.inputs["Mesh 2"])
    for sname, val in (("Self Intersection", bool(mod.use_self)), ("Hole Tolerant", bool(mod.use_hole_tolerant))):
        s = _live(node.inputs, sname)
        if s is not None:
            s.default_value = val
    return node.outputs["Mesh"], [node.name]


def _mirror_plane(tree, mod, axis, x, y):
    """(a point on the mirror plane, its unit normal) as vector outputs, from the mirror object's place and turn in the
    object's own space (Object Info, relative) - 2026-12-02. A scaled mirror object mirrors the same (a diagonal scale
    commutes with the flip); a shear from the object's own non-uniform scale is caught by the comparison."""
    lk = tree.links.new
    info = _new(tree, "GeometryNodeObjectInfo", x - 720, y)
    info.transform_space = "RELATIVE"
    info.inputs["Object"].default_value = mod.mirror_object
    rot = info.outputs["Rotation"]
    unit = [0.0, 0.0, 0.0]
    unit[axis] = 1.0
    if rot.type == "ROTATION":
        rv = _new(tree, "FunctionNodeRotateVector", x - 540, y)
        rv.inputs["Vector"].default_value = unit
        lk(rot, rv.inputs["Rotation"])
        normal = rv.outputs[0]
    else:
        rv = _new(tree, "ShaderNodeVectorRotate", x - 540, y)
        rv.rotation_type = "EULER_XYZ"
        rv.inputs["Vector"].default_value = unit
        rv.inputs["Center"].default_value = (0.0, 0.0, 0.0)
        lk(rot, _live(rv.inputs, "Rotation"))
        normal = rv.outputs[0]
    return info.outputs["Location"], normal


def _plane_distance(tree, point, normal, x, y):
    """(position - point) . normal as a float output."""
    lk = tree.links.new
    pos = _new(tree, "GeometryNodeInputPosition", x - 360, y)
    rel = _new(tree, "ShaderNodeVectorMath", x - 180, y)
    rel.operation = "SUBTRACT"
    lk(pos.outputs[0], rel.inputs[0])
    lk(point, rel.inputs[1])
    dot = _new(tree, "ShaderNodeVectorMath", x, y)
    dot.operation = "DOT_PRODUCT"
    lk(rel.outputs[0], dot.inputs[0])
    lk(normal, dot.inputs[1])
    return _live(dot.outputs, "Value")


def _build_mirror(tree, geo, mod, obj, x, tail):
    lk = tree.links.new
    made = []
    if mod.mirror_object is not None:
        for axis in range(3):
            if not mod.use_axis[axis]:
                continue
            point, normal = _mirror_plane(tree, mod, axis, x, -200)
            d = _plane_distance(tree, point, normal, x + 180, -380)
            k = _new(tree, "ShaderNodeMath", x + 360, -380)
            k.operation = "MULTIPLY"
            lk(d, k.inputs[0])
            k.inputs[1].default_value = -2.0
            off = _new(tree, "ShaderNodeVectorMath", x + 540, -380)
            off.operation = "SCALE"
            lk(normal, off.inputs[0])
            lk(k.outputs[0], _live(off.inputs, "Scale"))
            sp = _new(tree, "GeometryNodeSetPosition", x + 720, -200)
            lk(geo, sp.inputs["Geometry"])
            lk(off.outputs[0], sp.inputs["Offset"])
            ff = _new(tree, "GeometryNodeFlipFaces", x + 900, -200)
            lk(sp.outputs["Geometry"], ff.inputs["Mesh"])
            jn = _new(tree, "GeometryNodeJoinGeometry", x + 1080)
            lk(geo, jn.inputs["Geometry"])
            lk(ff.outputs["Mesh"], jn.inputs["Geometry"])
            geo = jn.outputs["Geometry"]
            made += [sp.name, ff.name, jn.name]
            x += 1260
            if mod.use_mirror_merge:
                point, normal = _mirror_plane(tree, mod, axis, x, -560)
                d = _plane_distance(tree, point, normal, x - 720, -300)
                geo, mg = _merge_near_plane(tree, geo, d, mod.merge_threshold, x, tail)
                made.append(mg)
                x += 900
        return geo, made
    for axis in range(3):
        if not mod.use_axis[axis]:
            continue
        tr = _new(tree, "GeometryNodeTransform", x, -200)
        scale = [1.0, 1.0, 1.0]
        scale[axis] = -1.0
        lk(geo, tr.inputs["Geometry"])
        tr.inputs["Scale"].default_value = scale
        ff = _new(tree, "GeometryNodeFlipFaces", x + 180, -200)
        lk(tr.outputs["Geometry"], ff.inputs["Mesh"])
        jn = _new(tree, "GeometryNodeJoinGeometry", x + 360)
        lk(geo, jn.inputs["Geometry"])
        lk(ff.outputs["Mesh"], jn.inputs["Geometry"])
        geo = jn.outputs["Geometry"]
        made += [tr.name, ff.name, jn.name]
        x += 540
        if mod.use_mirror_merge:
            geo, mg = _merge_on_plane(tree, geo, axis, mod.merge_threshold, x, tail)
            made.append(mg)
            x += 900
    return geo, made


def _merge_on_plane(tree, geo, axis, threshold, x, tail):
    """The Mirror modifier's merge: a vertex joins its mirror image when they are at most `threshold` apart - when it
    lies within threshold / 2 of the mirror plane - and nothing else merges."""
    lk = tree.links.new
    pos = _new(tree, "GeometryNodeInputPosition", x - 720, -300)
    sep = _new(tree, "ShaderNodeSeparateXYZ", x - 540, -300)
    lk(pos.outputs[0], sep.inputs[0])
    return _merge_near_plane(tree, geo, sep.outputs[axis], threshold, x, tail)


def _merge_near_plane(tree, geo, signed, threshold, x, tail):
    """Merge by Distance over the vertices whose signed distance to the mirror plane is within threshold / 2."""
    lk = tree.links.new
    ab = _new(tree, "ShaderNodeMath", x - 360, -300)
    ab.operation = "ABSOLUTE"
    lk(signed, ab.inputs[0])
    cmp_ = _new(tree, "FunctionNodeCompare", x - 180, -300)
    cmp_.data_type = "FLOAT"
    cmp_.operation = "LESS_EQUAL"
    lk(ab.outputs[0], _live(cmp_.inputs, "A"))
    _live(cmp_.inputs, "B").default_value = threshold / 2.0
    mg = _new(tree, "GeometryNodeMergeByDistance", x)
    lk(geo, mg.inputs["Geometry"])
    _choose(mg, "mode", "Mode", "ALL", "All", tail)
    _live(mg.inputs, "Distance").default_value = threshold
    lk(_live(cmp_.outputs, "Result"), mg.inputs["Selection"])
    return mg.outputs["Geometry"], mg.name


def _build_array(tree, geo, mod, obj, x, tail):
    lk = tree.links.new
    bb = _new(tree, "GeometryNodeBoundBox", x - 720, -260)
    lk(geo, bb.inputs[0])
    size = _new(tree, "ShaderNodeVectorMath", x - 540, -260)
    size.operation = "SUBTRACT"
    lk(bb.outputs["Max"], size.inputs[0])
    lk(bb.outputs["Min"], size.inputs[1])
    rel = _new(tree, "ShaderNodeVectorMath", x - 360, -260)
    rel.operation = "MULTIPLY"
    lk(size.outputs[0], rel.inputs[0])
    rel.inputs[1].default_value = tuple(mod.relative_offset_displace) if mod.use_relative_offset else (0.0, 0.0, 0.0)
    add = _new(tree, "ShaderNodeVectorMath", x - 180, -260)
    add.operation = "ADD"
    lk(rel.outputs[0], add.inputs[0])
    add.inputs[1].default_value = tuple(mod.constant_offset_displace) if mod.use_constant_offset else (0.0, 0.0, 0.0)
    if mod.use_object_offset:
        out, made = _array_object_chain(tree, geo, mod, add.outputs[0], x)
        return out, made
    line = _new(tree, "GeometryNodeMeshLine", x, -260)
    line.mode = "OFFSET"
    line.inputs["Count"].default_value = mod.count
    line.inputs["Start Location"].default_value = (0.0, 0.0, 0.0)
    lk(add.outputs[0], line.inputs["Offset"])
    iop = _new(tree, "GeometryNodeInstanceOnPoints", x + 180)
    if not mod.use_merge_vertices:
        lk(line.outputs["Mesh"], iop.inputs["Points"])
    made = [line.name, iop.name]
    if mod.use_merge_vertices:
        # 2026-12-02: the modifier merges a copy's vertices only into the copy BEFORE it; Merge by Distance merges any
        # pair, the mesh's own edges too, so a distance as long as an edge was refused as unequal. Every copy is the
        # first one moved by k x the step, so the copy before a vertex q + k.step holds r + (k-1).step for each vertex r
        # of the input: the target is the input's vertex nearest q + step. Each copy past the first is moved onto its
        # target (when it is within the distance), then only the points that now coincide are merged.
        disp, made_m = _array_merge_targets(tree, geo, add.outputs[0], mod.merge_threshold, x - 360, -620)
        lk(disp, iop.inputs["Instance"])
        st = _new(tree, "GeometryNodeStoreNamedAttribute", x - 180, -260)
        st.data_type = "INT"
        st.domain = "POINT"
        lk(line.outputs["Mesh"], st.inputs["Geometry"])
        _live(st.inputs, "Name").default_value = _ARRAY_COPY_ATTR
        idx = _new(tree, "GeometryNodeInputIndex", x - 360, -420)
        lk(idx.outputs[0], _live(st.inputs, "Value"))
        lk(st.outputs["Geometry"], iop.inputs["Points"])
        made += made_m + [st.name]
    else:
        lk(geo, iop.inputs["Instance"])
    rz = _new(tree, "GeometryNodeRealizeInstances", x + 360)
    lk(iop.outputs["Instances"], rz.inputs["Geometry"])
    out = rz.outputs["Geometry"]
    made.append(rz.name)
    if mod.use_merge_vertices:
        out, made_s = _array_merge_apply(tree, out, x + 540, tail)
        made += made_s
    if mod.start_cap is not None or mod.end_cap is not None:
        out, made_c = _array_caps(tree, out, mod, add.outputs[0], x + 900)
        made += made_c
    return out, made


_ARRAY_UNROLL_MAX = 64    # design choice: an object-offset Array of more copies is refused rather than built longer


def _array_object_chain(tree, geo, mod, step, x):
    """2026-12-02. An Array with an offset object: each copy is the one before it moved by the offset object's place,
    turn and scale in the object's own space (Object Info, relative) and then by the relative and constant offsets -
    the modifier's offset matrix, applied once per copy. One Transform per copy, joined; live while the offset object
    moves. A shear (a non-uniform scale under a turn) is not a place, turn and scale: the comparison catches it."""
    lk = tree.links.new
    info = _new(tree, "GeometryNodeObjectInfo", x - 360, -500)
    info.transform_space = "RELATIVE"
    info.inputs["Object"].default_value = mod.offset_object
    move = _new(tree, "ShaderNodeVectorMath", x - 180, -500)
    move.operation = "ADD"
    lk(info.outputs["Location"], move.inputs[0])
    lk(step, move.inputs[1])
    jn = _new(tree, "GeometryNodeJoinGeometry", x + 360)
    lk(geo, jn.inputs["Geometry"])
    made, cur = [jn.name], geo
    for k in range(1, mod.count):
        tr = _new(tree, "GeometryNodeTransform", x + 180 * (k % 2), -260 - 160 * k)
        lk(cur, tr.inputs["Geometry"])
        lk(move.outputs[0], tr.inputs["Translation"])
        lk(info.outputs["Rotation"], tr.inputs["Rotation"])
        lk(info.outputs["Scale"], tr.inputs["Scale"])
        lk(tr.outputs["Geometry"], jn.inputs["Geometry"])
        cur = tr.outputs["Geometry"]
        made.append(tr.name)
    return jn.outputs["Geometry"], made


def _array_caps(tree, geo, mod, step, x):
    """2026-12-02. The start cap's mesh (in its own space - the cap object's transform is not applied, as the modifier
    reads it) one step before the first copy, the end cap's one step after the last."""
    lk = tree.links.new
    jn = _new(tree, "GeometryNodeJoinGeometry", x + 360)
    lk(geo, jn.inputs["Geometry"])
    made = [jn.name]
    for cap, k, y in ((mod.start_cap, -1.0, -300), (mod.end_cap, float(mod.count), -600)):
        if cap is None:
            continue
        info = _new(tree, "GeometryNodeObjectInfo", x - 180, y)
        info.transform_space = "ORIGINAL"
        info.inputs["Object"].default_value = cap
        at = _new(tree, "ShaderNodeVectorMath", x - 180, y - 160)
        at.operation = "SCALE"
        lk(step, at.inputs[0])
        _live(at.inputs, "Scale").default_value = k
        tr = _new(tree, "GeometryNodeTransform", x, y)
        lk(info.outputs["Geometry"], tr.inputs["Geometry"])
        lk(at.outputs[0], tr.inputs["Translation"])
        lk(tr.outputs["Geometry"], jn.inputs["Geometry"])
        made.append(tr.name)
    return jn.outputs["Geometry"], made


_ARRAY_COPY_ATTR = "mif_array_copy"         # design choice: scratch attributes the group removes before its output
_ARRAY_SNAP_ATTR = "mif_array_snap"


def _array_merge_targets(tree, geo, step, dist, x, y):
    """The input mesh with a vector attribute: how far each vertex q must move, in every copy past the first, to land on
    the vertex of the copy before it that the modifier merges it into (the input's vertex r nearest q + step, when
    |q + step - r| <= dist; zero otherwise)."""
    lk = tree.links.new
    pos = _new(tree, "GeometryNodeInputPosition", x - 720, y)
    shifted = _new(tree, "ShaderNodeVectorMath", x - 540, y)
    shifted.operation = "ADD"
    lk(pos.outputs[0], shifted.inputs[0])
    lk(step, shifted.inputs[1])
    near = _new(tree, "GeometryNodeSampleNearest", x - 360, y)
    lk(geo, near.inputs["Geometry"])
    lk(shifted.outputs[0], _live(near.inputs, "Sample Position"))
    smp = _new(tree, "GeometryNodeSampleIndex", x - 180, y)
    smp.data_type = "FLOAT_VECTOR"
    smp.domain = "POINT"
    lk(geo, smp.inputs["Geometry"])
    lk(pos.outputs[0], _live(smp.inputs, "Value"))
    lk(near.outputs["Index"], smp.inputs["Index"])
    diff = _new(tree, "ShaderNodeVectorMath", x, y)
    diff.operation = "SUBTRACT"
    lk(_live(smp.outputs, "Value"), diff.inputs[0])
    lk(shifted.outputs[0], diff.inputs[1])
    ln = _new(tree, "ShaderNodeVectorMath", x + 180, y - 160)
    ln.operation = "LENGTH"
    lk(diff.outputs[0], ln.inputs[0])
    cmp_ = _new(tree, "FunctionNodeCompare", x + 360, y - 160)
    cmp_.data_type = "FLOAT"
    cmp_.operation = "LESS_EQUAL"
    lk(_live(ln.outputs, "Value"), _live(cmp_.inputs, "A"))
    _live(cmp_.inputs, "B").default_value = dist
    sw = _new(tree, "GeometryNodeSwitch", x + 540, y)
    sw.input_type = "VECTOR"
    lk(_live(cmp_.outputs, "Result"), _live(sw.inputs, "Switch"))
    lk(diff.outputs[0], _live(sw.inputs, "True"))
    st = _new(tree, "GeometryNodeStoreNamedAttribute", x + 720, y)
    st.data_type = "FLOAT_VECTOR"
    st.domain = "POINT"
    lk(geo, st.inputs["Geometry"])
    _live(st.inputs, "Name").default_value = _ARRAY_SNAP_ATTR
    lk(_live(sw.outputs, "Output"), _live(st.inputs, "Value"))
    return st.outputs["Geometry"], [near.name, smp.name, st.name]


def _array_merge_apply(tree, geo, x, tail):
    """Every point of a copy past the first moved by its snap vector, the points that now coincide merged, and the two
    scratch attributes removed."""
    lk = tree.links.new
    ca = _new(tree, "GeometryNodeInputNamedAttribute", x - 360, -260)
    ca.data_type = "INT"
    _live(ca.inputs, "Name").default_value = _ARRAY_COPY_ATTR
    gt = _new(tree, "FunctionNodeCompare", x - 180, -260)
    gt.data_type = "INT"
    gt.operation = "GREATER_THAN"
    lk(_live(ca.outputs, "Attribute"), _live(gt.inputs, "A"))
    _live(gt.inputs, "B").default_value = 0
    sa = _new(tree, "GeometryNodeInputNamedAttribute", x - 180, -420)
    sa.data_type = "FLOAT_VECTOR"
    _live(sa.inputs, "Name").default_value = _ARRAY_SNAP_ATTR
    sp = _new(tree, "GeometryNodeSetPosition", x)
    lk(geo, sp.inputs["Geometry"])
    lk(_live(gt.outputs, "Result"), sp.inputs["Selection"])
    lk(_live(sa.outputs, "Attribute"), sp.inputs["Offset"])
    mg = _new(tree, "GeometryNodeMergeByDistance", x + 180)
    lk(sp.outputs["Geometry"], mg.inputs["Geometry"])
    _choose(mg, "mode", "Mode", "ALL", "All", tail)
    _live(mg.inputs, "Distance").default_value = _COINCIDENT
    out = mg.outputs["Geometry"]
    made = [sp.name, mg.name]
    for k, name in enumerate((_ARRAY_COPY_ATTR, _ARRAY_SNAP_ATTR)):
        rm = _new(tree, "GeometryNodeRemoveAttribute", x + 360 + 180 * k)
        lk(out, rm.inputs["Geometry"])
        _live(rm.inputs, "Name").default_value = name
        out = rm.outputs["Geometry"]
        made.append(rm.name)
    return out, made


_COINCIDENT = 1.0e-6      # design choice: two points this close after the snap are the same point


def _weight(tree, mod, x, y):
    """The modifier's vertex group as a float field (0 off the group, as the modifier reads it), inverted when the
    modifier inverts it; None when it names none."""
    if not mod.vertex_group:
        return None
    lk = tree.links.new
    w = _named_attr(tree, mod.vertex_group, x - 180, y)
    if getattr(mod, "invert_vertex_group", False):
        inv = _new(tree, "ShaderNodeMath", x, y)
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        lk(w, inv.inputs[1])
        w = inv.outputs[0]
    return w


def _build_displace(tree, geo, mod, obj, x, tail):
    """2026-12-02. A Displace with no texture moves every vertex by (1 - midlevel) x strength (the texture value is 1
    without one) along the vertex normal or a local axis, scaled by its vertex group."""
    lk = tree.links.new
    delta = (1.0 - mod.mid_level) * mod.strength
    sp = _new(tree, "GeometryNodeSetPosition", x)
    lk(geo, sp.inputs["Geometry"])
    if mod.direction == "NORMAL":
        nrm = _new(tree, "GeometryNodeInputNormal", x - 540, -220)
        vec = nrm.outputs[0]
    else:
        cst = _new(tree, "FunctionNodeInputVector", x - 540, -220)
        v = [0.0, 0.0, 0.0]
        v["XYZ".index(mod.direction)] = 1.0
        cst.vector = v
        vec = cst.outputs[0]
    sc = _new(tree, "ShaderNodeVectorMath", x - 360, -220)
    sc.operation = "SCALE"
    lk(vec, sc.inputs[0])
    w = _weight(tree, mod, x - 540, -420)
    if w is None:
        _live(sc.inputs, "Scale").default_value = delta
    else:
        mul = _new(tree, "ShaderNodeMath", x - 360, -420)
        mul.operation = "MULTIPLY"
        lk(w, mul.inputs[0])
        mul.inputs[1].default_value = delta
        lk(mul.outputs[0], _live(sc.inputs, "Scale"))
    lk(sc.outputs[0], sp.inputs["Offset"])
    return sp.outputs["Geometry"], [sp.name]


_SMOOTH_UNROLL_MAX = 64     # design choice: a Smooth of more iterations is refused rather than built as a longer chain


def _build_smooth(tree, geo, mod, obj, x, tail):
    """2026-12-02. One Set Position per iteration, as the modifier runs: every vertex moves toward the mean of the
    midpoints of its edges by factor (x its vertex group weight), on the axes the modifier allows - an edge's value
    read on the point domain is that mean. A loose vertex has no edge, reads 0, and moves toward the origin: the
    modifier does the same (measured on 3.6.23 and 5.3.0)."""
    lk = tree.links.new
    made = []
    axes = (1.0 if mod.use_x else 0.0, 1.0 if mod.use_y else 0.0, 1.0 if mod.use_z else 0.0)
    for _it in range(mod.iterations):
        pos = _new(tree, "GeometryNodeInputPosition", x - 900, -260)
        on_e = _new(tree, "GeometryNodeFieldOnDomain", x - 720, -260)
        on_e.data_type = "FLOAT_VECTOR"
        on_e.domain = "EDGE"
        lk(pos.outputs[0], _live(on_e.inputs, "Value"))
        on_p = _new(tree, "GeometryNodeFieldOnDomain", x - 540, -260)
        on_p.data_type = "FLOAT_VECTOR"
        on_p.domain = "POINT"
        lk(_live(on_e.outputs, "Value"), _live(on_p.inputs, "Value"))
        step2 = _new(tree, "ShaderNodeVectorMath", x - 180, -420)
        step2.operation = "SUBTRACT"
        lk(_live(on_p.outputs, "Value"), step2.inputs[0])
        lk(pos.outputs[0], step2.inputs[1])
        mask = _new(tree, "ShaderNodeVectorMath", x - 180, -580)
        mask.operation = "MULTIPLY"
        lk(step2.outputs[0], mask.inputs[0])
        mask.inputs[1].default_value = axes
        sc = _new(tree, "ShaderNodeVectorMath", x, -420)
        sc.operation = "SCALE"
        lk(mask.outputs[0], sc.inputs[0])
        w = _weight(tree, mod, x - 180, -740)
        if w is None:
            _live(sc.inputs, "Scale").default_value = mod.factor
        else:
            mul = _new(tree, "ShaderNodeMath", x, -740)
            mul.operation = "MULTIPLY"
            lk(w, mul.inputs[0])
            mul.inputs[1].default_value = mod.factor
            lk(mul.outputs[0], _live(sc.inputs, "Scale"))
        sp = _new(tree, "GeometryNodeSetPosition", x + 180)
        lk(geo, sp.inputs["Geometry"])
        lk(sc.outputs[0], sp.inputs["Offset"])
        geo = sp.outputs["Geometry"]
        made.append(sp.name)
        x += 1200
    return geo, made


_BUILDERS = {"SUBSURF": _build_subsurf, "DISPLACE": _build_displace, "SMOOTH": _build_smooth,
             "TRIANGULATE": _build_triangulate, "WELD": _build_weld, "EDGE_SPLIT": _build_edge_split, "BOOLEAN": _build_boolean, "MIRROR": _build_mirror,
             "ARRAY": _build_array}


def _snapshot(obj):
    """The object's evaluated mesh, read off the depsgraph: counts, vertex positions, face centres and normals."""
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        return {"vertices": len(me.vertices), "edges": len(me.edges), "faces": len(me.polygons),
                "_v": [v.co.copy() for v in me.vertices],
                "_f": [(p.center.copy(), p.normal.copy()) for p in me.polygons]}
    finally:
        ev.to_mesh_clear()


def _kd(points):
    from mathutils.kdtree import KDTree                    # noqa: PLC0415 - Blender's own module
    kd = KDTree(max(1, len(points)))
    for i, p in enumerate(points):
        kd.insert(p, i)
    kd.balance()
    return kd


def _farthest(src, dst):
    """The largest distance from a point of src to its nearest point of dst (0 when src is empty)."""
    if not src:
        return 0.0
    if not dst:
        return float("inf")
    kd = _kd(dst)
    return max(kd.find(p)[2] for p in src)


def _compare(a, b, tol):
    """Two snapshots compared: counts, every vertex within tol of one in the other both ways, and every face matched
    by a face of the other at its centre (within tol) facing the same way."""
    out = {"counts": {k: [a[k], b[k]] for k in ("vertices", "edges", "faces")}}
    same_counts = all(a[k] == b[k] for k in ("vertices", "edges", "faces"))
    dv = max(_farthest(a["_v"], b["_v"]), _farthest(b["_v"], a["_v"]))
    out["maxVertexDistance"] = None if math.isinf(dv) else round(dv, 7)
    flipped = unmatched = 0
    if a["_f"] and b["_f"]:
        kd = _kd([c for c, _n in b["_f"]])
        for c, n in a["_f"]:
            hits = kd.find_range(c, tol)
            if any(b["_f"][i][1].dot(n) > 0.999 for _co, i, _d in hits):
                continue
            if any(b["_f"][i][1].dot(n) < -0.999 for _co, i, _d in hits):
                flipped += 1
            else:
                unmatched += 1
    elif a["_f"] or b["_f"]:
        unmatched = max(len(a["_f"]), len(b["_f"]))
    out["facesFlipped"], out["facesUnmatched"] = flipped, unmatched
    out["equal"] = bool(same_counts and dv <= tol and not flipped and not unmatched)
    return out


def _move_modifier(obj, name, index):
    cur = obj.modifiers.find(name)
    if cur in (-1, index):
        return
    if hasattr(obj.modifiers, "move"):
        obj.modifiers.move(cur, index)
    else:
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.modifier_move_to_index(modifier=name, index=index)


def op_modifier_to_geometry_nodes(params):
    """Rebuild a run of modifiers as one Geometry Nodes group in their place, and keep it only when it is proven equal.

    params:
      object (str)            a mesh object in object mode
      modifiers (list[str])   the modifiers to convert, a run with no other modifier between them; default the whole
                              stack. Converted: SUBSURF (Catmull-Clark or simple, levels with the render level through
                              an Is Viewport switch, creases, UV and boundary smoothing), TRIANGULATE, WELD (mode,
                              distance, vertex group), EDGE_SPLIT (angle, sharp edges), BOOLEAN (an object or a
                              collection operand, the solver the node has), MIRROR (axes about the origin or a mirror
                              object, merge), ARRAY (fixed count, relative, constant and object offsets, caps, merge
                              into the copy before as the modifier does), DISPLACE (no texture: normal or a local
                              axis, strength, midlevel, vertex group) and SMOOTH (factor, iterations, axes, vertex
                              group). SOLIDIFY and WIREFRAME are refused by name.
                              2026-12-02: Displace, Smooth, a collection operand, a mirror object, an Array's object
                              offset and caps were added, and an Array's merge now joins a copy's vertices only into
                              the copy before it (Merge by Distance alone merged any pair, the mesh's own edges too) -
                              each measured equal on 3.6.23, 5.0.1 and 5.3.0. Still refused by name: a textured or
                              RGB-to-XYZ or GLOBAL-axis Displace, a collection INTERSECT of more than one object, an
                              offset-object Array that merges or has caps, caps with a merge
      groupName (str)         the new node group, default "<object>_Modifiers"; refused when it exists
      modifierName (str)      the new Nodes modifier, default "GeometryNodes"; refused when the object has one
      keepOriginals (bool)    leave the converted modifiers on the stack, off in the viewport and the render (default
                              false: removed)
      dryRun (bool)           build, compare, then take everything back
      tolerance (float)       the distance two vertices or face centres may differ by, default 0.0001
    The object is evaluated before, then with the group in the run's place and the run off: kept only when the counts
    match, every vertex is within tolerance of one in the other both ways, and every face centre has a face facing the
    same way. Otherwise everything goes back and the comparison is the refusal.
    Reply: group, modifier, index, converted [{modifier, type, nodes}], notes (what is not carried), before, after,
    comparison {counts, maxVertexDistance, facesFlipped, facesUnmatched, equal}, originalsKept, dryRun.
    """
    reject_unknown(params, MODIFIER_TO_GEOMETRY_NODES_PARAMS, "modifier_to_geometry_nodes")
    tail = _TAIL
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "MESH":
        raise MifOpError("'%s' is a %s; this converts a mesh object's modifiers. %s" % (obj.name, obj.type, tail))
    if obj.mode != "OBJECT":
        raise MifOpError("'%s' is in %s mode - leave it first. %s" % (obj.name, obj.mode, tail))
    if not len(obj.modifiers):
        raise MifOpError("'%s' has no modifiers to convert. %s" % (obj.name, tail))
    names = take(params, "modifiers", kind=list)
    if names is None:
        names = [m.name for m in obj.modifiers]
    if not names or not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
        raise MifOpError("modifiers is a list of distinct modifier names on '%s'. %s" % (obj.name, tail))
    idx = []
    for n in names:
        i = obj.modifiers.find(n)
        if i < 0:
            raise MifOpError("'%s' has no modifier '%s'. It has: %s. %s"
                             % (obj.name, n, ", ".join(m.name for m in obj.modifiers), tail))
        idx.append(i)
    idx.sort()
    if idx != list(range(idx[0], idx[0] + len(idx))):
        between = [obj.modifiers[i].name for i in range(idx[0], idx[-1] + 1) if i not in idx]
        raise MifOpError("the modifiers to convert are not one run - %s sit%s between them. %s"
                         % (", ".join(between), "s" if len(between) == 1 else "", tail))
    run = [obj.modifiers[i] for i in idx]
    gname = take(params, "groupName", default="%s_Modifiers" % obj.name, kind=str)
    mname = take(params, "modifierName", default="GeometryNodes", kind=str)
    keep = take_bool(params, "keepOriginals", default=False)
    dry = take_bool(params, "dryRun", default=False)
    tol = take_float(params, "tolerance", default=1.0e-4)
    if not (0.0 < tol <= 1.0):
        raise MifOpError("tolerance is above 0 and at most 1, got %r. %s" % (tol, tail))
    if not gname or gname in bpy.data.node_groups:
        raise MifOpError("a node group named '%s' already exists - pass groupName. %s" % (gname, tail))
    if not mname or obj.modifiers.get(mname) is not None:
        raise MifOpError("'%s' already has a modifier '%s' - pass modifierName. %s" % (obj.name, mname, tail))
    notes = {}
    for m in run:
        got = _plan_one(obj, m, tail)
        if got:
            notes[m.name] = got
    before = _snapshot(obj)
    g = bpy.data.node_groups.new(gname, "GeometryNodeTree")
    new_mod = None
    toggles = [(m.name, m.show_viewport, m.show_render) for m in run]
    converted = []
    try:
        N._iface_new(g, "Geometry", "NodeSocketGeometry", "INPUT")
        N._iface_new(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
        gin = _new(g, "NodeGroupInput", -300)
        geo = gin.outputs[0]
        x = 0.0
        for m in run:
            geo, made = _BUILDERS[m.type](g, geo, m, obj, x, tail)
            converted.append({"modifier": m.name, "type": m.type, "nodes": made})
            x += 900.0
        gout = _new(g, "NodeGroupOutput", x)
        g.links.new(geo, gout.inputs[0])
        bad = [lk for lk in g.links if not lk.is_valid]
        if bad:
            raise MifOpError("%d link(s) Blender %s marks invalid (%s). %s"
                             % (len(bad), bpy.app.version_string, ", ".join("%s -> %s" % (lk.from_socket.name,
                                                                                         lk.to_socket.name)
                                                                            for lk in bad), tail))
        new_mod = obj.modifiers.new(mname, "NODES")
        new_mod.node_group = g
        _move_modifier(obj, new_mod.name, idx[0])
        for m in run:
            m.show_viewport = False
            m.show_render = False
        after = _snapshot(obj)
        cmp_ = _compare(before, after, tol)
        if not cmp_["equal"]:
            raise MifOpError("the node group does not evaluate to what the modifiers did on Blender %s: counts "
                             "(before, after) %s, the farthest vertex %s off, %d face(s) flipped, %d unmatched "
                             "(tolerance %g). %s" % (bpy.app.version_string, cmp_["counts"],
                                                     cmp_["maxVertexDistance"], cmp_["facesFlipped"],
                                                     cmp_["facesUnmatched"], tol, tail))
    except Exception:
        if new_mod is not None:
            obj.modifiers.remove(new_mod)
        for name, sv, sr in toggles:
            m = obj.modifiers.get(name)
            if m is not None:
                m.show_viewport, m.show_render = sv, sr
        bpy.data.node_groups.remove(g)
        raise
    out = {"object": obj.name, "requestedName": gname, "group": g.name, "modifier": new_mod.name, "index": idx[0],
           "converted": converted, "notes": notes,
           "before": {k: before[k] for k in ("vertices", "edges", "faces")},
           "after": {k: after[k] for k in ("vertices", "edges", "faces")}, "comparison": cmp_, "tolerance": tol,
           "dryRun": dry, "originalsKept": keep and not dry}
    if dry:
        obj.modifiers.remove(new_mod)
        for name, sv, sr in toggles:
            m = obj.modifiers[name]
            m.show_viewport, m.show_render = sv, sr
        bpy.data.node_groups.remove(g)
        out["group"] = out["modifier"] = None
        out["wouldBe"] = {"group": gname, "modifier": mname, "index": idx[0]}
    elif not keep:
        for name, _sv, _sr in toggles:
            obj.modifiers.remove(obj.modifiers[name])
    out["stack"] = [{"name": m.name, "type": m.type, "showViewport": bool(m.show_viewport)} for m in obj.modifiers]
    return out


# -------------------------------------------------------------------------------------------------- node_graph_cost

NODE_GRAPH_COST_PARAMS = ("object", "name", "modifier", "group", "repeat")


def _zone_partners(tree):
    """[(kind, input node, output node)] for every paired zone in the tree whose node type this build has."""
    rows = []
    for kind, (in_id, _out_id, _cname, _first) in N._ZONES.items():
        if not hasattr(bpy.types, in_id):
            continue
        for n in tree.nodes:
            if n.bl_idname == in_id and getattr(n, "paired_output", None) is not None:
                rows.append((kind, n, n.paired_output))
    return rows


def _reach(start, edges):
    seen, todo = set(), [start]
    while todo:
        n = todo.pop()
        for m in edges.get(n, ()):
            if m not in seen:
                seen.add(m)
                todo.append(m)
    return seen


def _zones(tree):
    fwd, back = {}, {}
    for lk in tree.links:
        fwd.setdefault(lk.from_node.name, set()).add(lk.to_node.name)
        back.setdefault(lk.to_node.name, set()).add(lk.from_node.name)
    out = []
    for kind, zin, zout in _zone_partners(tree):
        inside = (_reach(zin.name, fwd) & _reach(zout.name, back)) - {zin.name, zout.name}
        row = {"kind": kind, "input": zin.name, "output": zout.name, "nodesInside": len(inside),
               "inside": sorted(inside)[:40]}
        if kind == "REPEAT":
            it = _live(zin.inputs, "Iterations")
            row["iterations"] = ("linked" if it is not None and it.is_linked else
                                 int(it.default_value) if it is not None else None)
        if kind == "FOR_EACH":
            row["domain"] = getattr(zout, "domain", None)
        out.append(row)
    return out


def _expanded(tree, memo, depth=0):
    """(working nodes with nested groups expanded, the deepest nesting) - frames, reroutes and group I/O not counted."""
    key = tree.as_pointer()
    if key in memo:
        return memo[key]
    memo[key] = (0, 0)
    count, deepest = 0, 0
    for n in tree.nodes:
        if n.bl_idname in _FLAT:
            continue
        count += 1
        inner = getattr(n, "node_tree", None) if n.bl_idname in N._GROUP_NODE_TYPES else None
        if inner is not None and depth < 32:
            c, d = _expanded(inner, memo, depth + 1)
            count += c
            deepest = max(deepest, d + 1)
    memo[key] = (count, deepest)
    return memo[key]


def _graph_static(tree):
    zones = _zones(tree)
    nodes_exp, depth = _expanded(tree, {})
    reach = N2._reaching(tree)
    dead = sorted(n.name for n in tree.nodes if n.name not in reach and n.bl_idname not in ("NodeFrame",
                                                                                             "NodeGroupInput"))
    weight = nodes_exp + sum(z["nodesInside"] * (z["iterations"] - 1) for z in zones
                             if z["kind"] == "REPEAT" and isinstance(z.get("iterations"), int)
                             and z["iterations"] > 1)
    return {"group": tree.name, "nodes": len(tree.nodes),
            "workingNodes": sum(1 for n in tree.nodes if n.bl_idname not in _FLAT),
            "nodesExpanded": nodes_exp, "groupDepth": depth,
            "nestedGroups": sorted({n.node_tree.name for n in tree.nodes if n.bl_idname in N._GROUP_NODE_TYPES
                                    and getattr(n, "node_tree", None) is not None}),
            "zones": zones, "deadNodes": dead,
            "realizeNodes": sorted(n.name for n in tree.nodes if n.bl_idname == "GeometryNodeRealizeInstances"),
            "evaluationWeight": weight,
            "weightRule": ("a design choice: nodesExpanded, plus each repeat zone's inside nodes once more per "
                           "iteration past the first; a for-each zone runs once per element, unknown until evaluated")}


def _spine(tree):
    """[(node, output socket)] along the geometry chain into the Group Output, from its source to the output: each
    node's first linked geometry input followed back, reroutes passed through, a zone jumped from its output to its
    input (the nodes inside it are timed with the zone's output)."""
    gout = next((n for n in tree.nodes if n.bl_idname == "NodeGroupOutput" and getattr(n, "is_active_output", True)),
                None) or next((n for n in tree.nodes if n.bl_idname == "NodeGroupOutput"), None)
    if gout is None:
        return None, []
    target = next((s for s in gout.inputs if s.type == "GEOMETRY"), None)
    if target is None or not target.is_linked:
        return target, []
    partner = {zout.name: zin for _k, zin, zout in _zone_partners(tree)}
    out, seen = [], set()
    link = target.links[0]
    while link is not None and len(out) < _LIMIT_SPINE:
        n, sock = link.from_node, link.from_socket
        if n.name in seen:
            break
        seen.add(n.name)
        if n.bl_idname == "NodeReroute":
            link = n.inputs[0].links[0] if n.inputs[0].is_linked else None
            continue
        if n.bl_idname == "NodeGroupInput":
            break
        out.append((n, sock))
        src = partner.get(n.name, n)
        ins = [s for s in src.inputs if s.type == "GEOMETRY" and s.is_linked and getattr(s, "enabled", True)]
        link = ins[0].links[0] if ins else None
    out.reverse()
    return target, out


def _time(tmp, repeat):
    times = []
    dg = bpy.context.evaluated_depsgraph_get()
    tmp.update_tag(refresh={"DATA"})
    dg.update()                                  # one untimed evaluation first: the relinked graph's first run warms up
    for _ in range(repeat):
        tmp.update_tag(refresh={"DATA"})
        t0 = time.perf_counter()
        dg.update()
        times.append((time.perf_counter() - t0) * 1000.0)
    ev = tmp.evaluated_get(dg)
    counts = {"vertices": 0, "faces": 0}
    try:
        me = ev.to_mesh()
    except RuntimeError:
        me = None
    if me is not None:
        counts = {"vertices": len(me.vertices), "faces": len(me.polygons)}
        ev.to_mesh_clear()
    counts["instances"] = sum(1 for inst in dg.object_instances
                              if inst.is_instance and inst.parent is not None and inst.parent.original == tmp)
    return counts, statistics.median(times)


_STORE_TYPES = {"VALUE": "FLOAT", "INT": "INT", "VECTOR": "FLOAT_VECTOR", "RGBA": "FLOAT_COLOR", "BOOLEAN": "BOOLEAN",
                "ROTATION": "QUATERNION", "MATRIX": "FLOAT4X4"}
_BRANCH_ATTR = "mif_cost_branch"     # design choice: the scratch attribute a branch is stored to on the copy


def _upstream(node, stop):
    """Names of the nodes feeding `node` (itself included), not passing through any node named in `stop`."""
    seen, todo = set(), [node]
    while todo:
        n = todo.pop()
        if n.name in seen or n.name in stop:
            continue
        seen.add(n.name)
        for s in n.inputs:
            for lk in s.links:
                todo.append(lk.from_node)
    return seen


def _time_field_branches(g2, tmp, n2, chain_names, prev_ms, repeat, route, back):
    """2026-12-02. Each field branch feeding chain node n2 timed on its own: a Store Named Attribute on the geometry
    entering n2 evaluates the branch's output, the Group Output is routed to it, and the cut is timed."""
    geo_in = next((s for s in n2.inputs if s.type == "GEOMETRY" and s.is_linked and getattr(s, "enabled", True)), None)
    if geo_in is None:
        return []
    src_geo = geo_in.links[0].from_socket
    rows = []
    for sock in n2.inputs:
        if sock.type == "GEOMETRY" or not sock.is_linked or not getattr(sock, "enabled", True):
            continue
        lk = sock.links[0]
        f = lk.from_node
        if f.name in chain_names or f.bl_idname in ("NodeGroupInput", "NodeReroute"):
            continue
        row = {"reads": n2.name, "input": sock.name, "node": f.name, "type": f.bl_idname,
               "nodes": len(_upstream(f, chain_names | {n2.name}))}
        dtype = _STORE_TYPES.get(lk.from_socket.type)
        st = None
        try:
            if dtype is None:
                raise MifOpError("a %s value is not one a Store Named Attribute holds" % lk.from_socket.type)
            st = g2.nodes.new("GeometryNodeStoreNamedAttribute")
            try:
                st.data_type = dtype
            except TypeError as exc:
                raise MifOpError("this build stores no %s attribute (%s)" % (dtype, exc))
            st.domain = "POINT"
            _live(st.inputs, "Name").default_value = _BRANCH_ATTR
            g2.links.new(src_geo, st.inputs["Geometry"])
            g2.links.new(lk.from_socket, _live(st.inputs, "Value"))
            route(st.outputs["Geometry"])
            _counts, ms = _time(tmp, repeat)
            row.update(stackMs=round(ms, 3), ms=round(max(0.0, ms - prev_ms), 3), domain="POINT")
        except MifOpError as exc:
            row["notTimed"] = str(exc)
        finally:
            if st is not None:
                g2.nodes.remove(st)
            route(back)
        rows.append(row)
    return rows


def _time_zone_inside(g2, tmp, zone, zout2, back, whole_ms, repeat, route):
    """2026-12-02. A zone on the chain timed with its inside bypassed - the zone input's geometry linked straight to
    the zone output - so the inside's own time is the whole zone's less that."""
    row = {"kind": zone["kind"], "input": zone["input"], "output": zone["output"], "nodesInside": zone["nodesInside"],
           "stackMs": round(whole_ms, 3)}
    zin2 = g2.nodes[zone["input"]]
    dst = next((s for s in zout2.inputs if s.type == "GEOMETRY" and s.is_linked and getattr(s, "enabled", True)), None)
    src = next((s for s in zin2.outputs if s.type == "GEOMETRY" and getattr(s, "enabled", True)), None)
    if dst is None or src is None:
        row["notTimed"] = "the zone passes no geometry from its input to its output to bypass"
        return row
    old = dst.links[0].from_socket
    try:
        g2.links.new(src, dst)
        route(back)
        _counts, ms = _time(tmp, repeat)
        row.update(emptyMs=round(ms, 3), insideMs=round(max(0.0, whole_ms - ms), 3))
    finally:
        g2.links.new(old, dst)
    return row


def op_node_graph_cost(params):
    """Weigh a Geometry Nodes graph and time it node by node along its geometry chain, on copies. Read only.

    params:
      object (str)     an object with a Nodes modifier; modifier (str) names one when it has several
      group (str)      a geometry node group instead of an object: its static weight only (nothing to evaluate)
      repeat (int)     evaluations timed per step, 1-20, default 3 (the median is replied)
    Static: nodes, workingNodes and nodesExpanded (nested groups counted inside, frames, reroutes and group I/O not),
    groupDepth, zones [{kind, input, output, nodesInside, iterations (repeat), domain (for-each)}], deadNodes (reaching
    no Group Output), realizeNodes, evaluationWeight (a design choice, named). Measured (object): the chain into the
    Group Output's geometry - each node's first linked geometry input followed back - and the copy's Group Output
    linked to each node of it in turn; per step the counts there (vertices, faces, instances), stackMs and ms (that
    less the step before). Reply also base (the Group Input passed straight through), final, totalMs, heaviest,
    largestGrowth.
    2026-12-02: a field node off the chain was timed only inside the step that read it, and a zone's nodes only with
    its output. fieldBranches [{reads, input, node, type, nodes, stackMs, ms, domain}] now times each branch feeding a
    chain node's non-geometry input on its own (a Store Named Attribute on the geometry entering that node, POINT
    domain), and zoneInsides [{kind, input, output, nodesInside, stackMs, emptyMs, insideMs}] times each zone on the
    chain with its inside bypassed. A branch whose value no attribute holds carries notTimed with why.
    """
    reject_unknown(params, NODE_GRAPH_COST_PARAMS, "node_graph_cost")
    tail = _TAIL_M
    oname = take(params, "object", "name", default=None, kind=str)
    gname = take(params, "group", kind=str)
    repeat = take_int(params, "repeat", default=3)
    if not 1 <= repeat <= 20:
        raise MifOpError("repeat must be 1-20, got %d. %s" % (repeat, tail))
    if (oname is None) == (gname is None):
        raise MifOpError("pass object (a Nodes modifier to time) OR group (a node group to weigh). %s" % tail)
    if gname is not None:
        tree = N._tree(gname)
        if tree.bl_idname != "GeometryNodeTree":
            raise MifOpError("'%s' is a %s; this weighs a geometry node group. %s" % (tree.name, tree.bl_idname, tail))
        out = _graph_static(tree)
        out.update(measured=False, note="a group alone has no geometry to evaluate - pass object to time it")
        return out
    obj = get_object(oname)
    if obj.mode != "OBJECT":
        raise MifOpError("'%s' is in %s mode - leave it first. %s" % (obj.name, obj.mode, tail))
    mods = [m for m in obj.modifiers if m.type == "NODES"]
    mname = take(params, "modifier", kind=str)
    if mname is not None:
        mod = obj.modifiers.get(mname)
        if mod is None or mod.type != "NODES":
            raise MifOpError("'%s' has no Nodes modifier '%s'. Its Nodes modifiers: %s. %s"
                             % (obj.name, mname, ", ".join(m.name for m in mods) or "(none)", tail))
    elif len(mods) == 1:
        mod = mods[0]
    else:
        raise MifOpError("'%s' has %s - pass modifier. %s"
                         % (obj.name, "no Nodes modifier" if not mods else "%d Nodes modifiers (%s)"
                            % (len(mods), ", ".join(m.name for m in mods)), tail))
    tree = mod.node_group
    if tree is None:
        raise MifOpError("modifier '%s' holds no node group. %s" % (mod.name, tail))
    if not mod.show_viewport:
        raise MifOpError("modifier '%s' is off in the viewport - it evaluates to nothing to time. %s"
                         % (mod.name, tail))
    out = _graph_static(tree)
    out.update(object=obj.name, modifier=mod.name, repeat=repeat, measured=True)
    target, chain = _spine(tree)
    if target is None or not chain:
        out.update(steps=[], note=("the Group Output has no geometry input" if target is None else
                                   "nothing but the Group Input reaches the Group Output's geometry - no node to time"))
        return out
    g2 = tree.copy()
    tmp = obj.copy()
    bpy.context.scene.collection.objects.link(tmp)
    steps = []
    try:
        below = False
        for m in tmp.modifiers:
            if below:
                m.show_viewport = False
            if m.name == mod.name:
                m.node_group = g2
                below = True
        t2 = next(s for n in g2.nodes if n.bl_idname == "NodeGroupOutput"
                  for s in n.inputs if s.identifier == target.identifier and n.name == target.node.name)

        def route(sock):
            for lk in list(t2.links):
                g2.links.remove(lk)
            g2.links.new(sock, t2)
        gin = next((n for n in g2.nodes if n.bl_idname == "NodeGroupInput"), None)
        gin_geo = next((s for s in gin.outputs if s.type == "GEOMETRY"), None) if gin is not None else None
        base, base_ms = None, 0.0
        if gin_geo is not None:
            route(gin_geo)
            base, base_ms = _time(tmp, repeat)
        prev, prev_ms = base, base_ms
        branches, insides = [], []
        chain_names = {n.name for n, _s in chain}
        for n, sock in chain:
            n2 = g2.nodes[n.name]
            s2 = next(s for s in n2.outputs if s.identifier == sock.identifier)
            route(s2)
            counts, ms = _time(tmp, repeat)
            row = {"node": n.name, "type": n.bl_idname, "socket": sock.name, "after": counts,
                   "stackMs": round(ms, 3), "ms": round(max(0.0, ms - prev_ms), 3)}
            if prev is not None:
                row["addedVertices"] = counts["vertices"] - prev["vertices"]
                row["addedFaces"] = counts["faces"] - prev["faces"]
            zone = next((z for z in out["zones"] if z["output"] == n.name), None)
            if zone is not None:
                row["zone"] = zone["kind"]
                insides.append(_time_zone_inside(g2, tmp, zone, n2, s2, ms, repeat, route))
            branches.extend(_time_field_branches(g2, tmp, n2, chain_names, prev_ms, repeat, route, s2))
            steps.append(row)
            prev, prev_ms = counts, ms
    finally:
        remove_objects([tmp])
        bpy.data.node_groups.remove(g2)
    total = sum(s["ms"] for s in steps)
    for s in steps:
        s["shareOfTime"] = round(s["ms"] / total, 4) if total > 0 else None
    h = max(steps, key=lambda s: s["ms"])
    gr = max(steps, key=lambda s: s.get("addedVertices", 0))
    out.update(fieldBranches=branches, zoneInsides=insides,
               branchRule=("a field branch is the nodes feeding a chain node's non-geometry input from off the chain, "
                           "timed by a Store Named Attribute on the POINT domain of the geometry entering that node "
                           "(a design choice: the domain the reading node evaluates it on is not known) - ms is that "
                           "cut less the step before; a zone's inside is timed by bypassing it (the zone input's "
                           "geometry straight to its output) - insideMs is the whole zone less that"))
    out.update(base=base, baseMs=round(base_ms, 3), steps=steps, final=steps[-1]["after"], totalMs=round(total, 3),
               heaviest={"node": h["node"], "ms": h["ms"]},
               largestGrowth={"node": gr["node"], "addedVertices": gr.get("addedVertices")},
               timingNote=("wall-clock milliseconds on this machine, the median of %d evaluation(s) of the copied graph "
                           "cut at each node (stackMs), less the cut before it (ms); the modifiers below this one are "
                           "off on the copy; compare steps within this reply" % repeat))
    return out


# ------------------------------------------------------------------------------------------------ diff_node_graphs

DIFF_NODE_GRAPHS_PARAMS = ("a", "b", "spec", "includeLayout", "limit")
_ROW_KEYS = ("label", "parent", "mute", "hide", "nodeGroup", "pairedOutput", "items", "colorRamp", "curveMapping")


def _sock_names(tree):
    """{(node, 'out'|'in', index): socket name} for naming links read off a tree."""
    names = {}
    for n in tree.nodes:
        for i, s in enumerate(n.outputs):
            names[(n.name, "out", i)] = s.name
        for i, s in enumerate(n.inputs):
            names[(n.name, "in", i)] = s.name
    return names


def _link_row(lk, names):
    row = {"from": lk[0], "output": lk[1], "to": lk[2], "input": lk[3]}
    for side, key in (("fromSocket", (lk[0], "out", lk[1])), ("toSocket", (lk[2], "in", lk[3]))):
        if key in names:
            row[side] = names[key]
    return row


def _panel_dict(row):
    if row is None:
        return None
    return {"name": row[0], "open": row[1], "parent": row[2], "sockets": [list(x) for x in row[3]]}


def _diff_specs(a, b, layout, names_a, names_b):
    """Every difference between two graph specs, as rows {kind, node, field, a, b}."""
    rows = []
    an = {r["name"]: r for r in a.get("nodes") or []}
    bn = {r["name"]: r for r in b.get("nodes") or []}
    only_a = sorted(set(an) - set(bn))
    only_b = sorted(set(bn) - set(an))
    for name in sorted(set(an) & set(bn)):
        ra, rb = an[name], bn[name]
        if ra.get("type") != rb.get("type"):
            rows.append({"kind": "type", "node": name, "a": ra.get("type"), "b": rb.get("type")})
            continue
        pa, pb = ra.get("properties") or {}, rb.get("properties") or {}
        for key in sorted(set(pa) | set(pb)):
            if N2._norm(pa.get(key)) != N2._norm(pb.get(key)):
                rows.append({"kind": "property", "node": name, "field": key, "a": pa.get(key), "b": pb.get(key)})
        for side in ("inputs", "outputs"):
            va = {int(v["i"]): v.get("value") for v in ra.get(side) or []}
            vb = {int(v["i"]): v.get("value") for v in rb.get(side) or []}
            for i in sorted(set(va) | set(vb)):
                if N2._norm(va.get(i)) != N2._norm(vb.get(i)):
                    rows.append({"kind": side[:-1], "node": name, "field": i, "a": va.get(i), "b": vb.get(i),
                                 "socket": (names_a.get((name, "in" if side == "inputs" else "out", i))
                                            or names_b.get((name, "in" if side == "inputs" else "out", i)))})
        for key in _ROW_KEYS:
            if N2._norm(ra.get(key)) != N2._norm(rb.get(key)):
                rows.append({"kind": key, "node": name, "a": ra.get(key), "b": rb.get(key)})
        if layout:
            for key in ("location", "width"):
                xa, xb = ra.get(key), rb.get(key)
                if isinstance(xa, list) and isinstance(xb, list):
                    off = max(abs(float(p) - float(q)) for p, q in zip(xa, xb)) if len(xa) == len(xb) else 1.0e9
                else:
                    off = abs(float(xa or 0) - float(xb or 0))
                if off > 0.5:
                    rows.append({"kind": key, "node": name, "a": xa, "b": xb})
    la = {tuple(x) for x in a.get("links") or []}
    lb = {tuple(x) for x in b.get("links") or []}
    links_a = [_link_row(x, names_a) for x in sorted(la - lb)]
    links_b = [_link_row(x, names_b) for x in sorted(lb - la)]
    iface = []
    for io in ("INPUT", "OUTPUT"):
        ia = [i for i in a.get("interface") or [] if i.get("inOut") == io]
        ib = [i for i in b.get("interface") or [] if i.get("inOut") == io]
        for k in range(max(len(ia), len(ib))):
            x = ia[k] if k < len(ia) else None
            y = ib[k] if k < len(ib) else None
            if x is None or y is None or any(N2._norm(x.get(f)) != N2._norm(y.get(f))
                                             for f in ("name", "socketType", "default", "min", "max")):
                iface.append({"inOut": io, "index": k, "a": x, "b": y})
    pa = {r[0]: r for r in N2._panel_rows(a)}
    pb = {r[0]: r for r in N2._panel_rows(b)}
    for name in sorted(set(pa) | set(pb)):
        if pa.get(name) != pb.get(name):
            iface.append({"inOut": "PANEL", "panel": name, "a": _panel_dict(pa.get(name)), "b": _panel_dict(pb.get(name))})
    return {"onlyInA": only_a, "onlyInB": only_b, "changed": rows, "linksOnlyInA": links_a, "linksOnlyInB": links_b,
            "interface": iface}


def op_diff_node_graphs(params):
    """Compare two node trees - or a tree and a graph spec - node by node, by name. Read only.

    params:
      a (str)               a tree the resolver reaches: a node group, scene:compositor, scene:world,
                            material:<name>, world:<name>, light:<name>
      b (str)               the other tree; or spec (dict): a graph spec (what list_group_nodes spec:true returns)
      includeLayout (bool)  also compare node locations and widths (more than 0.5 apart), default false
      limit (int)           rows per list, default 50
    Nodes are matched by name. Reply: identical, treeTypes, onlyInA / onlyInB (node names), changed [{kind type |
    property | input | output | label | parent | mute | hide | nodeGroup | pairedOutput | items | colorRamp |
    curveMapping | location | width, node, field, a, b}], linksOnlyInA / linksOnlyInB [{from, output, to, input,
    fromSocket, toSocket}], interface [{inOut, index, a, b}] (and {inOut PANEL, panel, a, b} for an interface panel
    that differs, 2026-12-02), nestedGroups (against a spec: each nested group the spec
    carries compared with the file's group of that name), counts and truncated.
    """
    reject_unknown(params, DIFF_NODE_GRAPHS_PARAMS, "diff_node_graphs")
    tail = _TAIL_M
    ta = N._tree(take(params, "a", required=True, kind=str))
    bname = take(params, "b", kind=str)
    spec = params.get("spec")
    if (bname is None) == (spec is None):
        raise MifOpError("pass b (a second tree) OR spec (a graph spec). %s" % tail)
    layout = take_bool(params, "includeLayout", default=False)
    limit = take_int(params, "limit", default=50)
    if not 1 <= limit <= 1000:
        raise MifOpError("limit must be 1-1000, got %d. %s" % (limit, tail))
    if spec is not None:
        N2._check_spec(spec, tail)
        tb, sb, names_b = None, spec, {}
    else:
        tb = N._tree(bname)
        sb, names_b = N2.graph_spec(tb), _sock_names(tb)
    sa = N2.graph_spec(ta)
    diff = _diff_specs(sa, sb, layout, _sock_names(ta), names_b)
    nested = []
    if tb is None:
        for gname, sub in sorted((spec.get("groups") or {}).items()):
            have = bpy.data.node_groups.get(gname)
            if have is None:
                nested.append({"group": gname, "inFile": False})
                continue
            d = _diff_specs(N2.graph_spec(have), sub, layout, _sock_names(have), {})
            n = sum(len(d[k]) for k in d)
            nested.append({"group": gname, "inFile": True, "identical": n == 0, "differences": n,
                           "changed": d["changed"][:10], "onlyInFile": d["onlyInA"][:10], "onlyInSpec": d["onlyInB"][:10]})
    counts = {k: len(v) for k, v in diff.items()}
    total = sum(counts.values())
    out = {"a": ta.name, "b": tb.name if tb is not None else "(spec)",
           "treeTypes": [ta.bl_idname, tb.bl_idname if tb is not None else sb.get("treeType")],
           "nodes": [len(sa["nodes"]), len(sb.get("nodes") or [])],
           "links": [len(sa["links"]), len(sb.get("links") or [])],
           "identical": total == 0 and ta.bl_idname == (tb.bl_idname if tb is not None else sb.get("treeType"))
           and all(r.get("identical", False) for r in nested if r.get("inFile")),
           "counts": counts, "nestedGroups": nested, "includeLayout": layout}
    trunc = {}
    for k, v in diff.items():
        out[k] = v[:limit]
        if len(v) > limit:
            trunc[k] = len(v)
    if trunc:
        out["truncated"] = trunc
    if tb is not None and ta == tb:
        out["note"] = "a and b are the same tree"
    return out


# ----------------------------------------------------------------------------------------------- sync_node_signature

SYNC_NODE_SIGNATURE_PARAMS = ("group", "tree", "nodes", "dryRun")
# consumer bl_idname: (the input its source arrives on, the source's bl_idname, the item collections to match)
_SIG = {"NodeEvaluateClosure": ("Closure", "NodeClosureOutput", ("input_items", "output_items")),
        "NodeSeparateBundle": ("Bundle", "NodeCombineBundle", ("bundle_items",))}


def _source_node(sock):
    """The node a socket's link comes from, through reroutes, or None."""
    for _ in range(64):
        if not sock.is_linked:
            return None
        n = sock.links[0].from_node
        if n.bl_idname != "NodeReroute":
            return n
        sock = n.inputs[0]
    return None


def _sig_rows(coll):
    return [{"name": it.name, "type": it.socket_type} for it in coll]


def _renames(have, want):
    """{old: new} for the items read as renamed: after matching by name, an unmatched item takes the next unmatched
    item of the source with the same socket type, in order."""
    wn = {r["name"] for r in want}
    hn = {r["name"] for r in have}
    left = [r for r in want if r["name"] not in hn]
    out = {}
    for r in have:
        if r["name"] in wn:
            continue
        hit = next((w for w in left if w["type"] == r["type"]), None)
        if hit is not None:
            out[r["name"]] = hit["name"]
            left.remove(hit)
    return out


def _sig_state(node):
    """(status, source, {collection: {have, want, missing, extra, typeDiffers}})."""
    in_name, src_id, colls = _SIG[node.bl_idname]
    sock = next((s for s in node.inputs if s.name == in_name), None)
    src = _source_node(sock) if sock is not None else None
    if src is None:
        return "UNLINKED", None, {}
    if src.bl_idname != src_id:
        return "SOURCE_UNKNOWN", src.name, {}
    detail, same = {}, True
    for c in colls:
        have, want = _sig_rows(getattr(node, c)), _sig_rows(getattr(src, c))
        hn, wn = {r["name"]: r["type"] for r in have}, {r["name"]: r["type"] for r in want}
        row = {"have": have, "want": want, "missing": [n for n in wn if n not in hn],
               "extra": [n for n in hn if n not in wn],
               "typeDiffers": [n for n in wn if n in hn and hn[n] != wn[n]],
               "orderDiffers": [r["name"] for r in have] != [r["name"] for r in want],
               "renamed": _renames(have, want)}
        same = same and have == want
        detail[c] = row
    return ("MATCHES" if same else "MISMATCH"), src.name, detail


def _apply_sig(node, src, colls):
    """Rebuild the node's item collections as the source's, links and values kept by item name. Returns (kept,
    dropped) link descriptions."""
    tree = node.id_data
    keep_in, keep_out, values = {}, {}, {}
    names = {it.name for c in colls for it in getattr(node, c)}
    rename = {}
    for c in colls:
        rename.update(_renames(_sig_rows(getattr(node, c)), _sig_rows(getattr(src, c))))
    for s in node.inputs:
        if s.name in names:
            keep_in[s.name] = [lk.from_socket for lk in s.links]
            if hasattr(s, "default_value"):
                values[s.name] = (s.type, N._socket_default(s))
    for s in node.outputs:
        if s.name in names:
            keep_out[s.name] = [lk.to_socket for lk in s.links]
    for c in colls:
        coll, scoll = getattr(node, c), getattr(src, c)
        while len(coll):
            N._drop_item(node, coll, coll[len(coll) - 1])
        for it in scoll:
            coll.new(it.socket_type, it.name)
            new = coll[len(coll) - 1]
            if hasattr(it, "structure_type") and hasattr(new, "structure_type"):
                new.structure_type = it.structure_type
    kept, dropped = [], []
    for old_name, froms in keep_in.items():
        name = rename.get(old_name, old_name)
        s = next((x for x in node.inputs if x.name == name), None)
        for f in froms:
            if s is None:
                dropped.append("%s.%s -> %s.%s" % (f.node.name, f.name, node.name, name))
            else:
                tree.links.new(f, s)
                kept.append("%s.%s -> %s.%s" % (f.node.name, f.name, node.name, name))
        if s is not None and old_name in values and s.type == values[old_name][0] and not s.is_linked:
            try:
                val = values[old_name][1]
                s.default_value = tuple(val) if isinstance(val, list) else val
            except (TypeError, ValueError, AttributeError):
                pass
    for old_name, tos in keep_out.items():
        name = rename.get(old_name, old_name)
        s = next((x for x in node.outputs if x.name == name), None)
        for t in tos:
            if s is None:
                dropped.append("%s.%s -> %s.%s" % (node.name, name, t.node.name, t.name))
            else:
                tree.links.new(s, t)
                kept.append("%s.%s -> %s.%s" % (node.name, name, t.node.name, t.name))
    return kept, dropped


def op_sync_node_signature(params):
    """Set Evaluate Closure and Separate Bundle nodes' items to the closure's or bundle's that reaches them.

    params:
      group / tree (str)   the tree, through the one resolver
      nodes (list[str])    the Evaluate Closure / Separate Bundle nodes; default every one in the tree
      dryRun (bool)        report what would change and change nothing
    Blender (5.0+) matches these only from the node editor; a script's link leaves an Evaluate Closure with no items,
    and an item named unlike the closure's evaluates to its default silently. Per node: status MATCHES | MISMATCH |
    UNLINKED | SOURCE_UNKNOWN (fed by something other than a Closure Output or Combine Bundle, such as a group input) |
    DEFINES_SIGNATURE (define_signature on: the node is the signature, left alone), source, and per collection have,
    want, missing, extra, typeDiffers, orderDiffers. A MISMATCH is rebuilt in the source's order, links and unlinked
    values kept by item name; linksKept, linksDropped (an item that is gone) and the status read back after.
    """
    reject_unknown(params, SYNC_NODE_SIGNATURE_PARAMS, "sync_node_signature")
    tail = _TAIL
    if not hasattr(bpy.types, "NodeEvaluateClosure"):
        raise MifOpError("Blender %s has no closures or bundles - they arrived in Blender 5.0. %s"
                         % (bpy.app.version_string, tail))
    tree = N._tree(take(params, "group", "tree", required=True, kind=str))
    dry = take_bool(params, "dryRun", default=False)
    raw = take(params, "nodes", kind=list)
    if raw is not None:
        if not raw or not all(isinstance(n, str) for n in raw):
            raise MifOpError("nodes is a list of node names. %s" % tail)
        targets = []
        for name in dict.fromkeys(raw):
            n = tree.nodes.get(name)
            if n is None:
                raise MifOpError("'%s' has no node '%s'. %s" % (tree.name, name, tail))
            if n.bl_idname not in _SIG:
                raise MifOpError("'%s' is a %s; this syncs %s. %s" % (name, n.bl_idname, " and ".join(_SIG), tail))
            targets.append(n)
    else:
        targets = [n for n in tree.nodes if n.bl_idname in _SIG]
        if not targets:
            raise MifOpError("'%s' holds no Evaluate Closure or Separate Bundle node - there is nothing to sync (an "
                             "empty sync is not a pass). %s" % (tree.name, tail))
    rows = []
    for n in sorted(targets, key=lambda x: x.name):
        status, src, detail = _sig_state(n)
        if getattr(n, "define_signature", False):
            status = "DEFINES_SIGNATURE"
        rows.append({"node": n.name, "type": n.bl_idname, "status": status, "source": src, "items": detail})
    synced = 0
    if not dry:
        for row in rows:
            if row["status"] != "MISMATCH":
                continue
            n = tree.nodes[row["node"]]
            kept, dropped = _apply_sig(n, tree.nodes[row["source"]], _SIG[n.bl_idname][2])
            after, _src, after_detail = _sig_state(n)
            row.update(linksKept=kept, linksDropped=dropped, statusAfter=after,
                       itemsAfter={c: d["have"] for c, d in after_detail.items()})
            synced += 1
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return {"tree": tree.name, "nodes": rows, "statusCounts": counts, "synced": synced, "dryRun": dry,
            "invalidLinks": sum(1 for lk in tree.links if not lk.is_valid),
            "rule": ("an item is matched by name and socket type, in the source's order; an Evaluate Closure item "
                     "named unlike the closure's evaluates to its default with no error")}


OPS = {
    "modifier_to_geometry_nodes": op_modifier_to_geometry_nodes,
    "node_graph_cost": op_node_graph_cost,
    "diff_node_graphs": op_diff_node_graphs,
    "sync_node_signature": op_sync_node_signature,
}
