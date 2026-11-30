"""Geometry Nodes as a whole: a modifier stack rebuilt as one node group and proven equal, a graph's cost along its
geometry chain, two graphs compared, and closure and bundle signatures kept in step.

WHAT THIS IS FOR. ops_nodes makes zones (add_group_node zone: simulation, repeat, for-each, closure) and edits their
items (set_node_property items); ops_physics bakes a simulation zone; ops_nodes2 copies, lays out and audits a graph.
What nothing did:

  modifier_to_geometry_nodes  turn a run of modifiers (Subdivision Surface, Triangulate, Weld, Edge Split, Boolean,
                              Mirror, Array) into ONE Geometry Nodes group in their place, then evaluate the object both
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
_CONVERTIBLE = ("SUBSURF", "TRIANGULATE", "WELD", "EDGE_SPLIT", "BOOLEAN", "MIRROR", "ARRAY")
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
    elif t == "BOOLEAN":
        if mod.operand_type != "OBJECT":
            raise MifOpError("%s takes a collection operand; this converts an OBJECT operand. %s" % (who, tail))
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
        if mod.mirror_object is not None:
            raise MifOpError("%s mirrors about object '%s'; this converts a mirror about the object's own origin. %s"
                             % (who, mod.mirror_object.name, tail))
        if not any(mod.use_axis):
            raise MifOpError("%s mirrors on no axis. %s" % (who, tail))
        if mod.use_mirror_vertex_groups and len(obj.vertex_groups):
            notes.append("vertex groups are not swapped by side (.L / .R) on the mirrored half")
        if mod.use_mirror_u or mod.use_mirror_v or mod.offset_u or mod.offset_v:
            notes.append("UVs are not mirrored or offset on the mirrored half")
    elif t == "ARRAY":
        if mod.fit_type != "FIXED_COUNT":
            raise MifOpError("%s fits by %s; this converts a FIXED_COUNT array. %s" % (who, mod.fit_type, tail))
        if mod.use_object_offset:
            raise MifOpError("%s offsets by an object; this converts relative and constant offsets. %s" % (who, tail))
        if mod.start_cap is not None or mod.end_cap is not None:
            raise MifOpError("%s has caps, which this does not convert. %s" % (who, tail))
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
    lk(info.outputs["Geometry"], node.inputs["Mesh 2"])
    for sname, val in (("Self Intersection", bool(mod.use_self)), ("Hole Tolerant", bool(mod.use_hole_tolerant))):
        s = _live(node.inputs, sname)
        if s is not None:
            s.default_value = val
    return node.outputs["Mesh"], [node.name]


def _build_mirror(tree, geo, mod, obj, x, tail):
    lk = tree.links.new
    made = []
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
    ab = _new(tree, "ShaderNodeMath", x - 360, -300)
    ab.operation = "ABSOLUTE"
    lk(sep.outputs[axis], ab.inputs[0])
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
    line = _new(tree, "GeometryNodeMeshLine", x, -260)
    line.mode = "OFFSET"
    line.inputs["Count"].default_value = mod.count
    line.inputs["Start Location"].default_value = (0.0, 0.0, 0.0)
    lk(add.outputs[0], line.inputs["Offset"])
    iop = _new(tree, "GeometryNodeInstanceOnPoints", x + 180)
    lk(line.outputs["Mesh"], iop.inputs["Points"])
    lk(geo, iop.inputs["Instance"])
    rz = _new(tree, "GeometryNodeRealizeInstances", x + 360)
    lk(iop.outputs["Instances"], rz.inputs["Geometry"])
    out = rz.outputs["Geometry"]
    made = [line.name, iop.name, rz.name]
    if mod.use_merge_vertices:
        mg = _new(tree, "GeometryNodeMergeByDistance", x + 540)
        lk(out, mg.inputs["Geometry"])
        _choose(mg, "mode", "Mode", "ALL", "All", tail)
        _live(mg.inputs, "Distance").default_value = mod.merge_threshold
        out = mg.outputs["Geometry"]
        made.append(mg.name)
    return out, made


_BUILDERS = {"SUBSURF": _build_subsurf, "TRIANGULATE": _build_triangulate, "WELD": _build_weld,
             "EDGE_SPLIT": _build_edge_split, "BOOLEAN": _build_boolean, "MIRROR": _build_mirror,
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
                              distance, vertex group), EDGE_SPLIT (angle, sharp edges), BOOLEAN (an object operand,
                              the solver the node has), MIRROR (axes about the origin, merge) and ARRAY (fixed count,
                              relative and constant offsets, merge)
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
    less the step before). A field node off the chain is timed in the step that reads it; a zone's inside with its
    output. Reply also base (the Group Input passed straight through), final, totalMs, heaviest, largestGrowth.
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
    fromSocket, toSocket}], interface [{inOut, index, a, b}], nestedGroups (against a spec: each nested group the spec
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
