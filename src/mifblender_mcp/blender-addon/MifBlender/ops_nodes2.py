"""Node graphs as a whole: a graph copied as data and built again, laid out, its group inputs audited, and a scatter.

WHAT THIS IS FOR. ops_nodes edits a node tree one node, link or socket at a time. What it could not do was treat a graph
as ONE thing: hand a working graph to another file or another tree in one call, lay out a graph an agent has just built
node by node at the origin, say which of a group's inputs do nothing, or scatter one object over another on a build that
ships no scatter asset (Blender's bundled Scatter on Surface is in the essentials files from 5.0 only).

  build_node_graph         a graph spec (what list_group_nodes spec:true returns) built into a NEW node group, or into a
                           tree the one resolver reaches, replacing what it holds - then read back against the spec
  arrange_nodes            every node put in columns by its distance from the tree's output, a Frame as one block, links untouched
  node_group_input_usage   each group input: read inside or not, reaching the output or not, through nested groups, and
                           what every modifier and group node using the group sets it to
  scatter_on_surface       a Geometry Nodes scatter (Distribute Points on Faces, Instance on Points) on a mesh, measured

THE DATA PATH. Every tree is reached through ops_nodes._tree - the ONE resolver for node groups and for
'scene:compositor', 'scene:world', 'material:<name>', 'world:<name>' and 'light:<name>' (it follows the compositor's
move to scene.compositing_node_group in 5.0). Nothing here addresses a tree any other way. Node types go through
ops_nodes.resolve_node_type, property writes through ops_nodes._write_node_property, socket values through
ops_nodes._coerce_input, a group's sockets through ops_nodes._iface_new - the same code the one-node ops use.

UNITS. Node locations are Blender's node-editor units (the unit node.width is in). scatter_on_surface's density is points
per square unit of the surface mesh's OWN (object) space - Distribute Points on Faces reads the mesh before the object's
transform - and its distances are in that space too.

BLENDER VERSIONS. A graph spec names node types by bl_idname, so a type this build lacks is refused before anything is
made, naming it. The zones name their release: simulation 3.6, repeat 4.0, for-each element 4.3, closures 5.0. A group's
interface is tree.inputs / tree.outputs on 3.6 and tree.interface from 4.0 (_iface_new and _iface_spec take both).
"""
import math

import bpy

from .ops_common import (MifOpError, finite_floats, get_object, reject_unknown, rnd, take, take_bool, take_float,
                         take_int)
from . import ops_nodes as N

SPEC_FORMAT = "mif.nodegraph/1"
_TREE_TYPES = ("GeometryNodeTree", "ShaderNodeTree", "CompositorNodeTree")
# The release each zone's nodes arrived in (Blender's release notes) - a spec holding one is refused by name before it.
_ZONE_RELEASE = {
    "GeometryNodeSimulationInput": "3.6", "GeometryNodeSimulationOutput": "3.6",
    "GeometryNodeRepeatInput": "4.0", "GeometryNodeRepeatOutput": "4.0",
    "GeometryNodeForeachGeometryElementInput": "4.3", "GeometryNodeForeachGeometryElementOutput": "4.3",
    "NodeClosureInput": "5.0", "NodeClosureOutput": "5.0", "NodeEvaluateClosure": "5.0",
    "NodeCombineBundle": "5.0", "NodeSeparateBundle": "5.0",
}
# Nodes whose sockets come from an interface or an item collection: their socket identifiers are counters a fresh
# tree restarts (Socket_2 in one tree is Socket_0 in its copy), so a spec addresses their sockets by INDEX only.
_GROUP_IO = ("NodeGroupInput", "NodeGroupOutput")
_LIMIT_DIFFS = 20
# Nodes whose value lives on an OUTPUT socket (a Value or an RGB node has no input to hold it).
_OUTPUT_VALUE_NODES = ("ShaderNodeValue", "ShaderNodeRGB", "CompositorNodeValue", "CompositorNodeRGB")


# ------------------------------------------------------------------------------------------------- shared helpers

def _sock_index(coll, sock):
    for i, s in enumerate(coll):
        if s == sock:
            return i
    return -1


def _by_index_only(node):
    if node.bl_idname in _GROUP_IO or node.bl_idname in N._GROUP_NODE_TYPES:
        return True
    if getattr(node, "paired_output", None) is not None:
        return True
    _owner, colls = N._item_collections(node)
    return bool(colls)


def _id_pointer(node, key):
    rna = node.bl_rna.properties.get(key)
    fixed = getattr(rna, "fixed_type", None)
    return rna is not None and rna.type == "POINTER" and fixed is not None and \
        issubclass(getattr(bpy.types, fixed.identifier, type(None)), bpy.types.ID)


def _node_props(node):
    """ops_nodes.node_settings - the set _write_node_property writes - minus pointers to non-datablocks (an Image node's
    image_user is a struct, not a name, and reads back as null)."""
    out = {}
    for key, val in N.node_settings(node).items():
        rna = node.bl_rna.properties.get(key)
        if rna is not None and rna.type == "POINTER" and not _id_pointer(node, key):
            continue
        out[key] = val
    return out


def _iface_spec(tree):
    """The group's sockets in order as {name, inOut, socketType, default, min, max} - both interface APIs."""
    rows = []
    if hasattr(tree, "interface"):
        items = [it for it in tree.interface.items_tree if getattr(it, "item_type", "SOCKET") == "SOCKET"]
        srcs = [(it, it.in_out, getattr(it, "socket_type", None)) for it in items]
    else:
        srcs = [(s, "INPUT", s.bl_socket_idname) for s in getattr(tree, "inputs", [])] + \
               [(s, "OUTPUT", s.bl_socket_idname) for s in getattr(tree, "outputs", [])]
    for it, io, stype in srcs:
        row = {"name": it.name, "inOut": io, "socketType": stype}
        if hasattr(it, "default_value"):
            row["default"] = N._socket_default(it)
        for k, attr in (("min", "min_value"), ("max", "max_value")):
            if hasattr(it, attr):
                row[k] = round(float(getattr(it, attr)), 6)
        rows.append(row)
    return rows


def _iface_sockets(tree):
    """The interface SOCKET items in the order _iface_spec lists them (4.0+ only; [] on 3.6)."""
    if not hasattr(tree, "interface"):
        return []
    return [it for it in tree.interface.items_tree if getattr(it, "item_type", "SOCKET") == "SOCKET"]


def _panels_spec(tree):
    """The group's interface panels (4.0+) as [{name, open, description, parent, sockets}] - sockets are indexes into
    the spec's interface list, parent the name of the panel holding this one (4.4.0 and later nest panels; 4.2.17 keeps one at the root).
    Added 2026-12-02: a spec carried the sockets in order and not the panels holding them, so a copy came out flat."""
    if not hasattr(tree, "interface"):
        return []
    index = {it.as_pointer(): k for k, it in enumerate(_iface_sockets(tree))}
    rows = []
    for it in tree.interface.items_tree:
        if getattr(it, "item_type", None) != "PANEL":
            continue
        row = {"name": it.name, "open": not bool(getattr(it, "default_closed", False)),
               "sockets": [index[c.as_pointer()] for c in getattr(it, "interface_items", [])
                           if getattr(c, "item_type", None) == "SOCKET" and c.as_pointer() in index]}
        if getattr(it, "description", ""):
            row["description"] = it.description
        par = getattr(it, "parent", None)
        if par is not None and par.name and getattr(par, "parent", None) is not None:
            row["parent"] = par.name                  # the root panel has an empty name and no parent
        rows.append(row)
    return rows


def _build_panels(tree, panels, socks, tail):
    """Panels from a spec onto a tree whose interface sockets `socks` were just made in spec order. Each panel is made,
    nested under its parent, and given its sockets in the listed order; every step is read back and a build that will
    not hold it (4.2 keeps a panel inside a panel at the root) is refused by name."""
    if not panels:
        return
    if not hasattr(tree, "interface"):
        raise MifOpError("the spec carries %d interface panel(s) and Blender %s has none - panels arrived in 4.0; drop "
                         "the spec's panels to build the sockets flat. %s"
                         % (len(panels), bpy.app.version_string, tail))
    iface = tree.interface
    made = {}
    for p in panels:
        try:
            panel = iface.new_panel(p["name"], description=str(p.get("description") or ""),
                                    default_closed=not bool(p.get("open", True)))
        except (TypeError, RuntimeError) as exc:
            raise MifOpError("Blender would not make interface panel '%s': %s. %s" % (p["name"], exc, tail))
        made[p["name"]] = panel
    for p in panels:
        if p.get("parent"):
            outer = made[p["parent"]]
            panel = made[p["name"]]
            iface.move_to_parent(panel, outer, len(outer.interface_items))
            if panel.parent is None or panel.parent.name != outer.name:
                raise MifOpError("Blender %s would not put panel '%s' inside panel '%s' - a panel in a panel is "
                                 "measured on 4.4.0 and later (4.2.17 keeps it at the root). %s" % (bpy.app.version_string, p["name"], p["parent"], tail))
    for p in panels:
        panel = made[p["name"]]
        for k in p.get("sockets") or []:
            sock = socks[k]
            iface.move_to_parent(sock, panel, len(panel.interface_items))
            if sock.parent is None or sock.parent.name != panel.name:
                raise MifOpError("Blender would not put socket '%s' in panel '%s'. %s" % (sock.name, p["name"], tail))


def graph_spec(tree, groups=None):
    """A tree as data build_node_graph takes back: interface, nodes (type, place, settings, socket values, items, zone
    pairing, nested group) and links by socket index. Nested groups are added to `groups` once each."""
    top = groups is None
    groups = {} if top else groups
    nodes = []
    for n in tree.nodes:
        row = {"name": n.name, "type": n.bl_idname, "location": [round(n.location[0], 2), round(n.location[1], 2)],
               "width": round(float(n.width), 2)}
        if n.label:
            row["label"] = n.label
        if n.parent is not None:
            row["parent"] = n.parent.name
        if getattr(n, "mute", False):
            row["mute"] = True
        if getattr(n, "hide", False):
            row["hide"] = True
        props = _node_props(n)
        if props:
            row["properties"] = props
        inner = getattr(n, "node_tree", None) if n.bl_idname in N._GROUP_NODE_TYPES else None
        if inner is not None:
            row["nodeGroup"] = inner.name
            if inner.name not in groups:
                groups[inner.name] = None                     # held before recursing: a cycle cannot loop
                groups[inner.name] = graph_spec(inner, groups)
        paired = getattr(n, "paired_output", None)
        if paired is not None:
            row["pairedOutput"] = paired.name
        else:
            owner, colls = N._item_collections(n)
            if owner == n and colls:
                row["items"] = {}
                for cname, coll in colls.items():
                    elem = owner.bl_rna.properties[cname].fixed_type.properties
                    attr = "name" if "name" in elem else ("path" if "path" in elem else None)
                    row["items"][cname] = [{"name": getattr(it, attr, None) if attr else None,
                                            "type": getattr(it, "socket_type", getattr(it, "data_type", None))}
                                           for it in coll]
        vals = []
        for i, s in enumerate(n.inputs):
            if s.is_linked or not getattr(s, "enabled", True) or not hasattr(s, "default_value"):
                continue
            v = N._socket_default(s)
            if v is not None:
                vals.append({"i": i, "id": s.identifier, "value": v})
        if vals:
            row["inputs"] = vals
        if n.bl_idname in _OUTPUT_VALUE_NODES:
            row["outputs"] = [{"i": i, "id": s.identifier, "value": N._socket_default(s)}
                              for i, s in enumerate(n.outputs) if hasattr(s, "default_value")]
        ramp = N.color_ramp_stops(n)
        if ramp is not None:
            row["colorRamp"] = ramp
        curves = N.curve_mapping_points(n)
        if curves is not None:
            row["curveMapping"] = curves
        nodes.append(row)
    links = []
    for lk in tree.links:
        fi, ti = _sock_index(lk.from_node.outputs, lk.from_socket), _sock_index(lk.to_node.inputs, lk.to_socket)
        if fi < 0 or ti < 0:
            continue
        links.append([lk.from_node.name, fi, lk.to_node.name, ti])
    spec = {"format": SPEC_FORMAT, "treeType": tree.bl_idname, "blender": bpy.app.version_string,
            "interface": _iface_spec(tree) if tree.bl_idname in _TREE_TYPES and _has_interface(tree) else [],
            "nodes": nodes, "links": links}
    panels = _panels_spec(tree) if spec["interface"] else []
    if panels:
        spec["panels"] = panels
    if top and groups:
        spec["groups"] = groups
    return spec


def _has_interface(tree):
    """A node GROUP has an interface; a material's, world's or light's tree, and the 3.6-4.4 scene compositor, do not."""
    return tree.name in bpy.data.node_groups and bpy.data.node_groups[tree.name] == tree


def _spec_types(spec, where, out):
    """Every node type a spec and its nested groups use, with where."""
    for row in spec.get("nodes") or []:
        if isinstance(row, dict) and isinstance(row.get("type"), str):
            out.setdefault(row["type"], where)
    for gname, sub in (spec.get("groups") or {}).items():
        if isinstance(sub, dict):
            _spec_types(sub, "group '%s'" % gname, out)
    return out


def _check_spec(spec, tail, what="spec"):
    """Shape of a spec, refused before anything is built."""
    if not isinstance(spec, dict):
        raise MifOpError("%s is a graph spec {format, treeType, interface, nodes, links, groups} - what "
                         "list_group_nodes spec:true returns; got %r. %s" % (what, type(spec).__name__, tail))
    bad = sorted(set(spec) - {"format", "treeType", "blender", "interface", "panels", "nodes", "links", "groups"})
    if bad:
        raise MifOpError("%s has unknown key(s) %s. %s" % (what, bad, tail))
    if spec.get("format") not in (None, SPEC_FORMAT):
        raise MifOpError("%s format is %r; this Blender reads %s. %s" % (what, spec.get("format"), SPEC_FORMAT, tail))
    if spec.get("treeType") not in _TREE_TYPES:
        raise MifOpError("%s treeType must be one of %s, got %r. %s" % (what, ", ".join(_TREE_TYPES),
                                                                     spec.get("treeType"), tail))
    nodes = spec.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise MifOpError("%s nodes is a list of at least one {name, type, ...}. %s" % (what, tail))
    names = []
    node_keys = {"name", "type", "location", "width", "label", "parent", "mute", "hide", "properties", "nodeGroup",
                 "pairedOutput", "items", "inputs", "outputs", "colorRamp", "curveMapping"}
    for k, row in enumerate(nodes):
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"] \
                or not isinstance(row.get("type"), str):
            raise MifOpError("%s nodes[%d] needs a name and a type (a bl_idname), got %r. %s" % (what, k, row, tail))
        extra = sorted(set(row) - node_keys)
        if extra:
            raise MifOpError("%s node '%s' has unknown key(s) %s. %s" % (what, row["name"], extra, tail))
        names.append(row["name"])
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise MifOpError("%s names node(s) %s more than once. %s" % (what, dup, tail))
    for k, lk in enumerate(spec.get("links") or []):
        if not (isinstance(lk, list) and len(lk) == 4 and lk[0] in names and lk[2] in names
                and isinstance(lk[1], int) and isinstance(lk[3], int)):
            raise MifOpError("%s links[%d] is [fromNode, outputIndex, toNode, inputIndex] between named nodes, got "
                             "%r. %s" % (what, k, lk, tail))
    for k, it in enumerate(spec.get("interface") or []):
        if not isinstance(it, dict) or not isinstance(it.get("name"), str) or it.get("inOut") not in ("INPUT",
                                                                                                    "OUTPUT") \
                or not isinstance(it.get("socketType"), str):
            raise MifOpError("%s interface[%d] is {name, inOut INPUT|OUTPUT, socketType, default, min, max}, got "
                             "%r. %s" % (what, k, it, tail))
    panels = spec.get("panels") or []
    if not isinstance(panels, list):
        raise MifOpError("%s panels is a list of {name, open, description, parent, sockets}. %s" % (what, tail))
    pnames = [p.get("name") for p in panels if isinstance(p, dict)]
    n_iface = len(spec.get("interface") or [])
    held = []
    for k, p in enumerate(panels):
        if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not p["name"]:
            raise MifOpError("%s panels[%d] is {name, open, description, parent, sockets [interface index]}, got %r. %s"
                             % (what, k, p, tail))
        extra = sorted(set(p) - {"name", "open", "description", "parent", "sockets"})
        if extra:
            raise MifOpError("%s panel '%s' has unknown key(s) %s. %s" % (what, p["name"], extra, tail))
        if pnames.count(p["name"]) > 1:
            raise MifOpError("%s names panel '%s' more than once. %s" % (what, p["name"], tail))
        if p.get("parent") is not None and (p["parent"] not in pnames or p["parent"] == p["name"]):
            raise MifOpError("%s panel '%s' names parent %r, which is not another panel in the spec. %s"
                             % (what, p["name"], p["parent"], tail))
        socks = p.get("sockets") or []
        if not isinstance(socks, list) or any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < n_iface
                                              for i in socks):
            raise MifOpError("%s panel '%s' sockets are indexes into the spec's %d interface socket(s), got %r. %s"
                             % (what, p["name"], n_iface, socks, tail))
        held.extend(socks)
    twice = sorted({i for i in held if held.count(i) > 1})
    if twice:
        raise MifOpError("%s puts interface socket(s) %s in more than one panel. %s" % (what, twice, tail))
    seen_chain = {p["name"]: p.get("parent") for p in panels}
    for name in seen_chain:
        trail, cur = set(), name
        while cur is not None:
            if cur in trail:
                raise MifOpError("%s panel parents loop through '%s'. %s" % (what, name, tail))
            trail.add(cur)
            cur = seen_chain.get(cur)
    groups = spec.get("groups") or {}
    if not isinstance(groups, dict):
        raise MifOpError("%s groups is {name: spec}. %s" % (what, tail))
    for gname, sub in groups.items():
        _check_spec(sub, tail, "group '%s'" % gname)


def _check_types(spec, tail):
    """Every node type exists on this build - refused by name (a zone by its release) before anything is made."""
    missing = []
    for idname, where in sorted(_spec_types(spec, "the spec", {}).items()):
        cls = getattr(bpy.types, idname, None)
        if cls is None or not issubclass(cls, bpy.types.Node):
            rel = _ZONE_RELEASE.get(idname)
            missing.append("%s (in %s%s)" % (idname, where, ", a zone node from Blender %s" % rel if rel else ""))
    if missing:
        raise MifOpError("Blender %s has no node type %s. %s" % (bpy.app.version_string, "; ".join(missing), tail))


def _set_items(node, items, tail):
    """A node's item collections set to exactly the spec's rows: the defaults a new node comes with go first."""
    owner, colls = N._item_collections(node)
    for cname, rows in (items or {}).items():
        coll = colls.get(cname)
        if coll is None:
            raise MifOpError("node '%s' (%s) has no item collection '%s' on this build (it has: %s). %s"
                             % (node.name, node.bl_idname, cname, ", ".join(sorted(colls)) or "none", tail))
        while len(coll):
            N._drop_item(owner, coll, coll[len(coll) - 1])
        accepts = N._new_params(coll)
        for row in rows or []:
            args = []
            if "socket_type" in accepts:
                args.append(row.get("type"))
            if "name" in accepts:
                args.append(row.get("name") or "Item")
            try:
                coll.new(*args)
            except (TypeError, RuntimeError, ValueError) as exc:
                raise MifOpError("node '%s' would not take item %r in %s: %s. %s" % (node.name, row, cname, exc, tail))
            if "name" not in accepts and row.get("name") and "name" in coll[len(coll) - 1].bl_rna.properties:
                coll[len(coll) - 1].name = row["name"]


def _set_ramp(node, ramp, tail):
    cr = getattr(node, "color_ramp", None)
    if cr is None or not isinstance(ramp, dict):
        return
    stops = ramp.get("stops") or []
    if len(stops) < 1:
        return
    for k in ("interpolation", "colorMode", "hueInterpolation"):
        attr = {"interpolation": "interpolation", "colorMode": "color_mode", "hueInterpolation": "hue_interpolation"}[k]
        if ramp.get(k) is not None and hasattr(cr, attr):
            setattr(cr, attr, ramp[k])
    els = cr.elements
    while len(els) > len(stops):
        els.remove(els[len(els) - 1])
    while len(els) < len(stops):
        els.new(0.5)
    for e, st in zip(els, sorted(stops, key=lambda s: s.get("position", 0.0))):
        e.position = float(st.get("position", 0.0))
        e.color = tuple(finite_floats(list(st.get("color") or [0, 0, 0, 1]), "colorRamp.color"))


def _set_curves(node, cm):
    if not isinstance(cm, dict) or getattr(node, "mapping", None) is None:
        return
    names = N._CURVEMAP_COMPONENTS.get(node.bl_idname)
    rows = []
    for i, cu in enumerate(node.mapping.curves):
        key = names[i] if names and i < len(names) else ("VALUE" if len(node.mapping.curves) == 1 else str(i))
        pts = (cm.get("curves") or {}).get(key)
        if pts:
            rows.append((i, [(float(p[0]), float(p[1]), str(p[2])) for p in pts]))
    if "useClip" in cm:
        node.mapping.use_clip = bool(cm["useClip"])
    if rows:
        N._curvemap_write(node, rows)


def _find_in(node, coll, idx, ident):
    """The socket a spec names: by identifier on a node whose identifiers are fixed, else (and as fallback) by index."""
    if ident is not None and not _by_index_only(node):
        hit = next((s for s in coll if s.identifier == ident), None)
        if hit is not None:
            return hit
    return coll[idx] if 0 <= idx < len(coll) else None


def _clear_tree(tree):
    for n in list(tree.nodes):
        tree.nodes.remove(n)
    if _has_interface(tree):
        if hasattr(tree, "interface"):
            tree.interface.clear()
        else:
            for coll in (tree.inputs, tree.outputs):
                coll.clear()


def _fill(tree, spec, group_map, tail):
    """Build spec into an EMPTY tree. Raises MifOpError naming what would not go in; the caller rolls back."""
    made = {}
    if _has_interface(tree):
        socks = []
        for it in spec.get("interface") or []:
            sock = N._iface_new(tree, it["name"], it["socketType"], it["inOut"])
            socks.append(sock)
            for k, attr in (("min", "min_value"), ("max", "max_value")):
                if it.get(k) is not None and hasattr(sock, attr):
                    # an Int socket's bounds are ints: float() was refused with a TypeError, so an Int input read by
                    # graph_spec (min -2147483648.0) would not build back (found 2026-12-02)
                    cast = int if isinstance(getattr(sock, attr), int) else float
                    setattr(sock, attr, cast(it[k]))
            if it.get("default") is not None and hasattr(sock, "default_value"):
                try:
                    cur = sock.default_value
                    val = it["default"]
                    if isinstance(val, str) and not isinstance(cur, str):
                        holder = next((c for c in (bpy.data.objects, bpy.data.collections, bpy.data.materials,
                                                   bpy.data.images, bpy.data.textures) if val in c), None)
                        if holder is not None:
                            sock.default_value = holder[val]
                    else:
                        sock.default_value = tuple(val) if isinstance(val, list) else val
                except (TypeError, ValueError, AttributeError):
                    pass                               # a pointer default naming nothing in this file stays empty
        _build_panels(tree, spec.get("panels") or [], socks, tail)
    for row in spec["nodes"]:
        try:
            node = tree.nodes.new(row["type"])
        except RuntimeError as exc:
            raise MifOpError("a %s cannot hold a %s node: %s. %s" % (tree.bl_idname, row["type"], exc, tail))
        if node.bl_idname != row["type"]:
            raise MifOpError("Blender made a %s for '%s' (%s) - an undefined node. %s"
                             % (node.bl_idname, row["name"], row["type"], tail))
        node.name = row["name"]
        if node.name != row["name"]:
            raise MifOpError("Blender would not name a node '%s' (it is '%s'). %s" % (row["name"], node.name, tail))
        made[row["name"]] = node
    for row in spec["nodes"]:
        node = made[row["name"]]
        if row.get("parent"):
            frame = made.get(row["parent"])
            if frame is None or frame.bl_idname != "NodeFrame":
                raise MifOpError("node '%s' names parent %r, which is not a Frame in the spec. %s"
                                 % (row["name"], row["parent"], tail))
            node.parent = frame
        loc = row.get("location")
        if isinstance(loc, list) and len(loc) == 2:
            node.location = tuple(finite_floats(loc, "location"))
        if row.get("width") is not None:
            node.width = float(row["width"])
        if row.get("label"):
            node.label = row["label"]
        if row.get("mute"):
            node.mute = True
        if row.get("hide"):
            node.hide = True
        if row.get("nodeGroup") is not None:
            inner = group_map.get(row["nodeGroup"]) or bpy.data.node_groups.get(row["nodeGroup"])
            if inner is None or inner.bl_idname != tree.bl_idname:
                raise MifOpError("node '%s' holds group '%s', which is %s. %s"
                                 % (row["name"], row["nodeGroup"], "not in the spec's groups or the file"
                                    if inner is None else "a %s, not a %s" % (inner.bl_idname, tree.bl_idname), tail))
            node.node_tree = inner
            if node.node_tree != inner:
                raise MifOpError("Blender would not put group '%s' in node '%s' - it would contain itself. %s"
                                 % (inner.name, row["name"], tail))
    for row in spec["nodes"]:
        if row.get("pairedOutput"):
            zin, zout = made[row["name"]], made.get(row["pairedOutput"])
            if zout is None or not hasattr(zin, "pair_with_output") or not zin.pair_with_output(zout):
                raise MifOpError("Blender would not pair zone node '%s' with '%s'. %s"
                                 % (row["name"], row["pairedOutput"], tail))
    for row in spec["nodes"]:
        if row.get("items"):
            _set_items(made[row["name"]], row["items"], tail)
    unwritten = []
    for row in spec["nodes"]:
        node = made[row["name"]]
        for key, val in (row.get("properties") or {}).items():
            if key in ("is_active_output",):
                continue                                   # set last: Blender keeps one active output per type
            try:
                N._write_node_property(node, str(key), val, tail)
            except MifOpError as exc:
                unwritten.append("%s.%s: %s" % (node.name, key, str(exc).split(". ")[0]))
        _set_ramp(node, row.get("colorRamp"), tail)
        _set_curves(node, row.get("curveMapping"))
    if unwritten:
        raise MifOpError("%d node setting(s) would not go in: %s. %s" % (len(unwritten), "; ".join(unwritten[:8]),
                                                                        tail))
    for row in spec["nodes"]:
        if (row.get("properties") or {}).get("is_active_output"):
            made[row["name"]].is_active_output = True
    for row in spec["nodes"]:
        node = made[row["name"]]
        for v in row.get("inputs") or []:
            sock = _find_in(node, node.inputs, int(v.get("i", -1)), v.get("id"))
            if sock is None:
                raise MifOpError("node '%s' has no input %s (index %s) on this build. %s"
                                 % (node.name, v.get("id"), v.get("i"), tail))
            if not hasattr(sock, "default_value") or not getattr(sock, "enabled", True):
                continue
            value = N._coerce_input(node, sock, sock.identifier, v.get("value"), tail)
            try:
                sock.default_value = value
            except (TypeError, ValueError, AttributeError) as exc:
                raise MifOpError("input '%s' of '%s' would not take %r: %s. %s"
                                 % (sock.identifier, node.name, v.get("value"), exc, tail))
    for row in spec["nodes"]:
        node = made[row["name"]]
        for v in row.get("outputs") or []:
            k = int(v.get("i", -1))
            sock = node.outputs[k] if 0 <= k < len(node.outputs) else None
            if sock is None or not hasattr(sock, "default_value"):
                raise MifOpError("node '%s' has no output value %s on this build. %s" % (node.name, v.get("id"), tail))
            val = v.get("value")
            try:
                sock.default_value = tuple(finite_floats(val, "outputs")) if isinstance(val, list) else float(val)
            except (TypeError, ValueError) as exc:
                raise MifOpError("output '%s' of '%s' would not take %r: %s. %s" % (sock.identifier, node.name, val,
                                                                                  exc, tail))
    for lk in spec.get("links") or []:
        a, b = made[lk[0]], made[lk[2]]
        out = a.outputs[lk[1]] if 0 <= lk[1] < len(a.outputs) else None
        inp = b.inputs[lk[3]] if 0 <= lk[3] < len(b.inputs) else None
        if out is None or inp is None:
            raise MifOpError("link %s cannot be made: '%s' has %d outputs and '%s' %d inputs on this build. %s"
                             % (lk, a.name, len(a.outputs), b.name, len(b.inputs), tail))
        tree.links.new(out, inp)
    return made


def _norm(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    return v


def spec_differences(want, got):
    """What a built tree's spec holds that the asked spec does not, node by node - empty when they match."""
    diffs = []
    wn = {r["name"]: r for r in want.get("nodes") or []}
    gn = {r["name"]: r for r in got.get("nodes") or []}
    for name in sorted(set(wn) ^ set(gn)):
        diffs.append("node '%s' %s" % (name, "missing" if name in wn else "not in the spec"))
    for name in sorted(set(wn) & set(gn)):
        a, b = wn[name], gn[name]
        if a.get("type") != b.get("type"):
            diffs.append("node '%s' is a %s, spec %s" % (name, b.get("type"), a.get("type")))
        for key, val in (a.get("properties") or {}).items():
            if _norm(val) != _norm((b.get("properties") or {}).get(key)):
                diffs.append("%s.%s reads %r, spec %r" % (name, key, (b.get("properties") or {}).get(key), val))
        for side in ("inputs", "outputs"):
            av = {int(v["i"]): v.get("value") for v in a.get(side) or []}
            bv = {int(v["i"]): v.get("value") for v in b.get(side) or []}
            for i, val in av.items():
                if i in bv and _norm(val) != _norm(bv[i]):
                    diffs.append("%s %s %d reads %r, spec %r" % (name, side[:-1], i, bv[i], val))
    wl = sorted(tuple(x) for x in want.get("links") or [])
    gl = sorted(tuple(x) for x in got.get("links") or [])
    for lk in sorted(set(wl) ^ set(gl)):
        diffs.append("link %s %s" % (list(lk), "missing" if lk in wl else "not in the spec"))
    for io in ("INPUT", "OUTPUT"):
        # per direction: 3.6 lists a group's inputs before its outputs whatever order they were made in
        wi = [(i.get("name"), i.get("socketType")) for i in _canon_iface(want) if i.get("inOut") == io]
        gi = [(i.get("name"), i.get("socketType")) for i in _canon_iface(got) if i.get("inOut") == io]
        if wi != gi:
            diffs.append("interface %ss read %s, spec %s" % (io.lower(), gi, wi))
    wp, gp = _panel_rows(want), _panel_rows(got)
    if wp != gp:
        diffs.append("interface panels read %s, spec %s" % (gp, wp))
    return diffs


def _canon_iface(spec):
    """A spec's interface in the order Blender holds it: sockets in no panel first, then each panel's in panel order.
    Blender keeps a group's loose sockets above its panels, so a hand-written spec that lists a loose socket after a
    panel's sockets is built in this order (measured 2026-12-02 on 5.3.0)."""
    iface = spec.get("interface") or []
    panels = spec.get("panels") or []
    held = [i for p in panels for i in p.get("sockets") or [] if 0 <= i < len(iface)]
    return [s for k, s in enumerate(iface) if k not in held] + [iface[i] for i in held]


def _panel_rows(spec):
    """A spec's panels as comparable rows: (name, open, parent, the held sockets as (name, inOut)) - by socket name, not
    index, since 3.6-style input-before-output ordering may differ while the panel holds the same sockets."""
    iface = spec.get("interface") or []
    rows = []
    for p in spec.get("panels") or []:
        held = [(iface[i].get("name"), iface[i].get("inOut")) for i in p.get("sockets") or [] if 0 <= i < len(iface)]
        rows.append((p.get("name"), bool(p.get("open", True)), p.get("parent"), sorted(held)))
    return sorted(rows)


# ------------------------------------------------------------------------------------------------ build_node_graph

BUILD_NODE_GRAPH_PARAMS = ("spec", "group", "tree", "replace")


def op_build_node_graph(params):
    """Build a graph spec - what list_group_nodes spec:true returns - in one call, then read it back against the spec.

    params:
      spec (dict)      {format, treeType, interface [{name, inOut, socketType, default, min, max}], panels [{name,
                       open, description, parent, sockets [interface index]}] (4.0+; nested panels 4.4+), nodes [{name,
                       type (bl_idname), location, width, label, parent, mute, hide, properties, nodeGroup,
                       pairedOutput, items {collection: [{name, type}]}, inputs [{i, id, value}], outputs [{i,
                       value}] (a Value or RGB node's own value), colorRamp, curveMapping}], links [[fromNode, outputIndex, toNode, inputIndex]], groups {name: spec}}
      group (str)      build into a NEW node group of this name (refused when one exists); or
      tree (str)       build into a tree the resolver reaches - a node group, scene:compositor, scene:world,
                       material:<name>, world:<name>, light:<name> - whose nodes are REPLACED (replace: true is
                       required when it holds any). A failure rebuilds what it held from its own spec.
    A node group the spec's nodes hold is taken from the file when one of that name and kind is there (reused, with
    whether it matches the spec's copy), else built from spec.groups. Socket identifiers on group, group input/output
    and zone nodes are counters a new tree restarts, so links and values address sockets by index.
    Reply: tree, nodes, links, groupsBuilt, groupsReused, matchesSpec and differences (from the built tree's own spec).
    2026-12-02: a spec carried a group's sockets and not the 4.0+ panels holding them, so a copied group came out with
    its sockets ungrouped. spec.panels now carries each panel (name, open, description, its parent panel, the sockets it
    holds) both ways; a spec with panels is refused on 3.6 (no panels) and a nested panel on a build that keeps it at
    the root (4.2), each by name, and matchesSpec compares the panels too.
    """
    reject_unknown(params, BUILD_NODE_GRAPH_PARAMS, "build_node_graph")
    tail = "NOTHING was changed."
    spec = params.get("spec")
    _check_spec(spec, tail)
    gname = take(params, "group", kind=str)
    tname = take(params, "tree", kind=str)
    replace = take_bool(params, "replace", default=False)
    if (gname is None) == (tname is None):
        raise MifOpError("pass group (a new node group's name) OR tree (an existing tree to replace). %s" % tail)
    _check_types(spec, tail)
    target, before = None, None
    if tname is not None:
        target = N._tree(tname)
        if target.bl_idname != spec["treeType"]:
            raise MifOpError("'%s' is a %s and the spec is a %s. %s" % (tname, target.bl_idname, spec["treeType"],
                                                                          tail))
        if len(target.nodes) and not replace:
            raise MifOpError("'%s' holds %d node(s) - pass replace: true to replace them with the spec. %s"
                             % (tname, len(target.nodes), tail))
        before = graph_spec(target)
    else:
        if gname in bpy.data.node_groups:
            raise MifOpError("a node group named '%s' already exists - build into it with tree '%s' and replace: "
                             "true, or pick another name. %s" % (gname, gname, tail))
        if any(gname.startswith(p) for p in N.RESERVED_PREFIXES) or gname in (N.SCENE_COMPOSITOR, N.SCENE_WORLD):
            raise MifOpError("'%s' is a reserved tree address, not a group name. %s" % (gname, tail))
    made_groups, reused, group_map = [], [], {}
    tail_back = "NOTHING was changed - every group and node this call made was removed again%s." % (
        " and '%s' was rebuilt from what it held" % tname if tname else "")
    try:
        pending = dict(spec.get("groups") or {})

        def need(name, depth=0):
            if name in group_map or depth > 32:
                return
            sub = pending.get(name)
            have = bpy.data.node_groups.get(name)
            if have is not None and (sub is None or have.bl_idname == sub["treeType"]):
                group_map[name] = have
                if sub is not None:
                    reused.append({"group": name, "matchesSpec": not spec_differences(sub, graph_spec(have))})
                return
            if sub is None:
                return
            for row in sub.get("nodes") or []:
                if row.get("nodeGroup"):
                    need(row["nodeGroup"], depth + 1)
            g = bpy.data.node_groups.new(name, sub["treeType"])
            made_groups.append(g)
            group_map[name] = g
            _fill(g, sub, group_map, tail_back)
        for row in spec["nodes"]:
            if row.get("nodeGroup"):
                need(row["nodeGroup"])
        if target is None:
            target = bpy.data.node_groups.new(gname, spec["treeType"])
            made_groups.append(target)
        else:
            _clear_tree(target)
        _fill(target, spec, group_map, tail_back)
    except Exception:
        if tname is not None and before is not None:
            _clear_tree(target)
            try:
                _fill(target, before, {}, tail_back)
            except MifOpError:
                pass
        for g in reversed(made_groups):
            try:
                bpy.data.node_groups.remove(g)
            except (ReferenceError, RuntimeError):
                pass
        raise
    got = graph_spec(target)
    diffs = spec_differences(spec, got)
    out = {"tree": tname or target.name, "treeType": target.bl_idname, "nodes": len(target.nodes),
           "links": len(target.links), "invalidLinks": sum(1 for lk in target.links if not lk.is_valid),
           "groupsBuilt": [g.name for g in made_groups if g != target], "groupsReused": reused,
           "replaced": len(before["nodes"]) if before else 0, "matchesSpec": not diffs,
           "differences": diffs[:_LIMIT_DIFFS]}
    if len(diffs) > _LIMIT_DIFFS:
        out["differencesTruncated"] = len(diffs)
    if spec.get("blender") and spec["blender"] != bpy.app.version_string:
        out["note"] = ("the spec was read on Blender %s and built on %s; a socket index can differ between builds "
                       "where a node's sockets changed - read differences" % (spec["blender"], bpy.app.version_string))
    return out


# ------------------------------------------------------------------------------------------------- arrange_nodes

ARRANGE_NODES_PARAMS = ("group", "tree", "gap")
_HEADER_H = 36.0          # design choice: a node's title bar, in node units
_ROW_H = 22.0             # design choice: one socket row
_SETTING_H = 24.0         # design choice: one drawn setting (an enum or a toggle), at most _SETTINGS_SHOWN of them
_SETTINGS_SHOWN = 6


def _height(node):
    """An estimate of a node's drawn height - node.dimensions is 0 until the editor draws it (0 in a background
    Blender on every build)."""
    if node.hide:
        return _HEADER_H
    socks = sum(1 for s in list(node.inputs) + list(node.outputs) if getattr(s, "enabled", True) and not s.hide
                and s.identifier != "__extend__")
    shown = min(_SETTINGS_SHOWN, sum(1 for v in N.node_settings(node).values() if isinstance(v, (str, bool))))
    extra = 160.0 if getattr(node, "color_ramp", None) is not None or getattr(node, "mapping", None) is not None \
        else 0.0
    return _HEADER_H + _ROW_H * socks + _SETTING_H * shown + extra


def _boxes_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[3] < b[1] and b[3] < a[1]


_FRAME_PAD = 30.0         # design choice: the space between a frame's edge and the nodes it holds
_FRAME_LABEL = 40.0       # design choice: room for a frame's label above the nodes it holds


def _abs_loc(node):
    """A node's location in the tree's own space. node.location is relative to its parent Frame on every build
    (measured 2026-12-02 on 3.6.23, 4.2.17, 4.4.0, 5.0.1 and 5.3.0); location_absolute is read-only help from 4.4."""
    x, y = float(node.location[0]), float(node.location[1])
    p = node.parent
    while p is not None:
        x += float(p.location[0])
        y += float(p.location[1])
        p = p.parent
    return x, y


def _set_abs(node, xy):
    px, py = _abs_loc(node.parent) if node.parent is not None else (0.0, 0.0)
    node.location = (xy[0] - px, xy[1] - py)


def _columns(units, feeds, fed_by, gx, gy):
    """Units {key: (width, height, sortY)} in columns by distance from the output side. Returns (top-left positions
    with the first column-0 unit at (0, its y), column of each linked unit, loose keys, the anchor key)."""
    loose = [k for k in units if not feeds[k] and not fed_by[k]]
    placed = [k for k in units if k not in loose]
    col = {}

    def depth(name, trail=()):
        if name in col:
            return col[name]
        if name in trail or len(trail) > 512:
            return 0
        col[name] = 0 if not feeds[name] else 1 + max(depth(m, trail + (name,)) for m in feeds[name])
        return col[name]
    for k in placed:
        depth(k)
    ncols = (max(col.values()) + 1) if col else 0
    by_col = [[k for k in placed if col[k] == c] for c in range(ncols)]
    rank = {}
    for c, members in enumerate(by_col):
        if c == 0:
            members.sort(key=lambda k: -units[k][2])
        else:
            members.sort(key=lambda k: (sum(rank[m] for m in feeds[k] if m in rank) /
                                        max(1, sum(1 for m in feeds[k] if m in rank)), -units[k][2]))
        for i, k in enumerate(members):
            rank[k] = i
    pos = {}
    x = 0.0
    for c, members in enumerate(by_col):
        if c > 0:
            x -= max(units[k][0] for k in members) + gx
        total = sum(units[k][1] for k in members) + gy * (len(members) - 1)
        y = total / 2.0
        for k in members:
            pos[k] = (x, y)
            y -= units[k][1] + gy
    anchor = by_col[0][0] if by_col and by_col[0] else None
    if pos:
        bottom = min(p[1] - units[k][1] for k, p in pos.items())
        left = min(p[0] for p in pos.values())
        lx, ly = left, bottom - 2 * gy - 40.0
    else:
        lx, ly = 0.0, 0.0
    for k in sorted(loose):
        pos[k] = (lx, ly)
        lx += units[k][0] + gx
    if anchor is None and loose:
        anchor = sorted(loose)[0]
    return pos, col, sorted(loose), anchor


def _block(tree, container, gx, gy, empty):
    """Lay out the nodes whose parent is `container` (None: the top level), a Frame among them as ONE unit holding its
    own laid-out block. Returns (positions {node name: top-left relative to the block's top-left}, width, height,
    columns, loose, anchor, units) or None when the container holds no node that is not a Frame."""
    children = [n for n in tree.nodes if n.parent == container]
    units, inner = {}, {}
    for n in children:
        if n.bl_idname == "NodeFrame":
            sub = _block(tree, n, gx, gy, empty)
            if sub is None:
                empty.append(n.name)
                continue
            ys = [_abs_loc(tree.nodes[k])[1] for k in sub[0] if tree.nodes[k].bl_idname != "NodeFrame"]
            units[n.name] = (sub[1], sub[2], max(ys) if ys else _abs_loc(n)[1])
            inner[n.name] = sub[0]
        else:
            units[n.name] = (float(n.width), _height(n), _abs_loc(n)[1])
    if not units:
        return None

    def unit_of(node):
        while node is not None and node.parent != container:
            node = node.parent
        return node.name if node is not None and node.name in units else None
    feeds = {k: set() for k in units}
    fed_by = {k: set() for k in units}
    for lk in tree.links:
        a, b = unit_of(lk.from_node), unit_of(lk.to_node)
        if a and b and a != b:
            feeds[a].add(b)
            fed_by[b].add(a)
    pos, col, loose, anchor = _columns(units, feeds, fed_by, gx, gy)
    left = min(p[0] for p in pos.values())
    top = max(p[1] for p in pos.values())
    right = max(p[0] + units[k][0] for k, p in pos.items())
    bottom = min(p[1] - units[k][1] for k, p in pos.items())
    pad, label = (_FRAME_PAD, _FRAME_LABEL) if container is not None else (0.0, 0.0)
    out = {}
    for k, (x, y) in pos.items():
        rx, ry = x - left + pad, y - top - pad - label
        out[k] = (rx, ry)
        for d, (dx, dy) in inner.get(k, {}).items():
            out[d] = (rx + dx, ry + dy)
    return out, (right - left) + 2 * pad, (top - bottom) + 2 * pad + label, col, loose, anchor, units


def op_arrange_nodes(params):
    """Lay out a node tree in columns by each node's distance from the output, links untouched.

    params:
      group / tree (str)  a node group, or scene:compositor, scene:world, material:<name>, world:<name>, light:<name>
      gap [x, y]          the space between columns and between nodes in a column, node units, default [80, 30]
    Every node that is not a Frame is placed: a node no link leaves is column 0 (the output side, kept where the first
    such node was); every other node one column left of the furthest node it feeds. In a column, nodes keep the order of
    the nodes they feed. Nodes with no link at all go in a row under the graph. A Frame is ONE block: the nodes inside it
    are laid out the same way among themselves, the frame placed around them (30 units of padding, 40 for its label - a
    design choice) and the block placed in the outer layout by the links leaving and entering it; frames in frames
    nest. Heights are estimated - Blender sizes a node only when the editor draws it - from its sockets and settings (a
    design choice, named in the reply).
    2026-12-02: nodes inside a Frame used to be left where they were. A child's location is relative to its frame on
    every build (3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.3.0 measured; location_absolute is 4.4+ read help), so positions are
    worked in the tree's own space and written back relative to each parent.
    Reply: moved [{node, from, to, column, frame}] (tree-space locations), columns, loose, frames [{frame, nodes, box
    [left, top, right, bottom]}], emptyFrames (left where they are), overlaps (of the estimated boxes of the nodes,
    0 when nothing touches), outsideFrame (nodes whose box leaves their frame's) and linksUnchanged.
    """
    reject_unknown(params, ARRANGE_NODES_PARAMS, "arrange_nodes")
    tail = "NOTHING was moved."
    tree = N._tree(take(params, "group", "tree", required=True, kind=str))
    gap = params.get("gap", [80.0, 30.0])
    if not isinstance(gap, (list, tuple)) or len(gap) != 2:
        raise MifOpError("gap is [x, y] in node units, got %r. %s" % (gap, tail))
    gx, gy = finite_floats(list(gap), "gap")
    if not (0.0 <= gx <= 2000.0 and 0.0 <= gy <= 2000.0):
        raise MifOpError("gap is 0-2000 node units on each axis, got [%g, %g]. %s" % (gx, gy, tail))
    nodes = [n for n in tree.nodes if n.bl_idname != "NodeFrame"]
    if not nodes:
        raise MifOpError("'%s' has no node to arrange (only %d frame(s)). %s" % (tree.name, len(tree.nodes), tail))
    links_before = N._link_sig(tree)
    empty = []
    rel, _w, _h, col, loose, anchor, units = _block(tree, None, gx, gy, empty)
    ax, ay = _abs_loc(tree.nodes[anchor])
    dx, dy = ax - rel[anchor][0], ay - rel[anchor][1]
    target = {k: (v[0] + dx, v[1] + dy) for k, v in rel.items()}
    before = {n.name: _abs_loc(n) for n in tree.nodes}

    def top_unit(node):
        while node.parent is not None:
            node = node.parent
        return node.name

    def frame_depth(node):
        d, p = 0, node.parent
        while p is not None:
            d, p = d + 1, p.parent
        return d
    # outer frames first: a child's relative location is worked from its parent's NEW place
    for n in sorted((tree.nodes[k] for k in target), key=frame_depth):
        _set_abs(n, target[n.name])
    moved, frames = [], []
    for n in nodes:
        old, now = before[n.name], _abs_loc(n)
        row = {"node": n.name, "from": [round(old[0], 2), round(old[1], 2)], "to": [round(now[0], 2), round(now[1], 2)],
               "column": col.get(top_unit(n))}
        if n.parent is not None:
            row["frame"] = n.parent.name
        moved.append(row)
    boxes = {}
    for n in nodes:
        x, y = _abs_loc(n)
        boxes[n.name] = (x, y, x + float(n.width), y - _height(n))
    outside = []
    for f in [n for n in tree.nodes if n.bl_idname == "NodeFrame" and n.name in target]:
        held = [n for n in nodes if any(p == f for p in _parents(n))]
        x, y = _abs_loc(f)
        sub = [boxes[n.name] for n in held]
        right = max(b[2] for b in sub) + _FRAME_PAD
        bottom = min(b[3] for b in sub) - _FRAME_PAD
        box = [round(x, 2), round(y, 2), round(right, 2), round(bottom, 2)]
        if not f.shrink:
            f.width, f.height = right - x, y - bottom   # a frame that does not shrink keeps its own size: fit it
        frames.append({"frame": f.name, "nodes": len(held), "box": box})
        outside.extend(n.name for n in held if boxes[n.name][0] < x or boxes[n.name][1] > y)
    keys = sorted(boxes)
    overlaps = [[a, b] for i, a in enumerate(keys) for b in keys[i + 1:] if _boxes_overlap(boxes[a], boxes[b])]
    return {"tree": tree.name, "treeType": tree.bl_idname, "arranged": len(nodes),
            "columns": (max(col.values()) + 1) if col else 0, "moved": moved, "loose": loose, "frames": frames,
            "emptyFrames": sorted(empty), "outsideFrame": sorted(outside),
            "overlaps": overlaps[:20], "overlapCount": len(overlaps), "linksUnchanged": N._link_sig(tree) == links_before,
            "gap": [gx, gy],
            "heightRule": ("estimated: %g header + %g per shown socket + %g per drawn setting (at most %d) + 160 for a "
                           "ramp or curve - a design choice; node.dimensions is 0 until the editor draws the node"
                           % (_HEADER_H, _ROW_H, _SETTING_H, _SETTINGS_SHOWN))}


def _parents(node):
    p = node.parent
    while p is not None:
        yield p
        p = p.parent


# ------------------------------------------------------------------------------------------ node_group_input_usage

NODE_GROUP_INPUT_USAGE_PARAMS = ("groups", "group")


def _reaching(tree):
    """Names of the nodes from which some link path reaches one of the tree's terminals (the terminals included)."""
    terms, _note = N._terminals(tree)
    back = {}
    for lk in tree.links:
        if lk.is_valid and not getattr(lk, "is_muted", False):
            back.setdefault(lk.to_node.name, []).append(lk.from_node.name)
    seen, todo = set(), [n.name for n in tree.nodes if n.bl_idname in terms]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        todo.extend(back.get(n, ()))
    return seen


def _input_status(tree, memo):
    """{input index: (status, readBy)} for a group's inputs: USED (a reader reaches the output), DEAD (read only by
    nodes that reach nothing), UNREAD. A link into a nested group node counts only when that group's input is USED."""
    key = tree.as_pointer()
    if key in memo:
        return memo[key]
    memo[key] = {}
    reach = _reaching(tree)
    out = {}
    for gin in [n for n in tree.nodes if n.bl_idname == "NodeGroupInput"]:
        for i, s in enumerate(gin.outputs):
            if s.identifier == "__extend__":
                continue
            row = out.setdefault(i, {"readBy": [], "reaches": False})
            for lk in s.links:
                if not lk.is_valid or getattr(lk, "is_muted", False):
                    continue
                to = lk.to_node
                row["readBy"].append("%s.%s" % (to.name, lk.to_socket.name))
                live = to.name in reach
                if live and to.bl_idname in N._GROUP_NODE_TYPES and getattr(to, "node_tree", None) is not None:
                    inner = _input_status(to.node_tree, memo)
                    k = _sock_index(to.inputs, lk.to_socket)
                    live = inner.get(k, ("UNREAD", []))[0] == "USED"
                row["reaches"] = row["reaches"] or live
    res = {i: ("USED" if r["reaches"] else "DEAD" if r["readBy"] else "UNREAD", r["readBy"]) for i, r in out.items()}
    memo[key] = res
    return res


def _input_rows(tree):
    rows = []
    if hasattr(tree, "interface"):
        for it in tree.interface.items_tree:
            if getattr(it, "item_type", "SOCKET") == "SOCKET" and it.in_out == "INPUT":
                rows.append(it)
    else:
        rows = list(tree.inputs)
    return rows


def op_node_group_input_usage(params):
    """Audit node groups' inputs: which are read inside and reach the output, which are read only by a dead branch or
    by a nested group that ignores them, which are never read - and what every user sets each one to.

    params:
      groups (list[str]) / group (str)   the node groups; default every group in the file with at least one input
    Per input: name, identifier, socketType, default, status USED | DEAD | UNREAD, readBy [node.socket], and its users -
    each Nodes modifier (object, modifier, value, isDefault, fromAttribute, animated) and each group node in another tree
    (tree, node, linked, value). Findings: unreadInput, deadInput, and setButIgnored (a user gives a non-default value,
    an attribute or an animation to an input that does nothing). Read-only.
    """
    reject_unknown(params, NODE_GROUP_INPUT_USAGE_PARAMS, "node_group_input_usage")
    tail = "NOTHING was measured."
    raw = params.get("groups", params.get("group"))
    if raw is not None:
        names = [raw] if isinstance(raw, str) else raw
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise MifOpError("groups is a list of node group names. %s" % tail)
        trees = []
        for n in dict.fromkeys(names):
            g = bpy.data.node_groups.get(n)
            if g is None:
                raise MifOpError("no node group named '%s'. The file has: %s. %s"
                                 % (n, ", ".join(sorted(bpy.data.node_groups.keys())[:40]) or "(none)", tail))
            trees.append(g)
    else:
        trees = [g for g in bpy.data.node_groups if _input_rows(g)]
        if not trees:
            raise MifOpError("no node group in this file has an input - there is nothing to audit (an empty audit is "
                             "not a pass). %s" % tail)
    memo = {}
    groups_out, findings = [], []
    anim = {}
    for ob in bpy.data.objects:
        ad = getattr(ob, "animation_data", None)
        for fc in (getattr(ad, "action", None) and _fcurves(ad.action)) or []:
            anim.setdefault(ob.name, set()).add(fc.data_path)
        for drv in (getattr(ad, "drivers", None) or []):
            anim.setdefault(ob.name, set()).add(drv.data_path)
    for tree in sorted(trees, key=lambda t: t.name):
        status = _input_status(tree, memo)
        users_mod = [(ob, m) for ob in bpy.data.objects for m in ob.modifiers
                     if m.type == "NODES" and m.node_group == tree]
        users_node = [(t, n) for t in _all_trees() for n in t.nodes
                      if n.bl_idname in N._GROUP_NODE_TYPES and getattr(n, "node_tree", None) == tree]
        inputs = []
        for idx, it in enumerate(_input_rows(tree)):
            st, readers = status.get(idx, ("UNREAD", []))
            ident = getattr(it, "identifier", None)
            default = N._socket_default(it) if hasattr(it, "default_value") else None
            row = {"name": it.name, "identifier": ident,
                   "socketType": getattr(it, "socket_type", getattr(it, "bl_socket_idname", None)),
                   "default": default, "status": st, "readBy": readers, "modifiers": [], "groupNodes": []}
            for ob, m in users_mod:
                val = _read_plain(N._get_modifier_socket(m, ident)) if ident else None
                attr_name = _modifier_attribute(m, ident) if ident else None
                path = 'modifiers["%s"]["%s"]' % (m.name, ident)
                urow = {"object": ob.name, "modifier": m.name, "value": val,
                        "isDefault": _norm(val) == _norm(default),
                        "fromAttribute": attr_name,
                        "animated": path in anim.get(ob.name, ())}
                row["modifiers"].append(urow)
            for t, n in users_node:
                sock = n.inputs[idx] if idx < len(n.inputs) else None
                if sock is None:
                    continue
                val = None if sock.is_linked else N._socket_default(sock)
                row["groupNodes"].append({"tree": t.name, "node": n.name, "linked": bool(sock.is_linked),
                                          "value": val, "isDefault": not sock.is_linked and _norm(val) == _norm(default)})
            inputs.append(row)
            where = "group '%s' input '%s'" % (tree.name, it.name)
            if st == "UNREAD":
                findings.append({"check": "unreadInput", "severity": "warn", "group": tree.name, "input": it.name,
                                 "why": "no node inside reads it - a value set on it changes nothing",
                                 "fix": "link it, or remove it with add_group_interface remove"})
            elif st == "DEAD":
                findings.append({"check": "deadInput", "severity": "warn", "group": tree.name, "input": it.name,
                                 "readBy": readers,
                                 "why": "read only by nodes that never reach the output (or by a nested group that "
                                        "ignores that input)", "fix": "wire the branch to the output, or remove it"})
            if st != "USED":
                for u in row["modifiers"]:
                    if not u["isDefault"] or u["fromAttribute"] or u["animated"]:
                        findings.append({"check": "setButIgnored", "severity": "fail", "group": tree.name,
                                         "input": it.name, "user": "%s / %s" % (u["object"], u["modifier"]),
                                         "measured": {k: u[k] for k in ("value", "fromAttribute", "animated")},
                                         "why": "%s is %s, so this setting does nothing" % (where, st.lower()),
                                         "fix": "set the input that is read, or wire this one"})
                for u in row["groupNodes"]:
                    if u["linked"] or not u["isDefault"]:
                        findings.append({"check": "setButIgnored", "severity": "fail", "group": tree.name,
                                         "input": it.name, "user": "%s / %s" % (u["tree"], u["node"]),
                                         "measured": {"linked": u["linked"], "value": u["value"]},
                                         "why": "%s is %s, so this setting does nothing" % (where, st.lower()),
                                         "fix": "set the input that is read, or wire this one"})
        groups_out.append({"group": tree.name, "type": tree.bl_idname, "inputs": inputs,
                           "modifierUsers": len(users_mod), "groupNodeUsers": len(users_node),
                           "used": sum(1 for r in inputs if r["status"] == "USED"),
                           "dead": sum(1 for r in inputs if r["status"] == "DEAD"),
                           "unread": sum(1 for r in inputs if r["status"] == "UNREAD")})
    counts = {}
    for f in findings:
        counts[f["check"]] = counts.get(f["check"], 0) + 1
    return {"groupsChecked": len(groups_out), "groups": groups_out, "findings": findings, "findingCounts": counts,
            "follows": not findings,
            "rule": ("an input is USED when a link from a Group Input reaches the tree's output (Group Output, Material "
                     "or World Output, Composite), DEAD when every reader reaches nothing, UNREAD when no node reads "
                     "it; a link into a nested group counts only when that group's input is USED")}


def _modifier_attribute(mod, ident):
    """The attribute name a Nodes modifier input reads instead of its value, or None - the 5.2 input struct or the
    3.6-5.0 flat id-properties (ops_nodes._attribute_switch tells which)."""
    where, rna = N._attribute_switch(mod, ident)
    if where == "rna":
        return rna.attribute_name or None if rna.type == "ATTRIBUTE" else None
    if where == "flat":
        return (mod.get(ident + "_attribute_name") or None) if mod.get(ident + "_use_attribute") else None
    return None


def _read_plain(val):
    """(_read_: it formats what Blender stores, never a caller's value.) A modifier's stored input as JSON: numbers rounded, an array a list, a datablock its name."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return round(val, 6)
    if isinstance(getattr(val, "name", None), str):
        return val.name
    try:
        return [round(float(x), 6) for x in val]
    except (TypeError, ValueError):
        return str(val)


def _fcurves(action):
    """An action's F-curves on both action APIs (4.4+ slotted actions keep them in layers)."""
    if hasattr(action, "fcurves") and len(getattr(action, "fcurves", [])):
        return list(action.fcurves)
    out = []
    for layer in getattr(action, "layers", []) or []:
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []) or []:
                out.extend(bag.fcurves)
    return out


def _all_trees():
    out = list(bpy.data.node_groups)
    for coll in (bpy.data.materials, bpy.data.worlds, bpy.data.lights):
        out += [x.node_tree for x in coll if getattr(x, "node_tree", None) is not None]
    for sc in bpy.data.scenes:
        t = N.compositor_tree(sc)
        if t is not None and t not in out:
            out.append(t)
    return out


# ------------------------------------------------------------------------------------------- scatter_on_surface

SCATTER_ON_SURFACE_PARAMS = ("surface", "instance", "collection", "density", "distanceMin", "seed", "densityAttribute",
                             "alignToNormal", "scale", "randomRotation", "keepSurface", "realize", "modifierName")


def _live(coll, name):
    return next((s for s in coll if s.name == name and getattr(s, "enabled", True)), None)


def _instance_points(ev):
    """[(location, scale)] of every instance the evaluated object draws on top level, world space."""
    out = []
    deps = bpy.context.evaluated_depsgraph_get()
    for inst in deps.object_instances:
        if inst.is_instance and inst.parent is not None and inst.parent.original == ev.original:
            mw = inst.matrix_world
            out.append((mw.to_translation(), mw.to_scale()))
    return out


def op_scatter_on_surface(params):
    """Scatter an object or a collection over a mesh's faces with a Geometry Nodes modifier - Distribute Points on
    Faces into Instance on Points - and measure what came out.

    params:
      surface (str)            the mesh to scatter on
      instance (str)           the object to place; or collection (str): one of its children per point, picked at random
      density (float)          points per square unit of the surface's own (object) space, default 10
      distanceMin (float)      a least distance between points (Poisson disk) in that space; default 0 (random)
      seed (int)               default 0
      densityAttribute (str)   a vertex group or float attribute that scales the density per face (0-1)
      alignToNormal (bool)     turn each instance's Z to the face normal, default true
      scale [min, max]         a uniform scale picked per instance, default [1, 1]
      randomRotation (float)   radians: a turn about the instance's own Z picked per instance from 0 to this, default 0
      keepSurface (bool)       join the surface back in under the instances, default true
      realize (bool)           make the instances real geometry, default false
      modifierName (str)       default "MifScatter"; refused when the surface already has a modifier of that name
    Reply: group, modifier, nodes (by role, for set_node_property), the surface's own area, expected (density x area),
    instances (counted off the evaluated object), minSpacing and scaleRange (measured on up to 2,000 instances).
    """
    reject_unknown(params, SCATTER_ON_SURFACE_PARAMS, "scatter_on_surface")
    tail = "NOTHING was changed."
    surf = get_object(take(params, "surface", required=True, kind=str))
    if surf.type != "MESH":
        raise MifOpError("'%s' is a %s - the surface is a mesh. %s" % (surf.name, surf.type, tail))
    inst_name = take(params, "instance", kind=str)
    coll_name = take(params, "collection", kind=str)
    if (inst_name is None) == (coll_name is None):
        raise MifOpError("pass instance (an object) OR collection. %s" % tail)
    inst_obj = get_object(inst_name) if inst_name else None
    coll = None
    if coll_name:
        coll = bpy.data.collections.get(coll_name)
        if coll is None:
            raise MifOpError("no collection named '%s'. The file has: %s. %s"
                             % (coll_name, ", ".join(sorted(bpy.data.collections.keys())[:30]) or "(none)", tail))
        if not coll.objects and not coll.children:
            raise MifOpError("collection '%s' is empty - there is nothing to place. %s" % (coll_name, tail))
    if inst_obj is not None and inst_obj == surf:
        raise MifOpError("the instance is the surface itself. %s" % tail)
    density = take_float(params, "density", default=10.0)
    dmin = take_float(params, "distanceMin", default=0.0)
    seed = take_int(params, "seed", default=0)
    attr = take(params, "densityAttribute", kind=str)
    align = take_bool(params, "alignToNormal", default=True)
    keep = take_bool(params, "keepSurface", default=True)
    realize = take_bool(params, "realize", default=False)
    rot = take_float(params, "randomRotation", default=0.0)
    sc = params.get("scale", [1.0, 1.0])
    if not isinstance(sc, (list, tuple)) or len(sc) != 2:
        raise MifOpError("scale is [min, max], got %r. %s" % (sc, tail))
    smin, smax = finite_floats(list(sc), "scale")
    if not (math.isfinite(density) and 0.0 < density <= 1.0e5):
        raise MifOpError("density is points per square unit, above 0 and at most 100000, got %r. %s" % (density, tail))
    if not (math.isfinite(dmin) and 0.0 <= dmin <= 1.0e4):
        raise MifOpError("distanceMin is 0 or more (0: random), got %r. %s" % (dmin, tail))
    if not (0.0 < smin <= smax):
        raise MifOpError("scale is [min, max] with 0 < min <= max, got [%g, %g]. %s" % (smin, smax, tail))
    if not (math.isfinite(rot) and 0.0 <= rot <= 2 * math.pi):
        raise MifOpError("randomRotation is 0 to 2 pi radians, got %r. %s" % (rot, tail))
    if attr is not None:
        held = set(surf.vertex_groups.keys()) | {a.name for a in surf.data.attributes}
        if attr not in held:
            raise MifOpError("'%s' has no vertex group or attribute '%s'. It has: %s. %s"
                             % (surf.name, attr, ", ".join(sorted(held)) or "(none)", tail))
    mname = take(params, "modifierName", default="MifScatter", kind=str)
    if surf.modifiers.get(mname) is not None:
        raise MifOpError("'%s' already has a modifier '%s' - pass modifierName, or remove_modifier it first. %s"
                         % (surf.name, mname, tail))
    area = sum(p.area for p in surf.data.polygons)
    if area <= 0.0:
        raise MifOpError("'%s' has no face area to scatter on. %s" % (surf.name, tail))
    g = bpy.data.node_groups.new(mname, "GeometryNodeTree")
    mod = None
    try:
        N._iface_new(g, "Geometry", "NodeSocketGeometry", "INPUT")
        N._iface_new(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
        nd = g.nodes
        gin, gout = nd.new("NodeGroupInput"), nd.new("NodeGroupOutput")
        dist = nd.new("GeometryNodeDistributePointsOnFaces")
        dist.distribute_method = "POISSON" if dmin > 0 else "RANDOM"
        iop = nd.new("GeometryNodeInstanceOnPoints")
        roles = {"distribute": dist.name, "instanceOnPoints": iop.name}
        lk = g.links.new
        lk(gin.outputs[0], dist.inputs["Mesh"])
        dist.inputs["Seed"].default_value = seed
        if dmin > 0:
            dist.inputs["Distance Min"].default_value = dmin
            dist.inputs["Density Max"].default_value = density
        else:
            dist.inputs["Density"].default_value = density
        if attr is not None:
            na = nd.new("GeometryNodeInputNamedAttribute")
            na.data_type = "FLOAT"
            na.inputs["Name"].default_value = attr
            roles["densityAttribute"] = na.name
            fac = _live(na.outputs, "Attribute")
            if dmin > 0:
                lk(fac, dist.inputs["Density Factor"])
            else:
                mul = nd.new("ShaderNodeMath")
                mul.operation = "MULTIPLY"
                mul.inputs[1].default_value = density
                lk(fac, mul.inputs[0])
                lk(mul.outputs[0], dist.inputs["Density"])
                roles["densityMultiply"] = mul.name
        lk(dist.outputs["Points"], iop.inputs["Points"])
        if align:
            lk(dist.outputs["Rotation"], iop.inputs["Rotation"])
        if inst_obj is not None:
            info = nd.new("GeometryNodeObjectInfo")
            info.inputs["Object"].default_value = inst_obj
            info.inputs["As Instance"].default_value = True
            lk(info.outputs["Geometry"], iop.inputs["Instance"])
            roles["objectInfo"] = info.name
        else:
            info = nd.new("GeometryNodeCollectionInfo")
            info.inputs["Collection"].default_value = coll
            info.inputs["Separate Children"].default_value = True
            info.inputs["Reset Children"].default_value = True
            lk(info.outputs[0], iop.inputs["Instance"])
            iop.inputs["Pick Instance"].default_value = True
            pick = nd.new("FunctionNodeRandomValue")
            pick.data_type = "INT"
            _live(pick.inputs, "Min").default_value = 0
            _live(pick.inputs, "Max").default_value = max(0, len(coll.objects) + len(coll.children) - 1)
            _live(pick.inputs, "Seed").default_value = seed + 1
            lk(_live(pick.outputs, "Value"), iop.inputs["Instance Index"])
            roles["collectionInfo"], roles["pick"] = info.name, pick.name
        if smin != smax:
            rs = nd.new("FunctionNodeRandomValue")
            rs.data_type = "FLOAT"
            _live(rs.inputs, "Min").default_value = smin
            _live(rs.inputs, "Max").default_value = smax
            _live(rs.inputs, "Seed").default_value = seed + 2
            lk(_live(rs.outputs, "Value"), iop.inputs["Scale"])
            roles["scaleRandom"] = rs.name
        else:
            iop.inputs["Scale"].default_value = (smin, smin, smin)
        last = iop.outputs["Instances"]
        if rot > 0:
            rr = nd.new("FunctionNodeRandomValue")
            rr.data_type = "FLOAT_VECTOR"
            _live(rr.inputs, "Min").default_value = (0.0, 0.0, 0.0)
            _live(rr.inputs, "Max").default_value = (0.0, 0.0, rot)
            _live(rr.inputs, "Seed").default_value = seed + 3
            ri = nd.new("GeometryNodeRotateInstances")
            ri.inputs["Local Space"].default_value = True
            lk(last, ri.inputs["Instances"])
            lk(_live(rr.outputs, "Value"), ri.inputs["Rotation"])
            last = ri.outputs["Instances"]
            roles["rotateRandom"], roles["rotateInstances"] = rr.name, ri.name
        if realize:
            rz = nd.new("GeometryNodeRealizeInstances")
            lk(last, rz.inputs["Geometry"])
            last = rz.outputs["Geometry"]
            roles["realize"] = rz.name
        if keep:
            jg = nd.new("GeometryNodeJoinGeometry")
            lk(gin.outputs[0], jg.inputs["Geometry"])
            lk(last, jg.inputs["Geometry"])
            last = jg.outputs["Geometry"]
            roles["join"] = jg.name
        lk(last, gout.inputs[0])
        bad = [lk_ for lk_ in g.links if not lk_.is_valid]
        if bad:
            raise MifOpError("%d link(s) Blender %s marks invalid (%s). %s"
                             % (len(bad), bpy.app.version_string, ", ".join("%s -> %s" % (x.from_socket.name,
                                                                                           x.to_socket.name)
                                                                            for x in bad), tail))
        mod = surf.modifiers.new(mname, "NODES")
        mod.node_group = g
        bpy.context.view_layer.update()
    except Exception:
        if mod is not None:
            surf.modifiers.remove(mod)
        bpy.data.node_groups.remove(g)
        raise
    op_arrange_nodes({"group": g.name})
    deps = bpy.context.evaluated_depsgraph_get()
    ev = surf.evaluated_get(deps)
    pts = _instance_points(ev)
    out = {"surface": surf.name, "group": g.name, "modifier": mod.name, "nodes": roles,
           "method": dist.distribute_method, "density": density, "distanceMin": dmin, "seed": seed,
           "surfaceArea": round(area, 6), "expected": round(density * area, 3) if dmin == 0 and attr is None else None,
           "instances": len(pts), "realized": realize}
    if realize:
        m = ev.to_mesh()
        out["mesh"] = {"vertices": len(m.vertices), "faces": len(m.polygons)}
        ev.to_mesh_clear()
    sample = pts[:2000]
    if sample:
        scales = [max(s) for _l, s in sample]
        out["scaleRange"] = [round(min(scales), 4), round(max(scales), 4)]
        if len(sample) > 1:
            locs = [loc for loc, _s in sample]
            best = min((locs[i] - locs[j]).length for i in range(len(locs)) for j in range(i + 1, min(len(locs),
                                                                                                      i + 200)))
            out["minSpacing"] = round(best, 6)
            out["minSpacingNote"] = ("world space, each instance against the next 200 in Blender's order; distanceMin is "
                                     "in the surface's own space")
    if not pts and not realize:
        out["note"] = "no instance came out - the density or the density attribute gives no points on this surface"
    return out


# ------------------------------------------------------------------- inspect_node_output: fields and the compositor
# Called from ops_nodes.op_inspect_node_output, which reads and checks every parameter itself (one reject_unknown per op).

_FIELD_TYPES = {"VALUE": "FLOAT", "INT": "INT", "VECTOR": "FLOAT_VECTOR", "RGBA": "FLOAT_COLOR", "BOOLEAN": "BOOLEAN"}
PROBE_ATTR = "__mif_field_probe"


def _attr_values(attr, limit):
    from .ops_mesh import _ATTR_LAYOUT                   # noqa: PLC0415 - op modules do not import each other at load
    field = _ATTR_LAYOUT.get(attr.data_type, ("value", 1, False))[0]
    out = []
    for d in list(attr.data)[:limit]:
        v = getattr(d, field)
        out.append(v if isinstance(v, (bool, int)) else _read_plain(v))
    return out


def probe_field(obj, tree, node, sock, target, domain, sample, tail):
    """A field output of `node` evaluated on the geometry that reaches the Group Output, by a Store Named Attribute put
    between them for the read and taken out again; the geometry link is put back before this returns."""
    dt = _FIELD_TYPES.get(sock.type)
    if dt is None:
        raise MifOpError("output '%s' of '%s' is a %s socket; a field read takes a float, integer, vector, color or "
                         "boolean output. %s" % (sock.name, node.name, sock.type, tail))
    if obj.type != "MESH":
        raise MifOpError("a field is read off the evaluated mesh, and '%s' is a %s. %s" % (obj.name, obj.type, tail))
    held = [lk for lk in tree.links if lk.to_socket == target]
    if not held:
        raise MifOpError("nothing reaches the Group Output's geometry, so there is no geometry to evaluate the field "
                         "on. %s" % tail)
    src = held[0].from_socket
    probe = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    probe.data_type = dt
    doms = [i.identifier for i in probe.bl_rna.properties["domain"].enum_items]
    if domain not in doms:
        tree.nodes.remove(probe)
        raise MifOpError("domain is one of %s, got %r. %s" % (", ".join(doms), domain, tail))
    try:
        probe.domain = domain
        _live(probe.inputs, "Name").default_value = PROBE_ATTR
        for lk in held:
            tree.links.remove(lk)
        tree.links.new(src, probe.inputs["Geometry"])
        tree.links.new(sock, _live(probe.inputs, "Value"))
        tree.links.new(probe.outputs["Geometry"], target)
        bpy.context.view_layer.update()
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = ev.to_mesh()
        try:
            a = m.attributes.get(PROBE_ATTR)
            if a is None:
                raise MifOpError("the field did not come out on the evaluated mesh (domain %s). The links are put "
                                 "back." % domain)
            from .ops_mesh import _attribute_stats          # noqa: PLC0415
            stats = _attribute_stats(m, [PROBE_ATTR])[PROBE_ATTR]
            return {"field": {"socket": sock.name, "socketType": sock.type, "dataType": dt, "domain": domain,
                              "count": len(a.data), "stats": stats, "values": _attr_values(a, sample),
                              "evaluatedOn": "the geometry reaching the Group Output ('%s.%s')"
                                             % (src.node.name, src.name)},
                    "mesh": {"vertices": len(m.vertices), "edges": len(m.edges), "faces": len(m.polygons)}}
        finally:
            ev.to_mesh_clear()
    finally:
        tree.nodes.remove(probe)
        for lk in [x for x in tree.links if x.to_socket == target]:
            tree.links.remove(lk)
        tree.links.new(src, target)
        bpy.context.view_layer.update()


def compositor_target(tail):
    """(tree, the compositor's output socket) on either compositor API, or a refusal."""
    sc = bpy.context.scene
    tree = N._scene_tree()
    era, _attr = N.compositor_era(sc)
    if era == "old":
        outn = next((n for n in tree.nodes if n.bl_idname == "CompositorNodeComposite"), None)
        target = outn.inputs.get("Image") if outn is not None else None
    else:
        outn = next((n for n in tree.nodes if n.bl_idname == "NodeGroupOutput"), None)
        target = next((s for s in outn.inputs if s.name == "Image"), None) if outn is not None else None
    if target is None:
        raise MifOpError("the compositor has no %s to route the node to - set_compositing makes one. %s"
                         % ("Composite node" if era == "old" else "Group Output with an Image socket", tail))
    return tree, target


def probe_compositor(tree, target, sock, pixels, percent):
    """Render the scene once with `sock` routed to the compositor's output, read the result as float RGBA, and put the
    links and every render setting touched back - both checked."""
    import os
    import tempfile
    import numpy as np                                     # noqa: PLC0415 - Blender ships numpy
    sc = bpy.context.scene
    r = sc.render
    fmt = r.image_settings
    names = ("use_compositing", "use_sequencer", "resolution_percentage")
    fnames = ("file_format", "color_depth", "color_mode")
    keep = [getattr(r, k) for k in names] + [getattr(fmt, k) for k in fnames]
    held = [lk.from_socket for lk in tree.links if lk.to_socket == target]
    path = os.path.join(tempfile.gettempdir(), "mif_comp_probe_%d.exr" % os.getpid())
    out = {}
    try:
        for lk in [x for x in tree.links if x.to_socket == target]:
            tree.links.remove(lk)
        tree.links.new(sock, target)
        r.use_compositing, r.use_sequencer, r.resolution_percentage = True, False, percent
        fmt.file_format = "OPEN_EXR"
        fmt.color_depth, fmt.color_mode = "32", "RGBA"
        bpy.ops.render.render(write_still=False)
        res = bpy.data.images.get("Render Result")
        if res is None:
            raise MifOpError("the render left no Render Result. The links and settings are put back.")
        res.save_render(path, scene=sc)
        img = bpy.data.images.load(path, check_existing=False)
        try:
            w, h, ch = int(img.size[0]), int(img.size[1]), int(img.channels)
            px = np.empty(w * h * ch, dtype=np.float32)
            img.pixels.foreach_get(px)
            px = px.reshape(h, w, ch)
        finally:
            bpy.data.images.remove(img)
        out["image"] = {"size": [w, h], "channels": "RGBA"[:ch],
                        "min": rnd([float(px[:, :, c].min()) for c in range(ch)]),
                        "max": rnd([float(px[:, :, c].max()) for c in range(ch)]),
                        "mean": rnd([float(px[:, :, c].mean(dtype=np.float64)) for c in range(ch)])}
        if pixels:
            rows = []
            for u, v in pixels:
                x, y = min(w - 1, int(u * w)), min(h - 1, int(v * h))
                rows.append({"uv": [u, v], "pixel": [x, y], "value": rnd([float(c) for c in px[y, x]])})
            out["samples"] = rows
    finally:
        for lk in [x for x in tree.links if x.to_socket == target]:
            tree.links.remove(lk)
        for s in held:
            tree.links.new(s, target)
        for k, v in zip(names, keep[:3]):
            setattr(r, k, v)
        for k, v in zip(fnames, keep[3:]):
            try:
                setattr(fmt, k, v)
            except TypeError:
                pass
        try:
            os.remove(path)
        except OSError:
            pass
    after = [getattr(r, k) for k in names] + [getattr(fmt, k) for k in fnames]
    out["settingsRestored"] = after == keep
    out["readAs"] = "linear float RGBA - the compositor's output before the view transform, saved as an EXR and read"
    return out


OPS = {
    "build_node_graph": op_build_node_graph,
    "arrange_nodes": op_arrange_nodes,
    "node_group_input_usage": op_node_group_input_usage,
    "scatter_on_surface": op_scatter_on_surface,
}
