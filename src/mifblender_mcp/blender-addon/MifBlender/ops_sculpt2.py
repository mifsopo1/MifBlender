"""Sculpt, second batch: a dynamic-topology detail flood fill, the Line Project gesture, and the interactive sculpt brush's
settings (2026-11-29).

WHY THE FIRST TWO ARE NATIVE. sculpt.detail_flood_fill crashed Blender headless (EXCEPTION_ACCESS_VIOLATION) on 3.6.23,
4.4.0 and 5.0.1 - measured 2026-11-29 on a UV sphere in sculpt mode, right after sculpt.dynamic_topology_toggle answered
FINISHED - and the gesture operators (sculpt.project_line_gesture, trim and hide by box or lasso) take their shape from a
region of the 3D view a headless Blender does not have. So the detail fill and the line project are computed here on the
mesh, the same on every build: ops_sculpt's mesh-space reasoning, carried on.

UNITS AND THE DATA PATH. Lengths and positions given or returned are WORLD units (Blender units through the object's
matrix). The detail fill needs a uniform object scale (one world length is then one mesh length); it works in a bmesh
and writes it back with to_mesh, in OBJECT mode. The line project reads and writes mesh.vertices with foreach_get /
foreach_set. Every figure in a reply is read back off the mesh after the write.

THE BRUSH. sculpt_brush_settings edits Blender's own sculpt brush - the one a person sculpts with in the viewport - not
sculpt_stroke's, whose brushes are computed here and take their own radius and strength per call. Three generations
(read off each build, 2026-11-29):
  - 3.6 and 4.2: the brushes are local datablocks (77 in a factory 3.6 file), Paint.brush is writable, and the default
    sculpt brush exists from the start ("SculptDraw").
  - 4.3 and later: brushes are assets (datafiles/assets/brushes/essentials_brushes-mesh_sculpt.blend, 62 sculpt brushes
    on 4.4 and 5.0, 64 on 5.2), Paint.brush is read-only, a brush is chosen with brush.asset_activate, and no sculpt
    brush exists until sculpt mode has been entered once. asset_activate answered FINISHED on 5.0.1 and 5.2.1 headless
    and CANCELLED on 4.4.0 ("Asset loading is unfinished"), so choosing a brush is refused there by name.
  - 5.0 and later: Brush.size and the unified size are the DIAMETER in pixels ("Diameter of the brush in pixels"; 3.6-4.4
    say "Radius"), unprojected_radius became unprojected_size (a diameter too), curve_preset became
    curve_distance_falloff_preset, and the unified paint settings moved from ToolSettings onto the Paint (Sculpt) struct.
  The brush type is sculpt_tool to 4.4 and sculpt_brush_type from 5.0.
"""
from __future__ import annotations

import array
import math

import bmesh
import bpy
from mathutils import Vector

from .ops_common import (MifOpError, finite_floats, get_object, reject_unknown, require_editable, shared_data_note,
                         take, take_bool, take_float, take_int)

SCULPT_DETAIL_FLOOD_FILL_PARAMS = ("object", "name", "detailSize", "collapse", "collapseRatio", "maxPasses",
                                   "maxVertices", "useMask", "dryRun")
SCULPT_LINE_PROJECT_PARAMS = ("object", "name", "point", "normal", "side", "useMask", "vertexGroup", "dryRun")
SCULPT_BRUSH_SETTINGS_PARAMS = ("brush", "object", "radius", "radiusWorld", "radiusUnit", "strength", "direction",
                                "autosmooth", "hardness", "normalRadius", "frontFaceOnly", "falloff", "unifiedSize",
                                "unifiedStrength", "detail")
DETAIL_KEYS = ("type", "size", "resolution", "percent", "refine")

_DETAIL_MAX_VERTS = 400000          # the cap sculpt_stroke's dyntopo holds a mesh to (ops_topology _DYNTOPO_MAX_VERTS)
_MASK_ATTR = ".sculpt_mask"


# ----------------------------------------------------------------------------------------------------- shared helpers
def _scale_of(obj, tail):
    s = [abs(x) for x in obj.matrix_world.to_scale()]
    if max(s) <= 0.0 or max(s) - min(s) > 1e-6 * max(s):
        raise MifOpError("'%s' has a non-uniform scale %s, so one world length is not one mesh length - apply the "
                         "scale first (apply_transform). %s" % (obj.name, [round(x, 6) for x in s], tail))
    return s[0]


def _mask_layer(bm):
    """The bmesh layer holding the sculpt mask, or None: 3.6's paint_mask layer, else the '.sculpt_mask' float."""
    lay = getattr(bm.verts.layers, "paint_mask", None)
    if lay is not None:
        got = lay.active
        if got is not None:
            return got
    return bm.verts.layers.float.get(_MASK_ATTR)


def _edge_stats(lengths):
    n = len(lengths)
    if not n:
        return {"edges": 0, "min": None, "max": None, "mean": None}
    return {"edges": n, "min": round(min(lengths), 6), "max": round(max(lengths), 6),
            "mean": round(sum(lengths) / n, 6)}


def _world_edge_lengths(obj):
    mw = obj.matrix_world
    world = [mw @ v.co for v in obj.data.vertices]
    return [(world[e.vertices[0]] - world[e.vertices[1]]).length for e in obj.data.edges]


# --------------------------------------------------------------------------------------------- detail flood fill
def _split_long(bm, edges, max_len, protected):
    """Split every edge in `edges` still longer than max_len (mesh units) at its middle, and each triangle it opened into
    two, longest first - dynamic topology's subdivide step. Returns the number of edges split."""
    n = 0
    for e in sorted(edges, key=lambda x: -x.calc_length()):
        if not e.is_valid or e.calc_length() <= max_len or protected(e):
            continue
        v0 = e.verts[0]
        faces = list(e.link_faces)
        _ne, nv = bmesh.utils.edge_split(e, v0, 0.5)
        for f in faces:
            if not f.is_valid or len(f.verts) != 4:
                continue
            loop = next(lp for lp in f.loops if lp.vert is nv)
            opp = loop.link_loop_next.link_loop_next.vert
            bmesh.utils.face_split(f, nv, opp)
        n += 1
    return n


def _collapsible(e):
    """An interior manifold edge whose ends share exactly the two vertices of its two triangles (the link condition):
    collapsing it keeps the surface a manifold. Edges touching an open boundary are kept, so the outline holds."""
    if len(e.link_faces) != 2 or any(len(f.verts) != 3 for f in e.link_faces):
        return False
    a, b = e.verts
    if a.is_boundary or b.is_boundary:
        return False
    na = {x.other_vert(a) for x in a.link_edges}
    nb = {x.other_vert(b) for x in b.link_edges}
    return len(na & nb) == 2


def _collapse_short(bm, min_len, protected):
    n = 0
    for e in sorted([e for e in bm.edges if e.calc_length() < min_len], key=lambda x: x.calc_length()):
        if not e.is_valid or e.calc_length() >= min_len or protected(e) or not _collapsible(e):
            continue
        bmesh.ops.collapse(bm, edges=[e], uvs=True)
        n += 1
    return n


def op_sculpt_detail_flood_fill(params):
    """Bring a whole mesh to one detail size, as dynamic topology's Detail Flood Fill does: triangulate, split every edge
    longer than detailSize, collapse every edge shorter than collapseRatio x detailSize, repeated until nothing changes.

    params:
      object (str)          a mesh in object mode with a uniform scale
      detailSize (float)    the longest edge wanted, WORLD units (required)
      collapse (bool)       also collapse short edges (default true; false only adds detail, Blender's SUBDIVIDE)
      collapseRatio (float) edges under this x detailSize collapse, 0.1-0.7, default 0.4 (a design choice)
      maxPasses (int)       split-then-collapse passes, 1-50, default 8
      maxVertices (int)     refused before any work when the estimate (2 x area / (sqrt 3 x detailSize^2)) is over it,
                            default 400000 - sculpt_stroke's dyntopo cap
      useMask (bool)        default true: an edge whose two vertices are both masked at 0.5 or more is left alone
      dryRun (bool)         run it on a copy and report, writing nothing
    Edges on an open boundary are split but never collapsed, so the outline keeps its shape. Refused: shape keys, a
    Multires modifier, no faces, a non-uniform scale.
    Reply: vertices, faces and edge-length stats (world) before and after, splits, collapses, passes, and
    edgesOverDetail / edgesUnderCollapse after, read back off the mesh.
    """
    reject_unknown(params, SCULPT_DETAIL_FLOOD_FILL_PARAMS, "sculpt_detail_flood_fill")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    detail = take_float(params, "detailSize", required=True)
    if not detail > 0.0:
        raise MifOpError("detailSize is the longest edge wanted, above 0 (world units), got %r. %s" % (detail, tail))
    collapse = take_bool(params, "collapse", default=True)
    ratio = take_float(params, "collapseRatio", default=0.4)
    if not 0.1 <= ratio <= 0.7:
        raise MifOpError("collapseRatio is 0.1-0.7 (of detailSize), got %r. %s" % (ratio, tail))
    if params.get("collapseRatio") is not None and not collapse:
        raise MifOpError("collapseRatio sets which edges collapse, and collapse is false. %s" % tail)
    passes_max = take_int(params, "maxPasses", default=8)
    if not 1 <= passes_max <= 50:
        raise MifOpError("maxPasses is 1-50, got %r. %s" % (passes_max, tail))
    cap = take_int(params, "maxVertices", default=_DETAIL_MAX_VERTS)
    if not 1 <= cap <= 5_000_000:
        raise MifOpError("maxVertices is 1-5000000, got %r. %s" % (cap, tail))
    use_mask = take_bool(params, "useMask", default=True)
    dry = take_bool(params, "dryRun", default=False)
    if not len(me.polygons):
        raise MifOpError("'%s' has no faces to fill with detail. %s" % (obj.name, tail))
    if not dry:
        require_editable(obj, "fill with detail")
    if me.shape_keys is not None:
        raise MifOpError("'%s' has shape keys, and a detail fill makes new topology they cannot follow. %s"
                         % (obj.name, tail))
    if any(m.type == "MULTIRES" for m in obj.modifiers):
        raise MifOpError("'%s' has a Multires modifier, whose levels are bound to the base topology. %s"
                         % (obj.name, tail))
    s = _scale_of(obj, tail)
    area = sum(p.area for p in me.polygons) * s * s
    estimate = int(2.0 * area / (math.sqrt(3.0) * detail * detail))
    if estimate > cap:
        raise MifOpError("detailSize %g over %g square units of surface comes to about %d vertices (cap %d) - raise "
                         "detailSize or maxVertices. %s" % (detail, round(area, 6), estimate, cap, tail))
    before_len = _world_edge_lengths(obj)
    before = {"vertices": len(me.vertices), "faces": len(me.polygons), "edgeLength": _edge_stats(before_len)}
    max_l, min_l = detail / s, detail * ratio / s
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        non_tri = [f for f in bm.faces if len(f.verts) != 3]
        triangulated = len(non_tri)
        if non_tri:
            bmesh.ops.triangulate(bm, faces=non_tri)
        lay = _mask_layer(bm) if use_mask else None

        def protected(e):
            return lay is not None and e.verts[0][lay] >= 0.5 and e.verts[1][lay] >= 0.5
        splits = collapses = passes = 0
        for _p in range(passes_max):
            passes += 1
            k = _split_long(bm, [e for e in bm.edges if e.calc_length() > max_l], max_l, protected)
            c = _collapse_short(bm, min_l, protected) if collapse else 0
            splits, collapses = splits + k, collapses + c
            if len(bm.verts) > cap:
                raise MifOpError("the fill passed maxVertices %d (at %d) on pass %d. %s" % (cap, len(bm.verts), passes,
                                                                                            tail))
            if not k and not c:
                break
        bm.normal_update()
        over_after = sum(1 for e in bm.edges if e.calc_length() > max_l * (1 + 1e-6))
        if dry:
            lengths = [e.calc_length() * s for e in bm.edges]
            after = {"vertices": len(bm.verts), "faces": len(bm.faces), "edgeLength": _edge_stats(lengths)}
        else:
            bm.to_mesh(me)
    finally:
        bm.free()
    if not dry:
        me.update()
        lengths = _world_edge_lengths(obj)
        after = {"vertices": len(me.vertices), "faces": len(me.polygons), "edgeLength": _edge_stats(lengths)}
        over_after = sum(1 for x in lengths if x > detail * (1 + 1e-6))
    under_after = sum(1 for x in lengths if x < detail * ratio * (1 - 1e-6)) if collapse else None
    out = {"object": obj.name, "detailSize": detail, "collapse": collapse,
           "collapseRatio": ratio if collapse else None, "useMask": use_mask, "maskFound": lay is not None,
           "dryRun": dry, "trianglesMadeFrom": triangulated, "passes": passes, "splits": splits,
           "collapses": collapses, "before": before, "after": after, "edgesOverDetail": over_after,
           "edgesUnderCollapse": under_after, "converged": passes < passes_max or (not over_after)}
    if over_after:
        out["note"] = ("%d edge(s) are still over detailSize: masked edges are left, and maxPasses ran out first - "
                       "raise it" % over_after) if lay is not None else ("%d edge(s) are still over detailSize after "
                                                                          "%d passes - raise maxPasses"
                                                                          % (over_after, passes))
    if dry:
        out["note"] = (out.get("note", "") + "; " if out.get("note") else "") + "dryRun: nothing was written"
    else:
        out.update(shared_data_note(obj))
    return out


# --------------------------------------------------------------------------------------------------- line project
def op_sculpt_line_project(params):
    """Flatten every vertex on one side of a plane onto it - Blender's Line Project gesture, the plane given in world
    space instead of drawn as a line across the view.

    params:
      object (str)        a mesh in object mode
      point [x, y, z]     a point on the plane, world (required)
      normal [x, y, z]    the plane's normal, world (required)
      side                POSITIVE (default: the vertices in front of the plane, the way normal points) or NEGATIVE
      useMask (bool)      default true: each move is scaled by 1 - the sculpt mask, so a masked vertex stays
      vertexGroup (str)   scale each move by the vertex's weight in this group (0 outside it)
      dryRun (bool)       measure and write nothing
    Hidden vertices (hide_mesh_elements) are not moved, as in sculpt mode. Refused: shape keys, a zero normal, no vertex
    on that side.
    Reply: verticesOnSide, verticesMoved, maxMove and maxDistanceAfter (the largest distance still on that side, world),
    read back off the mesh.
    """
    reject_unknown(params, SCULPT_LINE_PROJECT_PARAMS, "sculpt_line_project")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    pts = {}
    for key in ("point", "normal"):
        raw = params.get(key)
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise MifOpError("%s is [x, y, z] in world units (required), got %r. %s" % (key, raw, tail))
        pts[key] = Vector(finite_floats(list(raw), key))
    if pts["normal"].length < 1e-12:
        raise MifOpError("normal [0, 0, 0] has no direction. %s" % tail)
    n = pts["normal"].normalized()
    side = str(take(params, "side", default="POSITIVE", kind=str)).strip().upper()
    if side not in ("POSITIVE", "NEGATIVE"):
        raise MifOpError("side is POSITIVE or NEGATIVE, got %r. %s" % (side, tail))
    use_mask = take_bool(params, "useMask", default=True)
    group = take(params, "vertexGroup", default=None, kind=str)
    dry = take_bool(params, "dryRun", default=False)
    if group is not None and obj.vertex_groups.get(group) is None:
        raise MifOpError("'%s' has no vertex group %r (it has %s). %s"
                         % (obj.name, group, [g.name for g in obj.vertex_groups] or "none", tail))
    if not dry:
        require_editable(obj, "project")
        if me.shape_keys is not None:
            raise MifOpError("'%s' has shape keys, and the projection moves the base mesh under them. %s"
                             % (obj.name, tail))
    sign = 1.0 if side == "POSITIVE" else -1.0
    mw = obj.matrix_world
    inv = mw.inverted_safe()
    nv = len(me.vertices)
    weight = [1.0] * nv
    if use_mask:
        from .ops_sculpt import _mask_read          # noqa: PLC0415 - the mask's two storages, read in one place
        mask, _where = _mask_read(me)
        weight = [w * (1.0 - min(1.0, max(0.0, m))) for w, m in zip(weight, mask)]
    if group is not None:
        gi = obj.vertex_groups[group].index
        gw = [0.0] * nv
        for v in me.vertices:
            for ge in v.groups:
                if ge.group == gi:
                    gw[v.index] = float(ge.weight)
        weight = [w * g for w, g in zip(weight, gw)]
    world = [mw @ v.co for v in me.vertices]
    dist = [sign * n.dot(p - pts["point"]) for p in world]
    on_side = [i for i in range(nv) if dist[i] > 1e-9 and not me.vertices[i].hide]
    if not on_side:
        raise MifOpError("no visible vertex of '%s' lies on the %s side of the plane through %s. %s"
                         % (obj.name, side, [round(x, 6) for x in pts["point"]], tail))
    moving = [i for i in on_side if weight[i] > 0.0]
    new = {i: world[i] - n * (sign * dist[i] * weight[i]) for i in moving}
    out = {"object": obj.name, "point": [round(x, 6) for x in pts["point"]], "normal": [round(x, 6) for x in n],
           "side": side, "useMask": use_mask, "vertexGroup": group, "dryRun": dry, "verticesOnSide": len(on_side),
           "verticesHeld": len(on_side) - len(moving)}
    if not dry and moving:
        flat = array.array("f", [0.0]) * (3 * nv)
        me.vertices.foreach_get("co", flat)
        for i in moving:
            lc = inv @ new[i]
            flat[3 * i:3 * i + 3] = array.array("f", (lc.x, lc.y, lc.z))
        me.vertices.foreach_set("co", flat)
        me.update()
        back = {i: mw @ me.vertices[i].co for i in on_side}
    else:
        back = {i: new.get(i, world[i]) for i in on_side}
    moves = [(back[i] - world[i]).length for i in on_side]
    after = [sign * n.dot(back[i] - pts["point"]) for i in on_side]
    out.update(verticesMoved=sum(1 for m in moves if m > 1e-9), maxMove=round(max(moves), 6),
               maxDistanceAfter=round(max(0.0, max(after)), 6))
    if dry:
        out["note"] = "dryRun: nothing was written"
    else:
        out.update(shared_data_note(obj))
    return out


# ------------------------------------------------------------------------------------------------- brush settings
_DIRECTIONS = ("ADD", "SUBTRACT")
_FALLOFFS = ("SMOOTH", "SMOOTHER", "SPHERE", "ROOT", "SHARP", "LIN", "POW4", "INVSQUARE", "CONSTANT")
_DETAIL_TYPES = ("RELATIVE", "CONSTANT", "BRUSH", "MANUAL")
_DETAIL_REFINES = ("SUBDIVIDE", "COLLAPSE", "SUBDIVIDE_COLLAPSE")
_ESSENTIALS = "brushes/essentials_brushes-mesh_sculpt.blend/Brush/"


def _brush_api():
    """This build's spellings: (assets, diameter, type field, falloff field, world-size field)."""
    rna = bpy.types.Brush.bl_rna.properties
    return {"assets": bool(bpy.types.Paint.bl_rna.properties["brush"].is_readonly),
            "diameter": "unprojected_size" in rna,
            "typeField": "sculpt_brush_type" if "sculpt_brush_type" in rna else "sculpt_tool",
            "falloffField": "curve_distance_falloff_preset" if "curve_distance_falloff_preset" in rna
            else "curve_preset",
            "worldField": "unprojected_size" if "unprojected_size" in rna else "unprojected_radius"}


def _unified(ts, sculpt):
    ups = getattr(sculpt, "unified_paint_settings", None)
    return ups if ups is not None else ts.unified_paint_settings


def _available_brushes(api):
    if not api["assets"]:
        return sorted(b.name for b in bpy.data.brushes if getattr(b, "use_paint_sculpt", False))
    import os                                            # noqa: PLC0415
    lib = os.path.join(bpy.utils.system_resource("DATAFILES"), "assets", "brushes",
                       "essentials_brushes-mesh_sculpt.blend")
    if not os.path.isfile(lib):
        return []
    with bpy.data.libraries.load(lib, assets_only=True) as (src, _dst):
        return sorted(src.brushes)


def _brush_reply(ts, sculpt, api):
    b = sculpt.brush
    ups = _unified(ts, sculpt)
    k = 0.5 if api["diameter"] else 1.0
    size_src = ups if ups.use_unified_size else b
    str_src = ups if ups.use_unified_strength else b
    lib = getattr(b, "library", None)
    return {"brush": b.name, "type": getattr(b, api["typeField"], None),
            "from": ("asset library %s" % lib.name) if lib is not None else "this file",
            "radius": round(size_src.size * k, 4), "radiusWorld": round(getattr(size_src, api["worldField"]) * k, 6),
            "radiusUnit": b.use_locked_size, "unifiedSize": bool(ups.use_unified_size),
            "strength": round(str_src.strength, 6), "unifiedStrength": bool(ups.use_unified_strength),
            "direction": b.direction, "autosmooth": round(b.auto_smooth_factor, 6), "hardness": round(b.hardness, 6),
            "normalRadius": round(b.normal_radius_factor, 6), "frontFaceOnly": bool(b.use_frontface),
            "falloff": getattr(b, api["falloffField"], None),
            "blenderFields": {"size": "%s (%s in pixels)" % ("size", "diameter" if api["diameter"] else "radius"),
                              "world": api["worldField"], "type": api["typeField"], "falloff": api["falloffField"],
                              "unified": "Sculpt.unified_paint_settings" if getattr(sculpt, "unified_paint_settings",
                                                                                     None) is not None
                              else "ToolSettings.unified_paint_settings"}}


def _detail_reply(sculpt):
    return {"type": sculpt.detail_type_method, "size": round(sculpt.detail_size, 6),
            "resolution": round(sculpt.constant_detail_resolution, 6), "percent": round(sculpt.detail_percent, 6),
            "refine": sculpt.detail_refine_method}


def op_sculpt_brush_settings(params):
    """Read or set Blender's own sculpt brush - the one used in the viewport - and its dynamic-topology detail: which
    brush, radius (pixels or world), strength, direction, autosmooth, hardness, normal radius, front faces only, falloff.

    params (none: read only):
      brush (str)          choose this brush by name (the reply's available lists them): a datablock on 3.6-4.2, an
                           essentials asset activated with brush.asset_activate on 4.3+ (refused on 4.4, where the call
                           answers CANCELLED headless)
      object (str)         a mesh the settings are made on in sculpt mode, entered and left (nothing else is done to
                           it): on 4.3+ no sculpt brush exists until sculpt mode is entered once, and direction and a
                           brush asset answer only in sculpt mode. Not needed when the active object is in sculpt mode
      radius (float)       the brush RADIUS in pixels on every build (written as the diameter on 5.0+, whose size is one)
      radiusWorld (float)  the radius in world units, used when radiusUnit is SCENE
      radiusUnit           VIEW (pixels) or SCENE (world units) - Blender's use_locked_size
      strength (0-10), direction ADD | SUBTRACT, autosmooth (0-1), hardness (0-1), normalRadius (0-2),
      frontFaceOnly (bool), falloff SMOOTH | SMOOTHER | SPHERE | ROOT | SHARP | LIN | POW4 | INVSQUARE | CONSTANT
      unifiedSize, unifiedStrength (bool)   share size / strength across brushes; radius and strength go to whichever
                           holds them (the unified settings when on)
      detail {type RELATIVE | CONSTANT | BRUSH | MANUAL, size (pixels), resolution (CONSTANT, per unit), percent,
              refine SUBDIVIDE | COLLAPSE | SUBDIVIDE_COLLAPSE}   the dynamic-topology detail settings
    These are interactive settings: sculpt_stroke's mesh-space brushes do not read them. Every value is read back.
    Reply: before and after blocks (brush, type, radius, radiusWorld, strength, ... and detail), changed, available
    (on a brush change or a refusal naming one).
    """
    reject_unknown(params, SCULPT_BRUSH_SETTINGS_PARAMS, "sculpt_brush_settings")
    tail = "NOTHING was changed."
    obj = None
    if params.get("object") is not None:
        obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    api = _brush_api()
    ts = bpy.context.scene.tool_settings
    want = {}
    for key, lo, hi in (("radius", 1.0, 5000.0), ("radiusWorld", 0.0005, 1.0e6), ("strength", 0.0, 10.0),
                        ("autosmooth", 0.0, 1.0), ("hardness", 0.0, 1.0), ("normalRadius", 0.0, 2.0)):
        v = take_float(params, key, default=None)
        if v is not None:
            if not lo <= v <= hi:
                raise MifOpError("%s is %g-%g, got %r. %s" % (key, lo, hi, v, tail))
            want[key] = v
    for key, allowed in (("radiusUnit", ("VIEW", "SCENE")), ("direction", _DIRECTIONS), ("falloff", _FALLOFFS)):
        v = take(params, key, default=None, kind=str)
        if v is not None:
            v = v.strip().upper()
            if v not in allowed:
                raise MifOpError("%s is one of %s, got %r. %s" % (key, ", ".join(allowed), v, tail))
            want[key] = v
    for key in ("frontFaceOnly", "unifiedSize", "unifiedStrength"):
        if params.get(key) is not None:
            want[key] = take_bool(params, key)
    detail = params.get("detail")
    dwant = {}
    if detail is not None:
        if not isinstance(detail, dict) or not detail:
            raise MifOpError("detail is {type, size, resolution, percent, refine}, got %r. %s" % (detail, tail))
        bad = sorted(k for k in detail if k not in DETAIL_KEYS)
        if bad:
            raise MifOpError("detail takes %s, not %s. %s" % (", ".join(DETAIL_KEYS), ", ".join(bad), tail))
        for key, allowed in (("type", _DETAIL_TYPES), ("refine", _DETAIL_REFINES)):
            v = detail.get(key)
            if v is not None:
                if not isinstance(v, str) or v.strip().upper() not in allowed:
                    raise MifOpError("detail.%s is one of %s, got %r. %s" % (key, ", ".join(allowed), v, tail))
                dwant[key] = v.strip().upper()
        for key, lo, hi in (("size", 0.5, 40.0), ("resolution", 0.0001, 10000.0), ("percent", 0.5, 100.0)):
            v = detail.get(key)
            if v is not None:
                v = take_float(detail, key)
                if not lo <= v <= hi:
                    raise MifOpError("detail.%s is %g-%g, got %r. %s" % (key, lo, hi, v, tail))
                dwant[key] = v
    name = take(params, "brush", default=None, kind=str)
    available = None
    if name is not None:
        available = _available_brushes(api)
        if name not in available:
            raise MifOpError("no sculpt brush named %r on this Blender (%s); it has %s. %s"
                             % (name, bpy.app.version_string, ", ".join(available) or "none", tail))
        if api["assets"] and tuple(bpy.app.version[:2]) == (4, 4):
            raise MifOpError("choosing a brush on Blender 4.4 is brush.asset_activate, which answers CANCELLED headless "
                             "on 4.4.0 ('Asset loading is unfinished'); 5.0 and later run it. The other settings work "
                             "on the brush already active. %s" % tail)
    in_sculpt = bpy.context.mode == "SCULPT"
    needs_mode = "direction" in want or (name is not None and api["assets"])
    if needs_mode and not in_sculpt and obj is None:
        raise MifOpError("%s answers only in sculpt mode (Blender lists a brush's directions, and activates a brush "
                         "asset, for the mode it is in), and nothing is in sculpt mode: pass object (a mesh) and the "
                         "settings are made in sculpt mode on it. %s"
                         % ("direction" if "direction" in want else "choosing a brush", tail))
    sculpt = ts.sculpt
    session = None
    if obj is not None and not in_sculpt:
        require_editable(obj, "enter sculpt mode on")
        session = (bpy.context.view_layer.objects.active, obj.mode)
        bpy.context.view_layer.objects.active = obj
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.mode_set(mode="SCULPT")
        tail = ("No brush setting was changed; sculpt mode was entered and left on '%s' (on 4.3+ that makes the brush)."
                % obj.name)
    made = session is not None and (sculpt is None or sculpt.brush is None)
    try:
        sculpt = ts.sculpt
        if sculpt is None or sculpt.brush is None:
            if session is None:
                raise MifOpError("this Blender (%s) has no sculpt brush yet - from 4.3 Blender makes it the first time "
                                 "sculpt mode is entered. Pass object (a mesh) and it is entered and left on it. %s"
                                 % (bpy.app.version_string, tail))
            raise MifOpError("sculpt mode on '%s' made no sculpt brush on this Blender (%s). %s"
                             % (obj.name, bpy.app.version_string, tail))
        before = dict(_brush_reply(ts, sculpt, api), detail=_detail_reply(sculpt))
        if name is not None and name != sculpt.brush.name:
            if api["assets"]:
                r = bpy.ops.brush.asset_activate(asset_library_type="ESSENTIALS",
                                                 relative_asset_identifier=_ESSENTIALS + name)
                if "FINISHED" not in r or sculpt.brush is None or sculpt.brush.name != name:
                    raise MifOpError("brush.asset_activate(%s) answered %s and the active brush is %s. %s"
                                     % (name, sorted(r), sculpt.brush.name if sculpt.brush else None, tail))
            else:
                sculpt.brush = bpy.data.brushes[name]
        b = sculpt.brush
        ups = _unified(ts, sculpt)
        if "unifiedSize" in want:
            ups.use_unified_size = want["unifiedSize"]
        if "unifiedStrength" in want:
            ups.use_unified_strength = want["unifiedStrength"]
        k = 2.0 if api["diameter"] else 1.0
        size_dst = ups if ups.use_unified_size else b
        if "radius" in want:
            size_dst.size = int(round(want["radius"] * k))
        if "radiusWorld" in want:
            setattr(size_dst, api["worldField"], want["radiusWorld"] * k)
        if "radiusUnit" in want:
            b.use_locked_size = want["radiusUnit"]
            if hasattr(ups, "use_locked_size"):
                ups.use_locked_size = want["radiusUnit"]
        if "strength" in want:
            (ups if ups.use_unified_strength else b).strength = want["strength"]
        for key, attr in (("direction", "direction"), ("autosmooth", "auto_smooth_factor"), ("hardness", "hardness"),
                          ("normalRadius", "normal_radius_factor"), ("frontFaceOnly", "use_frontface"),
                          ("falloff", api["falloffField"])):
            if key in want:
                setattr(b, attr, want[key])
        for key, attr in (("type", "detail_type_method"), ("size", "detail_size"),
                          ("resolution", "constant_detail_resolution"), ("percent", "detail_percent"),
                          ("refine", "detail_refine_method")):
            if key in dwant:
                setattr(sculpt, attr, dwant[key])
        after = dict(_brush_reply(ts, sculpt, api), detail=_detail_reply(sculpt))
    finally:
        if session is not None:
            with bpy.context.temp_override(object=obj, active_object=obj):
                bpy.ops.object.mode_set(mode=session[1] if session[1] in ("OBJECT", "EDIT") else "OBJECT")
            bpy.context.view_layer.objects.active = session[0]
    changed = sorted(k2 for k2 in after if after[k2] != before[k2] and k2 != "blenderFields")
    out = {"before": before, "after": after, "changed": changed, "madeBySculptMode": made,
           "blenderVersion": bpy.app.version_string,
           "note": "Blender's interactive sculpt brush - sculpt_stroke's mesh-space brushes do not read these"}
    if available is not None:
        out["available"] = available
    wrong = []
    for key in ("radius", "radiusWorld", "strength", "autosmooth", "hardness", "normalRadius"):
        if key in want and abs(after[key] - want[key]) > max(0.51 if key == "radius" else 1e-4, 1e-4 * want[key]):
            wrong.append(key)
    for key in ("direction", "falloff", "radiusUnit", "frontFaceOnly", "unifiedSize", "unifiedStrength"):
        if key in want and after[key] != want[key]:
            wrong.append(key)
    for key in dwant:
        got = after["detail"][key]
        if (isinstance(got, float) and abs(got - dwant[key]) > 1e-4 * max(1.0, dwant[key])) or (
                not isinstance(got, float) and got != dwant[key]):
            wrong.append("detail." + key)
    out["readBack"] = not wrong
    if wrong:
        out["notAsAsked"] = wrong
    return out


OPS = {
    "sculpt_detail_flood_fill": op_sculpt_detail_flood_fill,
    "sculpt_line_project": op_sculpt_line_project,
    "sculpt_brush_settings": op_sculpt_brush_settings,
}
