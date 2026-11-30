"""UV projections and UV audits: cylinder, sphere, camera and reset projections for uv_unwrap; a symmetric mesh's UVs
copied across its mirror plane; islands aligned and distributed; islands outside a tile found and wrapped back in; UVs
snapped to a texel grid; pins set and cleared; overlaps measured by exact triangle clipping; each face's stretch written
as a face attribute; UDIM tiles reported and islands assigned to them.

WHAT THIS IS FOR. uv_unwrap's solvers cut and flatten; a can, a bottle, a planet, a decal shot from a camera or a trim
sheet of one-tile faces wants a PROJECTION - every corner's UV a function of where it is. A mirrored character wants one
half's layout on the other half, not a second set of islands. A tidy atlas wants islands lined up on an edge or spread
evenly, and a layout that drifted off the 0-1 tile wants each island moved back by whole tiles.

UNITS. UVs are in tile units (0-1 is one tile). The projections read the mesh's own LOCAL coordinates (the object's
axes, its scale not applied), except CAMERA, which reads world positions through the camera. CYLINDER's v is in
circumferences of the mean radius, so texels are square at that radius; SPHERE is equirectangular (u around, v pole to
pole), so its texels are twice as wide as tall at the equator - the layout an equirectangular map is painted for.

THE DATA PATH. Every write goes straight to mesh.uv_layers[...].data with foreach_set in OBJECT mode - no uv.*
operator, so no UV-editor context is needed on any build (the uv.cylinder_project, sphere_project and project_from_view
operators read the 3D view's orientation, which a headless Blender does not have). Every reply's figures are read back
off the layer after the write, never off the array that was written.

PINS are Blender's pin_uv per corner, written through bmesh (the mesh's own pin attribute is made lazily from 3.5 on).
OVERLAP AREA is the area two UV triangles share, clipped exactly; a pair that touches along an edge shares none.

ISLANDS are uv_info's: faces joined across an edge when they share a UV corner (ops_mesh._uv_islands), so an island
index here is the one uv_info islands:true lists.
"""
from __future__ import annotations

import array
import math

import bpy
from mathutils import Vector

from .ops_common import (MifOpError, finite_float, finite_floats, finite_int, get_object, reject_unknown, require_editable,
                         shared_data_note, take, take_bool, take_float, take_int)
from .ops_uv import (_chosen_islands, _island_box, _island_loops, _measure, _read_uvs, _texture_size, _uv_layer_name,
                     _write_uvs)

_EPS = 1e-6
_AXES = ("X", "Y", "Z")


def _object_mode(obj):
    """Leave edit mode before a write: an edit-mode bmesh overwrites mesh.uv_layers on the way out."""
    if obj.mode != "OBJECT" and bpy.context.object is not None:
        bpy.ops.object.mode_set(mode="OBJECT")


def _signed_uv_area(buf, start, count):
    acc = 0.0
    for k in range(count):
        a, b = start + k, start + (k + 1) % count
        acc += buf[2 * a] * buf[2 * b + 1] - buf[2 * b] * buf[2 * a + 1]
    return acc * 0.5


def _r(x, n=6):
    return round(float(x), n)


# ============================================================================== projections, run by uv_unwrap
PROJECTION_METHODS = ("CYLINDER", "SPHERE", "CAMERA", "RESET")
PROJECTION_KEYS = ("axis", "center", "camera", "scaleToBounds")
_PROJECTION_ALLOWED = {"CYLINDER": ("axis", "center", "scaleToBounds"), "SPHERE": ("axis", "center", "scaleToBounds"),
                       "CAMERA": ("camera", "scaleToBounds"), "RESET": ()}


def projection_spec(raw, method, obj):
    """uv_unwrap's projection {axis, center, camera, scaleToBounds}, checked before anything is written, or None for a
    method that is not a projection (refused if one was given)."""
    tail = "NOTHING was changed."
    if method not in PROJECTION_METHODS:
        if raw is not None:
            raise MifOpError("projection is read only with method CYLINDER, SPHERE, CAMERA or RESET, and method %s "
                             "would ignore it. %s" % (method, tail))
        return None
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise MifOpError("projection is {axis, center, camera, scaleToBounds}, got %r. %s" % (raw, tail))
    unknown = sorted(set(raw) - set(PROJECTION_KEYS))
    if unknown:
        raise MifOpError("projection does not take %s - it takes %s. %s"
                         % (", ".join(unknown), ", ".join(PROJECTION_KEYS), tail))
    allowed = _PROJECTION_ALLOWED[method]
    extra = [k for k in PROJECTION_KEYS if raw.get(k) is not None and k not in allowed]
    if extra:
        raise MifOpError("projection %s %s not read by method %s (it takes %s). %s"
                         % (", ".join(extra), "is" if len(extra) == 1 else "are", method,
                            ", ".join(allowed) or "nothing", tail))
    spec = {"method": method}
    if method in ("CYLINDER", "SPHERE"):
        axis = str(raw.get("axis", "Z")).upper() if isinstance(raw.get("axis", "Z"), str) else None
        if axis not in _AXES:
            raise MifOpError("projection.axis is X, Y or Z (the object's own axis the %s turns about), got %r. %s"
                             % (method.lower(), raw.get("axis"), tail))
        spec["axis"] = axis
        if raw.get("center") is not None:
            c = raw["center"]
            if not isinstance(c, (list, tuple)) or len(c) != 3 or any(isinstance(x, bool) for x in c):
                raise MifOpError("projection.center is [x, y, z] in the object's local coordinates, got %r. %s"
                                 % (c, tail))
            spec["center"] = Vector(finite_floats(list(c), "projection.center"))
            spec["centerFrom"] = "given"
        else:
            bb = [Vector(v) for v in obj.bound_box]
            spec["center"] = sum(bb, Vector()) / 8.0
            spec["centerFrom"] = "the object's bounding-box centre"
    if method == "CAMERA":
        name = raw.get("camera")
        if name is not None and not isinstance(name, str):
            raise MifOpError("projection.camera is a camera object's name, got %r. %s" % (name, tail))
        cam = bpy.data.objects.get(name) if name else bpy.context.scene.camera
        if cam is None:
            raise MifOpError(("no object named %r" % name if name else "the scene has no camera")
                             + " - CAMERA projects through a camera; pass projection.camera. %s" % tail)
        if cam.type != "CAMERA":
            raise MifOpError("'%s' is a %s, not a camera. %s" % (cam.name, cam.type, tail))
        spec["camera"] = cam
    stb = raw.get("scaleToBounds", False)
    if not isinstance(stb, bool):
        raise MifOpError("projection.scaleToBounds is true or false, got %r. %s" % (stb, tail))
    spec["scaleToBounds"] = stb
    return spec


def _frame(p, axis):
    """(x, y, h): a local point in the frame whose third axis is `axis` - a cyclic swap, so it stays right-handed."""
    if axis == "Z":
        return p.x, p.y, p.z
    if axis == "X":
        return p.y, p.z, p.x
    return p.z, p.x, p.y


def project(obj, mesh, layer_name, spec):
    """Write the projection into one UV layer (object mode, no operator) and measure it off the layer."""
    method = spec["method"]
    n_loops = len(mesh.loops)
    lv = array.array("i", [0]) * n_loops
    mesh.loops.foreach_get("vertex_index", lv)
    nv = len(mesh.vertices)
    co = array.array("f", [0.0]) * (3 * nv)
    mesh.vertices.foreach_get("co", co)
    pts = [Vector((co[3 * i], co[3 * i + 1], co[3 * i + 2])) for i in range(nv)]
    uv = array.array("f", [0.0]) * (2 * n_loops)
    out = {"method": method}
    wrapped = pole_loops = behind = 0
    if method == "RESET":
        # Blender's Reset (uv.reset): a triangle on (0,0) (1,0) (1,1), a quad on the tile's four corners; an n-gon on
        # a circle of diameter 1 about the tile's centre, counter-clockwise from (1, 0.5) - a design choice, so no face
        # reads mirrored
        for p in mesh.polygons:
            s, k = p.loop_start, p.loop_total
            if k == 3:
                corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))
            elif k == 4:
                corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
            else:
                corners = [(0.5 + 0.5 * math.cos(2.0 * math.pi * i / k), 0.5 + 0.5 * math.sin(2.0 * math.pi * i / k))
                           for i in range(k)]
            for j, (u, v) in enumerate(corners):
                uv[2 * (s + j)], uv[2 * (s + j) + 1] = u, v
    elif method in ("CYLINDER", "SPHERE"):
        c = spec["center"]
        fr = [_frame(p - c, spec["axis"]) for p in pts]
        radial = [math.hypot(x, y) for x, y, _h in fr]
        size = max([abs(v) for f in fr for v in f] or [1.0]) or 1.0
        pole_eps = 1e-6 * size
        on_axis = [r <= pole_eps for r in radial]
        if method == "CYLINDER":
            off = [r for r in radial if r > pole_eps]
            if not off:
                raise MifOpError("every vertex of '%s' lies on the %s axis through the centre - a cylinder has no "
                                 "angle to read there. NOTHING was changed." % (obj.name, spec["axis"]))
            radius = sum(off) / len(off)
            hmin = min(h for _x, _y, h in fr)
            vert_uv = [((math.atan2(y, x) + math.pi) / (2.0 * math.pi), (h - hmin) / (2.0 * math.pi * radius))
                       for x, y, h in fr]
            out["radius"] = _r(radius)
        else:
            vert_uv = [((math.atan2(y, x) + math.pi) / (2.0 * math.pi), math.atan2(h, r) / math.pi + 0.5)
                       for (x, y, h), r in zip(fr, radial)]
        for p in mesh.polygons:
            s, k = p.loop_start, p.loop_total
            us = [vert_uv[lv[s + j]][0] for j in range(k)]
            vs = [vert_uv[lv[s + j]][1] for j in range(k)]
            real = [us[j] for j in range(k) if not on_axis[lv[s + j]]]
            # THE SEAM: a face across u = 0/1 reads its corners near 1 and near 0; the low ones move up a tile so the
            # face is not stretched back across the whole layout
            if real and max(real) - min(real) > 0.5:
                us = [u + 1.0 if u < 0.5 else u for u in us]
                wrapped += 1
            # A POLE (a corner on the axis) has no angle of its own: it takes the mean u of the face's other corners
            if any(on_axis[lv[s + j]] for j in range(k)):
                others = [us[j] for j in range(k) if not on_axis[lv[s + j]]]
                mean = sum(others) / len(others) if others else 0.5
                for j in range(k):
                    if on_axis[lv[s + j]]:
                        us[j] = mean
                        pole_loops += 1
            for j in range(k):
                uv[2 * (s + j)], uv[2 * (s + j) + 1] = us[j], vs[j]
        out.update(axis=spec["axis"], center=[_r(x) for x in spec["center"]], centerFrom=spec["centerFrom"],
                   facesAcrossSeam=wrapped, poleLoops=pole_loops)
    else:
        from bpy_extras.object_utils import world_to_camera_view   # noqa: PLC0415
        scene = bpy.context.scene
        cam = spec["camera"]
        mw = obj.matrix_world
        view = [world_to_camera_view(scene, cam, mw @ p) for p in pts]
        outside = 0
        for p in mesh.polygons:
            s, k = p.loop_start, p.loop_total
            vs_ = [view[lv[s + j]] for j in range(k)]
            if any(q.z <= 0.0 for q in vs_):
                behind += 1
            if any(not (-_EPS <= q.x <= 1.0 + _EPS and -_EPS <= q.y <= 1.0 + _EPS) for q in vs_):
                outside += 1
            for j, q in enumerate(vs_):
                uv[2 * (s + j)], uv[2 * (s + j) + 1] = q.x, q.y
        rx, ry = scene.render.resolution_x * scene.render.pixel_aspect_x, \
            scene.render.resolution_y * scene.render.pixel_aspect_y
        out.update(camera=cam.name, frameAspect=_r(rx / ry if ry else 0.0, 4), facesBehindCamera=behind,
                   facesOutsideFrame=outside)
    if spec.get("scaleToBounds"):
        us, vs = uv[0::2], uv[1::2]
        u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
        su = 1.0 / (u1 - u0) if u1 - u0 > _EPS else 1.0
        sv = 1.0 / (v1 - v0) if v1 - v0 > _EPS else 1.0
        for i in range(n_loops):
            uv[2 * i] = (uv[2 * i] - u0) * su
            uv[2 * i + 1] = (uv[2 * i + 1] - v0) * sv
        out["scaledToBounds"] = [_r(su), _r(sv)]
    layer = mesh.uv_layers[layer_name]
    layer.data.foreach_set("uv", uv)
    mesh.update()
    back = array.array("f", [0.0]) * (2 * n_loops)
    layer.data.foreach_get("uv", back)
    mirrored = 0
    for p in mesh.polygons:
        if p.area > 1e-12 and _signed_uv_area(back, p.loop_start, p.loop_total) < 0.0:
            mirrored += 1
    us, vs = back[0::2], back[1::2]
    out.update(faces=len(mesh.polygons), facesMirrored=mirrored,
               bounds={"min": [_r(min(us)), _r(min(vs))], "max": [_r(max(us)), _r(max(vs))]} if n_loops else None,
               maxWriteError=_r(max([abs(a - b) for a, b in zip(uv, back)] or [0.0]), 9))
    return out


# ============================================================================================ uv_mirror_islands
UV_MIRROR_ISLANDS_PARAMS = ("object", "name", "uvLayer", "layer", "axis", "direction", "tolerance", "offset")


def op_uv_mirror_islands(params):
    """Copy a symmetric mesh's UVs from one half onto the mirror half, face by mirrored face (Blender's Copy Mirrored
    UV Coords, uv.copy_mirrored_uv).

    params:
      object (str), uvLayer (str, default the active one)
      axis X (default) | Y | Z      the object's own axis the mesh is mirrored across, at 0 in local coordinates
      direction POSITIVE (default: the + half's UVs are copied onto the - half) | NEGATIVE
      tolerance (local units)       how far a vertex may sit from its mirror point and still match, default 1e-5 x the
                                    bounding box's diagonal (a design choice: an exact mirror matches at any tolerance)
      offset [du, dv]               added to every copied UV, default [0, 0] - the halves STACK on the same texels (one
                                    texture paints both sides); [1, 0] puts the copy one tile over, so a baker that
                                    reads only 0-1 sees one half
    A face on the target half is copied from the face whose vertices are its own mirrored; a face that crosses the
    plane (its centre on it) keeps its UVs. Reply: facesCopied, facesOnPlane, facesUnmatched (no mirror face - the mesh
    is not symmetric there) with the first indices, loopsWritten, maxCopyError (each copied loop read back against its
    source plus offset), islandsBefore / islandsAfter, facesMirroredAfter (UV winding reversed - a mirrored copy
    always is).
    """
    reject_unknown(params, UV_MIRROR_ISLANDS_PARAMS, "uv_mirror_islands")
    what = "changed"
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "copy the mirrored UVs of")
    me = obj.data
    name = _uv_layer_name(obj, params, what)
    axis = str(take(params, "axis", default="X", kind=str)).upper()
    if axis not in _AXES:
        raise MifOpError("axis is X, Y or Z (the object's own axis the mesh is mirrored across), got %r. %s"
                         % (params.get("axis"), tail))
    direction = str(take(params, "direction", default="POSITIVE", kind=str)).upper()
    if direction not in ("POSITIVE", "NEGATIVE"):
        raise MifOpError("direction is POSITIVE (the + half is copied onto the - half) or NEGATIVE, got %r. %s"
                         % (params.get("direction"), tail))
    bb = [Vector(v) for v in obj.bound_box]
    diag = (bb[6] - bb[0]).length
    tol = take_float(params, "tolerance", default=None)
    if tol is None:
        tol = max(1e-7, 1e-5 * diag)
    elif not tol > 0.0:
        raise MifOpError("tolerance is a distance above 0 in local units, got %r. %s" % (tol, tail))
    off_raw = params.get("offset")
    if off_raw is None:
        off = (0.0, 0.0)
    elif isinstance(off_raw, (list, tuple)) and len(off_raw) == 2 and not any(isinstance(x, bool) for x in off_raw):
        off = tuple(finite_floats(list(off_raw), "offset"))
    else:
        raise MifOpError("offset is [du, dv], got %r. %s" % (off_raw, tail))
    if not me.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    ax = _AXES.index(axis)
    sign = 1.0 if direction == "POSITIVE" else -1.0
    from mathutils.kdtree import KDTree                             # noqa: PLC0415
    nv = len(me.vertices)
    kd = KDTree(nv)
    for v in me.vertices:
        kd.insert(v.co, v.index)
    kd.balance()
    mirror = {}
    for v in me.vertices:
        m = v.co.copy()
        m[ax] = -m[ax]
        hit, idx, dist = kd.find(m)
        if hit is not None and dist <= tol:
            mirror[v.index] = idx
    by_verts = {frozenset(p.vertices): p.index for p in me.polygons}
    buf = _read_uvs(me, name)
    new = array.array("f", buf)
    copied, on_plane, unmatched, pairs = 0, 0, [], []
    for p in me.polygons:
        side = p.center[ax] * sign
        if abs(p.center[ax]) <= tol:
            on_plane += 1
            continue
        if side > 0.0:
            continue                                                   # a source face
        mv = [mirror.get(i) for i in p.vertices]
        src = by_verts.get(frozenset(mv)) if None not in mv else None
        if src is None or src == p.index:
            unmatched.append(p.index)
            continue
        sp = me.polygons[src]
        loop_of = {me.loops[li].vertex_index: li for li in sp.loop_indices}
        for li in p.loop_indices:
            s_li = loop_of[mirror[me.loops[li].vertex_index]]
            new[2 * li] = buf[2 * s_li] + off[0]
            new[2 * li + 1] = buf[2 * s_li + 1] + off[1]
            pairs.append((li, s_li))
        copied += 1
    if not copied:
        raise MifOpError("no face of '%s' on the %s side of %s = 0 has a mirror face within tolerance %g (%d unmatched, "
                         "%d on the plane) - the mesh is not symmetric across that axis. %s"
                         % (obj.name, "-" if sign > 0 else "+", axis, tol, len(unmatched), on_plane, tail))
    islands_before = _measure(obj, name, set(), 1, 1)[1]
    _object_mode(obj)
    _write_uvs(me, name, new)
    back = _read_uvs(me, name)
    err = max(max(abs(back[2 * li] - (back[2 * s] + off[0])), abs(back[2 * li + 1] - (back[2 * s + 1] + off[1])))
              for li, s in pairs)
    mirrored = sum(1 for p in me.polygons if p.area > 1e-12 and _signed_uv_area(back, p.loop_start, p.loop_total) < 0)
    out = {"object": obj.name, "layer": name, "axis": axis, "direction": direction, "tolerance": _r(tol, 9),
           "offset": [off[0], off[1]], "facesCopied": copied, "facesOnPlane": on_plane,
           "facesUnmatched": len(unmatched), "unmatchedFaces": unmatched[:50], "loopsWritten": len(pairs),
           "maxCopyError": _r(err, 9), "islandsBefore": islands_before,
           "islandsAfter": _measure(obj, name, set(), 1, 1)[1], "facesMirroredAfter": mirrored}
    if unmatched:
        out["unmatchedNote"] = ("%d face(s) on the target half have no mirror face within tolerance and kept their "
                                "UVs - the mesh is not symmetric there" % len(unmatched))
    out.update(shared_data_note(obj))
    return out


# =================================================================================================== uv_align
UV_ALIGN_PARAMS = ("object", "name", "uvLayer", "layer", "islands", "faces", "align", "distribute", "to", "toIsland",
                   "gap")
_ALIGN_MODES = ("MIN_U", "CENTER_U", "MAX_U", "MIN_V", "CENTER_V", "MAX_V")


def op_uv_align(params):
    """Line UV islands up on an edge or centre, or spread them evenly along U or V - each island moved whole.

    params:
      object (str), uvLayer (str, default the active one)
      islands [indices] | faces [indices] (a face picks its island)   required
      align MIN_U | CENTER_U | MAX_U | MIN_V | CENTER_V | MAX_V      each island's box edge (or centre) put on one line
      to SELECTION (default: the chosen islands' own outermost edge, or their combined box's centre) | TILE (the 0-1
            tile's edge or centre) | a number (that u or v)
      toIsland (int)       an island that stays put and the others line up with it (instead of to)
      distribute U | V     the islands' boxes spaced along that axis in the order they lie: the outermost two stay and
                           the gaps between neighbours are made equal (3 islands or more), or each placed `gap` after
                           the last from the first one's edge (2 or more)
      gap (tile units)     a fixed gap for distribute
    align and distribute may go together on different axes. Only translation: every island keeps its size and shape.
    Reply: per island its box before and after and the move [du, dv], read back off the layer, and the line or gaps
    used.
    """
    reject_unknown(params, UV_ALIGN_PARAMS, "uv_align")
    what = "changed"
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "align the UV islands of")
    me = obj.data
    name = _uv_layer_name(obj, params, what)
    align = take(params, "align", default=None, kind=str)
    align = align.upper() if align else None
    if align is not None and align not in _ALIGN_MODES:
        raise MifOpError("align is one of %s, got %r. %s" % (", ".join(_ALIGN_MODES), params.get("align"), tail))
    dist = take(params, "distribute", default=None, kind=str)
    dist = dist.upper() if dist else None
    if dist is not None and dist not in ("U", "V"):
        raise MifOpError("distribute is U or V, got %r. %s" % (params.get("distribute"), tail))
    if align is None and dist is None:
        raise MifOpError("nothing to do: pass align (%s) or distribute (U or V). %s" % (", ".join(_ALIGN_MODES), tail))
    if align is not None and dist is not None and align.endswith(dist):
        raise MifOpError("align %s and distribute %s move the islands along the same axis - pass one, or distribute "
                         "the other axis. %s" % (align, dist, tail))
    to_raw = params.get("to")
    to_island = take_int(params, "toIsland", default=None)
    if align is None and (to_raw is not None or to_island is not None):
        raise MifOpError("to and toIsland say where align puts the islands; there is no align in this call. %s" % tail)
    if to_raw is not None and to_island is not None:
        raise MifOpError("pass to OR toIsland - each says where the line is. %s" % tail)
    to_val = None
    to_mode = "SELECTION"
    if to_raw is not None:
        if isinstance(to_raw, str) and to_raw.upper() in ("SELECTION", "TILE"):
            to_mode = to_raw.upper()
        elif isinstance(to_raw, (int, float)) and not isinstance(to_raw, bool):
            to_mode, to_val = "VALUE", finite_float(to_raw, "to")
        else:
            raise MifOpError("to is SELECTION, TILE or a number (a u or v), got %r. %s" % (to_raw, tail))
    gap = take_float(params, "gap", default=None)
    if gap is not None and dist is None:
        raise MifOpError("gap spaces the islands of distribute; there is no distribute in this call. %s" % tail)
    rows, n_islands = _measure(obj, name, None, 1, 1)
    chosen = _chosen_islands(params, obj, rows, n_islands, what)
    if to_island is not None:
        if not 0 <= to_island < n_islands:
            raise MifOpError("toIsland %d is not an island of '%s' (it has %d). %s" % (to_island, obj.name, n_islands,
                                                                                      tail))
        to_mode = "ISLAND"
        if to_island not in chosen:
            chosen = sorted(set(chosen) | {to_island})
    if align is not None and to_mode == "SELECTION" and len(chosen) < 2:
        raise MifOpError("aligning to the selection needs 2 islands or more (this call names %d); pass to TILE, a "
                         "number or toIsland to line one island up. %s" % (len(chosen), tail))
    if dist is not None and len(chosen) < (2 if gap is not None else 3):
        raise MifOpError("distribute %s needs %s islands or more to space (this call names %d). %s"
                         % (dist, "2" if gap is not None else "3 (or a gap and 2)", len(chosen), tail))
    by = {r["island"]: r for r in rows}
    buf = _read_uvs(me, name)
    loops = {i: _island_loops(me, by[i]["faces"]) for i in chosen}
    box = {i: _island_box(buf, loops[i]) for i in chosen}
    move = {i: [0.0, 0.0] for i in chosen}
    line = None
    if align is not None:
        k = 0 if align.endswith("_U") else 1
        kind = align.split("_")[0]

        def edge(b):
            return b[k] if kind == "MIN" else b[k + 2] if kind == "MAX" else 0.5 * (b[k] + b[k + 2])
        if to_mode == "TILE":
            line = 0.0 if kind == "MIN" else 1.0 if kind == "MAX" else 0.5
        elif to_mode == "VALUE":
            line = to_val
        elif to_mode == "ISLAND":
            line = edge(box[to_island])
        else:
            if kind == "MIN":
                line = min(box[i][k] for i in chosen)
            elif kind == "MAX":
                line = max(box[i][k + 2] for i in chosen)
            else:
                line = 0.5 * (min(box[i][k] for i in chosen) + max(box[i][k + 2] for i in chosen))
        for i in chosen:
            if to_mode == "ISLAND" and i == to_island:
                continue
            move[i][k] = line - edge(box[i])
    gaps = None
    if dist is not None:
        k = 0 if dist == "U" else 1
        order = sorted(chosen, key=lambda i: (box[i][k], i))
        widths = [box[i][k + 2] - box[i][k] for i in order]
        if gap is None:
            span = box[order[-1]][k + 2] - box[order[0]][k]
            g = (span - sum(widths)) / (len(order) - 1)
        else:
            g = gap
        at = box[order[0]][k]
        for i, w in zip(order, widths):
            move[i][k] = at - box[i][k]
            at += w + g
        gaps = {"axis": dist, "order": order, "gap": _r(g), "fixed": gap is not None}
    new = array.array("f", buf)
    for i in chosen:
        du, dv = move[i]
        for li in loops[i]:
            new[2 * li] = buf[2 * li] + du
            new[2 * li + 1] = buf[2 * li + 1] + dv
    _object_mode(obj)
    _write_uvs(me, name, new)
    back = _read_uvs(me, name)
    rows_out = []
    for i in chosen:
        b1 = _island_box(back, loops[i])
        rows_out.append({"island": i, "faces": len(by[i]["faces"]), "boxBefore": [_r(x) for x in box[i]],
                         "boxAfter": [_r(x) for x in b1], "moved": [_r(b1[0] - box[i][0]), _r(b1[1] - box[i][1])]})
    out = {"object": obj.name, "layer": name, "islandCount": n_islands, "align": align, "to": to_mode,
           "toIsland": to_island, "line": _r(line) if line is not None else None, "distribute": gaps,
           "islands": rows_out}
    if gaps is not None and gaps["gap"] < 0:
        out["overlapNote"] = "the gap is negative: the islands are wider than the span, so neighbours overlap by %g" \
                             % -gaps["gap"]
    out.update(shared_data_note(obj))
    return out


# =========================================================================================== uv_out_of_bounds
UV_OUT_OF_BOUNDS_PARAMS = ("object", "name", "uvLayer", "layer", "tile", "wrap", "listLimit")


def _tile_of(x):
    return int(math.floor(x + 1e-9))


def op_uv_out_of_bounds(params):
    """Find the UV islands that lie outside a tile (0-1 by default) or straddle a tile border, and optionally wrap each
    one back into the tile by whole tiles.

    params:
      object (str), uvLayer (str, default the active one)
      tile [i, j]      the tile that should hold the layout, default [0, 0] (u 0-1, v 0-1); UDIM tile 1001 + i + 10 j
      wrap (bool)      move every island not inside the tile by the whole tiles from the tile its box centre is in to
                       this one. On a tiling texture a whole-tile move changes nothing on screen; on a lightmap or baked
                       channel it is what puts the island back in. An island that straddles a tile border moves by its
                       centre's tile too and still straddles after it, listed in stillOutside - it needs a pack or a
                       scale, not a move.
      listLimit (int)  island rows listed, default 100
    Reply: islandCount, islandsInside, islandsOutside, islandsStraddling, loopsOutside and facesOutside (a face with a
    corner outside the tile), and per island not inside: its box, the tile [i, j] and UDIM number its centre is in,
    straddles, and with wrap the move applied; after a wrap the same counts read back off the layer.
    """
    reject_unknown(params, UV_OUT_OF_BOUNDS_PARAMS, "uv_out_of_bounds")
    what = "changed"
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    name = _uv_layer_name(obj, params, what)
    t_raw = params.get("tile", [0, 0])
    if not isinstance(t_raw, (list, tuple)) or len(t_raw) != 2 or any(isinstance(x, bool) or not isinstance(x, int)
                                                                     for x in t_raw):
        raise MifOpError("tile is [i, j], two whole numbers (default [0, 0], the 0-1 tile), got %r. %s" % (t_raw, tail))
    ti, tj = finite_int(t_raw[0], "tile[0]"), finite_int(t_raw[1], "tile[1]")
    wrap = take_bool(params, "wrap", default=False)
    limit = take_int(params, "listLimit", default=100)
    if not 0 <= limit <= 100000:
        raise MifOpError("listLimit is a whole number from 0 to 100000, got %r. %s" % (limit, tail))
    if wrap:
        require_editable(obj, "wrap the UV islands of")
    rows, n_islands = _measure(obj, name, None, 1, 1)

    def survey(buf):
        inside, outside, straddling, per = 0, 0, 0, []
        for r in rows:
            lp = _island_loops(me, r["faces"])
            u0, v0, u1, v1 = _island_box(buf, lp)
            ok = ti - _EPS <= u0 and u1 <= ti + 1 + _EPS and tj - _EPS <= v0 and v1 <= tj + 1 + _EPS
            if ok:
                inside += 1
                continue
            cu, cv = _tile_of(0.5 * (u0 + u1)), _tile_of(0.5 * (v0 + v1))
            strad = _tile_of(u0 + _EPS) != _tile_of(u1 - _EPS) or _tile_of(v0 + _EPS) != _tile_of(v1 - _EPS)
            if strad:
                straddling += 1
            else:
                outside += 1
            per.append({"island": r["island"], "faces": len(r["faces"]), "box": [_r(x) for x in (u0, v0, u1, v1)],
                        "tile": [cu, cv], "udim": 1001 + cu + 10 * cv if 0 <= cu <= 9 and cv >= 0 else None,
                        "straddles": strad})
        lo_u, hi_u, lo_v, hi_v = ti - _EPS, ti + 1 + _EPS, tj - _EPS, tj + 1 + _EPS
        bad_loops = 0
        bad_faces = 0
        for p in me.polygons:
            hit = False
            for li in p.loop_indices:
                if not (lo_u <= buf[2 * li] <= hi_u and lo_v <= buf[2 * li + 1] <= hi_v):
                    bad_loops += 1
                    hit = True
            bad_faces += hit
        return {"islandsInside": inside, "islandsOutside": outside, "islandsStraddling": straddling,
                "loopsOutside": bad_loops, "facesOutside": bad_faces}, per

    buf = _read_uvs(me, name)
    before, per = survey(buf)
    out = {"object": obj.name, "layer": name, "tile": [ti, tj],
           "udim": 1001 + ti + 10 * tj if 0 <= ti <= 9 and tj >= 0 else None, "islandCount": n_islands}
    out.update(before)
    if wrap:
        new = array.array("f", buf)
        moved = 0
        for row in per:
            du, dv = ti - row["tile"][0], tj - row["tile"][1]
            row["moved"] = [du, dv]
            if du == 0 and dv == 0:
                continue
            moved += 1
            for li in _island_loops(me, next(r["faces"] for r in rows if r["island"] == row["island"])):
                new[2 * li] += du
                new[2 * li + 1] += dv
        if moved:
            _object_mode(obj)
            _write_uvs(me, name, new)
        after, per_after = survey(_read_uvs(me, name))
        out.update(wrapped=True, islandsMoved=moved, after=after,
                   stillOutside=[{"island": r["island"], "box": r["box"], "straddles": r["straddles"]}
                                 for r in per_after][:limit])
        if after["islandsStraddling"]:
            out["straddleNote"] = ("%d island(s) cross a tile border and cannot be wrapped whole - uv_pack or "
                                   "uv_transform_islands scale brings them inside" % after["islandsStraddling"])
        out.update(shared_data_note(obj))
    out["islands"] = per[:limit]
    out["islandsListed"] = min(len(per), limit)
    return out


# =========================================================================================== uv_snap_to_pixels
UV_SNAP_TO_PIXELS_PARAMS = ("object", "name", "uvLayer", "layer", "textureSize", "snap", "islands", "faces", "whole")


def _grid(x, size, centre):
    """The nearest grid value to a UV coordinate on a texture `size` texels across: a texel corner (k / size) or a texel
    centre ((k + 0.5) / size)."""
    if centre:
        return (math.floor(x * size) + 0.5) / size
    return round(x * size) / size


def _off_grid_px(x, size, centre):
    p = x * size - (0.5 if centre else 0.0)
    return abs(p - round(p))


def op_uv_snap_to_pixels(params):
    """Snap UVs onto a texture's texel grid - every UV corner to its nearest texel corner (or centre), or each island
    moved whole so its box corner lands on the grid.

    params:
      object (str), uvLayer (str, default the active one)
      textureSize (n | [w, h])   required - the grid is the texels of that texture
      snap CORNER (default: k / w, where texel edges meet - a pixel-art or trim-sheet layout) | CENTER ((k + 0.5) / w,
                                 a texel's centre - a one-texel colour swatch sampled without bleeding)
      islands [i] | faces [i]    which islands (default every island)
      whole (bool)               false (default): each UV corner rounds on its own, so an island's edges fall on texel
                                 lines; true: each island moves by the one offset that puts its box's lower-left corner
                                 on the grid and keeps its shape (an island already drawn to texels, moved off the grid)
    The move per corner is under half a texel on each axis. Reply: loopsMoved, maxMovePx, offGridBefore / offGridAfter
    (corners further than 1e-3 texel from the grid, read back off the layer - UVs are float32, so k / w is the nearest
    float to it), facesCollapsed (faces whose UV area went to 0 by the per-corner snap: under a texel across).
    """
    reject_unknown(params, UV_SNAP_TO_PIXELS_PARAMS, "uv_snap_to_pixels")
    what = "changed"
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "snap the UVs of")
    me = obj.data
    name = _uv_layer_name(obj, params, what)
    if params.get("textureSize") is None:
        raise MifOpError("textureSize is required - the grid is the texels of that texture (a number or [w, h]). %s"
                         % tail)
    w, h = _texture_size(params.get("textureSize"))
    snap = str(take(params, "snap", default="CORNER", kind=str)).upper()
    if snap not in ("CORNER", "CENTER"):
        raise MifOpError("snap is CORNER (texel corners) or CENTER (texel centres), got %r. %s"
                         % (params.get("snap"), tail))
    whole = take_bool(params, "whole", default=False)
    if not me.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    centre = snap == "CENTER"
    rows, n_islands = _measure(obj, name, None, 1, 1)
    chosen = _chosen_islands(params, obj, rows, n_islands, what, required=False)
    by = {r["island"]: r for r in rows}
    buf = _read_uvs(me, name)
    new = array.array("f", buf)
    loops_all = []
    for i in chosen:
        lp = _island_loops(me, by[i]["faces"])
        loops_all += lp
        if whole:
            u0, v0, _u1, _v1 = _island_box(buf, lp)
            du, dv = _grid(u0, w, centre) - u0, _grid(v0, h, centre) - v0
            for li in lp:
                new[2 * li] = buf[2 * li] + du
                new[2 * li + 1] = buf[2 * li + 1] + dv
        else:
            for li in lp:
                new[2 * li] = _grid(buf[2 * li], w, centre)
                new[2 * li + 1] = _grid(buf[2 * li + 1], h, centre)

    def off_grid(b):
        if whole:
            # a whole-island snap puts each island's box corner on the grid; its other corners keep their own offsets
            boxes = [_island_box(b, _island_loops(me, by[i]["faces"])) for i in chosen]
            return sum(1 for bx in boxes if max(_off_grid_px(bx[0], w, centre), _off_grid_px(bx[1], h, centre)) > 1e-3)
        return sum(1 for li in loops_all
                   if max(_off_grid_px(b[2 * li], w, centre), _off_grid_px(b[2 * li + 1], h, centre)) > 1e-3)

    before = off_grid(buf)
    area_before = {p.index: abs(_signed_uv_area(buf, p.loop_start, p.loop_total)) for p in me.polygons}
    _object_mode(obj)
    _write_uvs(me, name, new)
    back = _read_uvs(me, name)
    moved = sum(1 for li in loops_all if abs(back[2 * li] - buf[2 * li]) > 1e-9 or
                abs(back[2 * li + 1] - buf[2 * li + 1]) > 1e-9)
    max_move = max([max(abs(back[2 * li] - buf[2 * li]) * w, abs(back[2 * li + 1] - buf[2 * li + 1]) * h)
                    for li in loops_all] or [0.0])
    collapsed = [p.index for p in me.polygons if area_before[p.index] > 1e-15
                 and abs(_signed_uv_area(back, p.loop_start, p.loop_total)) <= 1e-15]
    out = {"object": obj.name, "layer": name, "textureSize": [int(w) if w.is_integer() else w,
                                                            int(h) if h.is_integer() else h],
           "snap": snap, "whole": whole, "islandCount": n_islands, "islandsSnapped": len(chosen),
           "loops": len(loops_all), "loopsMoved": moved, "maxMovePx": _r(max_move, 4),
           "offGridBefore": before, "offGridAfter": off_grid(back),
           "offGridCounts": "island box corners" if whole else "UV corners",
           "facesCollapsed": len(collapsed), "collapsedFaces": collapsed[:50]}
    if collapsed:
        out["collapsedNote"] = ("%d face(s) are under a texel across and snapped to no UV area - a bake gives them no "
                                "texel and their tangents cannot be built; scale those islands up first, or snap "
                                "whole" % len(collapsed))
    out.update(shared_data_note(obj))
    return out


# ============================================================================================ uv_pin_islands
UV_PIN_ISLANDS_PARAMS = ("object", "name", "uvLayer", "layer", "islands", "faces", "vertices", "action")


def _pins(me, name):
    """[pin_uv per loop] of one layer, read through bmesh (the pin attribute is made lazily on 3.5 and later, so the
    mesh's own uv_layers[...].pin can be empty where bmesh reads every loop False)."""
    import bmesh                                                       # noqa: PLC0415
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        uvl = bm.loops.layers.uv[name]
        out = [False] * len(me.loops)
        for f in bm.faces:
            for lp in f.loops:
                out[lp.index] = bool(lp[uvl].pin_uv)
        return out
    finally:
        bm.free()


def op_uv_pin_islands(params):
    """Pin or unpin UVs - whole islands, or every UV corner of chosen mesh vertices - so the next unwrap and
    Minimize Stretch hold them where they are.

    params:
      object (str), uvLayer (str, default the active one)
      action PIN (default) | UNPIN | CLEAR (unpin every corner of the layer; takes no selection)
      islands [i] | faces [i] (a face picks its island) | vertices [mesh vertex indices] (every UV corner of each)
    Blender's unwrap (ANGLE, CONFORMAL, MINIMUM_STRETCH) and uv_relax keep pinned UVs where they are and lay the rest
    out around them; SMART and LIGHTMAP cut their own islands and are not held by pins. Reply: loopsChanged,
    pinnedLoopsBefore / pinnedLoopsAfter and pinnedIslands (islands with a pinned corner), read back off the layer.
    """
    reject_unknown(params, UV_PIN_ISLANDS_PARAMS, "uv_pin_islands")
    what = "changed"
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "pin the UVs of")
    me = obj.data
    name = _uv_layer_name(obj, params, what)
    action = str(take(params, "action", default="PIN", kind=str)).upper()
    if action not in ("PIN", "UNPIN", "CLEAR"):
        raise MifOpError("action is PIN, UNPIN or CLEAR, got %r. %s" % (params.get("action"), tail))
    given = [k for k in ("islands", "faces", "vertices") if params.get(k) is not None]
    if action == "CLEAR" and given:
        raise MifOpError("CLEAR unpins every corner of the layer and takes no %s - pass action UNPIN to unpin a "
                         "selection. %s" % (given[0], tail))
    if action != "CLEAR" and not given:
        raise MifOpError("say which UVs to %s: islands, faces (a face picks its island) or vertices. %s"
                         % (action.lower(), tail))
    if len(given) > 1:
        raise MifOpError("pass one of islands, faces or vertices, got %s. %s" % (" and ".join(given), tail))
    if not me.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    rows, n_islands = _measure(obj, name, None, 1, 1)
    loops = set()
    if action == "CLEAR":
        loops = set(range(len(me.loops)))
    elif params.get("vertices") is not None:
        raw = params["vertices"]
        nv = len(me.vertices)
        if not isinstance(raw, (list, tuple)) or not raw:
            raise MifOpError("vertices is a list of vertex indices. %s" % tail)
        bad = [v for v in raw if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < nv]
        if bad:
            raise MifOpError("vertices %s are not vertex indices of '%s' (it has %d). %s" % (bad[:10], obj.name, nv,
                                                                                            tail))
        want = set(raw)
        lv = array.array("i", [0]) * len(me.loops)
        me.loops.foreach_get("vertex_index", lv)
        loops = {li for li, v in enumerate(lv) if v in want}
        if not loops:
            raise MifOpError("vertices %s belong to no face, so they have no UV corner to pin. %s" % (sorted(want)[:10],
                                                                                                     tail))
    else:
        by = {r["island"]: r for r in rows}
        for i in _chosen_islands(params, obj, rows, n_islands, what):
            loops.update(_island_loops(me, by[i]["faces"]))
    before = _pins(me, name)
    state = action == "PIN"
    import bmesh                                                       # noqa: PLC0415
    _object_mode(obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        uvl = bm.loops.layers.uv[name]
        for f in bm.faces:
            for lp in f.loops:
                if lp.index in loops:
                    lp[uvl].pin_uv = state
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    after = _pins(me, name)
    face_island = {f: r["island"] for r in rows for f in r["faces"]}
    pinned_isl = sorted({face_island[p.index] for p in me.polygons if any(after[li] for li in p.loop_indices)})
    out = {"object": obj.name, "layer": name, "action": action, "loopsSelected": len(loops),
           "loopsChanged": sum(1 for a, b in zip(before, after) if a != b),
           "pinnedLoopsBefore": sum(before), "pinnedLoopsAfter": sum(after),
           "pinnedIslands": pinned_isl[:200], "pinnedIslandCount": len(pinned_isl), "islandCount": n_islands,
           "wrongState": sum(1 for li in loops if after[li] != state)}
    out.update(shared_data_note(obj))
    return out


# ========================================================================================= uv_overlap_report
UV_OVERLAP_REPORT_PARAMS = ("object", "name", "uvLayer", "layer", "minArea", "listLimit")
_OVERLAP_MAX_TRIS = 200000


def _ccw(t):
    (ax, ay), (bx, by_), (cx, cy) = t
    if (bx - ax) * (cy - ay) - (by_ - ay) * (cx - ax) < 0:
        return [t[0], t[2], t[1]]
    return list(t)


def _poly_area(pts):
    n = len(pts)
    return 0.5 * abs(sum(pts[k][0] * pts[(k + 1) % n][1] - pts[(k + 1) % n][0] * pts[k][1] for k in range(n)))


def _clip_area(subject, clip):
    """The area shared by two triangles in UV (Sutherland-Hodgman: subject clipped by each edge of the convex,
    counter-clockwise clip triangle)."""
    out = subject
    for k in range(3):
        if not out:
            return 0.0
        (ax, ay), (bx, by_) = clip[k], clip[(k + 1) % 3]
        inp, out = out, []

        def side(p):
            return (bx - ax) * (p[1] - ay) - (by_ - ay) * (p[0] - ax)
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return _poly_area(out) if len(out) >= 3 else 0.0


def op_uv_overlap_report(params):
    """Measure where a UV layout overlaps itself: each pair of islands that shares UV area, and each island folded onto
    itself, with the area shared and the faces involved.

    params:
      object (str), uvLayer (str, default the active one)
      minArea (tile units squared)   overlaps at or under this count as touching, default 1e-9 (uv_info's near-zero UV
                                     area: about 1/240 of a texel at 2048)
      listLimit (int)                rows listed, default 50
    Every triangle pair whose UV boxes meet is clipped exactly (Sutherland-Hodgman), so the area is the shared area, not
    a box estimate - a pair that only touches along an edge has none. Reply: pairs [{islands [a, b], area, shareOfSmaller,
    facesA, facesB}], folded [{island, area, faces}] (an island whose own faces cover each other: a fold or a flipped
    face), overlapArea, uvArea, overlapShare, facesInvolved, lightmapClean (no pair and no fold). A read; nothing is
    written.
    """
    reject_unknown(params, UV_OVERLAP_REPORT_PARAMS, "uv_overlap_report")
    what = "measured"
    tail = "NOTHING was measured."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    name = _uv_layer_name(obj, params, what)
    min_area = take_float(params, "minArea", default=1e-9)
    if min_area < 0:
        raise MifOpError("minArea is 0 or more (tile units squared), got %g. %s" % (min_area, tail))
    limit = take_int(params, "listLimit", default=50)
    if not 0 <= limit <= 100000:
        raise MifOpError("listLimit is a whole number from 0 to 100000, got %r. %s" % (limit, tail))
    if not me.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    if nt > _OVERLAP_MAX_TRIS:
        raise MifOpError("'%s' has %d triangles; this report clips at most %d - decimate a copy first. %s"
                         % (obj.name, nt, _OVERLAP_MAX_TRIS, tail))
    rows, n_islands = _measure(obj, name, None, 1, 1)
    face_island = {f: r["island"] for r in rows for f in r["faces"]}
    buf = _read_uvs(me, name)
    tris, boxes, owner = [], [], []
    for t in me.loop_triangles:
        pts = [(buf[2 * li], buf[2 * li + 1]) for li in t.loops]
        if _poly_area(pts) <= 1e-15:
            continue
        tris.append(_ccw(pts))
        boxes.append((min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)))
        owner.append(t.polygon_index)
    uv_area = sum(_poly_area(t) for t in tris)
    # BROAD PHASE: a uniform grid of cells about the mean triangle box, each triangle in every cell its box touches
    n = len(tris)
    cell = max(1e-6, sum(max(b[2] - b[0], b[3] - b[1]) for b in boxes) / n) if n else 1.0
    grid = {}
    for k, b in enumerate(boxes):
        for gx in range(int(math.floor(b[0] / cell)), int(math.floor(b[2] / cell)) + 1):
            for gy in range(int(math.floor(b[1] / cell)), int(math.floor(b[3] / cell)) + 1):
                grid.setdefault((gx, gy), []).append(k)
    seen = set()
    pair_area, pair_faces, fold_area, fold_faces = {}, {}, {}, {}
    for members in grid.values():
        for x in range(len(members)):
            a = members[x]
            for y in range(x + 1, len(members)):
                b = members[y]
                key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                ba, bb = boxes[a], boxes[b]
                if ba[0] >= bb[2] or bb[0] >= ba[2] or ba[1] >= bb[3] or bb[1] >= ba[3]:
                    continue
                area = _clip_area(tris[a], tris[b])
                if area <= min_area:
                    continue
                fa, fb = owner[a], owner[b]
                ia, ib = face_island[fa], face_island[fb]
                if ia == ib:
                    fold_area[ia] = fold_area.get(ia, 0.0) + area
                    fold_faces.setdefault(ia, set()).update((fa, fb))
                else:
                    k2 = (ia, ib) if ia < ib else (ib, ia)
                    pair_area[k2] = pair_area.get(k2, 0.0) + area
                    fa, fb = (fa, fb) if ia < ib else (fb, fa)
                    pf = pair_faces.setdefault(k2, (set(), set()))
                    pf[0].add(fa)
                    pf[1].add(fb)
    isl_area = {r["island"]: r["uva"] for r in rows}
    pairs = sorted(pair_area, key=lambda k_: -pair_area[k_])
    folds = sorted(fold_area, key=lambda k_: -fold_area[k_])
    involved = set()
    for k_ in pairs:
        involved |= pair_faces[k_][0] | pair_faces[k_][1]
    for k_ in folds:
        involved |= fold_faces[k_]
    total = sum(pair_area.values()) + sum(fold_area.values())
    out = {"object": obj.name, "layer": name, "islandCount": n_islands, "triangles": n,
           "candidatePairsClipped": len(seen), "minArea": min_area,
           "islandPairsOverlapping": len(pairs), "islandsFolded": len(folds),
           "pairs": [{"islands": list(k_), "area": _r(pair_area[k_], 9),
                      "shareOfSmaller": _r(pair_area[k_] / min(isl_area[k_[0]], isl_area[k_[1]]), 4)
                      if min(isl_area[k_[0]], isl_area[k_[1]]) > 0 else None,
                      "facesA": sorted(pair_faces[k_][0])[:20], "facesB": sorted(pair_faces[k_][1])[:20]}
                     for k_ in pairs[:limit]],
           "folded": [{"island": k_, "area": _r(fold_area[k_], 9), "faces": sorted(fold_faces[k_])[:20]}
                      for k_ in folds[:limit]],
           "overlapArea": _r(total, 9), "uvArea": _r(uv_area, 9),
           "overlapShare": _r(total / uv_area, 6) if uv_area > 0 else None,
           "facesInvolved": len(involved), "lightmapClean": not pairs and not folds,
           "note": "a pair whose triangles only touch along an edge or at a corner shares no area and is not counted "
                   "(uv_info counts touching pairs for a lightmap's light bleed)"}
    return out


# ====================================================================================== uv_stretch_attribute
UV_STRETCH_ATTRIBUTE_PARAMS = ("object", "name", "uvLayer", "layer", "measure", "attribute", "threshold")


def op_uv_stretch_attribute(params):
    """Write each face's UV stretch into a FACE float attribute - the UV editor's Display Stretch as data a material,
    a selection or an export can read - and list the faces past a threshold.

    params:
      object (str), uvLayer (str, default the active one)
      measure AREA (default) | ANGLE   uv_info's stretch, per face: AREA is 1 - min(r, 1/r) with r the face's share of
                                       its island's UV area over its share of the island's world area (0 undistorted,
                                       towards 1); ANGLE the face's mean |UV corner angle - world corner angle| in degrees
      attribute (str)                  default UVStretch_<measure>; an existing FACE FLOAT attribute is overwritten, one
                                       of another domain or type is refused
      threshold (number)               faces at or over it are listed (overThreshold)
    A face with no world area is not measured and holds 0 (facesUnmeasured). Reply: the area-weighted mean and the worst
    face as uv_info reports them, and readBack {min, max, mean} off the attribute.
    """
    from .ops_mesh import uv_stretch                                    # noqa: PLC0415
    import bmesh                                                        # noqa: PLC0415
    from .ops_mesh import _uv_islands                                   # noqa: PLC0415
    reject_unknown(params, UV_STRETCH_ATTRIBUTE_PARAMS, "uv_stretch_attribute")
    what = "changed"
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "write the UV stretch of")
    me = obj.data
    name = _uv_layer_name(obj, params, what)
    measure = str(take(params, "measure", default="AREA", kind=str)).upper()
    if measure not in ("AREA", "ANGLE"):
        raise MifOpError("measure is AREA or ANGLE, got %r. %s" % (params.get("measure"), tail))
    attr_name = take(params, "attribute", default="UVStretch_" + measure, kind=str)
    if not attr_name or len(attr_name) > 63 or attr_name.startswith("."):
        raise MifOpError("attribute is a name of 1-63 characters not starting with a dot, got %r. %s"
                         % (attr_name, tail))
    threshold = take_float(params, "threshold", default=None)
    if not me.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    existing = me.attributes.get(attr_name)
    if existing is not None and (existing.domain != "FACE" or existing.data_type != "FLOAT"):
        raise MifOpError("'%s' already has an attribute %r on %s as %s - this writes a FACE FLOAT one; pick another "
                         "name or remove it (remove_mesh_attributes). %s"
                         % (obj.name, attr_name, existing.domain, existing.data_type, tail))
    per_face = {}
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        uvl = bm.loops.layers.uv[name]
        islands = _uv_islands(bm, uvl)[0]
        st = uv_stretch(islands, uvl, obj.matrix_world.to_3x3(), measure, 1, faces_out=per_face)
    finally:
        bm.free()
    vals = array.array("f", [per_face.get(p.index, 0.0) for p in me.polygons])
    _object_mode(obj)
    created = existing is None
    attr = me.attributes.new(attr_name, "FLOAT", "FACE") if created else existing
    if attr is None:
        raise MifOpError("Blender returned no attribute for %r. %s" % (attr_name, tail))
    attr.data.foreach_set("value", vals)
    me.update()
    back = array.array("f", [0.0]) * len(me.polygons)
    me.attributes[attr_name].data.foreach_get("value", back)
    worst = st["islands"][0] if st["islands"] else None
    over = sorted((p.index for p in me.polygons if threshold is not None and back[p.index] >= threshold),
                  key=lambda f: -back[f])
    out = {"object": obj.name, "layer": name, "measure": measure, "unit": st["unit"], "attribute": attr_name,
           "created": created, "faces": len(me.polygons), "facesMeasured": len(per_face),
           "facesUnmeasured": len(me.polygons) - len(per_face), "mean": st["mean"], "worst": st["worst"],
           "worstFace": max(per_face, key=per_face.get) if per_face else None,
           "worstIslandMean": worst["mean"] if worst else None,
           "readBack": {"min": _r(min(back), 6), "max": _r(max(back), 6), "mean": _r(sum(back) / len(back), 6)},
           "maxWriteError": _r(max(abs(a - b) for a, b in zip(vals, back)), 9),
           "threshold": threshold, "overThreshold": len(over) if threshold is not None else None,
           "overThresholdFaces": over[:50] if threshold is not None else None}
    out.update(shared_data_note(obj))
    return out


# ============================================================================================== uv_udim_tiles
UV_UDIM_TILES_PARAMS = ("object", "name", "uvLayer", "layer", "assign", "listLimit")
_ASSIGN_KEYS = ("tile", "islands", "faces", "material")


def _udim_of(i, j):
    return 1001 + i + 10 * j if 0 <= i <= 9 and 0 <= j <= 99 else None


def _tile_from(raw, tail):
    """[i, j] from a UDIM number (1001-1999) or [i, j]."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        if not 1001 <= raw <= 1999:
            raise MifOpError("tile %d is not a UDIM number (1001-1999). %s" % (raw, tail))
        return (raw - 1001) % 10, (raw - 1001) // 10
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(isinstance(x, int) and not isinstance(x, bool)
                                                              for x in raw):
        if not (0 <= raw[0] <= 9 and 0 <= raw[1] <= 99):
            raise MifOpError("tile [%d, %d] is outside the UDIM grid (i 0-9, j 0-99). %s" % (raw[0], raw[1], tail))
        return int(raw[0]), int(raw[1])
    raise MifOpError("tile is a UDIM number such as 1002 or [i, j], got %r. %s" % (raw, tail))


def op_uv_udim_tiles(params):
    """Say which UDIM tiles a layout uses - per tile its islands, faces, UV area and materials - and move islands onto
    chosen tiles by whole tiles: by island, by face or by material slot.

    params:
      object (str), uvLayer (str, default the active one)
      assign [{tile (1002 or [i, j]), islands [i] | faces [i] | material (slot index or material name)}]
             each island is moved from the tile its box centre is in to that tile, shape and place in the tile kept. A
             material picks every island at least half of whose faces use that slot. An island picked by two rows is
             refused.
      listLimit (int)   rows listed, default 100
    A tile is u i..i+1, v j..j+1, UDIM 1001 + i + 10 j (i 0-9); an island is in the tile its box centre is in, and one
    whose box crosses a border is listed in straddling. Reply: tiles [{udim, tile, islands, faces, uvArea (the share of
    the tile its islands cover, a tile being 1 x 1), materials}], straddling, outsideUdim (islands left of u 0 or
    below v 0); with assign the moves and the tiles read back off the layer.
    """
    reject_unknown(params, UV_UDIM_TILES_PARAMS, "uv_udim_tiles")
    what = "changed"
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    me = obj.data
    name = _uv_layer_name(obj, params, what)
    limit = take_int(params, "listLimit", default=100)
    if not 0 <= limit <= 100000:
        raise MifOpError("listLimit is a whole number from 0 to 100000, got %r. %s" % (limit, tail))
    raw_assign = params.get("assign")
    if raw_assign is not None:
        require_editable(obj, "move the UV islands of")
        if not isinstance(raw_assign, (list, tuple)) or not raw_assign:
            raise MifOpError("assign is a list of {tile, islands | faces | material}. %s" % tail)
    if not me.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    rows, n_islands = _measure(obj, name, None, 1, 1)
    by = {r["island"]: r for r in rows}
    loops = {r["island"]: _island_loops(me, r["faces"]) for r in rows}

    def survey(buf):
        tiles, strad, outside = {}, [], []
        for r in rows:
            u0, v0, u1, v1 = _island_box(buf, loops[r["island"]])
            ci, cj = _tile_of(0.5 * (u0 + u1)), _tile_of(0.5 * (v0 + v1))
            if _tile_of(u0 + _EPS) != _tile_of(u1 - _EPS) or _tile_of(v0 + _EPS) != _tile_of(v1 - _EPS):
                strad.append({"island": r["island"], "box": [_r(x) for x in (u0, v0, u1, v1)]})
            if _udim_of(ci, cj) is None:
                outside.append({"island": r["island"], "tile": [ci, cj]})
                continue
            t = tiles.setdefault((ci, cj), {"udim": _udim_of(ci, cj), "tile": [ci, cj], "islands": [], "faces": 0,
                                            "uvArea": 0.0, "slots": set()})
            t["islands"].append(r["island"])
            t["faces"] += len(r["faces"])
            t["uvArea"] += r["uva"]
            t["slots"].update(me.polygons[f].material_index for f in r["faces"])
        listed = []
        for key in sorted(tiles, key=lambda k_: (k_[1], k_[0])):
            t = tiles[key]
            mats = []
            for s in sorted(t.pop("slots")):
                m = obj.material_slots[s].material if s < len(obj.material_slots) else None
                mats.append(m.name if m is not None else s)
            t.update(uvArea=_r(t["uvArea"]), materials=mats,
                     islandCount=len(t["islands"]))
            t["islands"] = t["islands"][:limit]
            listed.append(t)
        return {"tileCount": len(listed), "udims": [t["udim"] for t in listed], "tiles": listed[:limit],
                "straddling": strad[:limit], "straddlingCount": len(strad), "outsideUdim": outside[:limit]}

    buf = _read_uvs(me, name)
    out = {"object": obj.name, "layer": name, "islandCount": n_islands}
    if raw_assign is None:
        out.update(survey(buf))
        return out
    # every row checked before anything moves
    target_of = {}
    plan_rows = []
    for k, row in enumerate(raw_assign):
        if not isinstance(row, dict):
            raise MifOpError("assign[%d] is {tile, islands | faces | material}, got %r. %s" % (k, row, tail))
        unknown = sorted(set(row) - set(_ASSIGN_KEYS))
        if unknown:
            raise MifOpError("assign[%d] does not take %s - it takes %s. %s" % (k, ", ".join(unknown),
                                                                              ", ".join(_ASSIGN_KEYS), tail))
        if row.get("tile") is None:
            raise MifOpError("assign[%d] has no tile. %s" % (k, tail))
        ti, tj = _tile_from(row["tile"], tail)
        picks = [x for x in ("islands", "faces", "material") if row.get(x) is not None]
        if len(picks) != 1:
            raise MifOpError("assign[%d] picks islands by one of islands, faces or material, got %s. %s"
                             % (k, picks or "none", tail))
        if picks[0] == "material":
            m = row["material"]
            slots = [s for s, sl in enumerate(obj.material_slots)
                     if (isinstance(m, int) and not isinstance(m, bool) and s == m)
                     or (isinstance(m, str) and sl.material is not None and sl.material.name == m)]
            if not slots:
                raise MifOpError("assign[%d] material %r is not a slot of '%s' (slots: %s). %s"
                                 % (k, m, obj.name, [sl.material.name if sl.material else None
                                                     for sl in obj.material_slots], tail))
            isl = [r["island"] for r in rows
                   if sum(1 for f in r["faces"] if me.polygons[f].material_index in slots) * 2 >= len(r["faces"])]
            if not isl:
                raise MifOpError("assign[%d]: no island has half its faces on material %r. %s" % (k, m, tail))
        else:
            isl = _chosen_islands({picks[0]: row[picks[0]]}, obj, rows, n_islands, what)
        for i in isl:
            if i in target_of and target_of[i] != (ti, tj):
                raise MifOpError("island %d is picked by two assign rows, onto tiles %s and %s. %s"
                                 % (i, list(target_of[i]), [ti, tj], tail))
            target_of[i] = (ti, tj)
        plan_rows.append({"row": k, "tile": [ti, tj], "udim": _udim_of(ti, tj), "islands": len(isl)})
    new = array.array("f", buf)
    moves = []
    for i, (ti, tj) in sorted(target_of.items()):
        u0, v0, u1, v1 = _island_box(buf, loops[i])
        du, dv = ti - _tile_of(0.5 * (u0 + u1)), tj - _tile_of(0.5 * (v0 + v1))
        moves.append({"island": i, "faces": len(by[i]["faces"]), "moved": [du, dv], "udim": _udim_of(ti, tj)})
        if du or dv:
            for li in loops[i]:
                new[2 * li] = buf[2 * li] + du
                new[2 * li + 1] = buf[2 * li + 1] + dv
    out["before"] = survey(buf)
    _object_mode(obj)
    _write_uvs(me, name, new)
    back = _read_uvs(me, name)
    out.update(survey(back))
    landed = 0
    for mv in moves:
        u0, v0, u1, v1 = _island_box(back, loops[mv["island"]])
        if _udim_of(_tile_of(0.5 * (u0 + u1)), _tile_of(0.5 * (v0 + v1))) == mv["udim"]:
            landed += 1
    out.update(assign=plan_rows, moves=moves[:limit], islandsMoved=sum(1 for m in moves if m["moved"] != [0, 0]),
               islandsLanded=landed, islandsAssigned=len(moves))
    out.update(shared_data_note(obj))
    return out

OPS = {
    "uv_mirror_islands": op_uv_mirror_islands,
    "uv_align": op_uv_align,
    "uv_out_of_bounds": op_uv_out_of_bounds,
    "uv_snap_to_pixels": op_uv_snap_to_pixels,
    "uv_pin_islands": op_uv_pin_islands,
    "uv_overlap_report": op_uv_overlap_report,
    "uv_stretch_attribute": op_uv_stretch_attribute,
    "uv_udim_tiles": op_uv_udim_tiles,
}
