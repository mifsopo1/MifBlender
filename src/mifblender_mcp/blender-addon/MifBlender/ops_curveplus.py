"""Curves: a legacy CURVE's splines edited point by point, and its length measured (2026-11-29).

WHAT THIS IS FOR. create_curve lays a path and set_curve writes the curve DATA's settings (bevel, fill, resolution);
nothing reached a spline itself, so turning a path round for a Follow Path, closing or opening a loop, making a corner
sharp with VECTOR handles, or turning a POLY sketch into a smooth BEZIER was raw Python. And nothing measured a
curve: a cable cut to length, a path a camera travels at a speed, a fence's run need the length, which no op reported.

THE DATA PATH. A CURVE object's data (bpy.types.Curve) holds splines; a BEZIER spline's points are bezier_points (co,
handle_left, handle_right and their types), a POLY or NURBS spline's are points (co is [x, y, z, w]). Both carry radius
and tilt. Everything here reads and writes those collections directly, in object mode - no edit-mode operator - so it
is the same on every build and leaves the object's mode alone.

SWITCHING DIRECTION is written as Blender's own curve.switch_direction does it, MEASURED on 3.6.23 and 5.0.1
(2026-11-29) by running that operator on a Bezier spline with free handles and a NURBS spline: the points reverse,
each Bezier point's left and right handles (and their types) swap, and every point's TILT IS NEGATED - a twist that
turned one way along the old direction turns the same way in space along the new one. Radius and a NURBS weight
travel with their point.

HANDLE TYPES are this build's own BezierSplinePoint enum (FREE, VECTOR, ALIGNED, AUTO on 3.6 to 5.2). Blender
recomputes AUTO and VECTOR handles the moment the type is written (measured: a 3-unit straight segment's VECTOR handles
read 1 and 2, a third of the way along), so the reply reads the handle positions back after the write.

LENGTH. Spline.calc_length(resolution) is the length Blender evaluates in the curve's own space, at the curve's
resolution_u unless another is given - the same polyline the curve renders and a Follow Path travels (a unit circle of
four AUTO points measured 6.2793 at resolution 12 and 6.2836 at 64, against 2 pi = 6.2832). Under a uniform scale the
world length is that times the scale; under a non-uniform one a BEZIER or POLY spline is sampled in world space at the
same resolution (mathutils.geometry.interpolate_bezier), and a NURBS spline's world length is not measured (Blender
exposes no NURBS evaluator to Python) and says so. Metres are world units x scene.unit_settings.scale_length.

POINT EDITS (wave 2, 2026-11-29): curve_subdivide (de Casteljau, so the shape is kept exactly), curve_extend (Blender's
Extrude at an end), curve_make_segment (Make Segment between two splines' ends), curve_smooth (Smooth, Smooth Curve
Radius, Smooth Curve Tilt), curve_resample (points evenly spaced along the length), curve_fit_bezier (few Bezier points
within a tolerance), curve_bend_check (the tightest bend radius against a limit, read-only) and edit_nurbs (weights,
orders, knot flags of a CURVE's NURBS splines or a SURFACE). They read and write the same collections in object mode.
The shape-reading ones (subdivide, resample, fit, bend check) refuse NURBS splines for the reason LENGTH gives: there
is no NURBS evaluator in Python. Every distance a caller gives or reads is world metres.
"""
import math

import bpy
from mathutils import Vector

from .ops_common import (MifOpError, finite_floats, get_object, reject_unknown, require_editable, rnd, take, take_bool,
                         take_float, take_int)

_CHANGED = "NOTHING was changed."
_MEASURED = "NOTHING was measured."
_SPLINE_TYPES = ("POLY", "BEZIER", "NURBS")
_LIST_DEFAULT = 50


def _curve_object(name, tail):
    obj = get_object(name)
    if obj.type != "CURVE" or obj.data is None:
        raise MifOpError("'%s' is a %s, not a CURVE (create_curve makes one; a CURVES hair object is groom_stroke's). %s"
                         % (obj.name, obj.type, tail))
    if not len(obj.data.splines):
        raise MifOpError("curve '%s' has no splines. %s" % (obj.name, tail))
    return obj


def _indices(raw, key, count, what, tail):
    """A caller's [indices] into `count` things, checked: whole numbers, in range, no repeats."""
    if raw is None:
        return list(range(count))
    if not isinstance(raw, (list, tuple)) or not raw:
        raise MifOpError("%s is a list of %s indices, not %r. %s" % (key, what, raw, tail))
    out = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int):
            raise MifOpError("%s holds whole numbers, not %r. %s" % (key, v, tail))
        if not 0 <= v < count:
            raise MifOpError("%s index %d is outside 0-%d. %s" % (key, v, count - 1, tail))
        if v in out:
            raise MifOpError("%s names %d twice. %s" % (key, v, tail))
        out.append(v)
    return out


def _points_of(sp):
    return sp.bezier_points if sp.type == "BEZIER" else sp.points


def spline_row(sp, index):
    """One spline as every reply here reads it back."""
    bez = sp.type == "BEZIER"
    pts = _points_of(sp)
    row = {"spline": index, "type": sp.type, "points": len(pts), "cyclic": bool(sp.use_cyclic_u),
           "first": rnd(pts[0].co[:3], 6) if len(pts) else None, "last": rnd(pts[-1].co[:3], 6) if len(pts) else None}
    if bez:
        row["handleTypes"] = [[bp.handle_left_type, bp.handle_right_type] for bp in pts][:_LIST_DEFAULT]
    if sp.type == "NURBS":
        row["orderU"] = int(sp.order_u)
    return row


# --------------------------------------------------------------------------------------------- edit_curve_splines

EDIT_CURVE_SPLINES_PARAMS = ("object", "name", "splines", "splineType", "reverse", "cyclic", "handleType", "points",
                             "side")


def _bezier_state(bp):
    return (bp.co.copy(), bp.handle_left.copy(), bp.handle_right.copy(), bp.handle_left_type, bp.handle_right_type,
            float(bp.radius), float(bp.tilt), float(bp.weight_softbody))


def _reverse_spline(sp):
    """Reverse a spline's points as curve.switch_direction does: handles and their types swap, tilt is negated."""
    if sp.type == "BEZIER":
        rows = [_bezier_state(bp) for bp in sp.bezier_points][::-1]
        for bp, (co, hl, hr, tl, tr, rad, tilt, wsb) in zip(sp.bezier_points, rows):
            # FREE first, so writing one handle cannot make Blender move the other to keep an ALIGNED or AUTO pair
            bp.handle_left_type = bp.handle_right_type = "FREE"
            bp.co = co
            bp.handle_left, bp.handle_right = hr, hl
            bp.handle_left_type, bp.handle_right_type = tr, tl
            bp.radius, bp.tilt, bp.weight_softbody = rad, -tilt, wsb
    else:
        rows = [(p.co.copy(), float(p.radius), float(p.tilt), float(p.weight_softbody)) for p in sp.points][::-1]
        for p, (co, rad, tilt, wsb) in zip(sp.points, rows):
            p.co = co
            p.radius, p.tilt, p.weight_softbody = rad, -tilt, wsb


def op_edit_curve_splines(params):
    """Edit a CURVE's splines: convert their type, reverse their direction, open or close them, set Bezier handle types.

    params:
      object (str)          required, a CURVE object
      splines [int]         the splines edited (default every one)
      splineType (str)      POLY | BEZIER | NURBS - converted by Spline.type, Blender's own conversion (a POLY of n
                            points becomes a BEZIER of n points; the reverse keeps the control points, not the handles)
      reverse (bool)        true reverses each spline's direction as curve.switch_direction does
      cyclic (bool|'TOGGLE') close (true) or open (false) each spline, or flip it
      handleType (str)      FREE | VECTOR | ALIGNED | AUTO (this build's enum) on BEZIER splines, with
      points [int]          the point indices on each spline (default every point) and
      side (str)            LEFT | RIGHT | BOTH (default BOTH)
    Applied in that order: type, reverse, cyclic, handles. Every value is checked before the first write. Reply: each
    spline before and after (type, points, cyclic, first and last point, handle types), and with handleType the handle
    positions of the edited points read back.
    """
    reject_unknown(params, EDIT_CURVE_SPLINES_PARAMS, "edit_curve_splines")
    tail = _CHANGED
    obj = _curve_object(take(params, "object", "name", required=True, kind=str), tail)
    cu = obj.data
    splines = list(cu.splines)
    idx = _indices(params.get("splines"), "splines", len(splines), "spline", tail)
    stype = take(params, "splineType", kind=str)
    if stype is not None:
        stype = stype.upper()
        if stype not in _SPLINE_TYPES:
            raise MifOpError("splineType is POLY, BEZIER or NURBS, not %r. %s" % (stype, tail))
    reverse = take_bool(params, "reverse", default=False)
    cyc = params.get("cyclic")
    if cyc is not None and not (isinstance(cyc, bool) or cyc == "TOGGLE"):
        raise MifOpError("cyclic is true, false or 'TOGGLE', not %r. %s" % (cyc, tail))
    htype = take(params, "handleType", kind=str)
    side = take(params, "side", kind=str)
    if (params.get("points") is not None or side is not None) and htype is None:
        raise MifOpError("points and side choose which handles handleType writes - give handleType with them. %s" % tail)
    if htype is not None:
        htype = htype.upper()
        valid = [e.identifier for e in bpy.types.BezierSplinePoint.bl_rna.properties["handle_left_type"].enum_items]
        if htype not in valid:
            raise MifOpError("handleType is one of this build's %s, not %r. %s" % (", ".join(valid), htype, tail))
        side = (side or "BOTH").upper()
        if side not in ("LEFT", "RIGHT", "BOTH"):
            raise MifOpError("side is LEFT, RIGHT or BOTH, not %r. %s" % (side, tail))
        not_bez = [i for i in idx if (stype or splines[i].type) != "BEZIER"]
        if not_bez:
            raise MifOpError("handleType sets Bezier handles, and spline(s) %s %s not BEZIER (%s) - pass splineType "
                             "BEZIER with it, or choose the Bezier splines. %s"
                             % (not_bez, "is" if len(not_bez) == 1 else "are",
                                ", ".join(stype or splines[i].type for i in not_bez), tail))
        point_idx = {}
        for i in idx:
            # a conversion keeps the point count (measured: POLY of 3 -> BEZIER of 3), so indices are checked against it
            n = len(_points_of(splines[i]))
            point_idx[i] = _indices(params.get("points"), "points", n, "point (spline %d has %d)" % (i, n), tail)
    if stype is None and not reverse and cyc is None and htype is None:
        raise MifOpError("nothing to do: give splineType, reverse, cyclic or handleType. %s" % tail)
    if stype is not None and stype != "BEZIER":
        few = [i for i in idx if stype == "NURBS" and len(_points_of(splines[i])) < 2]
        if few:
            raise MifOpError("a NURBS spline needs at least 2 points; spline(s) %s have fewer. %s" % (few, tail))

    before = [spline_row(splines[i], i) for i in idx]
    converted = []
    for i in idx:
        sp = cu.splines[i]
        if stype is not None and sp.type != stype:
            was = sp.type
            sp.type = stype
            converted.append({"spline": i, "from": was, "to": sp.type})
        if reverse:
            _reverse_spline(sp)
        if cyc is not None:
            # cyc is True, False or "TOGGLE" here - anything else was refused above - so no bool() of a caller value
            sp.use_cyclic_u = (not sp.use_cyclic_u) if cyc == "TOGGLE" else cyc is True
    handles = []
    if htype is not None:
        for i in idx:
            sp = cu.splines[i]
            for k in point_idx[i]:
                bp = sp.bezier_points[k]
                if side in ("LEFT", "BOTH"):
                    bp.handle_left_type = htype
                if side in ("RIGHT", "BOTH"):
                    bp.handle_right_type = htype
        cu.update_tag()
        bpy.context.view_layer.update()
        for i in idx:
            sp = cu.splines[i]
            for k in point_idx[i][:_LIST_DEFAULT]:
                bp = sp.bezier_points[k]
                handles.append({"spline": i, "point": k, "co": rnd(bp.co, 6),
                                "left": rnd(bp.handle_left, 6), "right": rnd(bp.handle_right, 6),
                                "leftType": bp.handle_left_type, "rightType": bp.handle_right_type})
    cu.update_tag()
    bpy.context.view_layer.update()
    after = [spline_row(cu.splines[i], i) for i in idx]
    out = {"object": obj.name, "splines": idx, "before": before, "after": after}
    if stype is not None:
        out["converted"] = converted
        if not converted:
            out["note"] = "every chosen spline was already %s" % stype
    if reverse:
        out["reversed"] = len(idx)
        out["reverseNote"] = "handles swapped and tilt negated, as Blender's Switch Direction does"
    if htype is not None:
        out.update({"handleType": htype, "side": side, "handles": handles,
                    "handlesTruncated": sum(len(v) for v in point_idx.values()) > len(handles)})
    return out


# --------------------------------------------------------------------------------------------------- curve_measure

CURVE_MEASURE_PARAMS = ("object", "name", "splines", "resolution", "listLimit")


def _uniform_scale(mw):
    """The scale of a matrix whose 3x3 is a uniform scale times a rotation, or None."""
    cols = [mw.col[i].xyz for i in range(3)]
    lens = [c.length for c in cols]
    s = max(lens)
    if s <= 0.0 or (max(lens) - min(lens)) > 1e-6 * s:
        return None
    for a in range(3):
        for b in range(a + 1, 3):
            if abs(cols[a].dot(cols[b])) > 1e-6 * s * s:
                return None
    return s


def _sampled_world(sp, mw, res):
    """World-space polyline of a POLY or BEZIER spline at `res` steps a Bezier segment."""
    # imported here: the offline refusal gate stubs mathutils as a module with no geometry submodule
    from mathutils.geometry import interpolate_bezier   # noqa: PLC0415
    if sp.type == "POLY":
        pts = [mw @ Vector(p.co[:3]) for p in sp.points]
        if sp.use_cyclic_u and len(pts) > 1:
            pts.append(pts[0])
        return pts
    bps = list(sp.bezier_points)
    segs = list(zip(bps, bps[1:]))
    if sp.use_cyclic_u and len(bps) > 1:
        segs.append((bps[-1], bps[0]))
    out = []
    for a, b in segs:
        run = interpolate_bezier(mw @ a.co, mw @ a.handle_right, mw @ b.handle_left, mw @ b.co, res + 1)
        out.extend(run if not out else run[1:])
    return out or [mw @ bps[0].co]


def _polyline_length(pts):
    return sum((b - a).length for a, b in zip(pts, pts[1:]))


def op_curve_measure(params):
    """The length of a CURVE's splines in metres, at the resolution Blender evaluates it, with their ends. Read-only.

    params:
      object (str)        required, a CURVE object
      splines [int]       which splines (default every one)
      resolution (int)    1-1024 steps a segment (default the curve's resolution_u, what it renders and what a Follow
                          Path travels)
      listLimit (int)     the spline rows listed (default 50)
    Reply: lengthM (the chosen splines' sum), per spline its type, points, cyclic, lengthLocal (Blender's
    calc_length in the curve's own space), lengthM (world, metres), chordM (first to last point, world; null when
    closed) and first and last control point in world space; scale, metresPerUnit and a note for what was not measured.
    """
    reject_unknown(params, CURVE_MEASURE_PARAMS, "curve_measure")
    tail = _MEASURED
    obj = _curve_object(take(params, "object", "name", required=True, kind=str), tail)
    cu = obj.data
    splines = list(cu.splines)
    idx = _indices(params.get("splines"), "splines", len(splines), "spline", tail)
    res = take_int(params, "resolution", default=int(cu.resolution_u))
    if not 1 <= res <= 1024:
        raise MifOpError("resolution is 1-1024 steps a segment, not %d. %s" % (res, tail))
    limit = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if not 1 <= limit <= 10000:
        raise MifOpError("listLimit is 1-10000, not %d. %s" % (limit, tail))
    bpy.context.view_layer.update()
    mw = obj.matrix_world.copy()
    mpu = float(getattr(bpy.context.scene.unit_settings, "scale_length", 1.0) or 1.0)
    s = _uniform_scale(mw)
    rows, total, unmeasured = [], 0.0, []
    for i in idx:
        sp = splines[i]
        pts = _points_of(sp)
        local = float(sp.calc_length(resolution=res))
        if s is not None:
            world = local * s
        elif sp.type in ("POLY", "BEZIER"):
            world = _polyline_length(_sampled_world(sp, mw, res))
        else:
            world = None
            unmeasured.append(i)
        first = mw @ Vector(pts[0].co[:3])
        last = mw @ Vector(pts[-1].co[:3])
        row = {"spline": i, "type": sp.type, "points": len(pts), "cyclic": bool(sp.use_cyclic_u),
               "lengthLocal": round(local, 6), "lengthM": round(world * mpu, 6) if world is not None else None,
               "chordM": None if sp.use_cyclic_u else round((last - first).length * mpu, 6),
               "firstWorld": rnd(first, 6), "lastWorld": rnd(last, 6)}
        if sp.type == "NURBS":
            row["endpointNote"] = ("a NURBS spline passes through its first and last control points only with "
                                   "use_endpoint_u on (%s here)" % bool(sp.use_endpoint_u))
        rows.append(row)
        if world is not None:
            total += world
    out = {"object": obj.name, "resolution": res, "splineCount": len(idx), "lengthM": round(total * mpu, 6),
           "metresPerUnit": mpu, "scale": round(s, 6) if s is not None else rnd(obj.matrix_world.to_scale(), 6),
           "uniformScale": s is not None, "splines": rows[:limit], "truncated": len(rows) > limit,
           "lengthSource": ("Spline.calc_length at the resolution, times the uniform scale" if s is not None else
                            "sampled in world space at the resolution (a non-uniform scale)")}
    if unmeasured:
        out["notMeasured"] = unmeasured
        out["notMeasuredNote"] = ("NURBS spline(s) %s under a non-uniform scale: Blender gives Python no NURBS evaluator, "
                                  "so their world length is not in lengthM (lengthLocal is)" % unmeasured)
    mods = [m.name for m in obj.modifiers]
    if mods:
        out["modifiersNotApplied"] = mods
        out["modifierNote"] = "measured as authored: the modifiers on '%s' are not in these lengths" % obj.name
    if any(not math.isfinite(r["lengthLocal"]) for r in rows):
        out["warning"] = "a length is not a finite number - a control point holds NaN or infinity"
    return out


# ================================================================================ point edits (wave 2, 2026-11-29)
# THE SPLINES ARE REBUILT, NOT PATCHED. Blender's data API adds points only at a spline's end (bezier_points.add,
# points.add) and makes splines only at the curve's end (splines.new), and it removes neither a point nor a spline in
# the middle; so an op that inserts, removes or replaces points snapshots EVERY spline of the curve, clears them and
# writes them back in their order with the edited ones changed. Spline indices are unchanged (but curve_make_segment,
# which says which moved), and every spline setting the API writes travels with its spline (_SPLINE_ATTRS).
# A curve with shape keys is refused by these writers: a key block holds one value per point of the curve as it was.

_SPLINE_ATTRS = ("use_cyclic_u", "use_endpoint_u", "use_bezier_u", "use_smooth", "material_index",
                 "tilt_interpolation", "radius_interpolation", "resolution_u", "hide", "order_u")
_MEASURE_RES = 64           # a design choice: the resolution the before/after lengths are read at, close to the true
                            # length (a unit circle reads 6.2836 at 64 against 2 pi = 6.2832, see LENGTH above)


def _writable_curve(name, tail, verb):
    """A CURVE these writers can rebuild: in object mode, local, no shape keys."""
    obj = _curve_object(name, tail)
    require_editable(obj, verb)
    if obj.mode != "OBJECT":
        raise MifOpError("'%s' is in %s mode, and an edit-mode curve keeps its own copy of the points that overwrites "
                         "these writes when it leaves - leave edit mode first. %s" % (obj.name, obj.mode, tail))
    if obj.data.shape_keys is not None:
        raise MifOpError("curve '%s' has shape keys, which hold one value per point of the curve as it is - %s would "
                         "leave them out of step. %s" % (obj.name, verb, tail))
    if obj.data.users > 1:
        users = [o.name for o in bpy.data.objects if o.data is obj.data]
        raise MifOpError("curve data '%s' is shared by %s; the edit would change every one of them. Make it single-user "
                         "first. %s" % (obj.data.name, ", ".join(users), tail))
    return obj


def _inverse(obj, tail):
    mw = obj.matrix_world.copy()
    if abs(mw.to_3x3().determinant()) < 1e-12:
        raise MifOpError("'%s' has a zero scale on an axis, so a world position cannot be put back in its space. %s"
                         % (obj.name, tail))
    return mw, mw.inverted()


def _snap_spline(sp):
    """A spline as plain data: its type, settings and points (Bezier co + handles + types, or 4D co)."""
    snap = {"type": sp.type, "attrs": {a: getattr(sp, a) for a in _SPLINE_ATTRS if hasattr(sp, a)}}
    if sp.type == "BEZIER":
        snap["points"] = [{"co": bp.co.copy(), "hl": bp.handle_left.copy(), "hr": bp.handle_right.copy(),
                           "tl": bp.handle_left_type, "tr": bp.handle_right_type, "radius": float(bp.radius),
                           "tilt": float(bp.tilt), "wsb": float(bp.weight_softbody)} for bp in sp.bezier_points]
    else:
        snap["points"] = [{"co": Vector(p.co[:3]), "w": float(p.co[3]), "radius": float(p.radius),
                           "tilt": float(p.tilt), "wsb": float(p.weight_softbody)} for p in sp.points]
    return snap


def _write_spline(cu, snap):
    sp = cu.splines.new(snap["type"])
    pts = snap["points"]
    if snap["type"] == "BEZIER":
        if len(pts) > 1:
            sp.bezier_points.add(len(pts) - 1)
        for bp, p in zip(sp.bezier_points, pts):
            bp.handle_left_type = bp.handle_right_type = "FREE"   # positions first, so no type moves a handle
            bp.co, bp.handle_left, bp.handle_right = p["co"], p["hl"], p["hr"]
            bp.radius, bp.tilt, bp.weight_softbody = p["radius"], p["tilt"], p["wsb"]
        for bp, p in zip(sp.bezier_points, pts):
            bp.handle_left_type, bp.handle_right_type = p["tl"], p["tr"]
    else:
        if len(pts) > 1:
            sp.points.add(len(pts) - 1)
        for q, p in zip(sp.points, pts):
            q.co = (p["co"][0], p["co"][1], p["co"][2], p.get("w", 1.0))
            q.radius, q.tilt, q.weight_softbody = p["radius"], p["tilt"], p["wsb"]
    for a, v in snap["attrs"].items():                    # order_u last: Blender clamps it to the point count
        try:
            setattr(sp, a, v)
        except (TypeError, ValueError, AttributeError):
            pass
    return sp


def _rewrite(obj, snaps):
    cu = obj.data
    cu.splines.clear()
    for s in snaps:
        _write_spline(cu, s)
    cu.update_tag()
    bpy.context.view_layer.update()


def _snaps_read_back(obj, snaps, idx):
    """The settled read-back: each chosen spline's points re-read off the curve after _rewrite and compared
    with the plan - position (object space), radius and tilt. Handles are not compared: a non-FREE handle type is put
    back after the positions, and Blender recomputes an AUTO or VECTOR handle from its neighbours."""
    worst = {"co": 0.0, "radius": 0.0, "tilt": 0.0}
    size = 1.0                          # float32 storage: the tolerance grows with the largest value written
    n = 0
    for i in idx:
        sp = obj.data.splines[i]
        live = _points_of(sp)
        plan = snaps[i]["points"]
        if len(live) != len(plan):
            return {"points": n, "matches": False, "countMismatch": {"spline": i, "planned": len(plan),
                                                                     "read": len(live)}}
        for q, p in zip(live, plan):
            worst["co"] = max(worst["co"], (Vector(q.co[:3]) - p["co"]).length)
            worst["radius"] = max(worst["radius"], abs(q.radius - p["radius"]))
            worst["tilt"] = max(worst["tilt"], abs(q.tilt - p["tilt"]))
            size = max(size, max(abs(c) for c in p["co"]), abs(p["radius"]), abs(p["tilt"]))
            n += 1
    return {"points": n, "maxError": round(worst["co"], 9), "maxRadiusError": round(worst["radius"], 9),
            "maxTiltError": round(worst["tilt"], 9), "matches": max(worst.values()) <= 1e-5 * size}


def _lengths(obj, idx):
    """World metres of the chosen splines at _MEASURE_RES, or None for a NURBS one under a non-uniform scale."""
    mw = obj.matrix_world
    s = _uniform_scale(mw)
    mpu = _mpu()
    out = []
    for i in idx:
        sp = obj.data.splines[i]
        if s is not None:
            out.append(round(float(sp.calc_length(resolution=_MEASURE_RES)) * s * mpu, 6))
        elif sp.type in ("POLY", "BEZIER"):
            out.append(round(_polyline_length(_sampled_world(sp, mw, _MEASURE_RES)) * mpu, 6))
        else:
            out.append(None)
    return out


def _mpu():
    return float(getattr(bpy.context.scene.unit_settings, "scale_length", 1.0) or 1.0)


def _no_nurbs(obj, idx, op, tail):
    bad = [i for i in idx if obj.data.splines[i].type == "NURBS"]
    if bad:
        raise MifOpError("spline(s) %s of '%s' are NURBS, and %s needs the curve's shape, which Blender gives Python no "
                         "evaluator for. Convert them with edit_curve_splines splineType BEZIER or POLY first (that "
                         "keeps the control points, not the shape), or choose the other splines. %s"
                         % (bad, obj.name, op, tail))


def _cubic(p0, p1, p2, p3, t):
    u = 1.0 - t
    return p0 * (u * u * u) + p1 * (3 * u * u * t) + p2 * (3 * u * t * t) + p3 * (t * t * t)


def _cubic_d1(p0, p1, p2, p3, t):
    u = 1.0 - t
    return (p1 - p0) * (3 * u * u) + (p2 - p1) * (6 * u * t) + (p3 - p2) * (3 * t * t)


def _cubic_d2(p0, p1, p2, p3, t):
    return (p2 - p1 * 2 + p0) * (6 * (1.0 - t)) + (p3 - p2 * 2 + p1) * (6 * t)


def _bez_segments(sp, mw):
    """[(i, j, P0, P1, P2, P3)] world control points of each Bezier segment, the closing one when cyclic."""
    bps = list(sp.bezier_points)
    pairs = [(i, i + 1) for i in range(len(bps) - 1)]
    if sp.use_cyclic_u and len(bps) > 1:
        pairs.append((len(bps) - 1, 0))
    return [(i, j, mw @ bps[i].co, mw @ bps[i].handle_right, mw @ bps[j].handle_left, mw @ bps[j].co)
            for i, j in pairs]


def _dense_world(sp, mw, res):
    """The spline's evaluated shape in world space as [(point, radius, tilt)], `res` steps a Bezier segment; a POLY
    spline is its own points. The closing segment is included for a cyclic spline (the first point repeated last)."""
    if sp.type == "POLY":
        rows = [(mw @ Vector(p.co[:3]), float(p.radius), float(p.tilt)) for p in sp.points]
        if sp.use_cyclic_u and len(rows) > 1:
            rows.append(rows[0])
        return rows
    bps = list(sp.bezier_points)
    out = []
    for i, j, p0, p1, p2, p3 in _bez_segments(sp, mw):
        ra, rb, ta, tb = bps[i].radius, bps[j].radius, bps[i].tilt, bps[j].tilt
        for k in range(0 if not out else 1, res + 1):
            t = k / float(res)
            out.append((_cubic(p0, p1, p2, p3, t), ra + (rb - ra) * t, ta + (tb - ta) * t))
    return out or [(mw @ bps[0].co, float(bps[0].radius), float(bps[0].tilt))]


def _arc(rows):
    acc = [0.0]
    for a, b in zip(rows, rows[1:]):
        acc.append(acc[-1] + (b[0] - a[0]).length)
    return acc


def _at_arc(rows, acc, s):
    """(point, radius, tilt) at arc length s along a dense polyline."""
    if s <= 0.0:
        return rows[0]
    if s >= acc[-1]:
        return rows[-1]
    lo, hi = 0, len(acc) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if acc[mid] <= s:
            lo = mid
        else:
            hi = mid
    span = acc[hi] - acc[lo]
    f = (s - acc[lo]) / span if span > 0 else 0.0
    a, b = rows[lo], rows[hi]
    return (a[0].lerp(b[0], f), a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f)


def _bez_point(co, hl, hr, tl, tr, radius, tilt, wsb=1.0):
    return {"co": co, "hl": hl, "hr": hr, "tl": tl, "tr": tr, "radius": radius, "tilt": tilt, "wsb": wsb}


def _auto_bezier(local_rows, cyclic):
    """Bezier points through [(co, radius, tilt)] with AUTO handles (Blender places them)."""
    out = []
    for k, (co, rad, tilt) in enumerate(local_rows):
        prev = local_rows[k - 1][0] if k else co
        nxt = local_rows[k + 1][0] if k + 1 < len(local_rows) else co
        out.append(_bez_point(co, co + (prev - co) / 3.0, co + (nxt - co) / 3.0, "AUTO", "AUTO", rad, tilt))
    return out


def _poly_points(local_rows):
    return [{"co": co, "w": 1.0, "radius": rad, "tilt": tilt, "wsb": 1.0} for co, rad, tilt in local_rows]


def _point_count(obj, i):
    return len(_points_of(obj.data.splines[i]))


# ------------------------------------------------------------------------------------------------ curve_subdivide

CURVE_SUBDIVIDE_PARAMS = ("object", "name", "splines", "cuts", "segments")


def _split_bezier(p0, p1, p2, p3, t):
    """de Casteljau at t -> (left P0..P3, right P0..P3): the same curve, exactly."""
    a, b, c = p0.lerp(p1, t), p1.lerp(p2, t), p2.lerp(p3, t)
    d, e = a.lerp(b, t), b.lerp(c, t)
    f = d.lerp(e, t)
    return (p0, a, d, f), (f, e, c, p3)


def op_curve_subdivide(params):
    """Insert points into a CURVE's segments without changing its shape: Bezier segments split exactly, POLY segments
    at even steps.

    params:
      object (str)       required, a CURVE object in object mode, without shape keys
      splines [int]      the splines (default every one); NURBS ones are refused (their shape needs an evaluator)
      cuts (int)         1-100 new points in each chosen segment (default 1), at even steps of its parameter
      segments [int]     the segment indices on each spline (segment k runs from point k to k + 1; a cyclic spline's
                         last segment closes it), default every one
    A Bezier segment is split by de Casteljau, so the curve keeps its shape exactly: the new points are ALIGNED, and an
    end point whose handle had to shorten keeps its handle positions with AUTO read as ALIGNED and VECTOR as FREE
    (Blender would recompute those and move the shape). Radius and tilt are interpolated. Reply: per spline the points
    before and after, the world length at resolution 64 before and after, and the handle types changed.
    """
    reject_unknown(params, CURVE_SUBDIVIDE_PARAMS, "curve_subdivide")
    tail = _CHANGED
    obj = _writable_curve(take(params, "object", "name", required=True, kind=str), tail, "subdivide")
    idx = _indices(params.get("splines"), "splines", len(obj.data.splines), "spline", tail)
    _no_nurbs(obj, idx, "curve_subdivide", tail)
    cuts = take_int(params, "cuts", default=1)
    if not 1 <= cuts <= 100:
        raise MifOpError("cuts is 1-100 new points a segment, not %d. %s" % (cuts, tail))
    seg_pick = {}
    for i in idx:
        sp = obj.data.splines[i]
        n = len(_points_of(sp))
        nseg = n if (sp.use_cyclic_u and n > 1) else n - 1
        if nseg < 1:
            raise MifOpError("spline %d has one point and no segment to subdivide. %s" % (i, tail))
        seg_pick[i] = set(_indices(params.get("segments"), "segments", nseg, "segment (spline %d has %d)" % (i, nseg),
                                   tail))
    before_pts = [_point_count(obj, i) for i in idx]
    len_before = _lengths(obj, idx)
    snaps = [_snap_spline(sp) for sp in obj.data.splines]
    retyped = []
    for i in idx:
        snap = snaps[i]
        pts = snap["points"]
        n = len(pts)
        cyc = bool(snap["attrs"].get("use_cyclic_u")) and n > 1
        out = []
        for k in range(n):
            out.append(dict(pts[k]))
            if k not in seg_pick[i] or (k == n - 1 and not cyc):
                continue
            a, b = out[-1], pts[(k + 1) % n]
            if snap["type"] == "POLY":
                for c in range(1, cuts + 1):
                    t = c / float(cuts + 1)
                    out.append({"co": a["co"].lerp(b["co"], t), "w": a["w"] + (b["w"] - a["w"]) * t,
                                "radius": a["radius"] + (b["radius"] - a["radius"]) * t,
                                "tilt": a["tilt"] + (b["tilt"] - a["tilt"]) * t, "wsb": a["wsb"]})
                continue
            rest = (a["co"], a["hr"], b["hl"], b["co"])
            made = []
            done = 0.0
            for c in range(1, cuts + 1):
                t_abs = c / float(cuts + 1)
                left, rest = _split_bezier(*rest, t=(t_abs - done) / (1.0 - done))
                done = t_abs
                made.append((left, t_abs))
            a["hr"] = made[0][0][1]
            for m, (left, t_abs) in enumerate(made):
                nxt = made[m + 1][0] if m + 1 < len(made) else rest
                out.append(_bez_point(left[3].copy(), left[2].copy(), nxt[1].copy(), "ALIGNED", "ALIGNED",
                                      a["radius"] + (b["radius"] - a["radius"]) * t_abs,
                                      a["tilt"] + (b["tilt"] - a["tilt"]) * t_abs, a["wsb"]))
            # b's left handle: the last piece's; b may be out[0] (the closing segment) or the next original point
            target = out[0] if k == n - 1 else None
            new_hl = rest[2].copy()
            if target is not None:
                target["hl"] = new_hl
            else:
                pts[k + 1] = dict(pts[k + 1], hl=new_hl)
            for holder, which in ((a, None), (target if target is not None else pts[k + 1], None)):
                for side in ("tl", "tr"):
                    t0 = holder[side]
                    if t0 in ("AUTO", "VECTOR"):
                        holder[side] = "ALIGNED" if t0 == "AUTO" else "FREE"
                        retyped.append({"spline": i, "from": t0, "to": holder[side]})
        snap["points"] = out
    _rewrite(obj, snaps)
    rows = []
    len_after = _lengths(obj, idx)
    for n0, i, lb, la in zip(before_pts, idx, len_before, len_after):
        rows.append({"spline": i, "type": obj.data.splines[i].type, "pointsBefore": n0,
                     "pointsAfter": _point_count(obj, i), "lengthBeforeM": lb, "lengthAfterM": la})
    return {"object": obj.name, "cuts": cuts, "splines": rows, "lengthResolution": _MEASURE_RES,
            "handleTypesChanged": len(retyped),
            "handleNote": ("handles kept where de Casteljau put them: AUTO read as ALIGNED, VECTOR as FREE on the "
                           "split segments' end points" if retyped else None)}


# --------------------------------------------------------------------------------------------------- curve_extend

CURVE_EXTEND_PARAMS = ("object", "name", "spline", "end", "points", "length", "count")


def op_curve_extend(params):
    """Extrude a CURVE spline's end: new points after its last point (or before its first), at world positions or
    straight on along the end's direction.

    params:
      object (str)      required, a CURVE object in object mode, without shape keys
      spline (int)      which spline (default 0); a cyclic one has no end and is refused
      end (str)         END (default) or START
      points [[x,y,z]]  world positions of the new points, in order outward from the end; or
      length (m)        how far the new points run on along the end's direction (the end handle's, or the last
                        segment's), with
      count (int)       1-1000 points spread evenly over that length (default 1)
    New Bezier points take AUTO handles (Blender places them); every new point takes the end point's radius and tilt,
    and a NURBS point weight 1. Reply: the spline's points before and after, its new end in world space, and its world
    length at resolution 64 before and after.
    """
    reject_unknown(params, CURVE_EXTEND_PARAMS, "curve_extend")
    tail = _CHANGED
    obj = _writable_curve(take(params, "object", "name", required=True, kind=str), tail, "extend")
    i = take_int(params, "spline", default=0)
    n_spl = len(obj.data.splines)
    if not 0 <= i < n_spl:
        raise MifOpError("spline %d is outside 0-%d. %s" % (i, n_spl - 1, tail))
    sp = obj.data.splines[i]
    if sp.use_cyclic_u:
        raise MifOpError("spline %d is cyclic and has no end to extend - open it with edit_curve_splines cyclic false "
                         "first. %s" % (i, tail))
    end = str(take(params, "end", default="END", kind=str)).upper()
    if end not in ("END", "START"):
        raise MifOpError("end is END or START, not %r. %s" % (end, tail))
    raw = params.get("points")
    has_len = params.get("length") is not None
    if raw is not None and has_len:
        raise MifOpError("give points or length, not both. %s" % tail)
    if raw is None and not has_len:
        raise MifOpError("give points (world positions) or length (metres along the end's direction). %s" % tail)
    if params.get("count") is not None and not has_len:
        raise MifOpError("count spreads points over length - give length with it. %s" % tail)
    mw, inv = _inverse(obj, tail)
    snaps = [_snap_spline(s) for s in obj.data.splines]
    pts = snaps[i]["points"]
    endp = pts[-1] if end == "END" else pts[0]
    end_world = mw @ endp["co"]
    if raw is not None:
        if not isinstance(raw, (list, tuple)) or not raw or len(raw) > 1000:
            raise MifOpError("points is 1-1000 world positions [[x, y, z], ...], not %r. %s" % (raw, tail))
        world = []
        for k, p in enumerate(raw):
            if not isinstance(p, (list, tuple)) or len(p) != 3:
                raise MifOpError("points[%d] is [x, y, z], not %r. %s" % (k, p, tail))
            try:
                world.append(Vector(finite_floats(p, "points[%d]" % k)))
            except MifOpError as exc:
                raise MifOpError("%s %s" % (exc, tail))
    else:
        length = take_float(params, "length") / _mpu()
        if not length > 0:
            raise MifOpError("length is above 0 metres. %s" % tail)
        count = take_int(params, "count", default=1)
        if not 1 <= count <= 1000:
            raise MifOpError("count is 1-1000, not %d. %s" % (count, tail))
        if sp.type == "BEZIER":
            bp = sp.bezier_points[-1] if end == "END" else sp.bezier_points[0]
            d = (mw @ (bp.handle_right if end == "END" else bp.handle_left)) - end_world
        else:
            d = Vector((0.0, 0.0, 0.0))
        if d.length < 1e-9 and len(pts) > 1:
            other = pts[-2] if end == "END" else pts[1]
            d = end_world - (mw @ other["co"])
        if d.length < 1e-9:
            raise MifOpError("spline %d's end has no direction (one point, or its last two coincide) - give points "
                             "instead. %s" % (i, tail))
        d.normalize()
        world = [end_world + d * (length * k / count) for k in range(1, count + 1)]
    len_before = _lengths(obj, [i])[0]
    n0 = len(pts)
    rows = [(inv @ w, endp["radius"], endp["tilt"]) for w in world]
    if sp.type == "BEZIER":
        chain = [(endp["co"], endp["radius"], endp["tilt"])] + rows
        new = _auto_bezier(chain, False)[1:]
    else:
        new = _poly_points(rows)
    snaps[i]["points"] = pts + new if end == "END" else new[::-1] + pts
    _rewrite(obj, snaps)
    sp = obj.data.splines[i]
    q = _points_of(sp)
    return {"object": obj.name, "spline": i, "end": end, "added": len(new), "pointsBefore": n0, "pointsAfter": len(q),
            "newEndWorld": rnd(mw @ Vector((q[-1] if end == "END" else q[0]).co[:3]), 6),
            "lengthBeforeM": len_before, "lengthAfterM": _lengths(obj, [i])[0], "lengthResolution": _MEASURE_RES,
            "handleNote": "new Bezier points have AUTO handles" if sp.type == "BEZIER" else None}


# --------------------------------------------------------------------------------------------- curve_make_segment

CURVE_MAKE_SEGMENT_PARAMS = ("object", "name", "splines", "ends")


def op_curve_make_segment(params):
    """Join two open splines of one CURVE into one by a new segment between an end of each - Blender's Make Segment.

    params:
      object (str)      required, a CURVE object in object mode, without shape keys
      splines [a, b]    the two spline indices, of one type (two BEZIER, two POLY, or two NURBS)
      ends [ea, eb]     which end of each is joined, START or END (default: the closest pair of ends, measured)
    The joined spline keeps the first spline's settings and takes its index; the second is removed, so every spline
    after it moves down one index (the reply says which). A spline joined at its START is turned round as Blender's
    Switch Direction does (handles swap, tilt negated). Reply: the joined spline read back, the gap the new segment
    spans (world metres), and the index map.
    """
    reject_unknown(params, CURVE_MAKE_SEGMENT_PARAMS, "curve_make_segment")
    tail = _CHANGED
    obj = _writable_curve(take(params, "object", "name", required=True, kind=str), tail, "join splines of")
    n_spl = len(obj.data.splines)
    raw = params.get("splines")
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise MifOpError("splines is the two spline indices to join, [a, b], not %r. %s" % (raw, tail))
    a, b = _indices(list(raw), "splines", n_spl, "spline", tail)
    sa, sb = obj.data.splines[a], obj.data.splines[b]
    if sa.type != sb.type:
        raise MifOpError("spline %d is %s and spline %d %s - convert one with edit_curve_splines splineType first. %s"
                         % (a, sa.type, b, sb.type, tail))
    cyc = [k for k, s in ((a, sa), (b, sb)) if s.use_cyclic_u]
    if cyc:
        raise MifOpError("spline(s) %s are cyclic and have no free end - open them with edit_curve_splines cyclic "
                         "false first. %s" % (cyc, tail))
    mw = obj.matrix_world
    ends = params.get("ends")
    pa, pb = _points_of(sa), _points_of(sb)
    ea_pts = {"START": mw @ Vector(pa[0].co[:3]), "END": mw @ Vector(pa[-1].co[:3])}
    eb_pts = {"START": mw @ Vector(pb[0].co[:3]), "END": mw @ Vector(pb[-1].co[:3])}
    if ends is None:
        ea, eb = min(((x, y) for x in ("END", "START") for y in ("START", "END")),
                     key=lambda xy: (ea_pts[xy[0]] - eb_pts[xy[1]]).length)
        chosen = "closest"
    else:
        if not isinstance(ends, (list, tuple)) or len(ends) != 2 or any(
                not isinstance(e, str) or e.upper() not in ("START", "END") for e in ends):
            raise MifOpError("ends is [START|END, START|END], one for each spline, not %r. %s" % (ends, tail))
        ea, eb = ends[0].upper(), ends[1].upper()
        chosen = "given"
    gap = (ea_pts[ea] - eb_pts[eb]).length * _mpu()
    na, nb = len(pa), len(pb)
    snaps = [_snap_spline(s) for s in obj.data.splines]

    def turned(snap):
        pts = snap["points"][::-1]
        if snap["type"] == "BEZIER":
            return [dict(p, hl=p["hr"], hr=p["hl"], tl=p["tr"], tr=p["tl"], tilt=-p["tilt"]) for p in pts]
        return [dict(p, tilt=-p["tilt"]) for p in pts]
    first = snaps[a]["points"] if ea == "END" else turned(snaps[a])
    second = snaps[b]["points"] if eb == "START" else turned(snaps[b])
    joined = dict(snaps[a], points=first + second)
    order = [k for k in range(n_spl) if k != b]
    new_snaps = [joined if k == a else snaps[k] for k in order]
    _rewrite(obj, new_snaps)
    new_a = order.index(a)
    moved = {str(k): order.index(k) for k in order if order.index(k) != k}
    return {"object": obj.name, "joined": [a, b], "ends": [ea, eb], "endsChosen": chosen, "gapM": round(gap, 6),
            "spline": spline_row(obj.data.splines[new_a], new_a), "pointsBefore": [na, nb],
            "pointsAfter": len(_points_of(obj.data.splines[new_a])), "splineCount": len(obj.data.splines),
            "removed": b, "indexMoved": moved,
            "turned": [k for k, e, keep in ((a, ea, "END"), (b, eb, "START")) if e != keep]}


# --------------------------------------------------------------------------------------------------- curve_smooth

CURVE_SMOOTH_PARAMS = ("object", "name", "splines", "channel", "iterations", "factor")


def op_curve_smooth(params):
    """Smooth a CURVE's splines - their point positions, radii or tilts - by moving each point toward its neighbours'
    mean, Blender's Smooth / Smooth Curve Radius / Smooth Curve Tilt.

    params:
      object (str)       required, a CURVE object in object mode, without shape keys
      splines [int]      the splines (default every one)
      channel (str)      POSITION (default), RADIUS or TILT
      iterations (int)   1-500 passes (default 1)
      factor (float)     0-1, how far each pass moves a value toward the mean of its two neighbours (default 0.5)
    An open spline's end points keep their values; on a cyclic one every point moves. A Bezier point's handles move
    with it. NURBS control points smooth as points. Reply: per spline the largest move (world metres, or the radius or
    tilt change) and, for POSITION, the world length at resolution 64 before and after.
    """
    reject_unknown(params, CURVE_SMOOTH_PARAMS, "curve_smooth")
    tail = _CHANGED
    obj = _writable_curve(take(params, "object", "name", required=True, kind=str), tail, "smooth")
    idx = _indices(params.get("splines"), "splines", len(obj.data.splines), "spline", tail)
    channel = str(take(params, "channel", default="POSITION", kind=str)).upper()
    if channel not in ("POSITION", "RADIUS", "TILT"):
        raise MifOpError("channel is POSITION, RADIUS or TILT, not %r. %s" % (channel, tail))
    iters = take_int(params, "iterations", default=1)
    if not 1 <= iters <= 500:
        raise MifOpError("iterations is 1-500, not %d. %s" % (iters, tail))
    factor = take_float(params, "factor", default=0.5)
    if not 0.0 <= factor <= 1.0:
        raise MifOpError("factor is 0-1, not %s. %s" % (factor, tail))
    mw = obj.matrix_world.copy()
    len_before = _lengths(obj, idx) if channel == "POSITION" else None
    snaps = [_snap_spline(sp) for sp in obj.data.splines]
    moves = []
    key = {"RADIUS": "radius", "TILT": "tilt"}.get(channel)
    for i in idx:
        pts = snaps[i]["points"]
        n = len(pts)
        cyc = bool(snaps[i]["attrs"].get("use_cyclic_u")) and n > 2
        inner = range(n) if cyc else range(1, n - 1)
        if channel == "POSITION":
            start = [p["co"].copy() for p in pts]
            for _ in range(iters):
                prev = [p["co"].copy() for p in pts]
                for k in inner:
                    mean = (prev[k - 1] + prev[(k + 1) % n]) * 0.5
                    delta = (mean - prev[k]) * factor
                    pts[k]["co"] = prev[k] + delta
                    if "hl" in pts[k]:
                        pts[k]["hl"] = pts[k]["hl"] + delta
                        pts[k]["hr"] = pts[k]["hr"] + delta
            worst = max([((mw @ p["co"]) - (mw @ s)).length for p, s in zip(pts, start)] or [0.0]) * _mpu()
        else:
            start = [p[key] for p in pts]
            for _ in range(iters):
                prev = [p[key] for p in pts]
                for k in inner:
                    pts[k][key] = prev[k] + ((prev[k - 1] + prev[(k + 1) % n]) * 0.5 - prev[k]) * factor
            worst = max([abs(p[key] - s) for p, s in zip(pts, start)] or [0.0])
        moves.append(round(worst, 6))
    _rewrite(obj, snaps)
    back = _snaps_read_back(obj, snaps, idx)
    if not back["matches"]:
        raise MifOpError("curve_smooth rewrote '%s' and the curve read back differs from the smoothed plan: %s. The "
                         "curve WAS changed." % (obj.name, back))
    len_after = _lengths(obj, idx) if channel == "POSITION" else None
    rows = []
    for k, i in enumerate(idx):
        row = {"spline": i, "type": obj.data.splines[i].type, "points": _point_count(obj, i),
               ("maxMoveM" if channel == "POSITION" else "maxChange"): moves[k]}
        if channel == "POSITION":
            row.update(lengthBeforeM=len_before[k], lengthAfterM=len_after[k])
        else:
            row["radii" if channel == "RADIUS" else "tilts"] = [round(getattr(p, key), 6) for p in _points_of(obj.data.splines[i])][
                :_LIST_DEFAULT]
        rows.append(row)
    return {"object": obj.name, "channel": channel, "iterations": iters, "factor": factor, "splines": rows,
            "lengthResolution": _MEASURE_RES if channel == "POSITION" else None,
            "tiltUnit": "radians" if channel == "TILT" else None, "readBack": back}


# ------------------------------------------------------------------------------------------------- curve_resample

CURVE_RESAMPLE_PARAMS = ("object", "name", "splines", "count", "spacing", "splineType", "resolution")


def op_curve_resample(params):
    """Resample a CURVE's splines to points evenly spaced along their length - by a count or a spacing in metres - as
    POLY or BEZIER.

    params:
      object (str)        required, a CURVE object in object mode, without shape keys
      splines [int]       the splines (default every one); NURBS ones are refused
      count (int)         2-10000 points a spline (a cyclic spline's points go round it), or
      spacing (m)         the distance along the curve between points; the count is the nearest that fits it evenly
      splineType (str)    POLY (default) or BEZIER (AUTO handles through the new points)
      resolution (int)    1-1024 steps a Bezier segment the shape is read at (default 64)
    The new points lie on the curve as it was, at equal distances along it; radius and tilt are carried. Reply: per
    spline the points before and after, the spacing along the curve, the shortest and longest gap straight between
    neighbours, and the world length at resolution 64 before and after.
    """
    reject_unknown(params, CURVE_RESAMPLE_PARAMS, "curve_resample")
    tail = _CHANGED
    obj = _writable_curve(take(params, "object", "name", required=True, kind=str), tail, "resample")
    idx = _indices(params.get("splines"), "splines", len(obj.data.splines), "spline", tail)
    _no_nurbs(obj, idx, "curve_resample", tail)
    has_c, has_s = params.get("count") is not None, params.get("spacing") is not None
    if has_c == has_s:
        raise MifOpError("give count or spacing (one of them). %s" % tail)
    count = take_int(params, "count") if has_c else None
    if count is not None and not 2 <= count <= 10000:
        raise MifOpError("count is 2-10000, not %d. %s" % (count, tail))
    spacing = take_float(params, "spacing") if has_s else None
    if spacing is not None and not spacing > 0:
        raise MifOpError("spacing is above 0 metres. %s" % tail)
    stype = str(take(params, "splineType", default="POLY", kind=str)).upper()
    if stype not in ("POLY", "BEZIER"):
        raise MifOpError("splineType is POLY or BEZIER, not %r. %s" % (stype, tail))
    res = take_int(params, "resolution", default=_MEASURE_RES)
    if not 1 <= res <= 1024:
        raise MifOpError("resolution is 1-1024, not %d. %s" % (res, tail))
    mw, inv = _inverse(obj, tail)
    mpu = _mpu()
    plans = []
    for i in idx:
        sp = obj.data.splines[i]
        rows = _dense_world(sp, mw, res)
        acc = _arc(rows)
        total = acc[-1]
        if total <= 1e-12:
            raise MifOpError("spline %d has no length to resample. %s" % (i, tail))
        cyc = bool(sp.use_cyclic_u)
        if count is not None:
            n = count
        else:
            steps = max(1, int(round(total * mpu / spacing)))
            n = steps if cyc else steps + 1
            if n > 10000:
                raise MifOpError("spacing %g m gives %d points on spline %d, more than 10000. %s"
                                 % (spacing, n, i, tail))
            n = max(n, 3 if cyc else 2)
        if cyc and n < 3:
            raise MifOpError("a cyclic spline needs at least 3 points, not %d. %s" % (n, tail))
        step = total / (n if cyc else n - 1)
        plans.append((i, [_at_arc(rows, acc, step * k) for k in range(n)], step, cyc))
    before_pts = [_point_count(obj, i) for i in idx]
    len_before = _lengths(obj, idx)
    snaps = [_snap_spline(sp) for sp in obj.data.splines]
    gaps = {}
    for i, world_rows, step, cyc in plans:
        local = [(inv @ p, r, t) for p, r, t in world_rows]
        chords = [(world_rows[k + 1][0] - world_rows[k][0]).length for k in range(len(world_rows) - 1)]
        if cyc:
            chords.append((world_rows[0][0] - world_rows[-1][0]).length)
        gaps[i] = (step, min(chords), max(chords))
        snap = snaps[i]
        snap["type"] = stype
        snap["points"] = _auto_bezier(local, cyc) if stype == "BEZIER" else _poly_points(local)
        snap["attrs"] = {k: v for k, v in snap["attrs"].items() if k not in ("order_u", "use_endpoint_u",
                                                                           "use_bezier_u")}
    _rewrite(obj, snaps)
    len_after = _lengths(obj, idx)
    rows = []
    for k, i in enumerate(idx):
        step, lo, hi = gaps[i]
        rows.append({"spline": i, "type": obj.data.splines[i].type, "pointsBefore": before_pts[k],
                     "pointsAfter": _point_count(obj, i), "spacingAlongM": round(step * mpu, 6),
                     "chordMinM": round(lo * mpu, 6), "chordMaxM": round(hi * mpu, 6),
                     "lengthBeforeM": len_before[k], "lengthAfterM": len_after[k]})
    return {"object": obj.name, "splineType": stype, "resolution": res, "splines": rows,
            "lengthResolution": _MEASURE_RES,
            "note": ("a POLY resample is the curve's chords between the new points, so its length is a little shorter "
                     "on a bend" if stype == "POLY" else "AUTO handles through the new points; Blender places them")}


# ----------------------------------------------------------------------------------------------- curve_fit_bezier

CURVE_FIT_BEZIER_PARAMS = ("object", "name", "splines", "tolerance", "cornerAngle", "resolution")


def _chord_params(d, first, last):
    u = [0.0]
    for k in range(first + 1, last + 1):
        u.append(u[-1] + (d[k] - d[k - 1]).length)
    tot = u[-1] or 1.0
    return [x / tot for x in u]


def _gen_bezier(d, first, last, u, t1, t2):
    """Least-squares cubic through d[first..last] at parameters u with end tangents t1, t2 (Schneider, Graphics Gems)."""
    c00 = c01 = c11 = x0 = x1 = 0.0
    p0, p3 = d[first], d[last]
    for k, t in enumerate(u):
        s = 1.0 - t
        a1 = t1 * (3 * s * s * t)
        a2 = t2 * (3 * s * t * t)
        c00 += a1.dot(a1)
        c01 += a1.dot(a2)
        c11 += a2.dot(a2)
        tmp = d[first + k] - (p0 * (s * s * s + 3 * s * s * t) + p3 * (3 * s * t * t + t * t * t))
        x0 += a1.dot(tmp)
        x1 += a2.dot(tmp)
    det = c00 * c11 - c01 * c01
    seg = (p3 - p0).length
    al = ar = 0.0
    if abs(det) > 1e-12:
        al = (x0 * c11 - c01 * x1) / det
        ar = (c00 * x1 - c01 * x0) / det
    if al < seg * 1e-6 or ar < seg * 1e-6:
        al = ar = seg / 3.0
    return (p0, p0 + t1 * al, p3 + t2 * ar, p3)


def _max_err(d, first, last, bez, u):
    worst, at = -1.0, (first + last) // 2
    for k, t in enumerate(u):
        e = (_cubic(*bez, t) - d[first + k]).length_squared
        if e > worst:
            worst, at = e, first + k
    return worst, at


def _newton(bez, p, t):
    q = _cubic(*bez, t) - p
    d1 = _cubic_d1(*bez, t)
    d2 = _cubic_d2(*bez, t)
    den = d1.dot(d1) + q.dot(d2)
    return t if abs(den) < 1e-12 else min(1.0, max(0.0, t - q.dot(d1) / den))


def _fit_run(d, t1, t2, err2):
    """[(P0, P1, P2, P3)] cubic segments fitting d (a run with no corner) within sqrt(err2)."""
    out = []
    stack = [(0, len(d) - 1, t1, t2)]
    while stack:
        first, last, ta, tb = stack.pop()
        if last - first == 1:
            dist = (d[last] - d[first]).length / 3.0
            out.append((d[first], d[first] + ta * dist, d[last] + tb * dist, d[last]))
            continue
        u = _chord_params(d, first, last)
        bez = _gen_bezier(d, first, last, u, ta, tb)
        err, split = _max_err(d, first, last, bez, u)
        if err > err2 and err < err2 * 16.0:
            for _ in range(8):
                u = [_newton(bez, d[first + k], t) for k, t in enumerate(u)]
                bez = _gen_bezier(d, first, last, u, ta, tb)
                err, split = _max_err(d, first, last, bez, u)
                if err <= err2:
                    break
        if err <= err2:
            out.append(bez)
            continue
        split = min(max(split, first + 1), last - 1)
        tc = d[split - 1] - d[split + 1]
        tc = tc.normalized() if tc.length > 1e-12 else (d[first] - d[last]).normalized()
        stack.append((split, last, -tc, tb))                 # popped after the left half: segments stay in order
        stack.append((first, split, ta, tc))
    return out


def _dist_to_polyline(p, pts, kd):
    _co, k, _dd = kd.find(p)
    best = (pts[k] - p).length
    for a, b in ((k - 1, k), (k, k + 1)):
        if 0 <= a and b < len(pts):
            ab = pts[b] - pts[a]
            L2 = ab.length_squared
            t = 0.0 if L2 <= 0 else max(0.0, min(1.0, (p - pts[a]).dot(ab) / L2))
            best = min(best, (pts[a] + ab * t - p).length)
    return best


def op_curve_fit_bezier(params):
    """Fit a smooth Bezier spline with few points to a dense CURVE spline - a traced, drawn or resampled path - within a
    tolerance in metres, keeping its corners sharp.

    params:
      object (str)          required, a CURVE object in object mode, without shape keys
      splines [int]         the splines (default every one); NURBS ones are refused
      tolerance (m)         how far the fitted curve may stray from the input points (default 0.01, a design choice;
                            1e-6 or more)
      cornerAngle (deg)     an input point where the path turns more than this stays a corner with FREE handles
                            (default 60, a design choice; 1-180, 180 keeps none)
      resolution (int)      1-1024 steps a Bezier segment of the INPUT is sampled at (default its resolution_u)
    The input is the spline's points (POLY) or its evaluated shape (BEZIER); the fit is Schneider's least-squares cubic
    with Newton reparameterisation, split where it strays. Each spline becomes BEZIER: ALIGNED handles inside a run,
    FREE at corners. Reply: per spline the points before and after, the corners kept, maxDeviationM measured (each input
    point's distance to the fitted curve sampled at 64 steps a segment), and the world length before and after.
    """
    reject_unknown(params, CURVE_FIT_BEZIER_PARAMS, "curve_fit_bezier")
    tail = _CHANGED
    obj = _writable_curve(take(params, "object", "name", required=True, kind=str), tail, "fit")
    idx = _indices(params.get("splines"), "splines", len(obj.data.splines), "spline", tail)
    _no_nurbs(obj, idx, "curve_fit_bezier", tail)
    tol_m = take_float(params, "tolerance", default=0.01)
    if not tol_m >= 1e-6:
        raise MifOpError("tolerance is 1e-6 metres or more, not %s. %s" % (tol_m, tail))
    corner = take_float(params, "cornerAngle", default=60.0)
    if not 1.0 <= corner <= 180.0:
        raise MifOpError("cornerAngle is 1-180 degrees, not %s. %s" % (corner, tail))
    res = take_int(params, "resolution", default=int(obj.data.resolution_u))
    if not 1 <= res <= 1024:
        raise MifOpError("resolution is 1-1024, not %d. %s" % (res, tail))
    from mathutils.kdtree import KDTree                    # noqa: PLC0415 - the offline stub has no submodules
    mw, inv = _inverse(obj, tail)
    mpu = _mpu()
    tol = tol_m / mpu
    plans = []
    for i in idx:
        sp = obj.data.splines[i]
        rows = _dense_world(sp, mw, res)
        cyc = bool(sp.use_cyclic_u) and len(rows) > 2
        dd, keep = [], []
        for r in rows:                                     # coincident inputs give no direction: dropped
            if not dd or (r[0] - dd[-1]).length > 1e-9:
                dd.append(r[0])
                keep.append(r)
        if len(dd) < 2:
            raise MifOpError("spline %d has no length to fit. %s" % (i, tail))
        corners = [0]
        cos_lim = math.cos(math.radians(corner))
        for k in range(1, len(dd) - 1):
            a, b = dd[k] - dd[k - 1], dd[k + 1] - dd[k]
            if corner < 180.0 and a.normalized().dot(b.normalized()) < cos_lim:
                corners.append(k)
        corners.append(len(dd) - 1)
        seam = None
        if cyc and len(dd) > 3 and (dd[0] - dd[-1]).length < 1e-9:
            a_in, b_out = dd[-1] - dd[-2], dd[1] - dd[0]
            if corner >= 180.0 or a_in.normalized().dot(b_out.normalized()) >= cos_lim:
                seam = (dd[1] - dd[-2]).normalized()      # a smooth seam: one tangent through the closing point
        segs, corner_pts = [], ({0} if cyc and seam is None else set())
        for c0, c1 in zip(corners, corners[1:]):
            run = dd[c0:c1 + 1]
            t1 = seam if (seam is not None and c0 == 0) else (run[1] - run[0]).normalized()
            t2 = -seam if (seam is not None and c1 == len(dd) - 1) else (run[-2] - run[-1]).normalized()
            if segs:
                corner_pts.add(len(segs))
            segs.extend(_fit_run(run, t1, t2, tol * tol))
        # deviation, measured: each input point against the fitted curve sampled densely
        dense = [segs[0][0]]
        for s in segs:
            dense.extend(_cubic(*s, k / 64.0) for k in range(1, 65))
        kd = KDTree(len(dense))
        for k, p in enumerate(dense):
            kd.insert(p, k)
        kd.balance()
        dev = max(_dist_to_polyline(p, dense, kd) for p in dd)
        acc = _arc(keep)
        plans.append((i, segs, corner_pts, cyc, dev, keep, acc))
    before_pts = [_point_count(obj, i) for i in idx]
    len_before = _lengths(obj, idx)
    snaps = [_snap_spline(sp) for sp in obj.data.splines]
    out_rows = []
    for i, segs, corner_pts, cyc, dev, keep, acc in plans:
        # radius and tilt at each new point: read off the input at the same distance along it
        total = acc[-1] or 1.0
        along = [0.0]
        for s in segs:
            along.append(along[-1] + (s[3] - s[0]).length)
        scale_al = total / (along[-1] or 1.0)
        pts = []
        for k in range(len(segs) + 1):
            co = segs[k][0] if k < len(segs) else segs[-1][3]
            hr = segs[k][1] if k < len(segs) else co + (co - segs[-1][2])
            hl = segs[k - 1][2] if k > 0 else co + (co - segs[0][1])
            _p, rad, tilt = _at_arc(keep, acc, along[k] * scale_al)
            typ = "FREE" if k in corner_pts else "ALIGNED"
            pts.append(_bez_point(inv @ co, inv @ hl, inv @ hr, typ, typ, rad, tilt))
        if cyc and len(pts) > 2:
            pts[0]["hl"] = pts[-1]["hl"]
            if (mw @ pts[-1]["co"] - mw @ pts[0]["co"]).length < 1e-6:
                pts.pop()
        snap = snaps[i]
        snap["type"] = "BEZIER"
        snap["points"] = pts
        snap["attrs"] = {k: v for k, v in snap["attrs"].items() if k not in ("order_u", "use_endpoint_u",
                                                                           "use_bezier_u")}
        out_rows.append((i, len(corner_pts), dev))
    _rewrite(obj, snaps)
    len_after = _lengths(obj, idx)
    rows = []
    for k, (i, nc, dev) in enumerate(out_rows):
        rows.append({"spline": i, "pointsBefore": before_pts[k], "pointsAfter": _point_count(obj, i),
                     "corners": nc, "maxDeviationM": round(dev * mpu, 6), "withinTolerance": dev <= tol * 1.000001,
                     "lengthBeforeM": len_before[k], "lengthAfterM": len_after[k],
                     "type": obj.data.splines[i].type})
    return {"object": obj.name, "toleranceM": tol_m, "cornerAngle": corner, "inputResolution": res, "splines": rows,
            "lengthResolution": _MEASURE_RES,
            "deviationSource": "each input point to the fitted curve sampled at 64 steps a segment"}


# ----------------------------------------------------------------------------------------------- curve_bend_check

CURVE_BEND_CHECK_PARAMS = ("object", "name", "splines", "minRadius", "resolution", "cornerAngle", "listLimit")


def op_curve_bend_check(params):
    """Check a CURVE's bends: the tightest radius along each spline, the samples tighter than a limit (by default the
    tube's own radius, where a bevelled curve folds into itself), and the sharp corners. Read-only.

    params:
      object (str)          required, a CURVE object
      splines [int]         the splines (default every one); NURBS ones are refused
      minRadius (m)         the tightest bend allowed (a cable's or pipe's bend radius). Default: the tube's radius
                            where the curve has a round bevel (bevel_depth x the larger point radius of the segment x
                            the world scale) - a bend tighter than that folds the bevel inside out; none, and no limit
      resolution (int)      1-1024 samples a Bezier segment (default 32, a design choice)
      cornerAngle (deg)     a point where the direction turns more than this is listed as a corner (default 10, a
                            design choice): every POLY point, and a Bezier point whose two handles are not in line
      listLimit (int)       rows listed (default 20)
    A Bezier segment's curvature is exact at each sample (|B' x B''| / |B'|^3 on the world control points); a POLY
    spline has no radius, only corners. Reply: per spline minRadiusM and where (segment, t, world point), the samples
    under the limit and the worst of them, the corners, and pass (true when nothing is under the limit and, with
    minRadius given, no corner either - a corner is a radius of 0).
    """
    reject_unknown(params, CURVE_BEND_CHECK_PARAMS, "curve_bend_check")
    tail = _MEASURED
    obj = _curve_object(take(params, "object", "name", required=True, kind=str), tail)
    cu = obj.data
    idx = _indices(params.get("splines"), "splines", len(cu.splines), "spline", tail)
    _no_nurbs(obj, idx, "curve_bend_check", tail)
    given = take_float(params, "minRadius")
    if given is not None and not given > 0:
        raise MifOpError("minRadius is above 0 metres. %s" % tail)
    res = take_int(params, "resolution", default=32)
    if not 1 <= res <= 1024:
        raise MifOpError("resolution is 1-1024, not %d. %s" % (res, tail))
    corner = take_float(params, "cornerAngle", default=10.0)
    if not 0.0 < corner <= 180.0:
        raise MifOpError("cornerAngle is above 0 and at most 180 degrees, not %s. %s" % (corner, tail))
    limit = take_int(params, "listLimit", default=20)
    if not 1 <= limit <= 10000:
        raise MifOpError("listLimit is 1-10000, not %d. %s" % (limit, tail))
    bpy.context.view_layer.update()
    mw = obj.matrix_world.copy()
    mpu = _mpu()
    scale_max = max(mw.to_scale()[:]) if _uniform_scale(mw) is None else _uniform_scale(mw)
    bevel_mode = getattr(cu, "bevel_mode", "ROUND")
    tube = float(cu.bevel_depth) if bevel_mode in ("ROUND", "PROFILE") and cu.bevel_depth > 0 else None
    if given is not None:
        source = "minRadius"
    elif tube is not None:
        source = "the tube's radius (bevel_depth x point radius x scale)"
    else:
        source = None
    rows, all_pass = [], True
    for i in idx:
        sp = cu.splines[i]
        under, corners, best = [], [], None
        n_samples = 0
        if sp.type == "BEZIER":
            bps = list(sp.bezier_points)
            for a, b, p0, p1, p2, p3 in _bez_segments(sp, mw):
                tube_r = tube * max(bps[a].radius, bps[b].radius) * scale_max if tube is not None else None
                lim = given / mpu if given is not None else tube_r
                for k in range(res + 1):
                    t = k / float(res)
                    d1 = _cubic_d1(p0, p1, p2, p3, t)
                    sp1 = d1.length
                    if sp1 < 1e-9:
                        continue
                    n_samples += 1
                    curv = d1.cross(_cubic_d2(p0, p1, p2, p3, t)).length / (sp1 ** 3)
                    radius = 1.0 / curv if curv > 1e-12 else math.inf
                    at = {"segment": a, "t": round(t, 4), "world": rnd(_cubic(p0, p1, p2, p3, t), 6),
                          "radiusM": round(radius * mpu, 6) if math.isfinite(radius) else None}
                    if best is None or radius < best[0]:
                        best = (radius, at)
                    if lim is not None and radius < lim:
                        under.append((radius, dict(at, limitM=round(lim * mpu, 6))))
            for k, bp in enumerate(bps):
                if not sp.use_cyclic_u and k in (0, len(bps) - 1):
                    continue
                a_in = (mw @ bp.co) - (mw @ bp.handle_left)
                a_out = (mw @ bp.handle_right) - (mw @ bp.co)
                if a_in.length < 1e-9 or a_out.length < 1e-9:
                    prev = mw @ bps[k - 1].co
                    nxt = mw @ bps[(k + 1) % len(bps)].co
                    a_in = a_in if a_in.length >= 1e-9 else (mw @ bp.co) - prev
                    a_out = a_out if a_out.length >= 1e-9 else nxt - (mw @ bp.co)
                if a_in.length < 1e-9 or a_out.length < 1e-9:
                    continue
                ang = math.degrees(a_in.angle(a_out))
                if ang > corner:
                    corners.append({"point": k, "turnDeg": round(ang, 3), "world": rnd(mw @ bp.co, 6)})
        else:
            pts = [mw @ Vector(p.co[:3]) for p in sp.points]
            n = len(pts)
            for k in range(n):
                if not sp.use_cyclic_u and k in (0, n - 1):
                    continue
                a_in, a_out = pts[k] - pts[k - 1], pts[(k + 1) % n] - pts[k]
                if a_in.length < 1e-9 or a_out.length < 1e-9:
                    continue
                ang = math.degrees(a_in.angle(a_out))
                if ang > corner:
                    corners.append({"point": k, "turnDeg": round(ang, 3), "world": rnd(pts[k], 6)})
        under.sort(key=lambda x: x[0])
        ok = not under and not (given is not None and corners)
        all_pass = all_pass and ok
        rows.append({"spline": i, "type": sp.type, "samples": n_samples,
                     "minRadiusM": round(best[0] * mpu, 6) if best and math.isfinite(best[0]) else None,
                     "minAt": best[1] if best else None, "underLimit": len(under),
                     "worst": [u for _r, u in under[:limit]], "corners": corners[:limit],
                     "cornerCount": len(corners), "pass": ok})
    out = {"object": obj.name, "resolution": res, "cornerAngle": corner, "limitSource": source,
           "minRadiusM": given, "splines": rows, "pass": all_pass, "metresPerUnit": mpu}
    if source is None:
        out["note"] = ("no minRadius and no round bevel, so nothing was judged against a limit - the radii and corners "
                       "are measured")
    if bevel_mode == "OBJECT" and given is None:
        out["bevelNote"] = "the bevel is an object's shape; its size is not read - pass minRadius"
    return out


# ----------------------------------------------------------------------------------------------------- edit_nurbs

EDIT_NURBS_PARAMS = ("object", "name", "splines", "points", "weight", "weights", "controlPoints", "orderU", "orderV",
                     "endpointU", "endpointV", "bezierU", "bezierV", "cyclicU", "cyclicV", "resolutionU",
                     "resolutionV")
_NURBS_FLAGS = (("endpointU", "use_endpoint_u"), ("endpointV", "use_endpoint_v"), ("bezierU", "use_bezier_u"),
                ("bezierV", "use_bezier_v"), ("cyclicU", "use_cyclic_u"), ("cyclicV", "use_cyclic_v"))
_V_KEYS = ("orderV", "endpointV", "bezierV", "cyclicV", "resolutionV")


def _nurbs_row(sp, index, chosen, surface):
    row = {"spline": index, "points": len(sp.points), "orderU": int(sp.order_u), "endpointU": bool(sp.use_endpoint_u),
           "bezierU": bool(sp.use_bezier_u), "cyclicU": bool(sp.use_cyclic_u), "resolutionU": int(sp.resolution_u),
           "weights": [round(float(sp.points[k].co[3]), 6) for k in chosen[:_LIST_DEFAULT]]}
    if surface:
        row.update(pointCountU=int(sp.point_count_u), pointCountV=int(sp.point_count_v), orderV=int(sp.order_v),
                   endpointV=bool(sp.use_endpoint_v), bezierV=bool(sp.use_bezier_v), cyclicV=bool(sp.use_cyclic_v),
                   resolutionV=int(sp.resolution_v))
    return row


def _evaluated_box(obj):
    """(vertices, [min], [max]) of the object's evaluated mesh in its own space - what it renders."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        if me is None or not len(me.vertices):
            return 0, None, None
        cos = [v.co for v in me.vertices]
        return (len(cos), [round(min(c[a] for c in cos), 6) for a in range(3)],
                [round(max(c[a] for c in cos), 6) for a in range(3)])
    finally:
        ev.to_mesh_clear()


def op_edit_nurbs(params):
    """Edit the NURBS splines of a CURVE or a SURFACE: point weights, control point positions, order, endpoint and
    Bezier knots, cyclic (a surface's), resolution.

    params:
      object (str)          required, a CURVE with NURBS splines or a SURFACE object, in object mode
      splines [int]         the splines (default every NURBS one)
      points [int]          the point indices on each chosen spline (a surface's are its U x V grid, U fastest),
                            default every point
      weight (float)        one weight (above 0) for every chosen point, or
      weights [float]       one per chosen point; a weight above 1 pulls the curve toward its point
      controlPoints [[x, y, z]]   new positions in the object's space, one per chosen point
      orderU / orderV (int) the order, read off this build's range (2-6); Blender holds it at most the point count
      endpointU / endpointV / bezierU / bezierV (bool)   the knot flags
      cyclicU / cyclicV (bool)   a SURFACE's (a CURVE spline's cyclic is edit_curve_splines')
      resolutionU / resolutionV (int)   evaluated steps a span, 1-1024
    V keys are a SURFACE's. Every value is checked before the first write. Reply: each spline before and after (points,
    U x V grid, orders, flags, resolutions, the chosen points' weights) and the evaluated shape's vertex count and
    bounds before and after.
    """
    reject_unknown(params, EDIT_NURBS_PARAMS, "edit_nurbs")
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type not in ("CURVE", "SURFACE") or obj.data is None:
        raise MifOpError("'%s' is a %s; edit_nurbs edits a CURVE's NURBS splines or a SURFACE (create_curve splineType "
                         "NURBS, create_nurbs_surface). %s" % (obj.name, obj.type, tail))
    require_editable(obj, "edit")
    if obj.mode != "OBJECT":
        raise MifOpError("'%s' is in %s mode - leave edit mode first. %s" % (obj.name, obj.mode, tail))
    if obj.data.shape_keys is not None:
        raise MifOpError("'%s' has shape keys, which hold the point positions - edit_nurbs would be overwritten by "
                         "them. %s" % (obj.name, tail))
    surface = obj.type == "SURFACE"
    cu = obj.data
    splines = list(cu.splines)
    nurbs = [k for k, s in enumerate(splines) if s.type == "NURBS"]
    if not nurbs:
        raise MifOpError("'%s' has no NURBS spline (its splines are %s) - convert one with edit_curve_splines "
                         "splineType NURBS. %s" % (obj.name, ", ".join(sorted({s.type for s in splines})) or "none",
                                                   tail))
    idx = nurbs if params.get("splines") is None else _indices(params.get("splines"), "splines", len(splines),
                                                               "spline", tail)
    bad = [k for k in idx if splines[k].type != "NURBS"]
    if bad:
        raise MifOpError("spline(s) %s are not NURBS. %s" % (bad, tail))
    if not surface:
        vk = [k for k in _V_KEYS if params.get(k) is not None]
        if vk:
            raise MifOpError("%s belong to a SURFACE; a curve spline has only U. %s" % (", ".join(vk), tail))
        if params.get("cyclicU") is not None:
            raise MifOpError("a CURVE spline's cyclic is edit_curve_splines' (cyclic true/false/'TOGGLE'). %s" % tail)
    chosen = {}
    for k in idx:
        n = len(splines[k].points)
        chosen[k] = _indices(params.get("points"), "points", n, "point (spline %d has %d)" % (k, n), tail)
    if params.get("weight") is not None and params.get("weights") is not None:
        raise MifOpError("give weight (one for every chosen point) or weights (one each), not both. %s" % tail)
    total_pts = sum(len(v) for v in chosen.values())
    weights = None
    if params.get("weight") is not None:
        w = take_float(params, "weight")
        if not w > 0:
            raise MifOpError("weight is above 0 (0 or less divides the curve by nothing). %s" % tail)
        weights = {k: [w] * len(chosen[k]) for k in idx}
    elif params.get("weights") is not None:
        raw = params["weights"]
        if not isinstance(raw, (list, tuple)) or len(raw) != total_pts:
            raise MifOpError("weights is one number per chosen point - %d chosen, and weights was %r. %s"
                             % (total_pts, raw, tail))
        try:
            flat = finite_floats(raw, "weights")
        except MifOpError as exc:
            raise MifOpError("%s %s" % (exc, tail))
        if any(v <= 0 for v in flat):
            raise MifOpError("every weight is above 0. %s" % tail)
        weights, pos = {}, 0
        for k in idx:
            weights[k] = flat[pos:pos + len(chosen[k])]
            pos += len(chosen[k])
    cps = None
    if params.get("controlPoints") is not None:
        raw = params["controlPoints"]
        if not isinstance(raw, (list, tuple)) or len(raw) != total_pts:
            raise MifOpError("controlPoints is one [x, y, z] per chosen point - %d chosen, got %s. %s"
                             % (total_pts, len(raw) if isinstance(raw, (list, tuple)) else repr(raw), tail))
        cps, pos = {}, 0
        for k in idx:
            rows = []
            for q in raw[pos:pos + len(chosen[k])]:
                if not isinstance(q, (list, tuple)) or len(q) != 3:
                    raise MifOpError("each controlPoints entry is [x, y, z], not %r (a weight is weight's). %s"
                                     % (q, tail))
                try:
                    rows.append(finite_floats(q, "controlPoints"))
                except MifOpError as exc:
                    raise MifOpError("%s %s" % (exc, tail))
            cps[k] = rows
            pos += len(chosen[k])
    sets = []
    rna = bpy.types.Spline.bl_rna.properties
    for key, attr in (("orderU", "order_u"), ("orderV", "order_v"), ("resolutionU", "resolution_u"),
                      ("resolutionV", "resolution_v")):
        if params.get(key) is None:
            continue
        v = take_int(params, key)
        lo, hi = int(rna[attr].hard_min), int(rna[attr].hard_max)
        if key.startswith("resolution"):
            hi = min(hi, 1024)
        if not lo <= v <= hi:
            raise MifOpError("%s is %d-%d on this build, not %d. %s" % (key, lo, hi, v, tail))
        sets.append((attr, v))
    for key, attr in _NURBS_FLAGS:
        if params.get(key) is not None:
            sets.append((attr, take_bool(params, key)))
    if weights is None and cps is None and not sets:
        raise MifOpError("nothing to do: give weight(s), controlPoints, an order, a knot flag, cyclic or a "
                         "resolution. %s" % tail)
    before = [_nurbs_row(splines[k], k, chosen[k], surface) for k in idx]
    ev_before = _evaluated_box(obj)
    for k in idx:
        sp = cu.splines[k]
        for j, pi in enumerate(chosen[k]):
            co = list(sp.points[pi].co)
            if cps is not None:
                co[:3] = cps[k][j]
            if weights is not None:
                co[3] = weights[k][j]
            sp.points[pi].co = co
        for attr, v in sets:
            setattr(sp, attr, v)
    cu.update_tag()
    bpy.context.view_layer.update()
    after = [_nurbs_row(cu.splines[k], k, chosen[k], surface) for k in idx]
    ev_after = _evaluated_box(obj)
    out = {"object": obj.name, "type": obj.type, "splines": idx, "before": before, "after": after,
           "evaluated": {"verticesBefore": ev_before[0], "boundsBefore": [ev_before[1], ev_before[2]],
                         "verticesAfter": ev_after[0], "boundsAfter": [ev_after[1], ev_after[2]]}}
    clamped = [{"spline": k, attr: getattr(cu.splines[k], attr), "asked": v} for k in idx for attr, v in sets
               if attr.startswith("order") and getattr(cu.splines[k], attr) != v]
    if clamped:
        out["orderClamped"] = clamped
        out["orderNote"] = "Blender holds a spline's order at most its point count in that direction"
    return out


OPS = {
    "edit_curve_splines": op_edit_curve_splines,
    "curve_measure": op_curve_measure,
    "curve_subdivide": op_curve_subdivide,
    "curve_extend": op_curve_extend,
    "curve_make_segment": op_curve_make_segment,
    "curve_smooth": op_curve_smooth,
    "curve_resample": op_curve_resample,
    "curve_fit_bezier": op_curve_fit_bezier,
    "curve_bend_check": op_curve_bend_check,
    "edit_nurbs": op_edit_nurbs,
}
