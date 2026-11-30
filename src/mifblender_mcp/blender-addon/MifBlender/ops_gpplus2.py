"""Grease Pencil strokes turned into a curve object - every stroke a spline, on either API generation (2026-11-29).

WHAT THIS IS FOR. A drawn line made into geometry: a tube to render with a bevel, a path for Follow Path or an array,
a profile to extrude. convert_object has no route there that works on every build - its GPENCIL / GREASEPENCIL targets
go the other way (curve or mesh INTO Grease Pencil), 3.6 and 4.2 keep a stroke-to-curve conversion in
gpencil.convert, which polls for an edit-mode 3D View, and 4.3 and later have none - so the strokes are read here and
the splines written directly.

THE DATA PATH. ops_gpencil owns the three generations (its header): a keyframe's strokes through _frame_strokes, the
layer by _find_layer, the drawing a frame shows through the layer's keyframes. Each point's position is the stroke's
LOCAL co (legacy point.co, v3 point.position) taken to world space through the Grease Pencil object's matrix_world, and
the new curve object sits at the world origin with an identity transform, so a spline point IS the world point. A
stroke's cyclic (legacy use_cyclic, v3 cyclic) closes its spline.

THICKNESS. bevelDepth (metres) gives the curve a round bevel; each point's radius is then a multiplier of it - a v3
point's radius (metres) over bevelDepth, so the tube is the stroke's own width, or a legacy point's pressure (the
legacy stroke's width is line_width pixels, which has no size in metres). Without bevelDepth every radius is 1.
"""
import math

import bpy
from mathutils import Vector

from .ops_common import MifOpError, assign_id_name, reject_unknown, rnd, take, take_float
from .ops_gpencil import _find_layer, _frame_strokes, _gp_object, _is_v3, _layers

_ADDED = "NOTHING was added."
_MAX_POINTS = 200000

GP_TO_CURVE_PARAMS = ("object", "layers", "frame", "strokes", "splineType", "name", "bevelDepth", "collection")


def _shown_keyframe(layer, frame):
    """The keyframe a layer shows at `frame`: the last one at or before it, or None."""
    best = None
    for fr in layer.frames:
        n = int(fr.frame_number)
        if n <= frame and (best is None or n > int(best.frame_number)):
            best = fr
    return best


def _layer_name(obj, layer):
    return layer.name if _is_v3(obj) else layer.info


def op_gp_to_curve(params):
    """Turn a Grease Pencil object's strokes into a new curve object - one spline per stroke, in world space, closed
    where the stroke is - with an optional bevel that keeps each point's width.

    params:
      object (str, required)  the Grease Pencil object; it is left as it is
      layers [str]            the layers read (default every layer that is not hidden)
      frame (int)             the drawing each layer shows at this frame (default the scene's frame)
      strokes [int]           stroke indices, with exactly one layer (default every stroke)
      splineType (str)        POLY (default: the points as drawn) | BEZIER (AUTO handles - a smooth curve through
                              every point) | NURBS (order 3 through the points as control points: smoother, not through)
      name (str)              the new object's name (default "<object> Curve"); collection (str) an existing one
      bevelDepth (float)      metres, a round bevel so it renders as a tube; point radius as the module header says
    Reply: the curve object, its splines read back (layer, frame, stroke, type, points, cyclic, lengthM - Spline's own
    calc_length, world metres), and the strokes left out with why.
    """
    reject_unknown(params, GP_TO_CURVE_PARAMS, "gp_to_curve", notes={
        "type": "spelled splineType", "layer": "spelled layers, a list", "bevel": "spelled bevelDepth (metres)",
        "keepOriginal": "the Grease Pencil object is always kept",
    })
    tail = _ADDED
    obj = _gp_object(take(params, "object", required=True, kind=str), tail)
    raw_layers = params.get("layers")
    if raw_layers is not None:
        if (not isinstance(raw_layers, (list, tuple)) or not raw_layers
                or any(not isinstance(x, str) for x in raw_layers)):
            raise MifOpError("layers is a list of layer names, not %r. %s" % (raw_layers, tail))
        layers = [_find_layer(obj, n, tail)[0] for n in raw_layers]
    else:
        layers = [lay for lay in _layers(obj) if not lay.hide]
        if not layers:
            raise MifOpError("every layer of '%s' is hidden - name the ones to read in layers. %s" % (obj.name, tail))
    frame = take(params, "frame")
    if frame is not None:
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise MifOpError("frame is a whole frame number, not %r. %s" % (frame, tail))
    else:
        frame = int(bpy.context.scene.frame_current)
    raw_strokes = params.get("strokes")
    if raw_strokes is not None:
        if len(layers) != 1:
            raise MifOpError("strokes picks stroke indices on one layer - pass exactly one layer with it. %s" % tail)
        if (not isinstance(raw_strokes, (list, tuple)) or not raw_strokes
                or any(isinstance(i, bool) or not isinstance(i, int) for i in raw_strokes)):
            raise MifOpError("strokes is a list of stroke indices, not %r. %s" % (raw_strokes, tail))
    stype = str(take(params, "splineType", default="POLY", kind=str)).strip().upper()
    if stype not in ("POLY", "BEZIER", "NURBS"):
        raise MifOpError("splineType is POLY, BEZIER or NURBS, not '%s'. %s" % (stype, tail))
    bevel = take_float(params, "bevelDepth")
    if bevel is not None and not 0.0 < bevel <= 1000.0:
        raise MifOpError("bevelDepth is a radius in metres above 0, not %g. %s" % (bevel, tail))
    name = take(params, "name", kind=str)
    if name is not None and not name.strip():
        raise MifOpError("name is blank. %s" % tail)
    coll = None
    if params.get("collection") is not None:
        coll = bpy.data.collections.get(str(params["collection"]))
        if coll is None:
            raise MifOpError("there is no collection named '%s'. %s" % (params["collection"], tail))

    # ------------------------------------------------------------------ read every stroke before writing anything
    mw = obj.matrix_world
    v3 = _is_v3(obj)
    plan, skipped = [], []
    for layer in layers:
        lname = _layer_name(obj, layer)
        fr = _shown_keyframe(layer, frame)
        if fr is None:
            skipped.append({"layer": lname, "why": "no keyframe at or before frame %d" % frame})
            continue
        strokes = list(_frame_strokes(obj, fr))
        idx = list(range(len(strokes)))
        if raw_strokes is not None:
            bad = [i for i in raw_strokes if not 0 <= i < len(strokes)]
            if bad:
                raise MifOpError("stroke index %s is outside 0-%d on layer '%s' frame %d. %s"
                                 % (bad, len(strokes) - 1, lname, int(fr.frame_number), tail))
            idx = sorted(set(raw_strokes))
        for i in idx:
            s = strokes[i]
            pts = []
            for p in s.points:
                co = mw @ Vector(p.position if v3 else p.co)
                w = float(p.radius) if v3 else float(p.pressure)
                pts.append((co, w))
            if len(pts) < 2:
                skipped.append({"layer": lname, "frame": int(fr.frame_number), "stroke": i,
                                "why": "%d point(s) - a spline needs 2" % len(pts)})
                continue
            if any(not all(math.isfinite(c) for c in co) for co, _w in pts):
                raise MifOpError("stroke %d on layer '%s' holds a point that is not finite. %s" % (i, lname, tail))
            plan.append({"layer": lname, "frame": int(fr.frame_number), "stroke": i, "points": pts,
                         "cyclic": bool(s.cyclic if v3 else s.use_cyclic)})
    if not plan:
        raise MifOpError("no stroke of 2 or more points to convert on '%s' at frame %d (%s). %s"
                         % (obj.name, frame, "; ".join("%s: %s" % (x["layer"], x["why"]) for x in skipped[:8])
                            or "no layers", tail))
    total = sum(len(x["points"]) for x in plan)
    if total > _MAX_POINTS:
        raise MifOpError("%d points is over the %d this converts at once - pick layers or strokes. %s"
                         % (total, _MAX_POINTS, tail))

    # ------------------------------------------------------------------ the writes
    want = name or "%s Curve" % obj.name
    cu = bpy.data.curves.new(want, "CURVE")
    cu.dimensions = "3D"
    if bevel is not None:
        cu.bevel_depth = bevel
        cu.use_fill_caps = True
    for item in plan:
        pts = item["points"]
        radii = [(w / bevel if v3 else w) if bevel is not None else 1.0 for _co, w in pts]
        if stype == "BEZIER":
            sp = cu.splines.new("BEZIER")
            sp.bezier_points.add(len(pts) - 1)
            for bp, (co, _w), r in zip(sp.bezier_points, pts, radii):
                bp.co = co
                bp.handle_left_type = bp.handle_right_type = "AUTO"
                bp.radius = r
        else:
            sp = cu.splines.new(stype)
            sp.points.add(len(pts) - 1)
            for cp, (co, _w), r in zip(sp.points, pts, radii):
                cp.co = (co.x, co.y, co.z, 1.0)
                cp.radius = r
            if stype == "NURBS":
                sp.order_u = min(3, len(pts))
                sp.use_endpoint_u = not item["cyclic"]
        sp.use_cyclic_u = item["cyclic"]
    cob = bpy.data.objects.new(want, cu)
    assign_id_name(cob, want, bpy.data.objects)
    (coll or bpy.context.scene.collection).objects.link(cob)
    out = {"object": cob.name, "requestedName": want, "nameWasSuffixed": cob.name != want, "source": obj.name,
           "generation": obj.type, "frame": frame, "splineType": stype,
           "bevelDepth": round(float(cu.bevel_depth), 6), "collection": (coll.name if coll else
                                                                        bpy.context.scene.collection.name)}
    rows = []
    for item, sp in zip(plan, cu.splines):
        pts = sp.bezier_points if sp.type == "BEZIER" else sp.points
        first = pts[0].co
        last = pts[len(pts) - 1].co
        rows.append({"layer": item["layer"], "frame": item["frame"], "stroke": item["stroke"], "type": sp.type,
                     "points": len(pts), "cyclic": bool(sp.use_cyclic_u),
                     "lengthM": round(float(sp.calc_length()), 6),
                     "first": rnd(list(first)[:3], 6), "last": rnd(list(last)[:3], 6),
                     "radius": [round(float(min(p.radius for p in pts)), 6),
                                round(float(max(p.radius for p in pts)), 6)]})
    out["splines"] = rows
    out["splineCount"] = len(rows)
    out["pointCount"] = sum(r["points"] for r in rows)
    out["skipped"] = skipped
    if bevel is not None and not v3:
        out["radiusNote"] = ("a legacy stroke's width is pixels, so each point's radius is its pressure times "
                             "bevelDepth - not the stroke's drawn width")
    return out


OPS = {
    "gp_to_curve": op_gp_to_curve,
}
