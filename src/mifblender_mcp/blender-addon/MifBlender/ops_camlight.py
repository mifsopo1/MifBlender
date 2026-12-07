"""Camera framing and a light meter - where a camera must stand to hold objects in frame, what its frustum holds, and
how much light reaches a point (2026-11-29).

WHAT THIS IS FOR. set_camera aims a camera (lookAt) and aim_object points anything at a point, but nothing could say
where a camera must stand so the objects FIT the frame, or which objects a camera actually holds - in frame, cut by an
edge, behind it, past its clip distances. And nothing measured light: a scene too dark or too bright was found by
rendering it. These ops answer each with numbers.

  camera_frame_object   moves an existing camera (keeping its view direction, or along a new one) so the objects'
                        evaluated vertices fit the frame with a margin, solved exactly for a perspective camera, or sets
                        an orthographic camera's scale; the result is re-measured by camera_frustum_check's own measure
  camera_frustum_check  each object's place in a camera's view: inside, partial (which edges cut it), outside, behind,
                        nearer than clip start or past clip end, with its box on the frame
  camera_project_points world points (and objects' origins and boxes) to frame position, image pixel and depth, with
                        a ray from the camera naming the first object in the way (2026-12-05)
  light_exposure_meter  the irradiance every light and a uniform world put on a point, occlusion by ray cast, and the
                        exposure that makes an 18% grey card there read 0.18

THE FRAME is read from Blender itself: Camera.view_frame(scene) gives the frame's corners in camera space with the
render's aspect, sensor fit and lens shift already applied, so a framing honours all three on every build. Positions
come from the EVALUATED mesh (modifiers applied) in world space; an object with more than _POINT_CAP vertices is measured
by its evaluated bounding box's corners, and the reply says so. Camera object scale is ignored, as Blender's own view is.

THE METER'S PHYSICS is Cycles', measured on 3.6.23, 4.2.17, 5.0.1 and 5.2.1 by rendering a white Diffuse BSDF plane
(Standard view transform, exposure 0, no bounces), whose pixel is E / pi:
  sun      E = strength x cos(incidence)                                   (strength 3: pixel 0.9549 = 3 / pi)
  point    E = power / (4 pi) x cos / d^2                                  (1000 W at 2 m: 6.3325; at 20 degrees off
           the vertical 5.2545 = 6.3325 x cos^3 20)
  spot     the point's E inside the cone - no extra cosine - times smoothstep((cos a - cos(size/2)) / ((1 - cos(size/2))
           x blend)) near the edge                                        (90 degrees, blend 1, 20 off: 4.678)
  area     a one-sided Lambertian emitter of radiance power / (pi x area), integrated over the light's surface
           (square 1 m at 2 m: 23.37 on 4.2+, the exact form factor's 23.40). On Blender 3.6 every area shape delivered
           pi/4 of that (18.38 square, 18.70 disk, 19.89 for a 1 cm square against 25.33), so the meter applies pi/4
           there.
  world    a uniform Background (color x strength = L, nothing linked): E = pi x L x the share of the hemisphere above
           the normal that rays reach                                     (L 0.5: pixel 0.5)
Irradiance is in Blender's watts per square metre (1 Blender unit taken as 1 m; the reply carries the scene's unit
scale). EEVEE approximates the same lights; light linking, light node trees and an area's spread under 180 degrees
are not modelled and are named in the reply when present.
"""
import math

import bpy
from mathutils import Matrix, Vector

from .ops_common import MifOpError, finite_floats, finite_int, get_object, reject_unknown, take, take_bool, take_float, take_int

_POINT_CAP = 200_000            # design choice: vertices read per object before its bounding box stands in
_LIST_DEFAULT = 100


def _r(v, places=4):
    return [round(float(x), places) for x in v]


def _camera(name, tail, default_scene=True):
    if name is None and default_scene:
        cam = bpy.context.scene.camera
        if cam is None:
            raise MifOpError("the scene has no camera - pass camera. %s" % tail)
        return cam
    if not isinstance(name, str) or not name:
        raise MifOpError("camera is required: a camera object's name (list_cameras). %s" % tail)
    obj = bpy.data.objects.get(name)
    if obj is None:
        known = [o.name for o in bpy.data.objects if o.type == "CAMERA"][:25]
        raise MifOpError("no object named '%s'. Cameras present: %s. %s" % (name, ", ".join(known) or "<none>", tail))
    if obj.type != "CAMERA":
        raise MifOpError("'%s' is a %s, not a CAMERA. %s" % (name, obj.type, tail))
    return obj


def frame_bounds(cam_obj, scene=None):
    """(x0, x1, y0, y1, ortho): the frame in camera space - at depth 1 for a perspective camera (x / depth), in scene
    units for an orthographic one - from Camera.view_frame, which applies the render aspect, sensor fit and shift."""
    sc = scene or bpy.context.scene
    corners = cam_obj.data.view_frame(scene=sc)
    ortho = cam_obj.data.type == "ORTHO"
    if ortho:
        xs = [c.x for c in corners]
        ys = [c.y for c in corners]
    else:
        xs = [c.x / -c.z for c in corners]
        ys = [c.y / -c.z for c in corners]
    return min(xs), max(xs), min(ys), max(ys), ortho


def _cam_matrix(cam_obj, rot=None):
    loc, q, _s = cam_obj.matrix_world.decompose()
    r3 = rot if rot is not None else q.to_matrix()
    return Matrix.Translation(loc) @ r3.to_4x4()


def object_points(obj, dg):
    """(N x 3 numpy array of world-space points, how) - the evaluated mesh's vertices, or its bounding box corners."""
    import numpy as np                                          # noqa: PLC0415 - Blender ships numpy
    ev = obj.evaluated_get(dg)
    mw = np.array(ev.matrix_world, dtype=np.float64)
    pts, how = None, None
    if obj.type in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
        me = None
        try:
            me = ev.to_mesh()
        except RuntimeError:
            me = None
        try:
            if me is not None and 0 < len(me.vertices) <= _POINT_CAP:
                co = np.empty(len(me.vertices) * 3, dtype=np.float64)
                me.vertices.foreach_get("co", co)
                pts, how = co.reshape(-1, 3), "evaluated vertices (%d)" % len(me.vertices)
        finally:
            if me is not None:
                ev.to_mesh_clear()
    if pts is None:
        bb = [list(c) for c in ev.bound_box]
        if obj.type in ("EMPTY", "LIGHT", "CAMERA", "SPEAKER") or not any(any(abs(x) > 0 for x in c) for c in bb):
            pts, how = np.zeros((1, 3)), "the object's origin"
        else:
            pts, how = np.array(bb, dtype=np.float64), "the evaluated bounding box's 8 corners"
    hom = np.hstack([pts, np.ones((len(pts), 1))])
    return (hom @ mw.T)[:, :3], how


def project(cam_obj, world_pts, scene=None, cam_matrix=None):
    """(u, v, depth) numpy arrays: u, v the frame position (0..1 inside, origin bottom left, world_to_camera_view's
    convention), depth along the view direction in scene units."""
    import numpy as np                                          # noqa: PLC0415
    x0, x1, y0, y1, ortho = frame_bounds(cam_obj, scene)
    m = cam_matrix if cam_matrix is not None else _cam_matrix(cam_obj)
    inv = np.array(m.inverted(), dtype=np.float64)
    hom = np.hstack([world_pts, np.ones((len(world_pts), 1))])
    loc = (hom @ inv.T)[:, :3]
    depth = -loc[:, 2]
    if ortho:
        xs, ys = loc[:, 0], loc[:, 1]
    else:
        safe = np.where(np.abs(depth) > 1e-12, depth, 1e-12)
        xs, ys = loc[:, 0] / safe, loc[:, 1] / safe
    return (xs - x0) / (x1 - x0), (ys - y0) / (y1 - y0), depth


def frustum_row(cam_obj, obj, pts, how, scene=None, cam_matrix=None):
    """One object's place in the camera's view."""
    cam = cam_obj.data
    u, v, d = project(cam_obj, pts, scene, cam_matrix)
    front = d > 0.0
    row = {"object": obj.name, "type": obj.type, "measuredOn": how, "points": int(len(pts)),
           "depthRange": [round(float(d.min()), 5), round(float(d.max()), 5)]}
    cuts = []
    if not front.any():
        row.update({"status": "behind", "inFrame": False, "frameRect": None, "frameCoverage": 0.0})
        return row
    uf, vf = u[front], v[front]
    rect = [float(uf.min()), float(vf.min()), float(uf.max()), float(vf.max())]
    crosses = bool((~front).any())
    if crosses:
        # a part behind the camera plane projects through infinity: the box on the frame is only the front part's
        cuts.append("cameraPlane")
    for name, out in (("left", rect[0] < 0.0), ("right", rect[2] > 1.0), ("bottom", rect[1] < 0.0),
                      ("top", rect[3] > 1.0)):
        if out:
            cuts.append(name)
    near = bool((d[front] < cam.clip_start).any())
    far = bool((d > cam.clip_end).any())
    if near:
        cuts.append("clipStart")
    if far:
        cuts.append("clipEnd")
    ix0, iy0, ix1, iy1 = max(rect[0], 0.0), max(rect[1], 0.0), min(rect[2], 1.0), min(rect[3], 1.0)
    overlap = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    in_depth = bool(((d >= cam.clip_start) & (d <= cam.clip_end)).any())
    if overlap <= 0.0 and not crosses:
        status = "outside"
    elif not in_depth:
        status = "clippedAway"
    elif not cuts:
        status = "inside"
    else:
        status = "partial"
    row.update({"status": status, "inFrame": status in ("inside", "partial"), "cutBy": cuts,
                "frameRect": [round(x, 5) for x in rect], "frameCoverage": round(overlap, 5),
                "clippedNear": near, "clippedFar": far})
    if status == "inside":
        row["marginLeft"] = round(rect[0], 5)
        row["marginRight"] = round(1.0 - rect[2], 5)
        row["marginBottom"] = round(rect[1], 5)
        row["marginTop"] = round(1.0 - rect[3], 5)
    return row


def _objects(params, tail, default_all=False):
    raw = take(params, "objects", "object")
    if raw is None:
        if not default_all:
            raise MifOpError("objects is required: the objects to frame. %s" % tail)
        return [o for o in bpy.context.view_layer.objects
                if o.type in ("MESH", "CURVE", "SURFACE", "FONT", "META") and not o.hide_render
                and o.visible_get()]
    names = [raw] if isinstance(raw, str) else raw
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise MifOpError("objects is a list of object names. %s" % tail)
    out = []
    for n in dict.fromkeys(names):
        o = bpy.data.objects.get(n)
        if o is None:
            raise MifOpError("no object named '%s'. %s" % (n, tail))
        out.append(o)
    return out


# --------------------------------------------------------------------------------------------- camera_frustum_check

CAMERA_FRUSTUM_CHECK_PARAMS = ("camera", "objects", "object", "listLimit")


def op_camera_frustum_check(params):
    """Each object's place in a camera's view: inside, partial (with the edges and clip planes that cut it), outside,
    behind the camera or clipped away, with its box on the frame and its depth range.

    params:
      camera (str)          default the scene camera
      objects (list[str])   default every render-visible mesh, curve, surface, text and metaball in the view layer
      listLimit (int)       rows listed, default 100 (the counts cover all)
    Frame positions are 0..1 from the bottom-left corner (world_to_camera_view's convention). frameCoverage is the share
    of the frame the object's box covers - a box, not its silhouette (silhouette_stats measures that). Read-only.
    """
    reject_unknown(params, CAMERA_FRUSTUM_CHECK_PARAMS, "camera_frustum_check")
    tail = "NOTHING was measured."
    cam_obj = _camera(take(params, "camera", kind=str), tail)
    limit = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if not 1 <= limit <= 10000:
        raise MifOpError("listLimit is 1 to 10000, not %r. %s" % (limit, tail))
    objs = [o for o in _objects(params, tail, default_all=True) if o is not cam_obj]
    if not objs:
        raise MifOpError("there is no object to check - the view layer holds no render-visible mesh, and none was "
                         "named (an empty check is not a pass). %s" % tail)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    rows = []
    for o in objs:
        pts, how = object_points(o, dg)
        rows.append(frustum_row(cam_obj, o, pts, how))
    order = {"inside": 0, "partial": 1, "clippedAway": 2, "outside": 3, "behind": 4}
    rows.sort(key=lambda r: (order.get(r["status"], 9), r["object"]))
    x0, x1, y0, y1, ortho = frame_bounds(cam_obj)
    by = {}
    for r in rows:
        by.setdefault(r["status"], []).append(r["object"])
    sc = bpy.context.scene
    out = {"camera": cam_obj.name, "type": cam_obj.data.type, "objectsChecked": len(rows),
           "inside": by.get("inside", []), "partial": by.get("partial", []), "outside": by.get("outside", []),
           "behind": by.get("behind", []), "clippedAway": by.get("clippedAway", []),
           "clippedNear": [r["object"] for r in rows if r.get("clippedNear")],
           "clippedFar": [r["object"] for r in rows if r.get("clippedFar")],
           "objects": rows[:limit], "truncated": len(rows) > limit,
           "clipStart": round(cam_obj.data.clip_start, 6), "clipEnd": round(cam_obj.data.clip_end, 6),
           "resolution": [sc.render.resolution_x, sc.render.resolution_y],
           "frame": {"x": [round(x0, 6), round(x1, 6)], "y": [round(y0, 6), round(y1, 6)],
                     "per": "scene unit" if ortho else "unit of depth"}}
    return out


# --------------------------------------------------------------------------------------------- camera_project_points

CAMERA_PROJECT_POINTS_PARAMS = ("camera", "points", "objects", "object", "lineOfSight", "ignore", "listLimit")
_PROJECT_POINT_CAP = 10000      # design choice: points (given, plus each object's origin) one call projects


def _pixel(u, v, sc):
    """Frame position (0..1 from the bottom left) to a pixel of the image Blender writes: origin at the TOP left, as
    an image viewer counts, at the render size resolution x percentage."""
    w = sc.render.resolution_x * sc.render.resolution_percentage / 100.0
    h = sc.render.resolution_y * sc.render.resolution_percentage / 100.0
    return [round(float(u) * w, 2), round((1.0 - float(v)) * h, 2)]


def _sight(sc, dg, cam_obj, p, depth):
    """(visible, occludedBy, hitDistance) for a world point: a ray from the camera (from the image plane, straight
    along the view, for an orthographic camera) to the point; the first surface hit nearer than the point blocks it.
    The caller reports a hit on the point's own object as selfHidden, not as a blocker."""
    m = cam_obj.matrix_world
    fwd = (m.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    pv = Vector(p)
    start = pv - fwd * depth if cam_obj.data.type == "ORTHO" else m.to_translation()
    ray = pv - start
    dist = ray.length
    if dist < 1e-9:
        return True, None, None
    ray /= dist
    tol = 1e-4 * max(1.0, dist)
    hit, loc, _n, _i, hobj, _m = sc.ray_cast(dg, start, ray, distance=dist + tol)
    if not hit or (loc - start).length >= dist - tol * 10.0:
        return True, None, None
    hname = hobj.original.name if getattr(hobj, "original", None) is not None else hobj.name
    return False, hname, round((loc - start).length, 5)


def op_camera_project_points(params):
    """Where world points land in a camera's image, and whether the camera sees them: frame position, pixel, depth,
    inFrame, and the first object standing between the camera and each point. Read-only.

    params:
      camera (str)              default the scene camera
      points (list)             world positions [[x, y, z], ...], or [{"name": str, "point": [x, y, z]}, ...]
      objects (list[str])       objects whose ORIGIN is projected as a point, plus each one's box on the image from its
                                evaluated vertices (or bounding box) - camera_frustum_check's measure
      lineOfSight (bool)        default true: cast a ray from the camera to each in-frame point
      ignore (list[str])        objects a ray passes through (glass, a helper); a point's own object is never its
                                blocker - a hit on it is selfHidden
      listLimit (int)           rows listed, default 100 (the counts cover all)
    points or objects, or both. frame is 0..1 from the bottom left (world_to_camera_view's convention); pixel is the
    written image's, origin at the top left, at resolution x percentage. depth is along the view direction; inFrame
    needs the point inside the frame and between clip start and clip end.
    """
    import numpy as np                                          # noqa: PLC0415
    reject_unknown(params, CAMERA_PROJECT_POINTS_PARAMS, "camera_project_points")
    tail = "NOTHING was measured."
    cam_obj = _camera(take(params, "camera", kind=str), tail)
    limit = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if not 1 <= limit <= 10000:
        raise MifOpError("listLimit is 1 to 10000, not %r. %s" % (limit, tail))
    los = take_bool(params, "lineOfSight", default=True)
    ign_raw = take(params, "ignore", default=[])
    ign_names = [ign_raw] if isinstance(ign_raw, str) else ign_raw
    if not isinstance(ign_names, list) or not all(isinstance(n, str) for n in ign_names):
        raise MifOpError("ignore is a list of object names. %s" % tail)
    for n in ign_names:
        if bpy.data.objects.get(n) is None:
            raise MifOpError("ignore names '%s', and no object has that name. %s" % (n, tail))
    ignore = set(ign_names)

    rows = []                                                   # (label, world point, own object name or None)
    raw = params.get("points")
    if raw is not None:
        if not isinstance(raw, list) or not raw:
            raise MifOpError("points is a non-empty list of [x, y, z] or {name, point}. %s" % tail)
        for i, it in enumerate(raw):
            label = "point %d" % i
            if isinstance(it, dict):
                extra = set(it) - {"name", "point"}
                if extra:
                    raise MifOpError("points[%d] has %s; a named point is {name, point}. %s"
                                     % (i, ", ".join(sorted(extra)), tail))
                label = it.get("name") if isinstance(it.get("name"), str) and it.get("name") else label
                it = it.get("point")
            if not isinstance(it, (list, tuple)) or len(it) != 3:
                raise MifOpError("points[%d] is [x, y, z], not %r. %s" % (i, it, tail))
            rows.append((label, finite_floats(it, "points[%d]" % i), None))
    objs = []
    if params.get("objects") is not None or params.get("object") is not None:
        objs = [o for o in _objects(params, tail) if o is not cam_obj]
    if not rows and not objs:
        raise MifOpError("give points or objects - there is nothing to project (an empty projection is not a "
                         "pass). %s" % tail)
    for o in objs:
        rows.append((o.name, list(o.matrix_world.translation), o.name))
    if len(rows) > _PROJECT_POINT_CAP:
        raise MifOpError("%d points is over the %d one call projects - split the call. %s"
                         % (len(rows), _PROJECT_POINT_CAP, tail))

    bpy.context.view_layer.update()
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    cam = cam_obj.data
    pts = np.array([r[1] for r in rows], dtype=np.float64)
    u, v, d = project(cam_obj, pts, sc)
    out_rows, counts = [], {"inFrame": 0, "visible": 0, "occluded": 0, "selfHidden": 0, "outOfFrame": 0}
    blockers = {}
    for i, (label, p, own) in enumerate(rows):
        depth = float(d[i])
        in_frame = bool(depth > 0.0 and 0.0 <= u[i] <= 1.0 and 0.0 <= v[i] <= 1.0
                        and cam.clip_start <= depth <= cam.clip_end)
        row = {"name": label, "world": _r(p), "depth": round(depth, 5), "inFrame": in_frame}
        if depth > 0.0:
            row["frame"] = [round(float(u[i]), 5), round(float(v[i]), 5)]
            row["pixel"] = _pixel(u[i], v[i], sc)
        else:
            row["frame"] = row["pixel"] = None
            row["behindCamera"] = True
        if own is not None:
            row["object"] = own
        if not in_frame:
            counts["outOfFrame"] += 1
        else:
            counts["inFrame"] += 1
            if los:
                seen, by, hd = _sight(sc, dg, cam_obj, p, depth)
                skipped = []
                while not seen and by in ignore and len(skipped) < 16:
                    # a ray passing through an ignored object: march on from just past its hit
                    skipped.append(by)
                    seen, by, hd = _sight_past(sc, dg, cam_obj, p, depth, hd)
                if seen:
                    row["visible"] = True
                    counts["visible"] += 1
                elif by == own:
                    row.update({"visible": False, "selfHidden": True, "hitDistance": hd})
                    counts["selfHidden"] += 1
                else:
                    row.update({"visible": False, "occludedBy": by, "hitDistance": hd})
                    counts["occluded"] += 1
                    blockers[by] = blockers.get(by, 0) + 1
                if skipped:
                    row["passedThrough"] = sorted(set(skipped))
        out_rows.append(row)
    boxes = []
    for o in objs:
        opts, how = object_points(o, dg)
        fr = frustum_row(cam_obj, o, opts, how, sc)
        box = {"object": o.name, "status": fr["status"], "measuredOn": how, "frameRect": fr.get("frameRect"),
               "depthRange": fr["depthRange"]}
        if fr.get("frameRect"):
            x0, y0, x1, y1 = fr["frameRect"]
            a, b = _pixel(x0, y1, sc), _pixel(x1, y0, sc)
            box["pixelRect"] = [a[0], a[1], b[0], b[1]]     # left, top, right, bottom in image pixels
        boxes.append(box)
    out = {"camera": cam_obj.name, "type": cam.type, "pointsProjected": len(out_rows),
           "lineOfSight": los, "counts": counts if los else {k: counts[k] for k in ("inFrame", "outOfFrame")},
           "points": out_rows[:limit], "truncated": len(out_rows) > limit,
           "imageSize": [int(sc.render.resolution_x * sc.render.resolution_percentage / 100),
                         int(sc.render.resolution_y * sc.render.resolution_percentage / 100)],
           "clipStart": round(cam.clip_start, 6), "clipEnd": round(cam.clip_end, 6)}
    if los:
        out["blockers"] = dict(sorted(blockers.items(), key=lambda kv: (-kv[1], kv[0])))
        if ignore:
            out["ignored"] = sorted(ignore)
    if boxes:
        out["objects"] = boxes
    return out


def _sight_past(sc, dg, cam_obj, p, depth, hit_dist):
    """_sight continued from just past an ignored object's hit at hit_dist along the same ray."""
    m = cam_obj.matrix_world
    fwd = (m.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    pv = Vector(p)
    start = pv - fwd * depth if cam_obj.data.type == "ORTHO" else m.to_translation()
    ray = pv - start
    dist = ray.length
    ray /= dist
    tol = 1e-4 * max(1.0, dist)
    begin = start + ray * (hit_dist + tol * 10.0)
    rest = dist - hit_dist - tol * 10.0
    if rest <= tol * 10.0:
        return True, None, None
    hit, loc, _n, _i, hobj, _m = sc.ray_cast(dg, begin, ray, distance=rest + tol)
    if not hit or (loc - begin).length >= rest - tol * 10.0:
        return True, None, None
    hname = hobj.original.name if getattr(hobj, "original", None) is not None else hobj.name
    return False, hname, round((loc - start).length, 5)


# --------------------------------------------------------------------------------------------- camera_frame_object

CAMERA_FRAME_OBJECT_PARAMS = ("camera", "objects", "object", "margin", "direction", "fitClip", "dryRun", "frames",
                              "frameStep")
_FRAME_CAP = 2000               # design choice: frames sampled by one framing over an animation


def _solve_axis(p_side, p_depth, lo, hi):
    """Least depth offset T and the side offset a so every point satisfies lo <= (p - a) / (depth + T) <= hi."""
    a1 = float((p_side - hi * p_depth).max())
    a2 = float((lo * p_depth - p_side).max())
    t = (a1 + a2) / (hi - lo)
    return t, a1, a2


def _frame_list(params, cam_obj, tail):
    """The frames a framing holds the objects over, or None for the current frame alone. Refuses before any write."""
    raw = params.get("frames")
    if raw is None:
        if params.get("frameStep") is not None:
            raise MifOpError("frameStep samples frames, and no frames were given. %s" % tail)
        return None
    if (not isinstance(raw, (list, tuple)) or len(raw) != 2
            or not all(isinstance(f, int) and not isinstance(f, bool) for f in raw)):
        raise MifOpError("frames is [start, end], two whole frame numbers, not %r. %s" % (raw, tail))
    f0, f1 = finite_int(raw[0], "frames[0]"), finite_int(raw[1], "frames[1]")
    if f1 < f0:
        raise MifOpError("frames runs from %d back to %d - give [start, end] with end >= start. %s" % (f0, f1, tail))
    step = take_int(params, "frameStep", default=1)
    if not 1 <= step <= 10000:
        raise MifOpError("frameStep is 1 to 10000, not %r. %s" % (step, tail))
    out = list(range(f0, f1 + 1, step))
    if out[-1] != f1:
        out.append(f1)
    if len(out) > _FRAME_CAP:
        raise MifOpError("frames %d-%d at step %d samples %d frames, over the %d this samples - raise frameStep. %s"
                         % (f0, f1, step, len(out), _FRAME_CAP, tail))
    anim = cam_obj.animation_data
    if anim is not None and anim.action is not None:
        raise MifOpError("'%s' is animated (action '%s') - a framing over frames fits a still camera, and its keys "
                         "would move it off the answer. Frame it on one frame, or remove the camera's action. %s"
                         % (cam_obj.name, anim.action.name, tail))
    return out


def _clouds_over(objs, frame_list):
    """[(object, world points, how)] at the current frame, or stacked over every frame of frame_list (the scene's
    frame put back after)."""
    import numpy as np                                          # noqa: PLC0415
    sc = bpy.context.scene
    if not frame_list:
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        return [(o,) + tuple(object_points(o, dg)) for o in objs]
    cur = sc.frame_current
    acc = {o.name: [] for o in objs}
    how = {}
    try:
        for f in frame_list:
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            for o in objs:
                pts, h = object_points(o, dg)
                acc[o.name].append(pts)
                how[o.name] = h
    finally:
        sc.frame_set(cur)
    return [(o, np.vstack(acc[o.name]), "%s, at each of %d frames" % (how[o.name], len(frame_list))) for o in objs]


def _frustum_over(cam_obj, objs, frame_list):
    """Each sampled frame re-measured after the write: the frames where any object is not inside, and the least margin
    on each side over all of them."""
    sc = bpy.context.scene
    cur = sc.frame_current
    cut, least = [], {"left": 1.0, "right": 1.0, "bottom": 1.0, "top": 1.0}
    try:
        for f in frame_list:
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            rows = [frustum_row(cam_obj, o, *object_points(o, dg)) for o in objs]
            if not all(r["status"] == "inside" for r in rows):
                cut.append(f)
            for r in rows:
                if r.get("frameRect"):
                    x0, y0, x1, y1 = r["frameRect"]
                    least["left"] = min(least["left"], x0)
                    least["right"] = min(least["right"], 1.0 - x1)
                    least["bottom"] = min(least["bottom"], y0)
                    least["top"] = min(least["top"], 1.0 - y1)
    finally:
        sc.frame_set(cur)
    return {"framesSampled": len(frame_list), "first": frame_list[0], "last": frame_list[-1],
            "allInsideEveryFrame": not cut, "framesNotAllInside": cut[:25], "framesNotAllInsideCount": len(cut),
            "leastMargins": {k: round(v, 5) for k, v in least.items()}}


def op_camera_frame_object(params):
    """Move a camera so objects fit its frame with a margin - keeping its view direction, or along a new one - and
    re-measure the result.

    params:
      camera (str)          required, a camera
      objects (list[str])   required, the objects to hold in frame (their evaluated vertices, world space)
      margin (float)        the share of the frame kept clear on every side, default 0.05 (a design choice), 0 to 0.45
      direction [x, y, z]   look along this world direction (world Z kept up); default the camera's own direction
      fitClip (bool)        also set clip start and end round the objects (half the nearest depth, 1.5 x the farthest -
                            a design choice), default false: a clipping camera is reported, not changed
      dryRun (bool)         answer where the camera would go; nothing is written
      frames [start, end]   hold the objects over these frames (inclusive): every sampled frame's evaluated vertices
                            are fitted at once, and the result is re-measured at each frame; the scene's frame is put
                            back. Refused when the camera itself is animated - this fits a still camera
      frameStep (int)       sample every n-th frame of frames, default 1 (the end frame is always sampled)
    A perspective camera is moved along its own axes to the nearest place where every point is inside the shrunk
    frame - solved exactly per axis from the frame Camera.view_frame gives (aspect, sensor fit and shift applied), so
    the objects touch the margin on at least one side. An orthographic camera keeps its depth when every point is in
    front of it, and its ortho scale is set. Refused: a camera with an enabled constraint (it would move it back).
    """
    reject_unknown(params, CAMERA_FRAME_OBJECT_PARAMS, "camera_frame_object")
    tail = "NOTHING was changed."
    import numpy as np                                          # noqa: PLC0415
    cam_obj = _camera(take(params, "camera", kind=str), tail, default_scene=False)
    objs = _objects(params, tail)
    if cam_obj in objs:
        raise MifOpError("the camera '%s' is in objects - it cannot frame itself. %s" % (cam_obj.name, tail))
    margin = take_float(params, "margin", default=0.05)
    if not (math.isfinite(margin) and 0.0 <= margin <= 0.45):
        raise MifOpError("margin is the share of the frame kept clear on each side, 0 to 0.45, not %r. %s"
                         % (margin, tail))
    fit_clip = take_bool(params, "fitClip", default=False)
    dry = take_bool(params, "dryRun", default=False)
    frame_list = _frame_list(params, cam_obj, tail)
    live = [c.name for c in cam_obj.constraints if getattr(c, "enabled", not getattr(c, "mute", False))]
    if live:
        raise MifOpError("'%s' has enabled constraints (%s) that set its transform each update - a framing would be "
                         "undone. Mute them (or frame the target they follow). %s" % (cam_obj.name, ", ".join(live),
                                                                                    tail))
    rot = None
    if params.get("direction") is not None:
        raw = params["direction"]
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise MifOpError("direction is [x, y, z], the way the camera looks, not %r. %s" % (raw, tail))
        dv = Vector(finite_floats(list(raw), "direction"))
        if dv.length < 1e-9:
            raise MifOpError("direction [0, 0, 0] has no direction. %s" % tail)
        rot = dv.normalized().to_track_quat("-Z", "Y").to_matrix()
    clouds = _clouds_over(objs, frame_list)
    allp = np.vstack([c[1] for c in clouds])
    m0 = _cam_matrix(cam_obj, rot)
    r3 = m0.to_3x3()
    right, up, fwd = r3.col[0].normalized(), r3.col[1].normalized(), -r3.col[2].normalized()
    ps = allp @ np.array(right)
    pu = allp @ np.array(up)
    pd = allp @ np.array(fwd)
    x0, x1, y0, y1, ortho = frame_bounds(cam_obj)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hx, hy = (x1 - x0) / 2.0 * (1.0 - 2.0 * margin), (y1 - y0) / 2.0 * (1.0 - 2.0 * margin)
    cam = cam_obj.data
    span = float(pd.max() - pd.min())
    before = {"location": _r(cam_obj.matrix_world.to_translation(), 6),
              "rotationEuler": _r(cam_obj.matrix_world.to_euler(), 6), "orthoScale": round(cam.ortho_scale, 6)
              if ortho else None}
    new_scale = None
    if not ortho:
        lo_x, hi_x, lo_y, hi_y = cx - hx, cx + hx, cy - hy, cy + hy
        th, a1, a2 = _solve_axis(ps, pd, lo_x, hi_x)
        tv, b1, b2 = _solve_axis(pu, pd, lo_y, hi_y)
        t = max(th, tv, float((-pd).max()) + cam.clip_start * 1.001)
        a = ((a1 - hi_x * t) + (-a2 - lo_x * t)) / 2.0
        b = ((b1 - hi_y * t) + (-b2 - lo_y * t)) / 2.0
        loc = right * a + up * b - fwd * t
        bound_by = "width" if th >= tv else "height"
    else:
        o_scale = cam.ortho_scale
        kx, ky = (x1 - x0) / o_scale, (y1 - y0) / o_scale
        need = max(float(ps.max() - ps.min()) / kx, float(pu.max() - pu.min()) / ky) / (1.0 - 2.0 * margin)
        new_scale = max(need, 1e-6)
        k = new_scale / o_scale
        a = (float(ps.max() + ps.min())) / 2.0 - cx * k
        b = (float(pu.max() + pu.min())) / 2.0 - cy * k
        cur = Vector(cam_obj.matrix_world.to_translation())
        t_cur = -cur.dot(fwd)
        nearest = float((pd + t_cur).min())
        # KEEP THE DEPTH when everything is in front of the camera; otherwise stand back to clip start plus 5% of the
        # objects' depth (a design choice)
        t = t_cur if nearest > cam.clip_start else float((-pd).max()) + cam.clip_start + 0.05 * span + 1e-3
        loc = right * a + up * b - fwd * t
        bound_by = ("width" if float(ps.max() - ps.min()) / kx >= float(pu.max() - pu.min()) / ky else "height")
    new_m = Matrix.Translation(loc) @ r3.to_4x4()
    depths = pd + t
    near, far = float(depths.min()), float(depths.max())
    clip_after = (cam.clip_start, cam.clip_end)
    if fit_clip:
        clip_after = (max(1e-4, near * 0.5), max(far * 1.5, near * 0.5 + 1e-3))
    plan = {"location": _r(loc, 6), "rotationEuler": _r(new_m.to_euler(), 6), "orthoScale": round(new_scale, 6)
            if new_scale is not None else None, "boundBy": bound_by, "nearestDepth": round(near, 6),
            "farthestDepth": round(far, 6), "clipStart": round(clip_after[0], 6), "clipEnd": round(clip_after[1], 6)}
    out = {"camera": cam_obj.name, "type": cam.type, "objects": [o.name for o in objs], "margin": margin,
           "measuredOn": {o.name: how for o, _p, how in clouds}, "before": before}
    clip_warn = near < clip_after[0] or far > clip_after[1]
    if dry:
        out.update({"dryRun": True, "changed": False, "plan": plan, "note": "DRY RUN - nothing was written."})
        if clip_warn:
            out["clipWarning"] = ("the objects run from %g to %g deep and the camera clips at %g-%g - pass fitClip"
                                  % (near, far, clip_after[0], clip_after[1]))
        return out
    # THE WRITE: matrix_world takes the parent into account, and the scale the camera had is kept
    _loc, _q, scale = cam_obj.matrix_world.decompose()
    cam_obj.matrix_world = new_m @ Matrix.Diagonal(scale.to_4d())
    if new_scale is not None:
        cam.ortho_scale = new_scale
    if fit_clip:
        cam.clip_start, cam.clip_end = clip_after
    per_frame = _frustum_over(cam_obj, objs, frame_list) if frame_list else None
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    rows = [frustum_row(cam_obj, o, object_points(o, dg)[0], how) for o, _p, how in clouds]
    rect = [min(r["frameRect"][0] for r in rows if r["frameRect"]), min(r["frameRect"][1] for r in rows if
                                                                        r["frameRect"]),
            max(r["frameRect"][2] for r in rows if r["frameRect"]), max(r["frameRect"][3] for r in rows if
                                                                        r["frameRect"])] \
        if all(r["frameRect"] for r in rows) else None
    after_loc = cam_obj.matrix_world.to_translation()
    out.update({"changed": True, "plan": plan,
                "after": {"location": _r(after_loc, 6), "rotationEuler": _r(cam_obj.matrix_world.to_euler(), 6),
                          "orthoScale": round(cam.ortho_scale, 6) if ortho else None,
                          "clipStart": round(cam.clip_start, 6), "clipEnd": round(cam.clip_end, 6)},
                "movedBy": round((after_loc - Vector(before["location"])).length, 6),
                "frameRect": [round(x, 5) for x in rect] if rect else None,
                "allInside": all(r["status"] == "inside" for r in rows), "frustum": rows})
    if per_frame is not None:
        out["overFrames"] = per_frame
    if rect:
        out["marginsAfter"] = {"left": round(rect[0], 5), "right": round(1 - rect[2], 5),
                               "bottom": round(rect[1], 5), "top": round(1 - rect[3], 5)}
    if clip_warn and not fit_clip:
        out["clipWarning"] = ("the objects run from %g to %g deep and the camera clips at %g-%g, so part is not drawn "
                              "- pass fitClip true, or set_camera clipStart / clipEnd" % (near, far, cam.clip_start,
                                                                                          cam.clip_end))
    anim = cam_obj.animation_data
    if anim is not None and anim.action is not None:
        out["animatedNote"] = ("'%s' has an action; a keyed location or rotation puts the camera back on the next frame "
                               "change - key the new transform (set_keyframe) to keep it" % cam_obj.name)
    return out


# --------------------------------------------------------------------------------------------- light_exposure_meter

LIGHT_EXPOSURE_METER_PARAMS = ("point", "normal", "lights", "occlusion", "worldSamples", "areaSamples", "albedo",
                               "worldRenderSamples")

_LUMENS_PER_WATT = 683.0        # Blender's glTF exporter's PBR_WATTS_TO_LUMENS (io_scene_gltf2 com/conversion)
_Y = (0.2126, 0.7152, 0.0722)   # Rec. 709 luminance weights, Blender's scene-linear primaries
# MEASURED (see the module docstring): Blender 3.6's Cycles area lights put pi/4 of 4.2+'s irradiance on a surface for
# the same power, every shape alike
_AREA_FACTOR = (math.pi / 4.0) if bpy.app.version < (4, 0, 0) else 1.0


def light_surface(lo):
    """The emitting surface Blender scales a light by when its normalize is off (5.0+), in square metres: an area's
    size x size_y x the object's scale (pi/4 of that for a disk or ellipse), a point's or spot's sphere 4 pi r^2, a
    sun's disc as the solid angle 2 pi (1 - cos(angle / 2)). MEASURED on 5.0.1 and 5.2.1 (Cycles, white diffuse card):
    with normalize off a 0.5 m area gave 0.25 of the same power normalized, a 1 x 0.5 m one 0.5, a 1 m one at scale 0.5
    gave 0.25, a point or spot of radius 0.5 pi times, a sun of the default angle about 6.6e-5 times."""
    ld = lo.data
    if ld.type == "AREA":
        s = lo.matrix_world.to_scale()
        sx = ld.size * abs(s.x)
        sy = (ld.size_y if ld.shape in ("RECTANGLE", "ELLIPSE") else ld.size) * abs(s.y)
        return sx * sy * (math.pi / 4.0 if ld.shape in ("DISK", "ELLIPSE") else 1.0)
    if ld.type in ("POINT", "SPOT"):
        r = float(getattr(ld, "shadow_soft_size", 0.0))
        return 4.0 * math.pi * r * r
    if ld.type == "SUN":
        return 2.0 * math.pi * (1.0 - math.cos(float(getattr(ld, "angle", 0.0)) / 2.0))
    return 1.0


def light_power(lo):
    """(the power a light emits - W, or W/m2 for a sun - and what it was read from). From 5.0 a light carries exposure
    (MEASURED on 5.0.1 and 5.2.1: exposure 1 doubled a point's and a sun's light on a card) and normalize (off multiplies
    by light_surface); on 3.6 to 4.4, which have neither, it is the energy."""
    ld = lo.data
    e = float(ld.energy)
    exposure = float(getattr(ld, "exposure", 0.0))
    normalize = bool(getattr(ld, "normalize", True))
    p = e * 2.0 ** exposure
    surface = None
    if not normalize:
        surface = light_surface(lo)
        p *= surface
    how = {"energy": round(e, 6), "exposure": round(exposure, 6) if hasattr(ld, "exposure") else None,
           "normalize": normalize if hasattr(ld, "normalize") else None,
           "surface": round(surface, 9) if surface is not None else None}
    return p, how


def _smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _blocked(sc, dg, origin, direction, dist):
    if dist <= 0.0:
        return False
    hit, _loc, _n, _i, _o, _m = sc.ray_cast(dg, origin, direction, distance=dist)
    return bool(hit)


def _area_samples(ld, sx, sy, n):
    """[(local x, local y, area)] over the light's shape, scaled by the object's scale: a midpoint grid for a square or
    rectangle, polar rings for a disk or ellipse."""
    shape = getattr(ld, "shape", "SQUARE")
    out = []
    if shape in ("DISK", "ELLIPSE"):
        rings, segs = n, 4 * n
        for i in range(rings):
            r0, r1 = i / rings, (i + 1) / rings
            rm = (r0 + r1) / 2.0
            for j in range(segs):
                th = (j + 0.5) / segs * 2.0 * math.pi
                da = 0.5 * (r1 * r1 - r0 * r0) * (2.0 * math.pi / segs) * (sx / 2.0) * (sy / 2.0)
                out.append((rm * math.cos(th) * sx / 2.0, rm * math.sin(th) * sy / 2.0, da))
    else:
        for i in range(n):
            for j in range(n):
                out.append(((i + 0.5) / n * sx - sx / 2.0, (j + 0.5) / n * sy - sy / 2.0, (sx / n) * (sy / n)))
    return out


def _light_row(lo, p, nrm, sc, dg, occl, n_area, eps):
    ld = lo.data
    mw = lo.matrix_world
    lpos = mw.to_translation()
    axis = (mw.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()     # lights shine down local -Z
    color = Vector(ld.color[:3])
    power, how = light_power(lo)
    row = {"light": lo.name, "type": ld.type, "color": _r(color, 4)}
    if how["exposure"] or how["normalize"] is False:
        # 5.0+: exposure and normalize change what a light emits; energy alone under- or over-read it (found 2026-11-29)
        row["powerFrom"] = how
    notes = []
    if getattr(ld, "use_nodes", False) and ld.node_tree is not None:
        notes.append("the light has a node tree, which is not modelled - the figure is its power alone")
    if abs(getattr(ld, "diffuse_factor", 1.0) - 1.0) > 1e-6:
        notes.append("diffuse_factor %g scales EEVEE's diffuse light from it; Cycles ignores it, and so does this"
                     % ld.diffuse_factor)
    e, occluded, formula = 0.0, None, None
    if ld.type == "SUN":
        to_l = -axis
        cos = to_l.dot(nrm)
        row.update({"strength": round(power, 6), "incidenceDeg": round(math.degrees(math.acos(max(-1, min(1, cos)))),
                                                                          3)})
        if cos > 0.0:
            blocked = occl and _blocked(sc, dg, p + nrm * eps, to_l, 1e9)
            occluded = 1.0 if blocked else 0.0
            e = 0.0 if blocked else power * cos
        formula = "strength x cos(incidence)"
    elif ld.type in ("POINT", "SPOT"):
        v = lpos - p
        d = v.length
        if d < 1e-9:
            raise MifOpError("the point is at light '%s' itself. NOTHING was measured." % lo.name)
        to_l = v / d
        cos = to_l.dot(nrm)
        radius = float(getattr(ld, "shadow_soft_size", 0.0))
        spot = 1.0
        if ld.type == "SPOT":
            half = ld.spot_size / 2.0
            ca = (-to_l).dot(axis)
            ch = math.cos(half)
            if ca <= ch:
                spot = 0.0
            else:
                smooth = (1.0 - ch) * ld.spot_blend
                t = ca - ch
                if smooth > 0.0 and t < smooth:
                    spot = _smoothstep(t / smooth)
            row["spotFactor"] = round(spot, 6)
            row["offAxisDeg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, ca)))), 3)
            sc_ = lo.matrix_world.to_scale()
            if abs(sc_.x - sc_.y) > 1e-6 * max(abs(sc_.x), 1e-6):
                notes.append("the spot is scaled unevenly, which makes Cycles' cone elliptical - modelled as round")
        row.update({"power": round(power, 6), "distance": round(d, 6),
                    "incidenceDeg": round(math.degrees(math.acos(max(-1.0, min(1.0, cos)))), 3)})
        if radius > 0.0 and d < radius * 2.0:
            notes.append("the point is within two radii of the light (radius %g): a sphere light's near field differs "
                         "from the point formula here" % radius)
        if cos > 0.0 and spot > 0.0:
            blocked = occl and _blocked(sc, dg, p + nrm * eps, to_l, d - eps)
            occluded = 1.0 if blocked else 0.0
            e = 0.0 if blocked else power / (4.0 * math.pi) * cos / (d * d) * spot
        formula = "power / (4 pi) x cos / d^2" + (" x spot factor" if ld.type == "SPOT" else "")
    elif ld.type == "AREA":
        s = lo.matrix_world.to_scale()
        sx = ld.size * abs(s.x)
        sy = (ld.size_y if ld.shape in ("RECTANGLE", "ELLIPSE") else ld.size) * abs(s.y)
        samples = _area_samples(ld, sx, sy, n_area)
        area = sum(a for _x, _y, a in samples)
        if area <= 0.0:
            raise MifOpError("area light '%s' has no area. NOTHING was measured." % lo.name)
        rad = power / (math.pi * area) * _AREA_FACTOR
        r3 = mw.to_3x3().normalized()
        tot, blocked_w, reach_w = 0.0, 0.0, 0.0
        for x, y, a in samples:
            q = lpos + r3 @ Vector((x, y, 0.0))
            v = q - p
            d = v.length
            if d < 1e-9:
                continue
            w = v / d
            cr = w.dot(nrm)
            ce = (-w).dot(axis)
            if cr <= 0.0 or ce <= 0.0:
                continue
            contrib = rad * ce * cr * a / (d * d)
            reach_w += contrib
            if occl and _blocked(sc, dg, p + nrm * eps, w, d - eps):
                blocked_w += contrib
                continue
            tot += contrib
        e = tot
        occluded = round(blocked_w / reach_w, 6) if reach_w > 0.0 else None
        row.update({"power": round(power, 6), "shape": ld.shape, "sizeM": [round(sx, 6), round(sy, 6)],
                    "distance": round((lpos - p).length, 6), "samples": len(samples)})
        spread = getattr(ld, "spread", math.pi)
        if spread < math.pi - 1e-6:
            notes.append("spread %g degrees narrows the light's emission, which is not modelled - the figure is for "
                         "180" % round(math.degrees(spread), 3))
        formula = ("power / (pi x area) radiance, integrated over the light's surface x cos at both ends / d^2"
                   + (" x pi/4 (Blender 3.6's area lights, measured)" if _AREA_FACTOR != 1.0 else ""))
    else:
        raise MifOpError("light '%s' is a %s, which this meter does not model. NOTHING was measured." % (lo.name,
                                                                                                    ld.type))
    rgb = color * e
    row.update({"irradiance": round(e * sum(c * w for c, w in zip(color, _Y)), 6), "irradianceRgb": _r(rgb, 6),
                "irradianceUncolored": round(e, 6), "occludedShare": occluded, "formula": formula})
    if notes:
        row["notes"] = notes
    return row


def _hemisphere_dirs(nrm, k):
    """k cosine-weighted directions about nrm on a golden-angle spiral."""
    t = nrm.orthogonal().normalized()
    b = nrm.cross(t)
    out = []
    for i in range(k):
        r = math.sqrt((i + 0.5) / k)
        ph = i * 2.399963229728653
        out.append((t * (r * math.cos(ph)) + b * (r * math.sin(ph)) + nrm * math.sqrt(max(0.0, 1.0 - r * r)))
                   .normalized())
    return out


def _world_render_irradiance(world, nrm, samples):
    """(irradiance RGB, how) of the world alone on a surface facing nrm, as Cycles renders it: a white Lambert card
    (albedo 1) facing nrm in a scene of its own under that world, seen by an orthographic camera; a pixel is E / pi.
    Every datablock made is removed; the file's scenes are not touched."""
    import os                                                   # noqa: PLC0415
    import tempfile                                             # noqa: PLC0415
    import bmesh                                                # noqa: PLC0415
    import numpy as np                                          # noqa: PLC0415
    made, img = [], None
    path = os.path.join(tempfile.gettempdir(), "mif_meter_world_%d.exr" % os.getpid())
    try:
        sc = bpy.data.scenes.new("MifMeterWorld")
        made.append((bpy.data.scenes, sc))
        sc.world = world
        me = bpy.data.meshes.new("MifMeterCard")
        made.append((bpy.data.meshes, me))
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
        bm.to_mesh(me)
        bm.free()
        mat = bpy.data.materials.new("MifMeterCard")
        made.append((bpy.data.materials, mat))
        mat.use_nodes = True
        nt = mat.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
        dif.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        dif.inputs["Roughness"].default_value = 0.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(dif.outputs[0], out.inputs["Surface"])
        me.materials.append(mat)
        rot = nrm.to_track_quat("Z", "Y" if abs(nrm.z) < 0.999 else "X").to_matrix().to_4x4()
        card = bpy.data.objects.new("MifMeterCard", me)
        made.append((bpy.data.objects, card))
        card.matrix_world = rot
        sc.collection.objects.link(card)
        cd = bpy.data.cameras.new("MifMeterCam")
        made.append((bpy.data.cameras, cd))
        cd.type = "ORTHO"
        cd.ortho_scale = 0.2
        cam = bpy.data.objects.new("MifMeterCam", cd)
        made.append((bpy.data.objects, cam))
        cam.matrix_world = Matrix.Translation(nrm * 1.0) @ rot
        sc.collection.objects.link(cam)
        sc.camera = cam
        sc.render.engine = "CYCLES"
        sc.cycles.samples = samples
        sc.cycles.device = "CPU"
        if hasattr(sc.cycles, "use_denoising"):
            sc.cycles.use_denoising = False
        sc.render.film_transparent = False
        sc.render.resolution_x = sc.render.resolution_y = 4
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_depth = "32"
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.exposure = 0.0
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=sc.name)
        img = bpy.data.images.load(path, check_existing=False)
        w, h, ch = img.size[0], img.size[1], img.channels
        px = np.empty(w * h * ch, dtype=np.float32)
        img.pixels.foreach_get(px)
        if w <= 0 or h <= 0:
            raise MifOpError("the world probe render was read back as 0 x 0 - NOTHING was measured.")
        rgb = px.reshape(-1, ch)[:, :3].mean(axis=0) * math.pi
    finally:
        if img is not None:
            bpy.data.images.remove(img)
        for coll, db in reversed(made):
            try:
                coll.remove(db)
            except (ReferenceError, RuntimeError):
                pass
        try:
            os.remove(path)
        except OSError:
            pass
    return Vector([float(x) for x in rgb]), ("rendered: Cycles, %d samples on a white Lambert card facing the normal "
                                             "under the world alone, pi x pixel" % samples)


def _world_row(sc, dg, p, nrm, k, occl, eps, render_samples=64):
    """The world's irradiance at p on nrm. A uniform Background is pi x L; an equirectangular HDRI or world_gradient
    sky is integrated over the cosine-weighted hemisphere from world_ambient_probe's field (EXTENDED 2026-12-02); any
    other world (a Sky Texture, a procedural) is rendered - a white Lambert card facing the normal under that world in
    Cycles, pi x its pixel - when render_samples > 0. Occlusion: rays over the hemisphere; for a field each ray carries
    the radiance it looks into (the visible share is radiance-weighted), for a rendered world the share is uniform."""
    w = sc.world
    if w is None:
        return {"measured": True, "radiance": [0.0, 0.0, 0.0], "irradiance": 0.0, "irradianceRgb": [0.0, 0.0, 0.0],
                "why": "the scene has no world"}
    L = None
    if not w.use_nodes or w.node_tree is None:
        L = Vector(w.color[:3])
        how = "world color (no nodes)"
    else:
        out = next((n for n in w.node_tree.nodes if n.type == "OUTPUT_WORLD" and getattr(n, "is_active_output", True)),
                   None)
        src = out.inputs["Surface"].links[0].from_node if out is not None and out.inputs["Surface"].is_linked else None
        if src is None:
            return {"measured": True, "radiance": [0.0, 0.0, 0.0], "irradiance": 0.0, "irradianceRgb": [0.0, 0.0, 0.0],
                    "why": "the world output has nothing linked"}
        if src.type == "BACKGROUND" and not src.inputs[0].is_linked and not src.inputs[1].is_linked:
            L = Vector(src.inputs[0].default_value[:3]) * float(src.inputs[1].default_value)
            how = "uniform Background node"
    dirs = _hemisphere_dirs(nrm, k) if occl and k > 0 else []
    vis = [not _blocked(sc, dg, p + nrm * eps, d, 1e9) for d in dirs]
    if L is not None:
        visible = (sum(vis) / float(len(vis))) if dirs else 1.0
        rgb = L * (math.pi * visible)
        return {"measured": True, "how": how, "radiance": _r(L, 6), "visibleShare": round(visible, 6),
                "samples": len(dirs), "irradiance": round(sum(c * w_ for c, w_ in zip(rgb, _Y)), 6),
                "irradianceRgb": _r(rgb, 6), "formula": "pi x radiance x the visible share of the hemisphere"}
    import numpy as np                                          # noqa: PLC0415
    from .ops_lightplus import _irradiance, _world_field        # noqa: PLC0415
    field = _world_field(w, 256, "NOTHING was measured.")
    if field.get("measured"):
        full = Vector(_irradiance(field, list(nrm)))
        visible = 1.0
        if dirs:
            fd = field["dirs"].reshape(-1, 3)
            lum = field["L"].reshape(-1, 3) @ np.array(_Y)
            wts = [float(lum[int(np.argmax(fd @ np.array(d[:])))]) for d in dirs]
            tot = sum(wts)
            visible = (sum(wv for wv, v in zip(wts, vis) if v) / tot) if tot > 0 else sum(vis) / float(len(vis))
        rgb = full * visible
        return {"measured": True, "how": field["how"], "integrated": "the field's directions, cosine-weighted",
                "visibleShare": round(visible, 6), "visibleShareWeighting": "by the radiance each ray looks into",
                "samples": len(dirs), "irradiance": round(sum(c * w_ for c, w_ in zip(rgb, _Y)), 6),
                "irradianceRgb": _r(rgb, 6), "unoccludedIrradianceRgb": _r(full, 6),
                "formula": "sum over directions of L x max(0, d . n) x solid angle, x the visible share"}
    if render_samples <= 0:
        return {"measured": False, "why": "%s, and worldRenderSamples 0 turns off rendering it" % field.get("why")}
    full, how = _world_render_irradiance(w, nrm, render_samples)
    visible = (sum(vis) / float(len(vis))) if dirs else 1.0
    rgb = full * visible
    return {"measured": True, "how": how, "integrated": "rendered (%s)" % field.get("why"),
            "visibleShare": round(visible, 6), "visibleShareWeighting": "uniform over the cosine-weighted hemisphere",
            "samples": len(dirs), "irradiance": round(sum(c * w_ for c, w_ in zip(rgb, _Y)), 6),
            "irradianceRgb": _r(rgb, 6), "unoccludedIrradianceRgb": _r(full, 6),
            "formula": "pi x the rendered card's pixel, x the visible share"}


def op_light_exposure_meter(params):
    """The light reaching a point: each light's and a uniform world's irradiance (Cycles' formulas, occlusion by ray
    cast), the total in W/m2 and lux, and the exposure that makes an 18% grey card there read 0.18.

    params:
      point [x, y, z]       required, world units (taken as metres)
      normal [x, y, z]      the surface's facing, default [0, 0, 1]
      lights (list[str])    these lights ([] for the world alone); default every render-visible light in the view
                            layer
      occlusion (bool)      cast a ray to each light (each area sample) and over the world's hemisphere, default true
      worldSamples (int)    hemisphere rays for the world's visibility, default 64 (0 to 4096)
      areaSamples (int)     an area light is integrated on an n x n grid (n rings for a disk), default 16 (2 to 64)
      albedo (float)        the reflectance the predicted pixel value is for, default 0.18 (a grey card)
      worldRenderSamples    (2026-12-02) a world neither uniform nor a field world_ambient_probe evaluates (a Sky
                            Texture, a procedural) is rendered: Cycles at this many samples on a white Lambert card
                            facing the normal under the world alone, pi x its pixel; default 64, 0 leaves it out
    THE WORLD (EXTENDED 2026-12-02): it was integrated only when it was one uniform Background; an image or sky world
    was "not measured" and left out of the totals. Now an equirectangular HDRI (its Mapping rotation and grade) or a
    world_gradient sky is integrated over the cosine-weighted hemisphere from world_ambient_probe's field, its
    occlusion weighted by the radiance each ray looks into; anything else is rendered (worldRenderSamples).
    replies lights [{light, type, irradiance, irradianceRgb, occludedShare, formula, ...}], world, irradiance (total,
    luminance-weighted), illuminanceLux, exposureForMidGrey, currentExposure, predictedLinear. Read-only.
    """
    reject_unknown(params, LIGHT_EXPOSURE_METER_PARAMS, "light_exposure_meter")
    tail = "NOTHING was measured."
    raw = params.get("point")
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("point is required: [x, y, z] in world units. %s" % tail)
    p = Vector(finite_floats(list(raw), "point"))
    rn = params.get("normal", [0.0, 0.0, 1.0])
    if not isinstance(rn, (list, tuple)) or len(rn) != 3:
        raise MifOpError("normal is [x, y, z], not %r. %s" % (rn, tail))
    nrm = Vector(finite_floats(list(rn), "normal"))
    if nrm.length < 1e-9:
        raise MifOpError("normal [0, 0, 0] has no direction. %s" % tail)
    nrm.normalize()
    occl = take_bool(params, "occlusion", default=True)
    k = take_int(params, "worldSamples", default=64)
    if not 0 <= k <= 4096:
        raise MifOpError("worldSamples is 0 to 4096, not %r. %s" % (k, tail))
    n_area = take_int(params, "areaSamples", default=16)
    if not 2 <= n_area <= 64:
        raise MifOpError("areaSamples is 2 to 64, not %r. %s" % (n_area, tail))
    wr_samples = take_int(params, "worldRenderSamples", default=64)
    if not 0 <= wr_samples <= 4096:
        raise MifOpError("worldRenderSamples is 0 to 4096, not %r. %s" % (wr_samples, tail))
    albedo = take_float(params, "albedo", default=0.18)
    if not (math.isfinite(albedo) and 0.0 < albedo <= 1.0):
        raise MifOpError("albedo is a reflectance above 0 and at most 1, not %r. %s" % (albedo, tail))
    sc = bpy.context.scene
    names = params.get("lights")
    if names is not None:
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise MifOpError("lights is a list of light object names ([] meters the world alone). %s" % tail)
        lights = []
        for n in dict.fromkeys(names):
            o = get_object(n)
            if o.type != "LIGHT":
                raise MifOpError("'%s' is a %s, not a LIGHT. %s" % (n, o.type, tail))
            lights.append(o)
    else:
        lights = [o for o in bpy.context.view_layer.objects if o.type == "LIGHT" and not o.hide_render]
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    eps = 1e-4 * max(1.0, p.length)
    rows = [_light_row(lo, p, nrm, sc, dg, occl, n_area, eps) for lo in lights]
    world = _world_row(sc, dg, p, nrm, k, occl, eps, wr_samples)
    total_rgb = Vector((0.0, 0.0, 0.0))
    for r in rows:
        total_rgb += Vector(r["irradianceRgb"])
    if world.get("measured"):
        total_rgb += Vector(world["irradianceRgb"])
    e = sum(c * w for c, w in zip(total_rgb, _Y))
    exposure = float(sc.view_settings.exposure)
    out = {"point": _r(p, 6), "normal": _r(nrm, 6), "lights": rows, "lightCount": len(rows), "world": world,
           "irradiance": round(e, 6), "irradianceRgb": _r(total_rgb, 6),
           "illuminanceLux": round(e * _LUMENS_PER_WATT, 3),
           "luxRule": ("irradiance x 683 lm/W - the constant Blender's glTF exporter converts point and spot watts with "
                       "(it writes a sun's W/m2 as lux unconverted)"),
           "unitScale": round(float(sc.unit_settings.scale_length), 6),
           "currentExposure": round(exposure, 4), "viewTransform": sc.view_settings.view_transform,
           "albedo": albedo,
           "engine": sc.render.engine,
           "occlusion": occl}
    if e > 0.0:
        out["exposureForMidGrey"] = round(math.log2(math.pi / e), 4)
        out["predictedLinear"] = round(albedo * e / math.pi * 2.0 ** exposure, 6)
        out["exposureRule"] = ("a diffuse surface of reflectance r under irradiance E reads r x E / pi x 2^exposure in "
                               "scene-linear; exposureForMidGrey = log2(pi / E) makes an 18% grey card read 0.18. Under "
                               "Filmic or AgX the display curve then maps it - a starting point, not a final grade")
    else:
        out["exposureForMidGrey"] = None
        out["predictedLinear"] = 0.0
        out["darkNote"] = "no light and no world reach this point - it renders black"
    if not world.get("measured"):
        out["worldNote"] = "the world's light is NOT in these totals: " + world.get("why", "")
    if not rows and not world.get("measured"):
        raise MifOpError("there is no light to meter: no light in the view layer (or named) and a world this meter "
                         "cannot integrate (%s). %s" % (world.get("why"), tail))
    return out


OPS = {
    "camera_frame_object": op_camera_frame_object,
    "camera_frustum_check": op_camera_frustum_check,
    "camera_project_points": op_camera_project_points,
    "light_exposure_meter": op_light_exposure_meter,
}
