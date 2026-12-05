"""Modelling, third batch: a quad patch between strokes, a 2D curve offset, 2D curve booleans and a point cloud's points
(2026-11-29).

WHAT THIS IS FOR. retopo_panels grids FLAT pattern panels and add_quads_on_surface draws quads one at a time; nothing
filled the space between drawn strokes with a quad grid on a surface (Blender's own Bsurfaces add-on does it from
grease pencil strokes in a viewport). Nothing offset a flat curve (a border, an inset, a kerf) or combined two flat
curves (union, difference, intersection) - Blender has no operator for either. And a POINTCLOUD could be made
(create_point_cloud) but not filled: Python cannot resize one before 5.2.

UNITS AND THE DATA PATH.
  - retopo_quad_from_strokes: strokes are WORLD points (or CURVE objects sampled in world space); the patch is built
    in world space and written to the mesh through its inverse matrix with bmesh, in OBJECT mode. Snapping reads the
    target's EVALUATED surface in world space (ops_topology._surface_tree, the one add_quads_on_surface uses).
  - curve_offset_2d and curve_boolean_2d work in the CURVE's OWN plane (local XY at its points' z): Bezier splines are
    sampled at `resolution` steps a segment (default the curve's resolution_u, what it renders), POLY splines are their
    points. Distances a caller gives and every distance or area returned are WORLD units (local x the object's uniform
    scale). The result is a NEW curve object of POLY splines beside the source, with its transform and curve settings,
    so the source is never changed. NURBS splines are refused by name: Blender gives Python no NURBS evaluator.
  - point_cloud_points writes a POINTCLOUD's `position` and `radius` POINT attributes. A point cloud's size cannot be
    set from Python before 5.2 (PointCloud.resize is new there), so a new point cloud datablock of the right size is
    made by a scratch object carrying a Geometry Nodes Points node, its modifier applied - MEASURED 2026-11-29 on
    3.6.23, 4.2.17, 4.4.0, 5.0.1 and 5.2.1: modifier_apply answered FINISHED and the data held the node's 7 points -
    then the positions and radii are written with foreach_set and the object is given the new data (materials and,
    with APPEND, every POINT attribute carried over). The scratch object and node group are removed in a finally.

THE 2D MACHINERY. Both curve ops cut the boundaries at every crossing and keep or drop each piece by a test, then chain
the kept pieces back into splines:
  - the offset keeps a piece of the raw offset (each edge moved along its normal, joined ROUND, MITER or BEVEL) when its
    middle - put back on the true arc for a round join - is no nearer the source than the distance: the classic
    trimming of an offset's self-overlaps, so an inward offset that pinches a shape in two gives two splines, and one
    past the shape's inradius gives none.
  - the boolean keeps a piece of either boundary when the result's membership differs on its two sides (probed a hair
    off its middle) and turns it so the inside is on its left: one rule for UNION, DIFFERENCE and INTERSECTION, shared
    edges included. Regions are EVEN-ODD (a spline inside another is a hole - how Blender fills a 2D curve).
  At a vertex where two result loops touch, the chain takes the sharpest right turn, so touching loops come out as
  separate simple splines.
"""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

from .ops_common import (MifOpError, finite_float, finite_floats, get_object, mesh_counts, reject_unknown,
                         require_editable, rnd, take, take_float, take_int)
from .ops_common import remove_objects

RETOPO_QUAD_FROM_STROKES_PARAMS = ("strokes", "curves", "segments", "edgeLength", "target", "offset", "object", "name",
                                   "newName", "weldDistance", "cornerTolerance", "resolution")
CURVE_OFFSET_2D_PARAMS = ("object", "name", "distance", "splines", "join", "miterLimit", "arcSteps", "resolution",
                          "newName", "splineType", "fitTolerance", "cornerAngle")
CURVE_BOOLEAN_2D_PARAMS = ("object", "name", "other", "operation", "splines", "otherSplines", "resolution", "newName",
                           "splineType", "fitTolerance", "cornerAngle")


# 2026-12-02: BEZIER OUTPUT. Both ops sample a Bezier source and wrote POLY splines only, so a smooth source came back
# as a polyline at its resolution. splineType BEZIER runs curve_fit_bezier's fit (Schneider's least-squares cubics,
# corners kept FREE) over the new curve's polylines within fitTolerance, and the deviation of every polyline point
# from the fitted curve is measured back (maxDeviationM per spline). The rows and areas stay the polyline's - the
# exact result - and the Bezier is reported beside them.
def _plan_bezier(params, tail):
    stype = str(take(params, "splineType", default="POLY", kind=str)).upper()
    if stype not in ("POLY", "BEZIER"):
        raise MifOpError("splineType is POLY (default) or BEZIER, got %r. %s" % (params.get("splineType"), tail))
    if stype == "POLY":
        bad = [k for k in ("fitTolerance", "cornerAngle") if params.get(k) is not None]
        if bad:
            raise MifOpError("%s shape the BEZIER fit; splineType is POLY. %s" % (" and ".join(bad), tail))
        return None
    tol = take_float(params, "fitTolerance", default=0.001)
    if not 1e-6 <= tol <= 1e3:
        raise MifOpError("fitTolerance is 1e-6 to 1000 metres, got %r. %s" % (tol, tail))
    corner = take_float(params, "cornerAngle", default=45.0)
    if not 1.0 <= corner <= 180.0:
        raise MifOpError("cornerAngle is 1-180 degrees, got %r. %s" % (corner, tail))
    return {"tolerance": tol, "cornerAngle": corner}


def _fit_output(new, plan):
    """Fit Bezier splines to the new curve's POLY splines; the fit's per-spline rows."""
    from .ops_curveplus import op_curve_fit_bezier   # noqa: PLC0415
    r = op_curve_fit_bezier({"object": new.name, "tolerance": plan["tolerance"], "cornerAngle": plan["cornerAngle"]})
    rows = [{"spline": x["spline"], "polylinePoints": x["pointsBefore"], "bezierPoints": x["pointsAfter"],
             "corners": x["corners"], "maxDeviationM": x["maxDeviationM"], "withinTolerance": x["withinTolerance"]}
            for x in r.get("splines") or []]
    return {"splineType": "BEZIER", "fitToleranceM": plan["tolerance"], "cornerAngle": plan["cornerAngle"],
            "bezierFit": rows, "maxDeviationM": max((x["maxDeviationM"] for x in rows), default=0.0),
            "fitNote": ("curve_fit_bezier's fit over the polyline result; maxDeviationM is each polyline point's "
                        "distance to the fitted curve (sampled 64 steps a segment). splines, length and area are the "
                        "polyline's.")}
POINT_CLOUD_POINTS_PARAMS = ("object", "name", "mode", "points", "radius", "radii", "fromMesh", "sample", "readLimit")
SAMPLE_KEYS = ("object", "count", "seed")

_CHANGED = "NOTHING was changed."
_CREATED = "NOTHING was created."
_MAX_PATCH_FACES = 250000
_MAX_CURVE_POINTS = 20000
_MAX_CLOUD_POINTS = 2000000
_JOINS = ("ROUND", "MITER", "BEVEL")
_BOOL_OPS = ("UNION", "DIFFERENCE", "INTERSECTION")


# ----------------------------------------------------------------------------------------------------- shared helpers
def _link_like(obj, like):
    """Link a new object into the collections `like` is in (the scene's own collection when it has none)."""
    cols = list(like.users_collection) if like is not None else []
    if not cols:
        cols = [bpy.context.scene.collection]
    for c in cols:
        c.objects.link(obj)


def _new_name(params, default):
    name = take(params, "newName", default=None, kind=str)
    if name is not None and not name.strip():
        raise MifOpError("newName is empty. %s" % _CREATED)
    return name or default


def _created(obj, want):
    return {"object": obj.name, "requestedName": want, "nameWasSuffixed": obj.name != want}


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


def _sample_spline(sp, mw, res):
    """A POLY or BEZIER spline as a polyline under `mw`, `res` steps a Bezier segment. A cyclic spline's first point is
    NOT repeated at the end."""
    # imported here: the offline refusal gate stubs mathutils as a module with no geometry submodule
    from mathutils.geometry import interpolate_bezier   # noqa: PLC0415
    if sp.type == "POLY":
        pts = [mw @ Vector(p.co[:3]) for p in sp.points]
    else:
        bps = list(sp.bezier_points)
        segs = list(zip(bps, bps[1:]))
        if sp.use_cyclic_u and len(bps) > 1:
            segs.append((bps[-1], bps[0]))
        pts = []
        for a, b in segs:
            run = interpolate_bezier(mw @ a.co, mw @ a.handle_right, mw @ b.handle_left, mw @ b.co, res + 1)
            pts.extend(run if not pts else run[1:])
        if not pts:
            pts = [mw @ bps[0].co]
        if sp.use_cyclic_u and len(pts) > 1:
            pts.pop()
    out = []
    for p in pts:
        if not out or (p - out[-1]).length > 1e-12:
            out.append(p)
    if sp.use_cyclic_u and len(out) > 1 and (out[0] - out[-1]).length <= 1e-12:
        out.pop()
    return out


def _curve_of(name, tail):
    obj = get_object(name)
    if obj.type != "CURVE" or obj.data is None:
        raise MifOpError("'%s' is a %s, not a CURVE (create_curve makes one). %s" % (obj.name, obj.type, tail))
    if not len(obj.data.splines):
        raise MifOpError("curve '%s' has no splines. %s" % (obj.name, tail))
    return obj


def _spline_indices(raw, key, obj, tail):
    count = len(obj.data.splines)
    if raw is None:
        return list(range(count))
    if not isinstance(raw, (list, tuple)) or not raw:
        raise MifOpError("%s is a list of spline indices, not %r. %s" % (key, raw, tail))
    out = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < count:
            raise MifOpError("%s holds spline indices 0-%d of '%s', not %r. %s" % (key, count - 1, obj.name, v, tail))
        if v in out:
            raise MifOpError("%s names spline %d twice. %s" % (key, v, tail))
        out.append(v)
    return out


def _resolution(params, obj, tail):
    res = take_int(params, "resolution", default=int(obj.data.resolution_u) if obj is not None else 12)
    if not 1 <= res <= 1024:
        raise MifOpError("resolution is 1-1024 steps a Bezier segment, got %r. %s" % (res, tail))
    return res


def _no_nurbs(obj, idx, tail):
    bad = [i for i in idx if obj.data.splines[i].type not in ("POLY", "BEZIER")]
    if bad:
        raise MifOpError("spline(s) %s of '%s' are NURBS, and Blender gives Python no NURBS evaluator to read their "
                         "shape - convert them with edit_curve_splines splineType BEZIER or POLY first, or choose the "
                         "other splines. %s" % (bad, obj.name, tail))


def _planar(obj, idx, res, tail):
    """[(spline index, [(x, y)], cyclic)] in the curve's local plane, and that plane's z. Refused unless every chosen
    point shares one local z."""
    rows, zs = [], []
    ident = Matrix.Identity(4)
    total = 0
    for i in idx:
        sp = obj.data.splines[i]
        pts = _sample_spline(sp, ident, res)
        total += len(pts)
        if total > _MAX_CURVE_POINTS:
            raise MifOpError("'%s' samples to over %d points at resolution %d - lower resolution. %s"
                             % (obj.name, _MAX_CURVE_POINTS, res, tail))
        zs.extend(p.z for p in pts)
        rows.append((i, [(p.x, p.y) for p in pts], bool(sp.use_cyclic_u)))
    xs = [p[0] for _i, ps, _c in rows for p in ps]
    ys = [p[1] for _i, ps, _c in rows for p in ps]
    size = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
    if max(zs) - min(zs) > 1e-6 * max(size, 1.0):
        raise MifOpError("'%s' is not flat in its own XY plane (its points' local z runs %g to %g) - these 2D tools "
                         "work in the curve's plane; set the curve's dimensions to 2D or flatten it first. %s"
                         % (obj.name, min(zs), max(zs), tail))
    return rows, sum(zs) / len(zs)


def _area(loop):
    a = 0.0
    n = len(loop)
    for k in range(n):
        x0, y0 = loop[k]
        x1, y1 = loop[(k + 1) % n]
        a += x0 * y1 - x1 * y0
    return 0.5 * a


def _length(pts, closed):
    s = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    if closed and len(pts) > 1:
        s += math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])
    return s


class _Welder:
    """Points within tol of each other become one id (a grid of tol-sized cells, the 3 x 3 around each searched)."""

    def __init__(self, tol):
        self.tol = tol
        self.cells = {}
        self.pts = []

    def id(self, p):
        cx, cy = int(math.floor(p[0] / self.tol)), int(math.floor(p[1] / self.tol))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for k in self.cells.get((cx + dx, cy + dy), ()):
                    q = self.pts[k]
                    if abs(q[0] - p[0]) <= self.tol and abs(q[1] - p[1]) <= self.tol:
                        return k
        self.pts.append((p[0], p[1]))
        self.cells.setdefault((cx, cy), []).append(len(self.pts) - 1)
        return len(self.pts) - 1


def _split_segments(segs, eps):
    """segs [(a, b, tag)] -> pieces [(a, b, tag)], every segment cut where another crosses it, touches it or runs along
    it. A uniform grid of cells about the mean segment length keeps it near linear."""
    n = len(segs)
    if not n:
        return []
    mean = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b, _t in segs) / n
    cell = max(mean, eps * 10.0)
    grid = {}
    for i, (a, b, _t) in enumerate(segs):
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        for cx in range(int(math.floor((x0 - eps) / cell)), int(math.floor((x1 + eps) / cell)) + 1):
            for cy in range(int(math.floor((y0 - eps) / cell)), int(math.floor((y1 + eps) / cell)) + 1):
                grid.setdefault((cx, cy), []).append(i)
    cuts = [[] for _ in range(n)]
    seen = set()
    for members in grid.values():
        for ii in range(len(members)):
            i = members[ii]
            a, b, _t = segs[i]
            rx, ry = b[0] - a[0], b[1] - a[1]
            rl2 = rx * rx + ry * ry
            for jj in range(ii + 1, len(members)):
                j = members[jj]
                key = (i, j) if i < j else (j, i)
                if key in seen:
                    continue
                seen.add(key)
                c, d, _u = segs[j]
                sx, sy = d[0] - c[0], d[1] - c[1]
                sl2 = sx * sx + sy * sy
                den = rx * sy - ry * sx
                qx, qy = c[0] - a[0], c[1] - a[1]
                if abs(den) > 1e-12 * math.sqrt(rl2 * sl2):
                    t = (qx * sy - qy * sx) / den
                    u = (qx * ry - qy * rx) / den
                    lt, lu = eps / math.sqrt(rl2), eps / math.sqrt(sl2)
                    if -lt <= t <= 1 + lt and -lu <= u <= 1 + lu:
                        p = (a[0] + rx * t, a[1] + ry * t)
                        cuts[i].append((min(1.0, max(0.0, t)), p))
                        cuts[j].append((min(1.0, max(0.0, u)), p))
                    continue
                # parallel: only collinear overlap cuts (each end of one lying on the other)
                if abs(qx * ry - qy * rx) > eps * math.sqrt(rl2):
                    continue
                for p in (c, d):
                    t = ((p[0] - a[0]) * rx + (p[1] - a[1]) * ry) / rl2
                    if 0.0 < t < 1.0:
                        cuts[i].append((t, p))
                for p in (a, b):
                    u = ((p[0] - c[0]) * sx + (p[1] - c[1]) * sy) / sl2
                    if 0.0 < u < 1.0:
                        cuts[j].append((u, p))
    out = []
    for i, (a, b, tag) in enumerate(segs):
        run = [(0.0, a)] + sorted(cuts[i]) + [(1.0, b)]
        for (_t0, p), (_t1, q) in zip(run, run[1:]):
            out.append((p, q, tag))
    return out


def _chain(pieces, welder, closed):
    """Kept pieces [(a, b, tag)] -> point lists. closed: loops, taking the sharpest right turn at a shared vertex;
    otherwise chains from each start no piece ends at (and any loop left). Returns (chains, pieces left unchained)."""
    edges = []
    for a, b, tag in pieces:
        ia, ib = welder.id(a), welder.id(b)
        if ia != ib:
            edges.append((ia, ib, tag))
    uniq = {}
    for e in edges:
        uniq.setdefault((e[0], e[1]), e)
    edges = list(uniq.values())
    outs = {}
    ins = {}
    for k, (ia, ib, _t) in enumerate(edges):
        outs.setdefault(ia, []).append(k)
        ins[ib] = ins.get(ib, 0) + 1
    used = [False] * len(edges)
    P = welder.pts

    def nxt(k):
        ia, ib, _t = edges[k]
        cands = [m for m in outs.get(ib, ()) if not used[m]]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        dx, dy = P[ib][0] - P[ia][0], P[ib][1] - P[ia][1]

        def turn(m):
            ex, ey = P[edges[m][1]][0] - P[ib][0], P[edges[m][1]][1] - P[ib][1]
            return math.atan2(dx * ey - dy * ex, dx * ex + dy * ey)
        return min(cands, key=turn)
    chains = []
    starts = [k for k in range(len(edges)) if not closed and ins.get(edges[k][0], 0) == 0]
    for k0 in starts + list(range(len(edges))):
        if used[k0]:
            continue
        used[k0] = True
        ids = [edges[k0][0], edges[k0][1]]
        k = k0
        while True:
            m = nxt(k)
            if m is None:
                break
            used[m] = True
            ids.append(edges[m][1])
            k = m
            if ids[-1] == ids[0]:
                break
        is_loop = len(ids) > 2 and ids[-1] == ids[0]
        if is_loop:
            ids.pop()
        chains.append(([P[i] for i in ids], is_loop))
    return chains


def _simplify(pts, closed):
    """Drop points that lie on the straight line through their neighbours (the cuts of a straight edge)."""
    if len(pts) < 3:
        return pts
    out = list(pts)
    changed = True
    while changed and len(out) > (3 if closed else 2):
        changed = False
        keep = []
        n = len(out)
        for k in range(n):
            if not closed and k in (0, n - 1):
                keep.append(out[k])
                continue
            a, b, c = out[k - 1], out[k], out[(k + 1) % n]
            ux, uy, vx, vy = b[0] - a[0], b[1] - a[1], c[0] - b[0], c[1] - b[1]
            cr = ux * vy - uy * vx
            if abs(cr) <= 1e-12 * max(1e-30, math.hypot(ux, uy) * math.hypot(vx, vy)) and ux * vx + uy * vy > 0:
                changed = True
                continue
            keep.append(b)
        out = keep
    return out


def _write_curve(src, loops, want, z):
    """A new CURVE object beside `src`: one POLY spline per (points, cyclic), in src's space and settings."""
    cu = bpy.data.curves.new(want, "CURVE")
    s = src.data
    for attr in ("dimensions", "fill_mode", "resolution_u", "bevel_depth", "bevel_resolution", "extrude", "offset"):
        try:
            setattr(cu, attr, getattr(s, attr))
        except (AttributeError, TypeError, ValueError):
            pass
    for m in s.materials:
        cu.materials.append(m)
    for pts, cyc in loops:
        sp = cu.splines.new("POLY")
        if len(pts) > 1:
            sp.points.add(len(pts) - 1)
        for q, p in zip(sp.points, pts):
            q.co = (p[0], p[1], z, 1.0)
        sp.use_cyclic_u = cyc
    obj = bpy.data.objects.new(want, cu)
    _link_like(obj, src)
    obj.matrix_world = src.matrix_world.copy()
    return obj


def _spline_rows_out(obj, scale):
    rows = []
    for k, sp in enumerate(obj.data.splines):
        pts = [(p.co[0], p.co[1]) for p in sp.points]
        cyc = bool(sp.use_cyclic_u)
        row = {"spline": k, "points": len(pts), "cyclic": cyc, "length": round(_length(pts, cyc) * scale, 6)}
        if cyc:
            a = _area(pts) * scale * scale
            row["area"] = round(abs(a), 6)
            row["clockwise"] = a < 0
        rows.append(row)
    return rows


# -------------------------------------------------------------------------------------------------- curve_offset_2d
class _SegIndex:
    """Nearest distance from a point to a polyline set, through a grid of the segments."""

    def __init__(self, polys, cell):
        self.segs = []
        for pts, closed in polys:
            pairs = list(zip(pts, pts[1:]))
            if closed and len(pts) > 2:
                pairs.append((pts[-1], pts[0]))
            if len(pts) == 1:
                pairs.append((pts[0], pts[0]))
            self.segs.extend(pairs)
        self.cell = cell
        self.grid = {}
        for i, (a, b) in enumerate(self.segs):
            for cx in range(int(math.floor(min(a[0], b[0]) / cell)), int(math.floor(max(a[0], b[0]) / cell)) + 1):
                for cy in range(int(math.floor(min(a[1], b[1]) / cell)), int(math.floor(max(a[1], b[1]) / cell)) + 1):
                    self.grid.setdefault((cx, cy), []).append(i)

    @staticmethod
    def _d(p, a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 <= 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
        return math.hypot(p[0] - a[0] - dx * t, p[1] - a[1] - dy * t)

    def nearest(self, p, reach):
        """The distance to the nearest segment, searched out to `reach` (beyond it, `reach` is returned)."""
        best = reach
        r = int(math.ceil(reach / self.cell))
        cx, cy = int(math.floor(p[0] / self.cell)), int(math.floor(p[1] / self.cell))
        seen = set()
        for gx in range(cx - r, cx + r + 1):
            for gy in range(cy - r, cy + r + 1):
                for i in self.grid.get((gx, gy), ()):
                    if i in seen:
                        continue
                    seen.add(i)
                    d = self._d(p, *self.segs[i])
                    if d < best:
                        best = d
        return best


def _raw_offset(pts, closed, dd, join, miter_limit, arc_steps):
    """The raw offset of one polyline by dd along its LEFT normal: [(a, b, arc centre or None)], every edge moved and
    its corners joined; a corner on the inner side goes through the corner itself (trimmed later)."""
    n = len(pts)
    segs = []
    m = n if closed else n - 1

    def norm(i):
        a, b = pts[i], pts[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy)
        return (-dy / ln, dx / ln), (dx / ln, dy / ln)
    nrm = [norm(i) for i in range(m)]
    sgn = 1.0 if dd > 0 else -1.0
    off = abs(dd)
    edges = []
    for i in range(m):
        (nx, ny), _d = nrm[i]
        a, b = pts[i], pts[(i + 1) % n]
        edges.append(((a[0] + nx * dd, a[1] + ny * dd), (b[0] + nx * dd, b[1] + ny * dd)))
    corners = range(m) if closed else range(1, m)
    joins = {}
    for i in corners:
        (n0x, n0y), (d0x, d0y) = nrm[i - 1]
        (n1x, n1y), (d1x, d1y) = nrm[i]
        p = pts[i]
        turn = d0x * d1y - d0y * d1x
        a, b = edges[i - 1][1], edges[i][0]
        if math.hypot(a[0] - b[0], a[1] - b[1]) <= 1e-15:
            joins[i] = []
            continue
        if turn * dd >= 0:            # the offset side is inside the turn: through the corner, trimmed later
            joins[i] = [(a, p, None), (p, b, None)]
            continue
        if join == "ROUND":
            a0 = math.atan2(n0y * sgn, n0x * sgn)
            a1 = math.atan2(n1y * sgn, n1x * sgn)
            da = a1 - a0
            while da > math.pi:
                da -= 2 * math.pi
            while da < -math.pi:
                da += 2 * math.pi
            steps = max(1, int(math.ceil(abs(da) / (math.pi / 2) * arc_steps)))
            arc = [(p[0] + off * math.cos(a0 + da * k / steps), p[1] + off * math.sin(a0 + da * k / steps))
                   for k in range(steps + 1)]
            arc[0], arc[-1] = a, b
            joins[i] = [(arc[k], arc[k + 1], p) for k in range(steps)]
            continue
        if join == "MITER":
            cos_half = math.sqrt(max(0.0, (1.0 + (n0x * n1x + n0y * n1y)) / 2.0))
            if cos_half > 1e-9 and 1.0 / cos_half <= miter_limit:
                bx, by = n0x + n1x, n0y + n1y
                bl = math.hypot(bx, by)
                q = (p[0] + bx / bl * off / cos_half * sgn, p[1] + by / bl * off / cos_half * sgn)
                joins[i] = [(a, q, None), (q, b, None)]
                continue
        joins[i] = [(a, b, None)]
    for i in range(m):
        if i in joins:
            segs.extend(joins[i])
        segs.append((edges[i][0], edges[i][1], None))
    return segs


def _offset_one(pts, closed, dd, join, miter_limit, arc_steps, index, welder, eps):
    """Offset of one source polyline by dd (left normal), trimmed: (chains, pieces dropped)."""
    raw = _raw_offset(pts, closed, dd, join, miter_limit, arc_steps)
    pieces = _split_segments([(a, b, c) for a, b, c in raw], eps)
    off = abs(dd)
    cell = max(off, _length(pts, closed) / max(1, len(pts)))
    idx = _SegIndex([(pts, closed)], cell)
    keep, dropped = [], 0
    tol = 1e-6 * off + eps
    for a, b, centre in pieces:
        mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        if centre is not None:           # the chord's middle put back on the true arc
            vx, vy = mx - centre[0], my - centre[1]
            vl = math.hypot(vx, vy)
            if vl > 0:
                mx, my = centre[0] + vx / vl * off, centre[1] + vy / vl * off
        if idx.nearest((mx, my), off * 1.5) >= off - tol:
            keep.append((a, b, index))
        else:
            dropped += 1
    return _chain(keep, welder, closed), dropped


def op_curve_offset_2d(params):
    """Offset a flat CURVE's splines by a distance in its own plane - an inset, a border, a kerf - as a new curve.

    params:
      object (str)        a CURVE, flat in its local XY (2D or 3D with every point at one z); POLY or BEZIER splines
      distance (float)    world units, not 0. A CLOSED spline grows by it (negative shrinks it: each closed spline's
                          own enclosed area, so a hole spline grows into the material); an OPEN spline moves to its
                          left (seen from local +Z along its direction), negative to its right
      splines [int]       which splines (default every one)
      join                ROUND (default) | MITER | BEVEL at the outer side of a corner; miterLimit (default 2, a
                          multiple of the distance) turns a sharper miter into a bevel; arcSteps (default 8) are the
                          round join's points a quarter turn
      resolution (int)    Bezier steps a segment sampled (default the curve's resolution_u)
      newName (str)       the new curve (default <object>_offset)
      splineType          POLY (default) | BEZIER: Bezier splines fitted to the result within fitTolerance (metres,
                          default 0.001), corners sharper than cornerAngle (default 45 deg) kept; the deviation measured
    The raw offset is trimmed wherever it comes nearer the source than the distance, so an inward offset that pinches a
    shape in two gives two splines and one past its inradius gives none. Reply: the new object, per source spline the
    splines it made (collapsed when none), every new spline's points, length and (closed) area, and the measured
    nearest and farthest distance of the new points and edge middles from the source (the distance, farther at a miter;
    a round join's chord middles dip to cos(45 / arcSteps degrees) of it).
    Refused: not a flat curve, NURBS splines, a non-uniform scale, distance 0, every spline collapsing.
    """
    reject_unknown(params, CURVE_OFFSET_2D_PARAMS, "curve_offset_2d")
    tail = _CREATED
    obj = _curve_of(take(params, "object", "name", required=True, kind=str), tail)
    idx = _spline_indices(params.get("splines"), "splines", obj, tail)
    _no_nurbs(obj, idx, tail)
    dist = take_float(params, "distance", required=True)
    if dist == 0.0:
        raise MifOpError("distance is 0 - an offset by nothing is the curve itself. %s" % tail)
    join = str(take(params, "join", default="ROUND", kind=str)).upper()
    if join not in _JOINS:
        raise MifOpError("join is ROUND, MITER or BEVEL, got %r. %s" % (params.get("join"), tail))
    miter = take_float(params, "miterLimit", default=2.0)
    if not 1.0 <= miter <= 100.0:
        raise MifOpError("miterLimit is 1-100 (a multiple of the distance), got %r. %s" % (miter, tail))
    if params.get("miterLimit") is not None and join != "MITER":
        raise MifOpError("miterLimit is the MITER join's; join is %s. %s" % (join, tail))
    arc_steps = take_int(params, "arcSteps", default=8)
    if not 1 <= arc_steps <= 64:
        raise MifOpError("arcSteps is 1-64 points a quarter turn, got %r. %s" % (arc_steps, tail))
    if params.get("arcSteps") is not None and join != "ROUND":
        raise MifOpError("arcSteps is the ROUND join's; join is %s. %s" % (join, tail))
    res = _resolution(params, obj, tail)
    bez = _plan_bezier(params, tail)
    scale = _uniform_scale(obj.matrix_world)
    if scale is None:
        raise MifOpError("'%s' has a non-uniform scale, so one world distance is no one distance in its plane - apply "
                         "the scale first (apply_transform). %s" % (obj.name, tail))
    want = _new_name(params, obj.name + "_offset")
    rows, z = _planar(obj, idx, res, tail)
    d_loc = dist / scale
    allp = [p for _i, ps, _c in rows for p in ps]
    diag = math.hypot(max(p[0] for p in allp) - min(p[0] for p in allp),
                      max(p[1] for p in allp) - min(p[1] for p in allp)) + abs(d_loc) * 2
    eps = max(1e-12, 1e-9 * diag)
    loops, per_spline = [], []
    welder = _Welder(eps * 10)
    for i, pts, cyc in rows:
        if len(pts) < 2 or (cyc and len(pts) < 3):
            raise MifOpError("spline %d of '%s' has %d distinct point(s) - nothing to offset. %s"
                             % (i, obj.name, len(pts), tail))
        work, rev = list(pts), False
        if cyc and _area(work) < 0:
            work.reverse()
            rev = True
        dd = -d_loc if cyc else d_loc         # a closed spline (counter-clockwise) grows to its right
        chains, dropped = _offset_one(work, cyc, dd, join, miter, arc_steps, i, welder, eps)
        made = []
        for cpts, is_loop in chains:
            cpts = _simplify(cpts, is_loop)
            if (is_loop and len(cpts) < 3) or len(cpts) < 2:
                continue
            if is_loop and abs(_area(cpts)) <= eps * diag:
                continue
            if rev:
                cpts = list(reversed(cpts))
            made.append(len(loops))
            loops.append((cpts, is_loop))
        per_spline.append({"spline": i, "cyclic": cyc, "made": made, "collapsed": not made, "piecesTrimmed": dropped})
    if not loops:
        raise MifOpError("an offset of %g collapses every chosen spline of '%s' (each is narrower than twice the "
                         "distance). %s" % (dist, obj.name, tail))
    src_idx = _SegIndex([(ps, c) for _i, ps, c in rows], max(abs(d_loc), diag / 500.0))
    dmin, dmax = None, None
    for cpts, is_loop in loops:
        ends = list(zip(cpts, cpts[1:] + cpts[:1])) if is_loop else list(zip(cpts, cpts[1:]))
        probes = list(cpts) + [((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0) for a, b in ends]
        for p in probes:
            d = src_idx.nearest(p, abs(d_loc) * (miter + 1.0))
            dmin = d if dmin is None else min(dmin, d)
            dmax = d if dmax is None else max(dmax, d)
    new = _write_curve(obj, loops, want, z)
    bpy.context.view_layer.update()
    out = _created(new, want)
    out.update({"source": obj.name, "distance": dist, "join": join, "resolution": res, "sourceSplines": per_spline,
                "splines": _spline_rows_out(new, scale), "splineCount": len(new.data.splines),
                "nearestToSource": round(dmin * scale, 6), "farthestFromSource": round(dmax * scale, 6)})
    if bez is not None:
        out.update(_fit_output(new, bez))
    if join == "MITER":
        out["miterLimit"] = miter
    if join == "ROUND":
        out["arcSteps"] = arc_steps
    return out


# ------------------------------------------------------------------------------------------------- curve_boolean_2d
class _Region:
    """An even-odd region of closed loops, with a point test through horizontal bands of its edges."""

    def __init__(self, loops):
        self.segs = []
        for lp in loops:
            self.segs.extend(zip(lp, lp[1:] + lp[:1]))
        ys = [p[1] for lp in loops for p in lp] or [0.0]
        self.y0, self.y1 = min(ys), max(ys)
        self.nb = max(1, int(math.sqrt(len(self.segs))))
        self.h = (self.y1 - self.y0) / self.nb or 1.0
        self.bands = [[] for _ in range(self.nb)]
        for a, b in self.segs:
            for k in range(self._band(min(a[1], b[1])), self._band(max(a[1], b[1])) + 1):
                self.bands[k].append((a, b))

    def _band(self, y):
        return min(self.nb - 1, max(0, int((y - self.y0) / self.h)))

    def inside(self, x, y):
        if y < self.y0 or y > self.y1:
            return False
        c = False
        for (ax, ay), (bx, by) in self.bands[self._band(y)]:
            if (ay > y) != (by > y):
                if ax + (y - ay) * (bx - ax) / (by - ay) > x:
                    c = not c
        return c


def _combine(op, a, b):
    if op == "UNION":
        return a or b
    if op == "INTERSECTION":
        return a and b
    if op == "DIFFERENCE":
        return a and not b
    return a                      # "A": the region itself, for its area


def _boolean(loops_a, loops_b, op, eps):
    """The boundary of op(A, B) as loops with the inside on their left."""
    ra, rb = _Region(loops_a), _Region(loops_b)
    segs = [(p, q, 0) for lp in loops_a for p, q in zip(lp, lp[1:] + lp[:1])]
    if op != "A":
        segs += [(p, q, 1) for lp in loops_b for p, q in zip(lp, lp[1:] + lp[:1])]
    pieces = _split_segments(segs, eps)
    probe = eps * 20.0
    keep = []
    for a, b, tag in pieces:
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy)
        if ln <= eps:
            continue
        nx, ny = -dy / ln * probe, dx / ln * probe
        mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        left = _combine(op, ra.inside(mx + nx, my + ny), rb.inside(mx + nx, my + ny))
        right = _combine(op, ra.inside(mx - nx, my - ny), rb.inside(mx - nx, my - ny))
        if left != right:
            keep.append((a, b, tag) if left else (b, a, tag))
    chains = _chain(keep, _Welder(eps * 10), True)
    return [_simplify(pts, True) for pts, is_loop in chains if is_loop and len(pts) >= 3]


def op_curve_boolean_2d(params):
    """Combine two flat CURVEs' closed splines - UNION, DIFFERENCE or INTERSECTION - into a new curve.

    params:
      object (str)          curve A: a CURVE flat in its local XY; its closed POLY or BEZIER splines are one region
      other (str)           curve B, read in A's space; its points must lie in A's plane
      operation             UNION | DIFFERENCE (A minus B) | INTERSECTION
      splines, otherSplines [int]   which closed splines of each (default every closed one)
      resolution (int)      Bezier steps a segment sampled (default A's resolution_u; B is sampled at its own)
      newName (str)         the new curve (default <object>_<operation>)
      splineType            POLY (default) | BEZIER, with fitTolerance and cornerAngle, as curve_offset_2d
    Regions are EVEN-ODD - a spline inside another is a hole, as Blender fills a 2D curve. Every boundary is cut where
    another crosses or runs along it, and a piece is kept when the result's inside is on one side of it only, turned so
    the inside is on its left: outer splines counter-clockwise, holes clockwise. Reply: the new object, areaA, areaB
    and area (world units squared, holes subtracted), splines with points, length, area and hole, and holes. An
    INTERSECTION of shapes that do not meet is refused (it would be empty); A UNION of disjoint shapes keeps both.
    Refused: not a flat curve, open or NURBS splines named, B off A's plane, an empty result.
    """
    reject_unknown(params, CURVE_BOOLEAN_2D_PARAMS, "curve_boolean_2d")
    tail = _CREATED
    obj = _curve_of(take(params, "object", "name", required=True, kind=str), tail)
    other = _curve_of(take(params, "other", required=True, kind=str), tail)
    if other is obj:
        raise MifOpError("other is '%s' itself - name a second curve. %s" % (obj.name, tail))
    op = str(take(params, "operation", required=True, kind=str)).upper()
    if op not in _BOOL_OPS:
        raise MifOpError("operation is UNION, DIFFERENCE or INTERSECTION, got %r. %s" % (params.get("operation"), tail))
    res = _resolution(params, obj, tail)
    bez = _plan_bezier(params, tail)
    want = _new_name(params, "%s_%s" % (obj.name, op.lower()))
    scale = _uniform_scale(obj.matrix_world)
    if scale is None:
        raise MifOpError("'%s' has a non-uniform scale, so an area in its plane is no one world area - apply the scale "
                         "first (apply_transform). %s" % (obj.name, tail))

    def closed_of(cv, key):
        raw = params.get(key)
        idx = _spline_indices(raw, key, cv, tail)
        if raw is None:
            idx = [i for i in idx if cv.data.splines[i].use_cyclic_u]
        else:
            open_ = [i for i in idx if not cv.data.splines[i].use_cyclic_u]
            if open_:
                raise MifOpError("%s names open spline(s) %s of '%s' - an open spline bounds no area (close it with "
                                 "edit_curve_splines cyclic). %s" % (key, open_, cv.name, tail))
        if not idx:
            raise MifOpError("'%s' has no closed spline - an open spline bounds no area. %s" % (cv.name, tail))
        _no_nurbs(cv, idx, tail)
        return idx
    ia = closed_of(obj, "splines")
    ib = closed_of(other, "otherSplines")
    rows_a, z = _planar(obj, ia, res, tail)
    loops_a = [ps for _i, ps, _c in rows_a]
    to_a = obj.matrix_world.inverted_safe() @ other.matrix_world
    loops_b, zs = [], []
    for i in ib:
        pts = _sample_spline(other.data.splines[i], to_a, int(other.data.resolution_u))
        zs.extend(p.z for p in pts)
        loops_b.append([(p.x, p.y) for p in pts])
    allp = [p for lp in loops_a + loops_b for p in lp]
    diag = math.hypot(max(p[0] for p in allp) - min(p[0] for p in allp),
                      max(p[1] for p in allp) - min(p[1] for p in allp))
    if max(abs(v - z) for v in zs) > 1e-6 * max(diag, 1.0):
        raise MifOpError("'%s' does not lie in the plane of '%s' (its points sit up to %g off it in %s's space). %s"
                         % (other.name, obj.name, max(abs(v - z) for v in zs), obj.name, tail))
    if any(len(lp) < 3 for lp in loops_a + loops_b):
        raise MifOpError("a chosen closed spline has fewer than 3 distinct points - it bounds no area. %s" % tail)
    eps = max(1e-12, 1e-9 * diag)
    result = _boolean(loops_a, loops_b, op, eps)
    result = [lp for lp in result if abs(_area(lp)) > eps * diag]
    if not result:
        raise MifOpError("%s of '%s' and '%s' is empty%s. %s" % (
            op, obj.name, other.name, " (they do not overlap)" if op == "INTERSECTION" else
            " (B covers all of A)" if op == "DIFFERENCE" else "", tail))
    s2 = scale * scale
    area_a = sum(_area(lp) for lp in _boolean(loops_a, [], "A", eps)) * s2
    area_b = sum(_area(lp) for lp in _boolean(loops_b, [], "A", eps)) * s2
    new = _write_curve(obj, [(lp, True) for lp in result], want, z)
    bpy.context.view_layer.update()
    rows = _spline_rows_out(new, scale)
    for r in rows:
        r["hole"] = r.pop("clockwise")
    out = _created(new, want)
    out.update({"source": obj.name, "other": other.name, "operation": op, "areaA": round(area_a, 6),
                "areaB": round(area_b, 6), "area": round(sum(_area(lp) for lp in result) * s2, 6),
                "splines": rows, "splineCount": len(rows), "holes": sum(1 for r in rows if r["hole"]),
                "fillRule": "EVEN_ODD", "resolution": res})
    if bez is not None:
        out.update(_fit_output(new, bez))
    return out


# ----------------------------------------------------------------------------------------- retopo_quad_from_strokes
def _resample(pts, n):
    """n + 1 points evenly spaced along a polyline by length."""
    acc = [0.0]
    for a, b in zip(pts, pts[1:]):
        acc.append(acc[-1] + (b - a).length)
    total = acc[-1]
    out = []
    k = 0
    for i in range(n + 1):
        s = total * i / n
        while k < len(acc) - 2 and acc[k + 1] < s:
            k += 1
        seg = acc[k + 1] - acc[k]
        t = 0.0 if seg <= 0 else (s - acc[k]) / seg
        out.append(pts[k].lerp(pts[k + 1], min(1.0, max(0.0, t))))
    return out


def _poly_len(pts):
    return sum((b - a).length for a, b in zip(pts, pts[1:]))


def _strokes_of(params, tail):
    """[[Vector world]] from strokes [[x,y,z]...] or curves [names] (each curve's first spline)."""
    raw, names = params.get("strokes"), params.get("curves")
    if (raw is None) == (names is None):
        raise MifOpError("give strokes [[[x,y,z], ...], ...] (world points) or curves [names] - one of them. %s" % tail)
    out = []
    if raw is not None:
        if not isinstance(raw, (list, tuple)):
            raise MifOpError("strokes is a list of strokes, each a list of [x, y, z] world points. %s" % tail)
        for k, st in enumerate(raw):
            if not isinstance(st, (list, tuple)) or len(st) < 2:
                raise MifOpError("strokes[%d] needs two [x, y, z] points or more. %s" % (k, tail))
            pts = []
            for p in st:
                if not isinstance(p, (list, tuple)) or len(p) != 3:
                    raise MifOpError("strokes[%d] holds [x, y, z] points, not %r. %s" % (k, p, tail))
                pts.append(Vector(finite_floats(list(p), "strokes")))
            out.append(pts)
    else:
        if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
            raise MifOpError("curves is a list of CURVE object names. %s" % tail)
        res = take_int(params, "resolution", default=12)
        if not 1 <= res <= 1024:
            raise MifOpError("resolution is 1-1024 steps a Bezier segment, got %r. %s" % (res, tail))
        for n in names:
            cv = _curve_of(n, tail)
            sp = cv.data.splines[0]
            if sp.type not in ("POLY", "BEZIER"):
                raise MifOpError("curve '%s''s first spline is NURBS - Blender gives Python no NURBS evaluator. %s"
                                 % (cv.name, tail))
            if sp.use_cyclic_u:
                raise MifOpError("curve '%s''s first spline is closed - a stroke is an open side. %s" % (cv.name, tail))
            out.append(_sample_spline(sp, cv.matrix_world, res))
    if params.get("resolution") is not None and raw is not None:
        raise MifOpError("resolution samples curves; strokes are used as given. %s" % tail)
    if len(out) not in (2, 4):
        raise MifOpError("%d strokes: give 2 (two rails, lofted across) or 4 (the sides in order round the patch). %s"
                         % (len(out), tail))
    for k, st in enumerate(out):
        if _poly_len(st) <= 1e-9:
            raise MifOpError("stroke %d has no length. %s" % (k, tail))
    return out


def _retopo_grid(strokes, segs, el, tol, tail):
    """(grid [[Vector]] rows v x columns u, nu, nv, reversed [bool], corner gaps)."""
    rev = [False] * len(strokes)
    gaps = []
    if len(strokes) == 2:
        a, b = strokes
        if (b[0] - a[0]).length + (b[-1] - a[-1]).length > (b[-1] - a[0]).length + (b[0] - a[-1]).length:
            b = list(reversed(b))
            rev[1] = True
        if segs is not None:
            nu, nv = segs
        else:
            nu = max(1, int(round(max(_poly_len(a), _poly_len(b)) / el)))
            nv = max(1, int(round(((a[0] - b[0]).length + (a[-1] - b[-1]).length) / 2.0 / el)))
        ra, rb = _resample(a, nu), _resample(b, nu)
        grid = [[ra[i].lerp(rb[i], j / nv) for i in range(nu + 1)] for j in range(nv + 1)]
        return grid, nu, nv, rev, gaps
    s = [list(strokes[0])]
    for k in range(1, 4):
        st = strokes[k]
        end = s[-1][-1]
        if (st[-1] - end).length < (st[0] - end).length:
            st = list(reversed(st))
            rev[k] = True
        s.append(list(st))
    for k in range(4):
        g = (s[k][-1] - s[(k + 1) % 4][0]).length
        gaps.append(round(g, 6))
        if g > tol:
            raise MifOpError("stroke %d ends %g from where stroke %d starts (cornerTolerance %g) - four strokes are the "
                             "sides in order round the patch, each starting where the last ended. %s"
                             % (k, g, (k + 1) % 4, tol, tail))
    corners = [(s[k][0] + s[(k - 1) % 4][-1]) / 2.0 for k in range(4)]
    for k in range(4):
        s[k][0] = corners[k]
        s[k][-1] = corners[(k + 1) % 4]
    if segs is not None:
        nu, nv = segs
    else:
        nu = max(1, int(round(max(_poly_len(s[0]), _poly_len(s[2])) / el)))
        nv = max(1, int(round(max(_poly_len(s[1]), _poly_len(s[3])) / el)))
    c0 = _resample(s[0], nu)                       # bottom, u 0 -> 1
    c1 = _resample(list(reversed(s[2])), nu)       # top, u 0 -> 1
    d1 = _resample(s[1], nv)                       # right, v 0 -> 1
    d0 = _resample(list(reversed(s[3])), nv)       # left, v 0 -> 1
    p00, p10, p11, p01 = c0[0], c0[-1], c1[-1], c1[0]
    grid = []
    for j in range(nv + 1):
        v = j / nv
        row = []
        for i in range(nu + 1):
            u = i / nu
            p = (c0[i] * (1 - v) + c1[i] * v + d0[j] * (1 - u) + d1[j] * u
                 - (p00 * ((1 - u) * (1 - v)) + p10 * (u * (1 - v)) + p01 * ((1 - u) * v) + p11 * (u * v)))
            row.append(p)
        grid.append(row)
    return grid, nu, nv, rev, gaps


def op_retopo_quad_from_strokes(params):
    """Fill the space between drawn strokes with a quad grid on a surface - two rails lofted across, or four sides as a
    Coons patch - snapped onto a target, as a new mesh or added to a retopo mesh.

    params:
      strokes [[[x,y,z], ...], ...]   2 or 4 strokes, world points (or curves [names]: each CURVE's first spline,
                          sampled at resolution steps a Bezier segment, default 12)
      segments [u, v]     quads along and across; or edgeLength (world): u from the longer rail / side pair, v from the
                          rails' mean gap or the longer other side pair
      target (str)        a mesh to snap every point onto (nearest point of its evaluated surface); offset (world,
                          default 0) lifts along the surface normal; faces are turned to face away from it
      object (str)        an existing mesh to add the patch to (new points within weldDistance, default 0.0001 world,
                          of one of its vertices use that vertex) - or newName for a new mesh (default QuadPatch)
      cornerTolerance     four strokes: how far (world) a stroke may start from the last one's end (default 2% of the
                          strokes' total length); each stroke is turned round when its far end is the nearer
    Two strokes are the rails (the second turned round when that pairs the ends better); four go round the patch in
    order, each starting where the last ended. Reply: the object (requestedName when made), segments, verticesAdded,
    facesAdded, strokesReversed, cornerGaps, snapped and largestSnap, welded, foldedQuads (quads facing against the
    patch or the target), edge lengths and counts. Refused: other than 2 or 4 strokes, a stroke without length,
    corners apart, segments and edgeLength both or neither, over 250,000 faces, the target being the object.
    """
    reject_unknown(params, RETOPO_QUAD_FROM_STROKES_PARAMS, "retopo_quad_from_strokes")
    tail = _CHANGED
    oname = take(params, "object", "name", default=None, kind=str)
    obj = get_object(oname, want_mesh=True) if oname is not None else None
    if obj is not None:
        require_editable(obj, "add a patch to")
        if obj.data.shape_keys is not None:
            raise MifOpError("'%s' has shape keys, which hold one value per vertex - adding vertices would leave them "
                             "out of step. %s" % (obj.name, tail))
        if params.get("newName") is not None:
            raise MifOpError("newName names a NEW mesh; object adds the patch to '%s'. Give one. %s" % (obj.name, tail))
    tgt = None
    if params.get("target") is not None:
        tgt = get_object(take(params, "target", required=True, kind=str), want_mesh=True)
        if tgt is obj:
            raise MifOpError("target is '%s' itself - the patch is snapped onto ANOTHER mesh. %s" % (obj.name, tail))
    strokes = _strokes_of(params, tail)
    raw_segs = params.get("segments")
    el = take_float(params, "edgeLength", default=None)
    if (raw_segs is None) == (el is None):
        raise MifOpError("give segments [u, v] or edgeLength (world) - one of them. %s" % tail)
    segs = None
    if raw_segs is not None:
        if not isinstance(raw_segs, (list, tuple)) or len(raw_segs) != 2 or any(
                isinstance(x, bool) or not isinstance(x, int) or not 1 <= x <= 2000 for x in raw_segs):
            raise MifOpError("segments is [u, v], whole numbers 1-2000, got %r. %s" % (raw_segs, tail))
        segs = (int(raw_segs[0]), int(raw_segs[1]))
    elif not el > 0:
        raise MifOpError("edgeLength must be above 0, got %r. %s" % (el, tail))
    offset = take_float(params, "offset", default=0.0)
    if params.get("offset") is not None and tgt is None:
        raise MifOpError("offset lifts the patch off the target's surface; there is no target. %s" % tail)
    weld = take_float(params, "weldDistance", default=1e-4)
    if not weld >= 0:
        raise MifOpError("weldDistance is 0 or more (world), got %r. %s" % (weld, tail))
    if params.get("weldDistance") is not None and obj is None:
        raise MifOpError("weldDistance joins the patch to the vertices of object; there is no object. %s" % tail)
    total = sum(_poly_len(s) for s in strokes)
    tol = take_float(params, "cornerTolerance", default=0.02 * total)
    if not tol >= 0:
        raise MifOpError("cornerTolerance is 0 or more (world), got %r. %s" % (tol, tail))
    if params.get("cornerTolerance") is not None and len(strokes) != 4:
        raise MifOpError("cornerTolerance is for four strokes, whose ends meet at the corners. %s" % tail)
    if segs is None:
        nu_est = max(_poly_len(s) for s in strokes) / el
        if nu_est * nu_est > _MAX_PATCH_FACES:
            raise MifOpError("edgeLength %g would make about %d faces (over %d). %s"
                             % (el, int(nu_est * nu_est), _MAX_PATCH_FACES, tail))
    want = None if obj is not None else _new_name(params, "QuadPatch")
    grid, nu, nv, rev, gaps = _retopo_grid(strokes, segs, el, tol, tail)
    if nu * nv > _MAX_PATCH_FACES:
        raise MifOpError("%d x %d segments is %d faces (over %d). %s" % (nu, nv, nu * nv, _MAX_PATCH_FACES, tail))
    snapped, largest, hit_n = 0, 0.0, {}
    if tgt is not None:
        from .ops_topology import _surface_tree        # noqa: PLC0415 - after every refusal
        tree = _surface_tree(tgt)
        for j, row in enumerate(grid):
            for i, p in enumerate(row):
                co, no, _ix, d = tree.find_nearest(p)
                if co is None:
                    continue
                row[i] = co + no * offset
                hit_n[(j, i)] = no
                snapped += 1
                largest = max(largest, d)
    quads = [(j, i) for j in range(nv) for i in range(nu)]

    def qn(j, i):
        a, b, c, d = grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]
        return (c - a).cross(d - b)
    flip = False
    if tgt is not None:
        score = sum(qn(j, i).dot(hit_n.get((j, i), Vector())) for j, i in quads)
        flip = score < 0
    mean_n = sum((qn(j, i) for j, i in quads), Vector()) * (-1.0 if flip else 1.0)
    folded = 0
    for j, i in quads:
        n = qn(j, i) * (-1.0 if flip else 1.0)
        ref = hit_n.get((j, i)) if tgt is not None else mean_n
        if ref is not None and n.dot(ref) < 0:
            folded += 1
    lengths = [(grid[j][i + 1] - grid[j][i]).length for j in range(nv + 1) for i in range(nu)] + [
        (grid[j + 1][i] - grid[j][i]).length for j in range(nv) for i in range(nu + 1)]
    # ---- the write
    made = obj is None
    if made:
        me = bpy.data.meshes.new(want)
        obj = bpy.data.objects.new(want, me)
        _link_like(obj, tgt)
        if tgt is None:
            bpy.context.scene.collection.objects.unlink(obj)
            (bpy.context.collection or bpy.context.scene.collection).objects.link(obj)
    before = mesh_counts(obj)
    inv = obj.matrix_world.inverted_safe()
    mw = obj.matrix_world
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        old_verts = list(bm.verts)
        kd = None
        welded = 0
        if not made and len(bm.verts):
            from mathutils.kdtree import KDTree      # noqa: PLC0415
            kd = KDTree(len(old_verts))
            for k, v in enumerate(old_verts):
                kd.insert(mw @ v.co, k)
            kd.balance()
        vid = {}
        added = 0
        for j, row in enumerate(grid):
            for i, p in enumerate(row):
                hit = kd.find(p) if kd is not None else None
                if hit is not None and hit[1] is not None and hit[2] <= weld:
                    vid[(j, i)] = old_verts[hit[1]]
                    welded += 1
                else:
                    vid[(j, i)] = bm.verts.new(inv @ p)
                    added += 1
        faces = 0
        for j, i in quads:
            vs = [vid[(j, i)], vid[(j, i + 1)], vid[(j + 1, i + 1)], vid[(j + 1, i)]]
            if flip:
                vs.reverse()
            if len(set(vs)) < 4 or bm.faces.get(vs) is not None:
                continue
            bm.faces.new(vs)
            faces += 1
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()
    out = {"object": obj.name}
    if made:
        out.update(_created(obj, want))
    out.update({"created": made, "segments": [nu, nv], "strokes": len(strokes), "strokesReversed": rev,
                "verticesAdded": added, "facesAdded": faces, "welded": welded,
                "snapped": snapped, "largestSnap": round(largest, 6), "foldedQuads": folded, "facesFlipped": flip,
                "edgeLength": {"min": round(min(lengths), 6), "max": round(max(lengths), 6),
                               "mean": round(sum(lengths) / len(lengths), 6)},
                "countsBefore": before, "counts": mesh_counts(obj)})
    if len(strokes) == 4:
        out["cornerGaps"] = gaps
    if tgt is not None:
        out["target"] = tgt.name
    return out


# ---------------------------------------------------------------------------------------------- point_cloud_points
_PC_MODES = ("REPLACE", "APPEND")


def _cloud_read(obj, limit):
    pc = obj.data
    n = len(pc.points)
    mw = obj.matrix_world
    pos = [0.0] * (3 * n)
    rad = [0.0] * n
    pa = pc.attributes.get("position")
    if n and pa is not None:
        pa.data.foreach_get("vector", pos)
    ra = pc.attributes.get("radius")
    if n and ra is not None:
        ra.data.foreach_get("value", rad)
    world = [mw @ Vector(pos[3 * k:3 * k + 3]) for k in range(n)]
    out = {"pointCount": n, "attributes": sorted(a.name for a in pc.attributes
                                                  if not a.name.startswith(".") and a.domain == "POINT")}
    if n:
        out["bounds"] = {"min": rnd([min(p[a] for p in world) for a in range(3)], 6),
                         "max": rnd([max(p[a] for p in world) for a in range(3)], 6)}
        if ra is not None:
            out["radius"] = {"min": round(min(rad), 6), "max": round(max(rad), 6), "mean": round(sum(rad) / n, 6)}
        out["points"] = [{"index": k, "co": rnd(world[k], 6), "radius": round(rad[k], 6)} for k in range(min(n, limit))]
    out["truncated"] = n > limit
    return out, world, rad


def _cloud_sources(params, obj, tail):
    """(world points, radii or None, source name) - exactly one of points, fromMesh, sample."""
    given = [k for k in ("points", "fromMesh", "sample") if params.get(k) is not None]
    if len(given) > 1:
        raise MifOpError("%s are each a source of points - give one. %s" % (" and ".join(given), tail))
    if not given:
        return None, None
    src = given[0]
    if src == "points":
        raw = params["points"]
        if not isinstance(raw, (list, tuple)) or not raw:
            raise MifOpError("points is a non-empty list of [x, y, z] world points. %s" % tail)
        pts = []
        for p in raw:
            if not isinstance(p, (list, tuple)) or len(p) != 3:
                raise MifOpError("points holds [x, y, z] world points, not %r. %s" % (p, tail))
            pts.append(Vector(finite_floats(list(p), "points")))
        return pts, src
    if src == "fromMesh":
        me_obj = get_object(take(params, "fromMesh", required=True, kind=str))
        if me_obj.type != "MESH":
            raise MifOpError("fromMesh '%s' is a %s, not a MESH. %s" % (me_obj.name, me_obj.type, tail))
        dg = bpy.context.evaluated_depsgraph_get()
        ev = me_obj.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            pts = [me_obj.matrix_world @ v.co for v in me.vertices]
        finally:
            ev.to_mesh_clear()
        if not pts:
            raise MifOpError("fromMesh '%s' has no vertices. %s" % (me_obj.name, tail))
        return pts, src
    smp = params["sample"]
    if not isinstance(smp, dict):
        raise MifOpError("sample is {object, count, seed}. %s" % tail)
    bad = sorted(set(smp) - set(SAMPLE_KEYS))
    if bad:
        raise MifOpError("sample takes %s; %s is not one. %s" % (", ".join(SAMPLE_KEYS), ", ".join(bad), tail))
    me_obj = get_object(take(smp, "object", required=True, kind=str))
    if me_obj.type != "MESH":
        raise MifOpError("sample.object '%s' is a %s, not a MESH. %s" % (me_obj.name, me_obj.type, tail))
    count = take_int(smp, "count", required=True)
    seed = take_int(smp, "seed", default=0)
    if not 1 <= count <= _MAX_CLOUD_POINTS:
        raise MifOpError("sample.count is 1-%d, got %r. %s" % (_MAX_CLOUD_POINTS, count, tail))
    dg = bpy.context.evaluated_depsgraph_get()
    ev = me_obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        mw = me_obj.matrix_world
        vs = [mw @ v.co for v in me.vertices]
        tris = [tuple(vs[i] for i in t.vertices) for t in me.loop_triangles]
    finally:
        ev.to_mesh_clear()
    areas = [(b - a).cross(c - a).length / 2.0 for a, b, c in tris]
    tot = sum(areas)
    if not tris or tot <= 0:
        raise MifOpError("sample.object '%s' has no faces with area to sample. %s" % (me_obj.name, tail))
    acc, run = [], 0.0
    for a in areas:
        run += a
        acc.append(run)
    rng = random.Random(seed)
    import bisect                                     # noqa: PLC0415
    pts = []
    for _k in range(count):
        t = tris[min(len(tris) - 1, bisect.bisect_left(acc, rng.random() * tot))]
        r1, r2 = math.sqrt(rng.random()), rng.random()
        pts.append(t[0] * (1 - r1) + t[1] * (r1 * (1 - r2)) + t[2] * (r1 * r2))
    return pts, src


def _cloud_of_size(n):
    """A new POINTCLOUD datablock holding n points: a scratch object with a Geometry Nodes Points node, applied."""
    pc = bpy.data.pointclouds.new("MifCloudScratch")
    tmp = bpy.data.objects.new("MifCloudScratch", pc)
    ng = bpy.data.node_groups.new("MifCloudScratch", "GeometryNodeTree")
    made = None
    try:
        bpy.context.scene.collection.objects.link(tmp)
        if hasattr(ng, "interface"):
            ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        else:
            ng.outputs.new("NodeSocketGeometry", "Geometry")
        out = ng.nodes.new("NodeGroupOutput")
        node = ng.nodes.new("GeometryNodePoints")
        node.inputs["Count"].default_value = n
        ng.links.new(node.outputs[0], out.inputs[0])
        mod = tmp.modifiers.new("MifCloud", "NODES")
        mod.node_group = ng
        with bpy.context.temp_override(object=tmp, active_object=tmp):
            r = bpy.ops.object.modifier_apply(modifier=mod.name)
        made = tmp.data
        if "FINISHED" not in r or len(made.points) != n:
            raise MifOpError("making a point cloud of %d points answered %s with %d points. %s"
                             % (n, sorted(r), len(made.points), _CHANGED))
        made.use_fake_user = False
        tmp.data = bpy.data.pointclouds.new("MifCloudEmpty")
        return made
    finally:
        empty = tmp.data
        remove_objects([tmp])
        if empty is not None and empty is not made and empty.users == 0:
            bpy.data.pointclouds.remove(empty)
        if pc is not made and pc.name in bpy.data.pointclouds and pc.users == 0:
            bpy.data.pointclouds.remove(pc)
        bpy.data.node_groups.remove(ng)


_ATTR_FIELD = {"FLOAT": ("value", 1), "INT": ("value", 1), "BOOLEAN": ("value", 1), "INT8": ("value", 1),
               "FLOAT_VECTOR": ("vector", 3), "FLOAT2": ("vector", 2), "FLOAT_COLOR": ("color", 4),
               "BYTE_COLOR": ("color", 4), "QUATERNION": ("value", 4)}


def op_point_cloud_points(params):
    """Fill a POINTCLOUD with points - given, a mesh's vertices or sampled over a mesh's surface - with their radii, or
    read its points.

    params:
      object (str)          a POINTCLOUD (create_point_cloud makes one)
      points [[x,y,z]]      world points; or fromMesh (a mesh's evaluated vertices, world); or sample {object, count,
                            seed} (count points at random over the mesh's evaluated surface, by area, seed default 0)
      radius (float)        every new point's radius (default 0.05, world units); or radii [one per new point]
      mode                  REPLACE (default: the cloud holds only the new points) | APPEND (after its own, which
                            keep their radii and every POINT attribute; the new points take 0 in those)
      readLimit (int)       points listed in the reply (default 20)
    With no source the cloud is READ: pointCount, bounds (world), radius min / max / mean, its POINT attributes and the
    first points. Python cannot size a point cloud before 5.2, so a new datablock of the right size is made by a Geometry
    Nodes Points node applied on a scratch object (removed after) and handed to the object with its materials. Reply:
    before and after counts, added, attributesDropped (REPLACE), the read block, and maxPositionError of the points as
    read back against those asked (world). Refused: not a POINTCLOUD, shared data, two sources, radius not above 0,
    radii of the wrong length, over 2,000,000 points.
    """
    reject_unknown(params, POINT_CLOUD_POINTS_PARAMS, "point_cloud_points")
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "POINTCLOUD":
        raise MifOpError("'%s' is a %s, not a POINTCLOUD (create_point_cloud makes one). %s" % (obj.name, obj.type, tail))
    limit = take_int(params, "readLimit", default=20)
    if not 0 <= limit <= 10000:
        raise MifOpError("readLimit is 0-10000, got %r. %s" % (limit, tail))
    mode = str(take(params, "mode", default="REPLACE", kind=str)).upper()
    if mode not in _PC_MODES:
        raise MifOpError("mode is REPLACE or APPEND, got %r. %s" % (params.get("mode"), tail))
    pts, src = _cloud_sources(params, obj, tail)
    if pts is None:
        for k in ("mode", "radius", "radii"):
            if params.get(k) is not None:
                raise MifOpError("%s describes points to write; give points, fromMesh or sample. %s" % (k, tail))
        read, _w, _r = _cloud_read(obj, limit)
        return dict(read, object=obj.name, read=True)
    require_editable(obj, "fill")
    if obj.data.users > 1:
        users = sorted(o.name for o in bpy.data.objects if o.data is obj.data)
        raise MifOpError("point cloud data '%s' is shared by %s; filling it would change every one. %s"
                         % (obj.data.name, ", ".join(users), tail))
    radius = take_float(params, "radius", default=None)
    radii = params.get("radii")
    if radius is not None and radii is not None:
        raise MifOpError("radius sets every new point; radii one each - give one. %s" % tail)
    if radius is not None and not radius > 0:
        raise MifOpError("radius must be above 0, got %r. %s" % (radius, tail))
    if radii is not None:
        if not isinstance(radii, (list, tuple)) or len(radii) != len(pts):
            raise MifOpError("radii holds one radius per new point (%d), got %s. %s"
                             % (len(pts), len(radii) if isinstance(radii, (list, tuple)) else repr(radii), tail))
        radii = [finite_float(r, "radii") for r in radii]
        if any(r <= 0 for r in radii):
            raise MifOpError("every radius must be above 0. %s" % tail)
    else:
        radii = [0.05 if radius is None else radius] * len(pts)
    old = obj.data
    n_old = len(old.points)
    keep = mode == "APPEND"
    n = (n_old if keep else 0) + len(pts)
    if n > _MAX_CLOUD_POINTS:
        raise MifOpError("%d points is over %d. %s" % (n, _MAX_CLOUD_POINTS, tail))
    mw = obj.matrix_world
    if abs(mw.to_3x3().determinant()) < 1e-12:
        raise MifOpError("'%s' has a zero scale on an axis, so a world point cannot be put in its space. %s"
                         % (obj.name, tail))
    inv = mw.inverted()
    carried = []
    for a in old.attributes:
        if a.domain != "POINT" or a.name in ("position", "radius") or a.name.startswith("."):
            continue
        if a.data_type not in _ATTR_FIELD:
            continue
        carried.append(a)
    before, _w, old_rad = _cloud_read(obj, 0)
    old_pos = [0.0] * (3 * n_old)
    if n_old and old.attributes.get("position") is not None:
        old.attributes["position"].data.foreach_get("vector", old_pos)
    keep_vals = []
    if keep:
        for a in carried:
            field, width = _ATTR_FIELD[a.data_type]
            vals = [0] * (n_old * width) if a.data_type in ("INT", "INT8", "BOOLEAN") else [0.0] * (n_old * width)
            if n_old:
                a.data.foreach_get(field, vals)
            keep_vals.append((a.name, a.data_type, field, width, vals))
    new = _cloud_of_size(n)
    try:
        pos = (old_pos if keep else []) + [c for p in pts for c in (inv @ p)]
        new.attributes["position"].data.foreach_set("vector", pos)
        ra = new.attributes.get("radius") or new.attributes.new("radius", "FLOAT", "POINT")
        ra.data.foreach_set("value", (list(old_rad) if keep else []) + list(radii))
        for name, dtype, field, width, vals in keep_vals:
            at = new.attributes.new(name, dtype, "POINT")
            pad = [0] if dtype in ("INT", "INT8", "BOOLEAN") else [0.0]
            at.data.foreach_set(field, vals + pad * (width * len(pts)))
        for m in old.materials:
            new.materials.append(m)
    except Exception:
        bpy.data.pointclouds.remove(new)
        raise
    old_name = old.name
    obj.data = new
    if old.users == 0:
        bpy.data.pointclouds.remove(old)
        new.name = old_name
    bpy.context.view_layer.update()
    after, world, rad = _cloud_read(obj, limit)
    start = n_old if keep else 0
    err = max(((world[start + k] - p).length for k, p in enumerate(pts)), default=0.0)
    rerr = max((abs(rad[start + k] - r) for k, r in enumerate(radii)), default=0.0)
    return {"object": obj.name, "data": obj.data.name, "mode": mode, "source": src, "pointsBefore": before["pointCount"],
            "added": len(pts), "pointCount": after["pointCount"],
            "attributesDropped": [] if keep else sorted(a for a in before["attributes"] if a not in ("position",
                                                                                                    "radius")),
            "attributesCarried": [v[0] for v in keep_vals], "maxPositionError": round(err, 9),
            "maxRadiusError": round(rerr, 9), "readBack": after}


OPS = {
    "retopo_quad_from_strokes": op_retopo_quad_from_strokes,
    "curve_offset_2d": op_curve_offset_2d,
    "curve_boolean_2d": op_curve_boolean_2d,
    "point_cloud_points": op_point_cloud_points,
}
