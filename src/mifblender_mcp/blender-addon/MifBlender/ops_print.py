"""3D printing - checks a slicer would fail on, and the edits that make a model printable (2026-11-29).

WHAT THIS IS FOR. A model built for a screen and a model built for a printer fail in different places: a printer needs a
closed solid, walls a nozzle can lay down, overhangs it can bridge or support, a real size in millimetres, and parts
that fit its bed. Each op here measures one of those on the mesh, in MILLIMETRES, and names the faces or points it
failed at; the editing ops read the result back with the same measures.

UNITS. One Blender unit is scene.unit_settings.scale_length metres, so a length in millimetres is
units x scale_length x 1000 (mmPerUnit in every reply). A scene in metres (scale 1) has 1000 mm per unit; a scene set up
for printing at scale 0.001 has 1 mm per unit. Positions a caller gives (atMm, hinge ends, points) are millimetres
from the world origin along the world axes, for the same reason: a print is measured with calipers, not in units.

MESH AS AUTHORED. Every measure reads the object's mesh data in world space, not the evaluated result of its modifiers,
so face indices in a reply are the indices select_faces and assign_material_to_faces take. A mesh with modifiers says so
(modifiersNotApplied) - apply them first to measure what will print. export_scene's 3MF writes the evaluated mesh, and
print_motion (2026-12-02) sweeps copies of the evaluated meshes: it names objects, never faces, and a moving part is
checked as it will print.

THE BUILD DIRECTION is the way the print grows: "+Z" by default (the bed is the plane below the model, facing up). It is
an axis word ("+Z", "-Y") or a vector, normalised.

OVERHANG ANGLE. A face is an overhang when it faces down more steeply than the support angle from vertical: a vertical
wall is 0 degrees, a flat ceiling 90. The usual figure for FDM is 45 degrees (the default): the slicer's own support
threshold is the authority, so it is a parameter, never a constant.

WALL THICKNESS is read the way the common print toolbox does it: a ray from each face's centre, inward along the
reversed normal, to the first face it leaves the solid through (a hit face facing the other way is not counted - it is
a crossing, not a wall). Faces whose wall is under the threshold are grouped into connected regions, each with its
area, its thinnest point and its faces.
"""
import math
import os
import time
import zipfile

import bmesh
import bpy
from mathutils import Matrix, Vector

from .ops_common import (MifOpError, file_before, finite_floats, get_object, reject_unknown,
                         replaced_fields, rotation_is_identity, take, take_bool, take_float, take_int)
from .ops_common import remove_objects

# ----------------------------------------------------------------------------------------------------- shared helpers

_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
_FACE_CAP = 500_000                 # design choice: beyond this the per-face ray casts take minutes in Python
_LIST_DEFAULT = 50
_WALL_TOL_MM = 0.001               # a wall within 1 micrometre of minMm passes (float noise, not a thin wall)

# FIT PRESETS, DIAMETRAL, FDM PLA, in mm: the hole's diameter less the pin's (across a plug lid: the opening's width less
# the lid's). The per-side clearance - the gap between one face and the face opposite it, which is what the geometry is
# offset by - is half of it. press 0.0 is MEASURED: pegs and holes printed at the same nominal 3, 5 and 8 mm diameter in
# PLA were a tight press fit at every size. slide 0.2 and loose 0.4 are DESIGN STARTING POINTS, not yet measured; a
# printer that runs wide or narrow moves all three, which is why the clearance number stays an override.
FITS_MM = {"press": 0.0, "slide": 0.2, "loose": 0.4}
FIT_BASIS = {"press": "measured: same-diameter pegs and holes printed in PLA press-fit tight",
             "slide": "a design starting point, not yet measured",
             "loose": "a design starting point, not yet measured",
             "custom": "the clearance number given, no preset"}
_FIT_EPS = 1e-9


def take_fit(spec, where, tail):
    """The fit preset named in spec['fit'], or None. An unknown name is refused."""
    raw = spec.get("fit")
    if raw is None:
        return None
    word = raw.strip().lower() if isinstance(raw, str) else None
    if word not in FITS_MM:
        raise MifOpError("%sfit is press, slide or loose (diametral %s mm for FDM PLA), not %r. %s"
                         % (where, ", ".join("%g" % v for v in FITS_MM.values()), raw, tail))
    return word


def resolve_fit(fit, explicit_per_side, default_fit, clr_key, tail):
    """(fit name, per-side clearance mm). An explicit per-side number wins; with a fit it must agree or it is refused."""
    if explicit_per_side is not None:
        if fit is not None and abs(FITS_MM[fit] * 0.5 - explicit_per_side) > _FIT_EPS:
            raise MifOpError("fit %s is %g mm on the diameter (%g mm per side), but %s %g is per side (%g mm on the "
                             "diameter) - give one or the other. %s"
                             % (fit, FITS_MM[fit], FITS_MM[fit] * 0.5, clr_key, explicit_per_side,
                                explicit_per_side * 2.0, tail))
        named = [k for k, v in FITS_MM.items() if abs(v * 0.5 - explicit_per_side) <= _FIT_EPS]
        return (fit or (named[0] if named else "custom")), explicit_per_side
    name = fit or default_fit
    return name, FITS_MM[name] * 0.5


_PIN_SEGMENTS = 32                 # dowel pins and their holes
_HINGE_SEGMENTS = 24               # hinge pins and their bores


def bore_circumradius(clear_r, segments):
    """The corner radius of an n-sided bore whose FLATS are clear_r from the axis.

    A cylinder here is a polygon: its corners sit on the radius asked for, its flats nearer, by cos(pi / n). A pin can
    turn (a hinge does, a dowel goes in at any angle), so the tightest it gets is a pin corner against a bore flat;
    sizing the corners at clear_r / cos(pi / n) puts the flats - the narrowest of the hole - at clear_r. Measured before
    this on a 24-sided hinge bore: 0.2 mm of diametral clearance asked was 0.181 mm at the flats."""
    return clear_r / math.cos(math.pi / segments)


def _round_faces(obj, p0, u, t0, t1, rmax):
    """(world points, unit normal, centre offset) of obj's faces that are walls round the axis p0 + t*u: side faces
    (normal across the axis) facing it, centre within rmax of it and between t0 and t1 (world units). A cut face that
    crosses near the axis is not a wall round it and is left out."""
    mw = obj.matrix_world
    for poly in obj.data.polygons:
        pts = [mw @ obj.data.vertices[i].co for i in poly.vertices]
        if len(pts) < 3:
            continue
        n = (pts[1] - pts[0]).cross(pts[2] - pts[0])
        if n.length < 1e-20:
            continue
        n.normalize()
        if abs(n.dot(u)) > 0.01:
            continue
        c = sum(pts, Vector()) / len(pts)
        d = c - p0
        t = d.dot(u)
        if t < t0 or t > t1:
            continue
        radial = d - u * t
        if radial.length >= rmax or radial.length < 1e-12:
            continue
        if abs(n.dot(radial.normalized())) < 0.95:
            continue
        yield pts, n, d


def bore_inradius(obj, p0, u, t0, t1, rmax):
    """The narrowest radius of a bore round the axis, read off obj's built mesh: the least distance from the axis to the
    plane of a wall face round it (_round_faces). None when no face qualifies."""
    dists = [abs(n.dot(d)) for _pts, n, d in _round_faces(obj, p0, u, t0, t1, rmax)]
    return min(dists) if dists else None


def pin_circumradius(obj, p0, u, t0, t1, rmax):
    """The widest radius of a pin round the axis, read off obj's built mesh: the farthest corner of a wall face round it
    (_round_faces) - stray vertices where a pin's cap merges with a knuckle's face are not on its wall. None when none."""
    rs = [((q - p0) - u * (q - p0).dot(u)).length for pts, _n, _d in _round_faces(obj, p0, u, t0, t1, rmax) for q in pts]
    return max(rs) if rs else None


def fit_report(name, per_side_mm, measured_per_side_mm, extra=None):
    """The fit block of a reply: the preset, its basis, and the clearance read back off the geometry."""
    out = {"fit": name, "basis": FIT_BASIS.get(name, FIT_BASIS["custom"]),
           "requestedDiameterMm": round(per_side_mm * 2.0, 4), "requestedPerSideMm": round(per_side_mm, 4),
           "diameterMm": None if measured_per_side_mm is None else round(measured_per_side_mm * 2.0, 4),
           "perSideMm": None if measured_per_side_mm is None else round(measured_per_side_mm, 4),
           "measured": measured_per_side_mm is not None,
           "matches": (measured_per_side_mm is not None and abs(measured_per_side_mm - per_side_mm) <= 1e-3)}
    if extra:
        out.update(extra)
    return out


def mm_per_unit(scene=None):
    """Millimetres in one Blender unit for this scene's unit scale."""
    sc = scene or bpy.context.scene
    scale = float(getattr(sc.unit_settings, "scale_length", 1.0) or 1.0)
    return scale * 1000.0


def _unit_note(mpu):
    return ("1 Blender unit is %g mm here (scene unit scale %g); every length in this reply is in mm"
            % (round(mpu, 6), round(mpu / 1000.0, 9)))


def parse_direction(raw, key="buildDirection", tail="NOTHING was changed."):
    """'+Z' / '-Y' / 'Z' or [x, y, z] -> a unit Vector."""
    if raw is None:
        return Vector((0.0, 0.0, 1.0))
    if isinstance(raw, str):
        word = raw.strip().upper()
        sign = -1.0 if word.startswith("-") else 1.0
        ax = word.lstrip("+-")
        if ax not in _AXES:
            raise MifOpError("%s is an axis word (+X, -X, +Y, -Y, +Z, -Z) or [x, y, z], not %r. %s" % (key, raw, tail))
        return Vector(_AXES[ax]) * sign
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("%s is an axis word (+Z) or [x, y, z], not %r. %s" % (key, raw, tail))
    v = Vector(finite_floats(list(raw), key))
    if v.length < 1e-9:
        raise MifOpError("%s [0, 0, 0] has no direction. %s" % (key, tail))
    return v.normalized()


def _mm_point(raw, key, mpu, tail):
    """[x, y, z] millimetres from the world origin -> a world-space Vector in Blender units."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("%s is [x, y, z] in millimetres from the world origin, not %r. %s" % (key, raw, tail))
    return Vector(finite_floats(list(raw), key)) / mpu


def _positive_mm(params, key, default, tail, lo=0.0, hi=1e7):
    value = take_float(params, key, default=default)
    if value is None:
        return None
    if not lo < value <= hi:
        raise MifOpError("%s is a length in millimetres above %g, not %r. %s" % (key, lo, value, tail))
    return value


def _modifier_note(obj):
    mods = [m.name for m in obj.modifiers]
    if not mods:
        return {}
    return {"modifiersNotApplied": mods,
            "modifierNote": ("measured as authored: %d modifier(s) (%s) are not in these numbers - apply_modifier them "
                             "to measure what will print" % (len(mods), ", ".join(mods[:6])))}


def _sub_keys(raw, accepted, where, tail):
    """A nested dict's keys checked against its own list - the op's one reject_unknown reads its top-level keys (parity_check)."""
    bad = sorted(k for k in raw if k not in accepted)
    if bad:
        raise MifOpError("%s: unknown key(s) %s. Accepted: %s. %s" % (where, ", ".join(bad), ", ".join(accepted), tail))


def world_bmesh(obj):
    """The object's mesh data as a BMesh in world space, normals updated, lookup tables built."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    if obj.matrix_world.determinant() < 0.0:
        # a mirrored transform turns every face inside out; flip back so normals mean what they meant in local space
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.index_update()
    return bm


def face_islands(bm, faces=None):
    """Connected groups of faces (through shared edges) -> list of lists of face indices, biggest first."""
    pool = set(f.index for f in (faces if faces is not None else bm.faces))
    seen, out = set(), []
    for start in sorted(pool):
        if start in seen:
            continue
        stack, group = [start], []
        seen.add(start)
        while stack:
            i = stack.pop()
            group.append(i)
            for e in bm.faces[i].edges:
                for g in e.link_faces:
                    if g.index in pool and g.index not in seen:
                        seen.add(g.index)
                        stack.append(g.index)
        out.append(sorted(group))
    out.sort(key=lambda g: -len(g))
    return out


def _signed_volume(faces):
    vol = 0.0
    for f in faces:
        vs = [v.co for v in f.verts]
        for j in range(1, len(vs) - 1):
            vol += vs[0].dot(vs[j].cross(vs[j + 1])) / 6.0
    return vol


def _bounds(points):
    lo = [min(p[k] for p in points) for k in range(3)]
    hi = [max(p[k] for p in points) for k in range(3)]
    return lo, hi


def _r(v, places=3):
    return [round(float(x), places) for x in v]


def _limit(params, tail):
    n = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if not 0 <= n <= 10000:
        raise MifOpError("listLimit is a whole number from 0 to 10000, not %r. %s" % (n, tail))
    return n


def _need_faces(obj, bm, tail):
    if not len(bm.faces):
        raise MifOpError("'%s' has no faces (%d vertices), so there is no surface to print. %s"
                         % (obj.name, len(bm.verts), tail))
    if len(bm.faces) > _FACE_CAP:
        raise MifOpError("'%s' has %d faces, over the %d this measures face by face - decimate_mesh a copy first. %s"
                         % (obj.name, len(bm.faces), _FACE_CAP, tail))


# ------------------------------------------------------------------------------------- the print report (mesh_quality)

PRINT_READY_KEYS = ("minVolumeMm3",)


def parse_print_ready(raw):
    """mesh_quality's printReady: None when not asked, else {minVolumeMm3}. Read before anything is measured."""
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise MifOpError("printReady is true or {minVolumeMm3}, not %r. NOTHING was measured." % (raw,))
    _sub_keys(raw, PRINT_READY_KEYS, "mesh_quality printReady", "NOTHING was measured.")
    mv = raw.get("minVolumeMm3", 1.0)
    if isinstance(mv, bool) or not isinstance(mv, (int, float)) or not (math.isfinite(mv) and mv >= 0.0):
        raise MifOpError("printReady.minVolumeMm3 is a volume in cubic millimetres, 0 or more, not %r. NOTHING was "
                         "measured." % (mv,))
    return {"minVolumeMm3": float(mv)}


def print_ready_report(obj, spec):
    """Will a slicer take this mesh? Watertight, manifold, not crossing itself, facing out, no stray parts.

    Each reason is a measured count with the faces, edges or parts it is about and the call that fixes it. Read off the
    mesh as authored in world space."""
    from .ops_mesh import _crossing_face_pairs            # noqa: PLC0415 - the one crossing counter, shared
    mpu = mm_per_unit()
    mm3 = mpu ** 3
    bm = world_bmesh(obj)
    try:
        boundary = [e.index for e in bm.edges if len(e.link_faces) == 1]
        wire = [e.index for e in bm.edges if not e.link_faces]
        nonman = [e.index for e in bm.edges if len(e.link_faces) > 2]
        bowtie = [v.index for v in bm.verts if v.link_faces and not v.is_manifold and not v.is_boundary]
        loose_verts = [v.index for v in bm.verts if not v.link_edges]
        flipped_edges = [e.index for e in bm.edges if len(e.link_faces) == 2 and not e.is_contiguous]
        degenerate = [f.index for f in bm.faces if f.calc_area() <= 1e-12]
        crossings = _crossing_face_pairs(bm)
        parts = []
        for group in face_islands(bm):
            faces = [bm.faces[i] for i in group]
            closed = all(len(e.link_faces) == 2 for f in faces for e in f.edges)
            vol = _signed_volume(faces) if closed else None
            lo, hi = _bounds([v.co for f in faces for v in f.verts])
            parts.append({"faces": len(group), "firstFace": group[0], "closed": closed,
                          "volumeMm3": round(abs(vol) * mm3, 3) if vol is not None else None,
                          "insideOut": bool(vol is not None and vol < 0.0),
                          "sizeMm": _r([(hi[k] - lo[k]) * mpu for k in range(3)]),
                          "centerMm": _r([(hi[k] + lo[k]) * 0.5 * mpu for k in range(3)])})
    finally:
        bm.free()
    reasons = []

    def reason(key, count, what, fix, items=None):
        if count:
            row = {"reason": key, "count": count, "what": what, "fix": fix}
            if items is not None:
                row["first"] = items[:50]
            reasons.append(row)

    reason("openEdges", len(boundary), "edges with one face - the solid has a hole, and a slicer guesses where the "
           "inside is", "fill the hole (fill_mesh_loop on the open loop, or clean_mesh)", boundary)
    reason("nonManifoldEdges", len(nonman), "edges shared by three or more faces - no inside and outside a slicer can "
           "read", "separate or dissolve the extra faces (clean_mesh, dissolve_mesh_elements)", nonman)
    reason("bowtieVertices", len(bowtie), "vertices where two parts of the surface touch at a point only",
           "split or merge them (rip_edges, merge_vertices)", bowtie)
    reason("wireEdges", len(wire), "edges with no face - they print as nothing and confuse some slicers",
           "delete them (delete_mesh_elements, clean_mesh)", wire)
    reason("looseVertices", len(loose_verts), "vertices joined to nothing", "clean_mesh", loose_verts)
    reason("flippedNormals", len(flipped_edges), "edges between two faces facing opposite ways - one of them is "
           "inside out", "recalculate normals outside (clean_mesh normals)", flipped_edges)
    inside_out = [p for p in parts if p["insideOut"]]
    reason("insideOutParts", len(inside_out), "closed parts whose every face points inward (negative volume)",
           "flip that part's faces", [p["firstFace"] for p in inside_out])
    if crossings:
        reason("selfIntersections", crossings, "pairs of faces that pass through each other - the slicer's inside "
               "and outside disagree there", "boolean_op UNION the crossing parts, or remesh_mesh VOXEL a copy")
    reason("degenerateFaces", len(degenerate), "faces with no area", "clean_mesh (merge by distance)", degenerate)
    tiny = [p for p in parts if p["volumeMm3"] is not None and p["volumeMm3"] < spec["minVolumeMm3"]]
    reason("tinyParts", len(tiny), "closed parts under %g mm3 - flecks a slicer prints as blobs or drops"
           % spec["minVolumeMm3"], "delete them or join them to the body", [p["firstFace"] for p in tiny])
    notes = []
    if len(parts) > 1:
        notes.append("%d separate parts: each prints as its own shell; parts that overlap each other print as their "
                     "union only if the slicer merges them" % len(parts))
    if crossings is None:
        notes.append("self-intersections not counted: more faces than the crossing check reads")
    return {"sliceable": not reasons, "reasons": reasons, "reasonCount": len(reasons), "parts": parts[:100],
            "partCount": len(parts), "mmPerUnit": round(mpu, 6), "selfIntersectingFacePairs": crossings,
            "notes": notes, "next": [{"when": "the walls must be thick enough for the nozzle",
                                      "call": "print_wall_thickness", "args": {"object": obj.name}},
                                     {"when": "the model must print without too much support",
                                      "call": "print_overhangs", "args": {"object": obj.name}}]}


# ------------------------------------------------------------------------------------------------- wall thickness

PRINT_WALL_THICKNESS_PARAMS = ("object", "name", "minMm", "listLimit", "facesPerRegion")


def wall_per_face(bm):
    """Per face: the wall's thickness in BLENDER UNITS along the inward normal, or None (no far side found, or the ray
    met a face pointing back at it - a crossing, not a wall)."""
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    tree = BVHTree.FromBMesh(bm)
    lo, hi = _bounds([v.co for v in bm.verts])
    eps = 1e-6 * max(1e-6, max(hi[k] - lo[k] for k in range(3)))
    out = []
    for f in bm.faces:
        n = f.normal
        if n.length < 0.5:
            out.append(None)
            continue
        c = f.calc_center_median()
        start = c - n * eps
        loc, hn, idx, _dist = tree.ray_cast(start, -n)
        # skip hits on the face itself or on a face that faces the ray (entering, not leaving)
        tries = 0
        while loc is not None and (idx == f.index or hn.dot(-n) <= 0.0) and tries < 4:
            start = loc - n * eps
            loc, hn, idx, _dist = tree.ray_cast(start, -n)
            tries += 1
        if loc is None or hn.dot(-n) <= 0.0 or idx == f.index:
            out.append(None)
        else:
            out.append((loc - c).length)
    return out


def op_print_wall_thickness(params):
    """The thinnest walls of a mesh against a nozzle or resin threshold, grouped into regions and named by face.

    params:
      object (str)          required, a mesh
      minMm (float)         the thinnest wall that prints, default 1.2 (three perimeters of a 0.4 mm nozzle). The
                            slicer's line width and wall count are the authority; this only measures against it
      listLimit (int)       regions listed, thinnest first, default 50
      facesPerRegion (int)  face indices listed per region, default 200
    replies regions (faceCount, areaMm2, minMm, centerMm, faces, part), perPart (each connected part's thinnest wall),
    thinFaceCount, thinAreaMm2, minMm over the whole mesh, unmeasuredFaces (no far side: an open or one-sided piece),
    follows (every measured wall at or over minMm).
    """
    reject_unknown(params, PRINT_WALL_THICKNESS_PARAMS, "print_wall_thickness")
    tail = "NOTHING was measured."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    min_mm = _positive_mm(params, "minMm", 1.2, tail)
    limit = _limit(params, tail)
    per_region = take_int(params, "facesPerRegion", default=200)
    if not 0 <= per_region <= 100000:
        raise MifOpError("facesPerRegion is a whole number from 0 to 100000, not %r. %s" % (per_region, tail))
    mpu = mm_per_unit()
    bm = world_bmesh(obj)
    try:
        _need_faces(obj, bm, tail)
        walls = wall_per_face(bm)
        parts = face_islands(bm)
        part_of = {}
        for pi, g in enumerate(parts):
            for i in g:
                part_of[i] = pi
        # A WALL EQUAL TO minMm PASSES (FOUND 2026-11-29 on a printed test kit): a 1.2 mm wall measured 1.19999 in float,
        # so a strict compare flagged it. 1 micrometre is far under any printer's resolution and over float32 noise here.
        thin = [bm.faces[i] for i, w in enumerate(walls) if w is not None and w * mpu < min_mm - _WALL_TOL_MM]
        regions = []
        for g in face_islands(bm, thin):
            ws = [walls[i] for i in g]
            k = min(range(len(g)), key=lambda j: ws[j])
            fmin = bm.faces[g[k]]
            area = sum(bm.faces[i].calc_area() for i in g)
            regions.append({"faceCount": len(g), "areaMm2": round(area * mpu * mpu, 3),
                            "minMm": round(ws[k] * mpu, 4), "thinnestFace": g[k],
                            "centerMm": _r(fmin.calc_center_median() * mpu), "part": part_of.get(g[0]),
                            "faces": g[:per_region]})
        regions.sort(key=lambda r: (r["minMm"], -r["areaMm2"]))
        per_part = []
        for pi, g in enumerate(parts):
            ws = [(walls[i], i) for i in g if walls[i] is not None]
            per_part.append({"part": pi, "faces": len(g), "measured": len(ws),
                             "minMm": round(min(ws)[0] * mpu, 4) if ws else None,
                             "thinnestFace": min(ws)[1] if ws else None})
        measured = [w for w in walls if w is not None]
        thin_area = sum(f.calc_area() for f in thin) * mpu * mpu
        unmeasured = sum(1 for w in walls if w is None)
        total = len(walls)
    finally:
        bm.free()
    out = {"object": obj.name, "minMmThreshold": min_mm, "mmPerUnit": round(mpu, 6), "unitNote": _unit_note(mpu),
           "faces": total, "measuredFaces": total - unmeasured, "unmeasuredFaces": unmeasured,
           "minMm": round(min(measured) * mpu, 4) if measured else None,
           "thinFaceCount": sum(r["faceCount"] for r in regions), "thinAreaMm2": round(thin_area, 3),
           "regionCount": len(regions), "regions": regions[:limit], "perPart": per_part[:100],
           "follows": (not regions) if measured else None}
    if unmeasured:
        out["unmeasuredNote"] = ("%d face(s) found no far side along the inward normal - an open, one-sided or "
                                 "inside-out piece has no wall to measure there (mesh_quality printReady says which)"
                                 % unmeasured)
    if regions:
        out["next"] = {"when": "to act on the thinnest region's faces (select, material, thicken)",
                       "call": "select_faces", "faces": regions[0]["faces"][:50]}
    out.update(_modifier_note(obj))
    return out


# ------------------------------------------------------------------------------------------------------ overhangs

PRINT_OVERHANGS_PARAMS = ("object", "name", "angle", "buildDirection", "bedToleranceMm", "listLimit",
                          "facesPerIsland")


def _classify(bm, up, angle_deg, tol_bu):
    """Per face: 'bed', 'over' or None for the build direction `up`. Also the bed height (min along up)."""
    s = math.sin(math.radians(angle_deg))
    hmin = min(v.co.dot(up) for v in bm.verts)
    kinds = []
    for f in bm.faces:
        if all(v.co.dot(up) - hmin <= tol_bu for v in f.verts):
            kinds.append("bed")
        elif f.normal.dot(-up) > s + 1e-9:
            kinds.append("over")
        else:
            kinds.append(None)
    return kinds, hmin


def op_print_overhangs(params):
    """The faces that need support for a build direction: past the support angle from vertical, with area and where.

    params:
      object (str)               required, a mesh
      angle (float)              the support angle in DEGREES from vertical, default 45 (a face pointing down more
                                 steeply than this needs support). Above 0, under 90
      buildDirection (str|list)  the way the print grows, default "+Z"; the bed is the plane under the model
      bedToleranceMm (float)     faces within this of the lowest point sit on the bed (not overhangs), default 0.1
      listLimit (int)            islands listed, largest first, default 50
      facesPerIsland (int)       face indices listed per island, default 200
    replies overhangAreaMm2, overhangFaceCount, islands (faceCount, areaMm2, lowestMm above the bed, centerMm,
    worstAngle, faces), bedContactAreaMm2, heightMm along the build direction, supportNeeded.
    """
    reject_unknown(params, PRINT_OVERHANGS_PARAMS, "print_overhangs")
    tail = "NOTHING was measured."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    angle = take_float(params, "angle", default=45.0)
    if not 0.0 < angle < 90.0:
        raise MifOpError("angle is the support angle in degrees from vertical, above 0 and under 90, not %r. %s"
                         % (angle, tail))
    up = parse_direction(params.get("buildDirection"), tail=tail)
    tol_mm = take_float(params, "bedToleranceMm", default=0.1)
    if not 0.0 <= tol_mm <= 1000.0:
        raise MifOpError("bedToleranceMm is 0 to 1000 mm, not %r. %s" % (tol_mm, tail))
    limit = _limit(params, tail)
    per = take_int(params, "facesPerIsland", default=200)
    if not 0 <= per <= 100000:
        raise MifOpError("facesPerIsland is a whole number from 0 to 100000, not %r. %s" % (per, tail))
    mpu = mm_per_unit()
    bm = world_bmesh(obj)
    try:
        _need_faces(obj, bm, tail)
        kinds, hmin = _classify(bm, up, angle, tol_mm / mpu)
        hmax = max(v.co.dot(up) for v in bm.verts)
        over = [bm.faces[i] for i, k in enumerate(kinds) if k == "over"]
        bed_area = sum(f.calc_area() for f, k in zip(bm.faces, kinds) if k == "bed")
        islands = []
        for g in face_islands(bm, over):
            fs = [bm.faces[i] for i in g]
            area = sum(f.calc_area() for f in fs)
            low_v = min((v for f in fs for v in f.verts), key=lambda v: v.co.dot(up))
            # atan2, not asin: a float32 normal of a flat ceiling reads 0.99999994 down, which asin makes 89.98 degrees
            worst = max(math.degrees(math.atan2(f.normal.dot(-up), (f.normal - up * f.normal.dot(up)).length))
                        for f in fs)
            ctr = sum((f.calc_center_median() * f.calc_area() for f in fs), Vector()) / max(area, 1e-30)
            islands.append({"faceCount": len(g), "areaMm2": round(area * mpu * mpu, 3),
                            "lowestMm": round((low_v.co.dot(up) - hmin) * mpu, 3), "lowestPointMm": _r(low_v.co * mpu),
                            "centerMm": _r(ctr * mpu), "worstAngle": round(worst, 2), "faces": g[:per]})
        islands.sort(key=lambda r: -r["areaMm2"])
        over_area = sum(f.calc_area() for f in over)
        total_area = sum(f.calc_area() for f in bm.faces)
    finally:
        bm.free()
    out = {"object": obj.name, "angle": angle, "buildDirection": _r(up, 6), "mmPerUnit": round(mpu, 6),
           "unitNote": _unit_note(mpu), "overhangAreaMm2": round(over_area * mpu * mpu, 3),
           "overhangFaceCount": len(over), "overhangShare": round(over_area / total_area, 4) if total_area else 0.0,
           "islandCount": len(islands), "islands": islands[:limit],
           "bedContactAreaMm2": round(bed_area * mpu * mpu, 3), "heightMm": round((hmax - hmin) * mpu, 3),
           "supportNeeded": bool(over),
           "rule": ("a face is an overhang when it faces down more than %g degrees from vertical; faces within %g mm of "
                    "the lowest point rest on the bed" % (angle, tol_mm))}
    if not bed_area:
        out["bedNote"] = "nothing rests flat on the bed in this direction - the first layer touches only points or edges"
    if over:
        out["next"] = {"when": "to find the direction with the least support", "call": "print_orient",
                       "args": {"object": obj.name, "angle": angle}}
    out.update(_modifier_note(obj))
    return out


# ------------------------------------------------------------------------------------------------------- orientation

PRINT_ORIENT_PARAMS = ("object", "name", "angle", "candidates", "keep", "apply", "choice", "bedToleranceMm")


def _down_rotation(down):
    """The rotation that turns world vector `down` to -Z (so that face rests on the bed)."""
    return down.normalized().rotation_difference(Vector((0.0, 0.0, -1.0)))


def _score_direction(bm, up, angle, tol_bu, mpu):
    kinds, hmin = _classify(bm, up, angle, tol_bu)
    over = bed = 0.0
    for f, k in zip(bm.faces, kinds):
        if k == "over":
            over += f.calc_area()
        elif k == "bed":
            bed += f.calc_area()
    hmax = max(v.co.dot(up) for v in bm.verts)
    return {"supportAreaMm2": round(over * mpu * mpu, 3), "bedContactAreaMm2": round(bed * mpu * mpu, 3),
            "heightMm": round((hmax - hmin) * mpu, 3)}


def op_print_orient(params):
    """The build direction with the least support area: candidates scored, the best few answered with their rotation.

    params:
      object (str)          required, a mesh
      angle (float)         support angle in degrees from vertical, default 45 (as print_overhangs)
      candidates (int)      directions tried beyond the six axes: the convex hull's largest faces, default 24, 0-200
      keep (int)            best directions answered, default 3
      apply (bool)          default false: true rotates the object (about its origin) so the chosen face rests on
                            the bed and moves it so its lowest point is at Z 0
      choice (int)          with apply: which of the answered directions, default 0 (the best)
      bedToleranceMm (float) as print_overhangs, default 0.1
    replies best [{down (the world direction that faces the bed), rotationEuler degrees, rotationQuaternion,
    supportAreaMm2, bedContactAreaMm2, heightMm}], current (the same for the object as it stands, build +Z), tried,
    and with apply: applied (the measured support area afterwards, which must equal the prediction).
    """
    reject_unknown(params, PRINT_ORIENT_PARAMS, "print_orient")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    angle = take_float(params, "angle", default=45.0)
    if not 0.0 < angle < 90.0:
        raise MifOpError("angle is the support angle in degrees from vertical, above 0 and under 90, not %r. %s"
                         % (angle, tail))
    n_cand = take_int(params, "candidates", default=24)
    if not 0 <= n_cand <= 200:
        raise MifOpError("candidates is a whole number from 0 to 200, not %r. %s" % (n_cand, tail))
    keep = take_int(params, "keep", default=3)
    if not 1 <= keep <= 50:
        raise MifOpError("keep is a whole number from 1 to 50, not %r. %s" % (keep, tail))
    apply = take_bool(params, "apply", default=False)
    choice = take_int(params, "choice", default=None)
    if choice is not None and not apply:
        raise MifOpError("choice picks which answered direction apply uses, and apply is off. %s" % tail)
    choice = 0 if choice is None else choice
    if not 0 <= choice < keep:
        raise MifOpError("choice is 0 to keep-1 (%d), not %r. %s" % (keep - 1, choice, tail))
    tol_mm = take_float(params, "bedToleranceMm", default=0.1)
    if not 0.0 <= tol_mm <= 1000.0:
        raise MifOpError("bedToleranceMm is 0 to 1000 mm, not %r. %s" % (tol_mm, tail))
    mpu = mm_per_unit()
    tol_bu = tol_mm / mpu
    bm = world_bmesh(obj)
    try:
        _need_faces(obj, bm, tail)
        downs = [Vector(v) for v in ((0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
        if n_cand:
            hb = bmesh.new()
            try:
                for v in bm.verts:
                    hb.verts.new(v.co)
                res = bmesh.ops.convex_hull(hb, input=list(hb.verts))
                hull_faces = [g for g in res.get("geom", []) if isinstance(g, bmesh.types.BMFace)]
                if not hull_faces:
                    hull_faces = list(hb.faces)
                for f in hull_faces:
                    f.normal_update()
                ctr = sum((v.co for v in hb.verts), Vector()) / max(1, len(hb.verts))
                rows = []
                for f in hull_faces:
                    n = f.normal.copy()
                    if n.length < 0.5:
                        continue
                    if n.dot(f.calc_center_median() - ctr) < 0.0:
                        n = -n
                    rows.append((f.calc_area(), n))
                rows.sort(key=lambda t: -t[0])
                for _a, n in rows:
                    if len(downs) >= 6 + n_cand:
                        break
                    if all(n.dot(d) < 0.9999 for d in downs):
                        downs.append(n)
            finally:
                hb.free()
        scored = []
        for d in downs:
            row = _score_direction(bm, -d, angle, tol_bu, mpu)
            q = _down_rotation(d)
            e = q.to_euler("XYZ")
            row.update({"down": _r(d, 6), "rotationEuler": _r([math.degrees(a) for a in e], 3),
                        "rotationQuaternion": _r(q, 6)})
            scored.append(row)
        scored.sort(key=lambda r: (r["supportAreaMm2"], -r["bedContactAreaMm2"], r["heightMm"]))
        current = _score_direction(bm, Vector((0.0, 0.0, 1.0)), angle, tol_bu, mpu)
    finally:
        bm.free()
    best = scored[:keep]
    out = {"object": obj.name, "angle": angle, "mmPerUnit": round(mpu, 6), "unitNote": _unit_note(mpu),
           "tried": len(scored), "best": best, "current": current,
           "rule": ("each direction is scored by the area that would need support at %g degrees, then by bed contact "
                    "(more is better), then by height (less is faster)" % angle)}
    if apply:
        pick = best[min(choice, len(best) - 1)]
        q = _down_rotation(Vector(pick["down"]))
        loc = obj.matrix_world.translation.copy()
        rot = Matrix.Translation(loc) @ q.to_matrix().to_4x4() @ Matrix.Translation(-loc)
        obj.matrix_world = rot @ obj.matrix_world
        bpy.context.view_layer.update()
        zmin = min((obj.matrix_world @ v.co).z for v in obj.data.vertices)
        obj.matrix_world = Matrix.Translation((0.0, 0.0, -zmin)) @ obj.matrix_world
        bpy.context.view_layer.update()
        bm2 = world_bmesh(obj)
        try:
            after = _score_direction(bm2, Vector((0.0, 0.0, 1.0)), angle, tol_bu, mpu)
            zmin2 = min(v.co.z for v in bm2.verts)
        finally:
            bm2.free()
        out["applied"] = dict(after, choice=choice, lowestZMm=round(zmin2 * mpu, 4),
                              location=_r(obj.location, 6), rotationEuler=_r([math.degrees(a) for a in
                                                                             obj.rotation_euler], 3),
                              matchesPrediction=abs(after["supportAreaMm2"] - pick["supportAreaMm2"])
                              <= max(0.01, 1e-4 * pick["supportAreaMm2"]))
    out.update(_modifier_note(obj))
    return out


# -------------------------------------------------------------------------------------------------------- real size

PRINT_SCALE_PARAMS = ("object", "name", "fitMm", "uniform", "between", "distanceMm", "factor")


def _size_mm(obj, mpu):
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not pts:
        raise MifOpError("'%s' has no vertices, so it has no size. NOTHING was changed." % obj.name)
    lo, hi = _bounds(pts)
    return [(hi[k] - lo[k]) * mpu for k in range(3)], lo, hi


def _point_of(raw, key, mpu, tail):
    if isinstance(raw, str):
        o = bpy.data.objects.get(raw)
        if o is None:
            raise MifOpError("%s names no object %r (a point is [x, y, z] mm or an object's name). %s" % (key, raw, tail))
        return o.matrix_world.translation.copy(), raw
    return _mm_point(raw, key, mpu, tail), None


def op_print_scale(params):
    """Read a model's real size in millimetres, or scale it to given dimensions or to a measured distance.

    params:
      object (str)           required, a mesh
      fitMm {x, y, z}        target size along world axes in mm, any of the three; with uniform (default true) the
                             model scales by the smallest factor so every given size is met or under (fits inside)
      uniform (bool)         default true; false scales each given axis to its size exactly (the object must not be
                             rotated, as its scale is along its own axes)
      between [a, b]         two points - [x, y, z] mm from the world origin, or object names (an empty at a wheel
                             hub, a post) - with distanceMm: scales uniformly about the object's origin so their
                             distance becomes distanceMm. Object points move with the model only if parented to it
      distanceMm (float)     the distance between wants
      factor (float)         scale by this directly
    No target reads the size only. replies sizeMm before (and after), factor (per axis when not uniform), mmPerUnit,
    and for between the measured distance after.
    """
    reject_unknown(params, PRINT_SCALE_PARAMS, "print_scale")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    fit = params.get("fitMm")
    between = params.get("between")
    dist_mm = take_float(params, "distanceMm")
    factor = take_float(params, "factor")
    uniform = take_bool(params, "uniform", default=True)
    asked = [k for k, v in (("fitMm", fit), ("between", between), ("factor", factor)) if v is not None]
    if len(asked) > 1:
        raise MifOpError("give one of fitMm, between (with distanceMm) or factor, not %s. %s" % (" and ".join(asked), tail))
    if (between is None) != (dist_mm is None):
        raise MifOpError("between and distanceMm go together: two points and the distance they should be apart. %s"
                         % tail)
    if params.get("uniform") is not None and fit is None:
        raise MifOpError("uniform is read only with fitMm. %s" % tail)
    mpu = mm_per_unit()
    size, lo, hi = _size_mm(obj, mpu)
    out = {"object": obj.name, "mmPerUnit": round(mpu, 6), "unitNote": _unit_note(mpu), "sizeMm": _r(size, 4)}
    out.update(_modifier_note(obj))
    if not asked:
        out["note"] = "read only: pass fitMm, between with distanceMm, or factor to scale"
        return out
    f = None
    if factor is not None:
        if not 0.0 < factor <= 1e6:
            raise MifOpError("factor is above 0, not %r. %s" % (factor, tail))
        f = [factor] * 3
    elif fit is not None:
        if not isinstance(fit, dict) or not fit or set(fit) - {"x", "y", "z"}:
            raise MifOpError("fitMm is {x, y, z} in millimetres, any of the three, not %r. %s" % (fit, tail))
        want = {}
        for k, v in fit.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0.0):
                raise MifOpError("fitMm.%s is a size in mm above 0, not %r. %s" % (k, v, tail))
            want["xyz".index(k)] = float(v)
        for k in want:
            if size[k] <= 1e-9:
                raise MifOpError("the model has no size along %s, so it cannot be scaled to one. %s" % ("XYZ"[k], tail))
        if uniform:
            f = [min(want[k] / size[k] for k in want)] * 3
        else:
            if not rotation_is_identity(obj):
                raise MifOpError("uniform false scales along the object's own axes, and '%s' is rotated, so a world "
                                 "size would not come out - apply its rotation first, or keep uniform. %s"
                                 % (obj.name, tail))
            f = [want[k] / size[k] if k in want else 1.0 for k in range(3)]
    else:
        if not isinstance(between, (list, tuple)) or len(between) != 2:
            raise MifOpError("between is two points: [x, y, z] mm or object names. %s" % tail)
        if not 0.0 < dist_mm <= 1e9:
            raise MifOpError("distanceMm is above 0, not %r. %s" % (dist_mm, tail))
        a, an = _point_of(between[0], "between[0]", mpu, tail)
        b, bn = _point_of(between[1], "between[1]", mpu, tail)
        d0 = (b - a).length * mpu
        if d0 <= 1e-9:
            raise MifOpError("the two points are the same place, so no scale gives them a distance. %s" % tail)
        f = [dist_mm / d0] * 3
        out["betweenMeasuredMm"] = round(d0, 4)
    before = obj.scale.copy()
    obj.scale = (before[0] * f[0], before[1] * f[1], before[2] * f[2])
    bpy.context.view_layer.update()
    after, _lo, _hi = _size_mm(obj, mpu)
    out.update({"sizeMmBefore": out.pop("sizeMm"), "sizeMm": _r(after, 4),
                "factor": round(f[0], 6) if len(set(f)) == 1 else _r(f, 6), "scale": _r(obj.scale, 6),
                "scaleBefore": _r(before, 6)})
    if between is not None:
        a2, _ = _point_of(between[0], "between[0]", mpu, tail)
        b2, _ = _point_of(between[1], "between[1]", mpu, tail)
        if an is None and bn is None:
            # points given in mm are fixed in the world; they are measured on the model as they scale about its origin
            o = obj.matrix_world.translation
            a2 = o + (a - o) * f[0]
            b2 = o + (b - o) * f[0]
        out["betweenAfterMm"] = round((b2 - a2).length * mpu, 4)
        out["betweenNote"] = ("points given in mm are taken as points ON the model and move with its scale about the "
                              "object's origin; an object named as a point moves only if parented to the model")
    return out


# ------------------------------------------------------------------------------------------- booleans and solids

def _temp_object(name, mesh, matrix=None):
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if matrix is not None:
        obj.matrix_world = matrix
    return obj


def _drop(objs):
    objs = list(objs)
    meshes = [o.data for o in objs if o.type == "MESH" and o.data is not None]
    remove_objects(objs)
    for me in meshes:
        if me.users == 0:
            bpy.data.meshes.remove(me)


def _evaluated_mesh(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = obj.evaluated_get(dg)
    return bpy.data.meshes.new_from_object(ev)


def boolean_into(target_mesh, target_matrix, cutters, operation):
    """target_mesh after BOOLEAN `operation` ('DIFFERENCE', 'UNION', 'INTERSECT') with each cutter object in turn, on a
    scratch object - the target's own object and its other modifiers are not touched. Returns a new mesh datablock."""
    scratch = _temp_object("_mif_print_bool", target_mesh.copy(), target_matrix)
    made = []
    try:
        for c in cutters:
            mod = scratch.modifiers.new("_mif_bool", "BOOLEAN")
            mod.operation = operation
            mod.object = c
            if hasattr(mod, "solver"):
                mod.solver = "EXACT"
            me = _evaluated_mesh(scratch)
            scratch.modifiers.remove(mod)
            old = scratch.data
            scratch.data = me
            made.append(old)
        result = scratch.data
        scratch.data = bpy.data.meshes.new("_mif_print_empty")
        return result
    finally:
        _drop([scratch])
        for m in made:
            if m.users == 0:
                bpy.data.meshes.remove(m)


def _cylinder(name, p0, p1, radius, segments=32):
    """A closed cylinder object from world point p0 to p1 (world units)."""
    axis = p1 - p0
    length = axis.length
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius, radius2=radius,
                              depth=length)
        bm.to_mesh(me)
    finally:
        bm.free()
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(axis.normalized()).to_matrix().to_4x4()
    return _temp_object(name, me, Matrix.Translation((p0 + p1) * 0.5) @ rot)


def _box(name, lo, hi):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(me)
    finally:
        bm.free()
    ctr = (Vector(lo) + Vector(hi)) * 0.5
    size = Vector(hi) - Vector(lo)
    return _temp_object(name, me, Matrix.Translation(ctr) @ Matrix.Diagonal((size.x, size.y, size.z, 1.0)))


def _mesh_report(obj, mpu):
    bm = world_bmesh(obj)
    try:
        open_e = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        closed = not open_e and not nonman and len(bm.faces) > 0
        vol = _signed_volume(bm.faces) if closed else None
        lo, hi = _bounds([v.co for v in bm.verts]) if len(bm.verts) else ([0, 0, 0], [0, 0, 0])
        return {"faces": len(bm.faces), "watertight": closed, "openEdges": open_e, "nonManifoldEdges": nonman,
                "volumeMm3": round(abs(vol) * mpu ** 3, 3) if vol is not None else None,
                "sizeMm": _r([(hi[k] - lo[k]) * mpu for k in range(3)])}
    finally:
        bm.free()


def _closed_or_refuse(obj, tail):
    bm = world_bmesh(obj)
    try:
        open_e = sum(1 for e in bm.edges if len(e.link_faces) != 2)
        faces = len(bm.faces)
    finally:
        bm.free()
    if not faces:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    if open_e:
        raise MifOpError("'%s' is not a closed solid (%d edge(s) without exactly two faces) - this needs an inside. "
                         "mesh_quality printReady names the holes. %s" % (obj.name, open_e, tail))


def _swap_mesh(obj, new_mesh):
    old = obj.data
    new_mesh.name = old.name
    # the scratch object worked in world space; bring the mesh back into the object's local space
    obj.data = new_mesh
    if old.users == 0:
        bpy.data.meshes.remove(old)


def _to_local(mesh, src_matrix, obj):
    """A mesh built under src_matrix, re-expressed in obj's local space (in place)."""
    m = obj.matrix_world.inverted() @ src_matrix
    if m != Matrix.Identity(4):
        mesh.transform(m)
        mesh.update()


# --------------------------------------------------------------------------------------------------------- shell

PRINT_SHELL_PARAMS = ("object", "name", "wallMm", "holes", "buildDirection")
_HOLE_KEYS = ("count", "diameterMm")


def _hole_sites(outer_obj, shelled_mesh, up, wall_bu, count, min_gap):
    """`count` drain-hole sites: points on the outer surface's down-facing faces, lowest first, where a ray inward
    (along up) leaves the wall within 1.5 walls - so the hole opens into the cavity - spread at least min_gap apart."""
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    obm = world_bmesh(outer_obj)
    sbm = bmesh.new()
    try:
        sbm.from_mesh(shelled_mesh)
        sbm.transform(outer_obj.matrix_world)
        sbm.normal_update()
        tree = BVHTree.FromBMesh(sbm)
        cands = []
        for f in obm.faces:
            if f.normal.dot(-up) < 0.5:
                continue
            c = f.calc_center_median()
            pts = [c] + [c + (v.co - c) * 0.5 for v in f.verts]
            for p in pts:
                loc, _n, _i, dist = tree.ray_cast(p + up * (wall_bu * 1e-3), up)
                if loc is not None and dist <= wall_bu * 1.5:
                    cands.append(p)
    finally:
        obm.free()
        sbm.free()
    if not cands:
        return []
    hmin = min(p.dot(up) for p in cands)
    hmax = max(p.dot(up) for p in cands)
    band = [p for p in cands if p.dot(up) - hmin <= max(wall_bu, 0.1 * (hmax - hmin))]
    band.sort(key=lambda p: p.dot(up))
    picked = [band[0]]
    while len(picked) < count:
        cand = max(band, key=lambda p: min((p - q).length for q in picked))
        if min((cand - q).length for q in picked) < min_gap:
            break
        picked.append(cand)
    return picked


def op_print_shell(params):
    """Hollow a closed model to a wall thickness, with drain and escape holes at its lowest points (resin printing).

    params:
      object (str)            required, a closed mesh (watertight; mesh_quality printReady says)
      wallMm (float)          required, the wall left inside the outer surface
      holes {count, diameterMm}   drain holes through the wall at the lowest points for the build direction: count
                              default 1 (0 for none - an FDM shell), diameterMm default 3. Two holes let resin drain and
                              air in; one is the least that stops a sealed cavity
      buildDirection          default "+Z", as print_overhangs
    replies before and after (watertight, volumeMm3 of material, faces), holes [{centerMm, diameterMm}], wall
    (print_wall_thickness's minMm and thin regions after, against wallMm less 5%), materialSaved share.
    """
    reject_unknown(params, PRINT_SHELL_PARAMS, "print_shell")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    wall = _positive_mm(params, "wallMm", None, tail)
    if wall is None:
        raise MifOpError("wallMm is required - the wall left inside the outer surface, in mm. %s" % tail)
    holes = params.get("holes") or {}
    if not isinstance(holes, dict):
        raise MifOpError("holes is {count, diameterMm}, not %r. %s" % (holes, tail))
    _sub_keys(holes, _HOLE_KEYS, "print_shell holes", tail)
    count = take_int(holes, "count", default=1)
    if not 0 <= count <= 16:
        raise MifOpError("holes.count is 0 to 16, not %r. %s" % (count, tail))
    dia = _positive_mm(holes, "diameterMm", 3.0, tail)
    up = parse_direction(params.get("buildDirection"), tail=tail)
    if obj.modifiers:
        raise MifOpError("'%s' has modifiers (%s); the shell is built from the mesh as authored and would be wrong "
                         "under them - apply or remove them first. %s"
                         % (obj.name, ", ".join(m.name for m in obj.modifiers), tail))
    _closed_or_refuse(obj, tail)
    mpu = mm_per_unit()
    before = _mesh_report(obj, mpu)
    size_min = min(before["sizeMm"])
    if wall * 2.0 >= size_min:
        raise MifOpError("a %g mm wall on both sides is %g mm, and the model's thinnest size is %g mm - nothing would "
                         "be left hollow. %s" % (wall, wall * 2.0, size_min, tail))
    # the scale of the object enters the solidify thickness: thickness is in local units
    sc = obj.matrix_world.to_scale()
    if max(sc) - min(sc) > 1e-6 * max(sc):
        raise MifOpError("'%s' is scaled unevenly (%s), so one wall thickness in its own units is several in the world "
                         "- apply its scale first. %s" % (obj.name, _r(sc, 4), tail))
    scratch = _temp_object("_mif_print_shell", obj.data.copy(), obj.matrix_world.copy())
    cutters = []
    try:
        mod = scratch.modifiers.new("_mif_solid", "SOLIDIFY")
        mod.thickness = wall / mpu / abs(sc[0])
        mod.offset = -1.0
        mod.use_even_offset = True
        mod.use_quality_normals = True
        mod.use_rim = False
        shelled = _evaluated_mesh(scratch)
        scratch.modifiers.remove(mod)
        if count:
            r = dia * 0.5 / mpu
            for p in _hole_sites(obj, shelled, up, wall / mpu, count, 4.0 * r):
                cutters.append(_cylinder("_mif_drain", p - up * (wall * 3.0 / mpu), p + up * (wall * 3.0 / mpu), r))
            result = boolean_into(shelled, obj.matrix_world, cutters, "DIFFERENCE")
            bpy.data.meshes.remove(shelled)
        else:
            result = shelled
    finally:
        hole_centers = [_r(c.matrix_world.translation * mpu) for c in cutters]
        _drop(cutters + [scratch])
    _swap_mesh(obj, result)
    bpy.context.view_layer.update()
    after = _mesh_report(obj, mpu)
    wt = op_print_wall_thickness({"object": obj.name, "minMm": wall * 0.95, "listLimit": 5, "facesPerRegion": 20})
    out = {"object": obj.name, "wallMm": wall, "mmPerUnit": round(mpu, 6), "before": before, "after": after,
           "holes": [{"centerMm": c, "diameterMm": dia} for c in hole_centers], "holeCount": len(hole_centers),
           "wall": {"minMm": wt.get("minMm"), "thinRegionCount": wt.get("regionCount"),
                    "thinRegions": wt.get("regions"), "against": round(wall * 0.95, 4)}}
    if before.get("volumeMm3") and after.get("volumeMm3") is not None:
        out["materialSaved"] = round(1.0 - after["volumeMm3"] / before["volumeMm3"], 4)
    if count and len(hole_centers) < count:
        out["holesNote"] = ("%d of %d holes placed: the lowest down-facing band had no more room for %g mm holes 4 "
                            "diameters apart that open into the cavity" % (len(hole_centers), count, dia))
    if not count:
        out["holesNote"] = "no holes: the cavity is sealed - right for FDM, wrong for resin (it traps liquid and cups)"
    return out


# --------------------------------------------------------------------------------------------- split for the bed

PRINT_SPLIT_PARAMS = ("object", "name", "buildVolumeMm", "marginMm", "pins", "keepOriginal", "collection")
_PIN_KEYS = ("diameterMm", "lengthMm", "fit", "clearanceMm", "perCut")
# DEFAULT FIT press: a dowel pin registers two glued or clamped parts and is meant to stay put, and press (zero designed
# clearance) is the one fit measured in print. A pin you want to pull out again is fit slide or loose.
SPLIT_DEFAULT_FIT = "press"


def _bisect_keep(bm, co, no):
    """Cut bm by the plane (co, no), keep the side where (p - co).no <= 0, and cap the cut. Returns faces made."""
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    res = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7, plane_co=co, plane_no=no, clear_outer=True,
                                 clear_inner=False)
    cut_edges = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
    if not cut_edges:
        return []
    open_edges = [e for e in cut_edges if e.is_valid and len(e.link_faces) == 1]
    if not open_edges:
        return []
    filled = bmesh.ops.holes_fill(bm, edges=open_edges, sides=0)
    return filled.get("faces", [])


def _cap_points(bm, co, no, tol):
    """Sample points on the faces lying in the plane (co, no), with each one's distance to the cap's boundary."""
    caps = [f for f in bm.faces if abs(f.normal.dot(no)) > 0.999 and all(abs((v.co - co).dot(no)) <= tol for v in f.verts)]
    if not caps:
        return []
    cap_set = set(caps)
    edges = {e for f in caps for e in f.edges}
    # the cap's rim: edges with one face in the cap
    rim = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in edges
           if sum(1 for g in e.link_faces if g in cap_set) == 1]
    samples = []
    for f in caps:
        vs = [v.co for v in f.verts]
        for j in range(1, len(vs) - 1):
            a, b, c = vs[0], vs[j], vs[j + 1]
            for u, v in ((1 / 3, 1 / 3), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2)):
                samples.append(a + (b - a) * u + (c - a) * v)
        samples.append(f.calc_center_median())

    def dseg(p, a, b):
        ab = b - a
        t = 0.0 if ab.length_squared < 1e-30 else max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
        return (p - (a + ab * t)).length

    return [(p, min(dseg(p, a, b) for a, b in rim) if rim else 0.0) for p in samples]


def _hole_depth(obj, p0, into, reach, rmax):
    """How deep a blind hole runs from p0 along `into`: the farthest vertex within rmax of the axis (world units)."""
    mw = obj.matrix_world
    best = None
    for v in obj.data.vertices:
        d = mw @ v.co - p0
        t = d.dot(into)
        if t < -1e-6 or t > reach:
            continue
        if (d - into * t).length >= rmax:
            continue
        if best is None or t > best:
            best = t
    return best


def op_print_split(params):
    """Cut a model larger than the printer's build volume into parts that fit, with dowel pins so the parts register.

    params:
      object (str)             required, a closed mesh
      buildVolumeMm [x, y, z]  required, the printer's build volume in mm
      marginMm (float)         room kept inside the volume on every axis, default 5
      pins {diameterMm, lengthMm, fit, clearanceMm, perCut}   dowel pins across each cut: diameter default 4, length
                               default 12, perCut default 2 (fewer when the cut face has no room). fit press (default:
                               a dowel stays put), slide or loose - DIAMETRAL clearance 0.0, 0.2, 0.4 mm for FDM PLA
                               (press measured, slide and loose design starting points). clearanceMm overrides it and
                               is PER SIDE: added to the hole's radius and to its depth, so the hole's diameter is the
                               pin's plus 2 x clearanceMm. pins false makes no pins
      keepOriginal (bool)      default true: the original is hidden (viewport and render), not deleted
      collection (str)         where the parts go: default a new collection '<object>_parts'
    replies cuts [{axis, atMm}], parts [{name, sizeMm, fits, watertight, faces}], pins [{name, centerMm, axis,
    parts, holeDiameterMm, holeDepthMm, pinDiameterMm, clearanceDiameterMm}], fit {fit, basis, requested and measured
    diameterMm / perSideMm}, allFit. Every hole and pin diameter is read off the built mesh. A model that already fits
    is answered with nothing cut.
    """
    reject_unknown(params, PRINT_SPLIT_PARAMS, "print_split")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    vol_raw = params.get("buildVolumeMm")
    if not isinstance(vol_raw, (list, tuple)) or len(vol_raw) != 3:
        raise MifOpError("buildVolumeMm is required: [x, y, z] in mm. %s" % tail)
    vol = finite_floats(list(vol_raw), "buildVolumeMm")
    if min(vol) <= 0.0:
        raise MifOpError("buildVolumeMm is three sizes above 0, not %r. %s" % (vol_raw, tail))
    margin = take_float(params, "marginMm", default=5.0)
    if not 0.0 <= margin < min(vol) / 2.0:
        raise MifOpError("marginMm is 0 or more and under half the smallest build size, not %r. %s" % (margin, tail))
    pins_raw = params.get("pins", True)
    if pins_raw is False:
        pin_spec = None
    else:
        pin_spec = {} if pins_raw is True or pins_raw is None else pins_raw
        if not isinstance(pin_spec, dict):
            raise MifOpError("pins is {diameterMm, lengthMm, fit, clearanceMm, perCut} or false, not %r. %s"
                             % (pins_raw, tail))
        _sub_keys(pin_spec, _PIN_KEYS, "print_split pins", tail)
        fit = take_fit(pin_spec, "pins.", tail)
        explicit = take_float(pin_spec, "clearanceMm", default=None)
        if explicit is not None and not 0.0 <= explicit <= 5.0:
            raise MifOpError("pins.clearanceMm (per side) is 0 to 5, not %r. %s" % (explicit, tail))
        fit_name, per_side = resolve_fit(fit, explicit, SPLIT_DEFAULT_FIT, "pins.clearanceMm", tail)
        pin_spec = {"d": _positive_mm(pin_spec, "diameterMm", 4.0, tail), "l": _positive_mm(pin_spec, "lengthMm", 12.0, tail),
                    "c": per_side, "fit": fit_name,
                    "n": take_int(pin_spec, "perCut", default=2)}
        if not 1 <= pin_spec["n"] <= 8:
            raise MifOpError("pins.perCut is 1 to 8, not %r. %s" % (pin_spec["n"], tail))
    keep = take_bool(params, "keepOriginal", default=True)
    coll_name = take(params, "collection", default=None, kind=str)
    if coll_name is not None and bpy.data.collections.get(coll_name) is None:
        raise MifOpError("no collection named '%s'. %s" % (coll_name, tail))
    if obj.modifiers:
        raise MifOpError("'%s' has modifiers (%s); the parts are cut from the mesh as authored - apply or remove them "
                         "first. %s" % (obj.name, ", ".join(m.name for m in obj.modifiers), tail))
    _closed_or_refuse(obj, tail)
    mpu = mm_per_unit()
    size, lo, hi = _size_mm(obj, mpu)
    usable = [v - 2.0 * margin for v in vol]
    counts = [max(1, int(math.ceil(size[k] / usable[k] - 1e-9))) for k in range(3)]
    if counts == [1, 1, 1]:
        return {"object": obj.name, "sizeMm": _r(size, 3), "buildVolumeMm": _r(vol, 3), "cuts": [], "parts": [],
                "allFit": True, "mmPerUnit": round(mpu, 6),
                "note": "the model already fits the build volume less the margin - nothing was cut"}
    if counts[0] * counts[1] * counts[2] > 64:
        raise MifOpError("the model would be cut into %d parts (%s per axis), over 64 - check the units (mmPerUnit %g) "
                         "or scale it with print_scale. %s" % (counts[0] * counts[1] * counts[2], counts, mpu, tail))
    planes = []
    for k in range(3):
        for i in range(1, counts[k]):
            planes.append((k, lo[k] + (hi[k] - lo[k]) * i / counts[k]))
    if coll_name:
        coll = bpy.data.collections[coll_name]
    else:
        coll = bpy.data.collections.new("%s_parts" % obj.name)
        bpy.context.scene.collection.children.link(coll)
    src = world_bmesh(obj)
    parts = []
    try:
        for i in range(counts[0]):
            for j in range(counts[1]):
                for kk in range(counts[2]):
                    idx = (i, j, kk)
                    bm = src.copy()
                    try:
                        for k in range(3):
                            n = counts[k]
                            if n == 1:
                                continue
                            step = (hi[k] - lo[k]) / n
                            a = lo[k] + step * idx[k]
                            b = a + step
                            axis = Vector(_AXES["XYZ"[k]])
                            if idx[k] > 0:
                                _bisect_keep(bm, axis * a, -axis)
                            if idx[k] < n - 1:
                                _bisect_keep(bm, axis * b, axis)
                        if not len(bm.faces):
                            continue
                        bm.normal_update()
                        me = bpy.data.meshes.new("%s_part_%d_%d_%d" % (obj.name, i, j, kk))
                        bm.to_mesh(me)
                    finally:
                        bm.free()
                    po = bpy.data.objects.new(me.name, me)
                    coll.objects.link(po)
                    for slot_mat in obj.data.materials:
                        me.materials.append(slot_mat)
                    parts.append({"obj": po, "cell": idx})
    finally:
        src.free()
    pins = []
    pin_objs = []
    if pin_spec is not None:
        r = pin_spec["d"] * 0.5 / mpu
        half = pin_spec["l"] * 0.5 / mpu
        clr = pin_spec["c"] / mpu
        by_cell = {p["cell"]: p["obj"] for p in parts}
        tol = 1e-5 * max(hi[k] - lo[k] for k in range(3))
        for k, at in planes:
            axis = Vector(_AXES["XYZ"[k]])
            co = axis * at
            step = (hi[k] - lo[k]) / counts[k]
            below_index = int(round((at - lo[k]) / step)) - 1
            for cell, a_obj in list(by_cell.items()):
                if cell[k] != below_index:
                    continue
                other = list(cell)
                other[k] += 1
                b_obj = by_cell.get(tuple(other))
                if b_obj is None:
                    continue
                bm = bmesh.new()
                try:
                    bm.from_mesh(a_obj.data)
                    bm.normal_update()
                    samples = _cap_points(bm, co, axis, tol)
                finally:
                    bm.free()
                need = bore_circumradius(r + clr, _PIN_SEGMENTS) + 1.0 / mpu   # 1 mm of wall round the hole, a design choice
                samples = [s for s in samples if s[1] >= need]
                picked = []
                for p, dist in sorted(samples, key=lambda s: -s[1]):
                    if len(picked) >= pin_spec["n"]:
                        break
                    if all((p - q).length >= 4.0 * r for q in picked):
                        picked.append(p)
                for p in picked:
                    hole_r = bore_circumradius(r + clr, _PIN_SEGMENTS)
                    hole_a = _cylinder("_mif_pinhole", p - axis * (half + clr), p + axis * 1e-4, hole_r, _PIN_SEGMENTS)
                    hole_b = _cylinder("_mif_pinhole", p - axis * 1e-4, p + axis * (half + clr), hole_r, _PIN_SEGMENTS)
                    try:
                        for o, cut in ((a_obj, hole_a), (b_obj, hole_b)):
                            me = boolean_into(o.data, o.matrix_world, [cut], "DIFFERENCE")
                            _swap_mesh(o, me)
                    finally:
                        _drop([hole_a, hole_b])
                    pin = _cylinder("%s_pin" % obj.name, p - axis * half, p + axis * half, r, _PIN_SEGMENTS)
                    for c in list(pin.users_collection):
                        c.objects.unlink(pin)
                    coll.objects.link(pin)
                    pin_objs.append(pin)
                    pins.append({"name": pin.name, "centerMm": _r(p * mpu), "axis": "XYZ"[k],
                                 "parts": [a_obj.name, b_obj.name], "diameterMm": pin_spec["d"],
                                 "lengthMm": pin_spec["l"], "_p": p.copy(), "_axis": axis.copy(), "_objs": (a_obj, b_obj),
                                 "_pin": pin})
    if keep:
        obj.hide_set(True)
        obj.hide_render = True
    bpy.context.view_layer.update()
    fit_out = None
    if pin_spec is not None:
        # READ BACK, NOT ECHOED: each hole's radius is its narrowest, the nearest face plane to the pin's axis inside
        # the hole's depth (the cut face's other edges stay 1 mm or more beyond the hole); the pin's is its widest, the
        # farthest vertex of the pin object - so the clearance is the tightest a turned pin meets
        worst = None
        for row in pins:
            p, axis, (a_obj, b_obj), pin = row.pop("_p"), row.pop("_axis"), row.pop("_objs"), row.pop("_pin")
            reach = (pin_spec["l"] * 0.5 + pin_spec["c"]) / mpu + 1e-6
            rmax = (pin_spec["d"] * 0.5 + pin_spec["c"] + 0.5) / mpu
            ha = bore_inradius(a_obj, p, axis, -reach, 0.0, rmax)
            hb = bore_inradius(b_obj, p, axis, 0.0, reach, rmax)
            rp = pin_circumradius(pin, p, axis, -reach, reach, rmax)
            depth_a = _hole_depth(a_obj, p, -axis, reach, rmax)
            hole = None if ha is None or hb is None else min(ha, hb)
            row["holeDiameterMm"] = None if hole is None else round(hole * 2.0 * mpu, 4)
            row["holeDepthMm"] = None if depth_a is None else round(depth_a * mpu, 4)
            row["pinDiameterMm"] = None if rp is None else round(rp * 2.0 * mpu, 4)
            clr = None if hole is None or rp is None else (hole - rp) * mpu
            row["clearanceDiameterMm"] = None if clr is None else round(clr * 2.0, 4)
            if clr is not None and (worst is None or clr < worst):
                worst = clr
        fit_out = fit_report(pin_spec["fit"], pin_spec["c"], worst,
                             {"where": "dowel pin holes: hole diameter less pin diameter, the tightest of every hole"})
    rows = []
    for p in parts:
        rep = _mesh_report(p["obj"], mpu)
        fits = all(rep["sizeMm"][k] <= vol[k] + 1e-6 for k in range(3))
        rows.append({"name": p["obj"].name, "cell": list(p["cell"]), "sizeMm": rep["sizeMm"], "fits": fits,
                     "watertight": rep["watertight"], "faces": rep["faces"], "volumeMm3": rep["volumeMm3"]})
    return {"object": obj.name, "sizeMm": _r(size, 3), "buildVolumeMm": _r(vol, 3), "marginMm": margin,
            "mmPerUnit": round(mpu, 6), "counts": counts, "collection": coll.name,
            "cuts": [{"axis": "XYZ"[k], "atMm": round(at * mpu, 4)} for k, at in planes],
            "parts": rows, "partCount": len(rows), "allFit": all(r["fits"] for r in rows),
            "allWatertight": all(r["watertight"] for r in rows), "pins": pins, "pinCount": len(pins),
            "original": {"kept": keep, "hidden": keep}, "fit": fit_out,
            "pinNote": (None if pin_spec is None else
                        "dowel pins print separately; each hole is the pin's diameter plus the fit's diametral "
                        "clearance, and half the pin's length plus the per-side clearance deep, so the pin seats with "
                        "the clearance at its end")}


# ------------------------------------------------------------------------------------------------------- mounts

PRINT_MOUNTS_PARAMS = ("object", "name", "posts")
_POST_KEYS = ("atMm", "direction", "outerMm", "holeMm", "lengthMm", "holeDepthMm", "embedMm")


def op_print_mounts(params):
    """Screw posts at measured positions inside a shell - an RC car body's mounting posts, an enclosure's bosses.

    params:
      object (str)     required, a closed mesh (a shell: print_shell, or a modelled body with thickness)
      posts [{atMm, direction, outerMm, holeMm, lengthMm, holeDepthMm, embedMm}]   each post starts at atMm ([x, y, z]
                       mm from the world origin - where the chassis meets it) and runs along direction (default "+Z")
                       until it meets the shell, embedMm (default 1) into the wall; lengthMm fixes the length instead.
                       outerMm the post's diameter (default 6), holeMm the screw hole's (default 2.5, a pilot for an
                       M3 self-tapper), holeDepthMm how deep from the post's start (default the post's length less 1 mm)
    replies posts [{atMm, lengthMm, hitMm (the distance to the shell, or null with lengthMm), outerMm, holeMm}], before
    and after (watertight, volumeMm3).
    """
    reject_unknown(params, PRINT_MOUNTS_PARAMS, "print_mounts")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    raw = params.get("posts")
    if not isinstance(raw, list) or not raw:
        raise MifOpError("posts is a list of {atMm, direction, outerMm, holeMm, lengthMm, holeDepthMm, embedMm}. %s"
                         % tail)
    if len(raw) > 64:
        raise MifOpError("at most 64 posts in one call, not %d. %s" % (len(raw), tail))
    if obj.modifiers:
        raise MifOpError("'%s' has modifiers (%s) - apply or remove them first. %s"
                         % (obj.name, ", ".join(m.name for m in obj.modifiers), tail))
    _closed_or_refuse(obj, tail)
    mpu = mm_per_unit()
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    bm = world_bmesh(obj)
    try:
        tree = BVHTree.FromBMesh(bm)
    except Exception:
        bm.free()
        raise
    plan = []
    try:
        for i, p in enumerate(raw):
            if not isinstance(p, dict):
                raise MifOpError("posts[%d] is an object, not %r. %s" % (i, p, tail))
            _sub_keys(p, _POST_KEYS, "print_mounts posts[%d]" % i, tail)
            at = _mm_point(p.get("atMm"), "posts[%d].atMm" % i, mpu, tail)
            d = parse_direction(p.get("direction"), "posts[%d].direction" % i, tail)
            outer = _positive_mm(p, "outerMm", 6.0, tail)
            hole = _positive_mm(p, "holeMm", 2.5, tail)
            if hole >= outer - 0.8:
                raise MifOpError("posts[%d]: a %g mm hole in a %g mm post leaves under 0.4 mm of wall. %s"
                                 % (i, hole, outer, tail))
            embed = take_float(p, "embedMm", default=1.0)
            if not 0.0 <= embed <= 100.0:
                raise MifOpError("posts[%d].embedMm is 0 to 100, not %r. %s" % (i, embed, tail))
            fixed = _positive_mm(p, "lengthMm", None, tail)
            hit = None
            if fixed is None:
                loc, _n, _idx, dist = tree.ray_cast(at + d * 1e-6, d)
                if loc is None:
                    raise MifOpError("posts[%d] at %s mm along %s meets no surface of '%s' - give lengthMm, or a "
                                     "start under the shell. %s" % (i, _r(at * mpu), _r(d, 3), obj.name, tail))
                hit = dist * mpu
                length = hit + embed
            else:
                length = fixed
            depth = _positive_mm(p, "holeDepthMm", max(0.5, length - 1.0), tail)
            if depth > length:
                raise MifOpError("posts[%d].holeDepthMm %g is longer than the post (%g mm). %s" % (i, depth, length, tail))
            plan.append({"at": at, "d": d, "outer": outer, "hole": hole, "length": length, "hit": hit, "depth": depth})
    finally:
        bm.free()
    before = _mesh_report(obj, mpu)
    bodies, bores = [], []
    try:
        for pl in plan:
            bodies.append(_cylinder("_mif_post", pl["at"], pl["at"] + pl["d"] * (pl["length"] / mpu),
                                    pl["outer"] * 0.5 / mpu))
            bores.append(_cylinder("_mif_bore", pl["at"] - pl["d"] * (0.5 / mpu), pl["at"] + pl["d"] * (pl["depth"] / mpu),
                                   pl["hole"] * 0.5 / mpu, segments=24))
        me = boolean_into(obj.data, obj.matrix_world, bodies, "UNION")
        _swap_mesh(obj, me)
        me = boolean_into(obj.data, obj.matrix_world, bores, "DIFFERENCE")
        _swap_mesh(obj, me)
    finally:
        _drop(bodies + bores)
    bpy.context.view_layer.update()
    after = _mesh_report(obj, mpu)
    return {"object": obj.name, "mmPerUnit": round(mpu, 6), "before": before, "after": after,
            "posts": [{"atMm": _r(pl["at"] * mpu), "direction": _r(pl["d"], 4), "lengthMm": round(pl["length"], 4),
                       "hitMm": round(pl["hit"], 4) if pl["hit"] is not None else None, "outerMm": pl["outer"],
                       "holeMm": pl["hole"], "holeDepthMm": round(pl["depth"], 4)} for pl in plan],
            "postCount": len(plan)}


# ------------------------------------------------------------------------------------------------------ openings

PRINT_OPENINGS_PARAMS = ("object", "name", "cutter", "plane", "fit", "gapMm", "partName", "hinge", "keepCutter",
                         # a cut along an edge loop drawn on the surface (2026-12-02)
                         "loop")
_LOOP_KEYS = ("edges", "seam", "vertexGroup", "partFace", "depthMm")
# DEFAULT FIT slide: a hinge must turn and a lid must come off, so the opening's seam and the hinge's pin both default to
# the smallest fit that moves. press is refused on a hinge (it cannot turn); on a lid with no hinge it makes a push-on lid.
OPENINGS_DEFAULT_FIT = "slide"
_HINGE_MIN_CLR = 0.05               # per side; under it a printed pin fuses to its bore (design choice, not measured)
_PLANE_KEYS = ("pointMm", "normal")
_HINGE_KEYS = ("fromMm", "toMm", "pinMm", "clearanceMm", "knuckles", "knuckleMm", "style")
_PRINT_IN_PLACE_NOTE = ("print_in_place prints the pin inside its bore in one piece; the fit presets are for parts "
                        "printed apart, and a printed-in-place hinge may need loose or a larger clearanceMm to come "
                        "free - not yet measured")


def _offset_copy(src_obj, dist_bu, name):
    """A copy of a closed cutter with every FACE moved along its normal by dist (world units; negative shrinks).

    Each vertex moves along its normal by dist x its shell factor, the even-thickness rule: a box corner's vertex normal
    is the diagonal, and moved by dist alone its three faces moved only dist / sqrt(3) - a 0.3 mm seam cut 0.17 mm."""
    bm = world_bmesh(src_obj)
    try:
        bm.normal_update()
        moves = [(v, v.normal * (dist_bu * v.calc_shell_factor())) for v in bm.verts]
        for v, m in moves:
            v.co += m
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
    finally:
        bm.free()
    return _temp_object(name, me)


def _half_space(lo, hi, point, normal, offset):
    """A box covering the model's bounds (with room) on the +normal side of the plane through point, moved by offset."""
    span = max(hi[k] - lo[k] for k in range(3)) * 4.0 + 1.0
    me = bpy.data.meshes.new("_mif_half")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(me)
    finally:
        bm.free()
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(normal).to_matrix().to_4x4()
    ctr = point + normal * (offset + span * 0.5)
    return _temp_object("_mif_half", me, Matrix.Translation(ctr) @ rot @ Matrix.Diagonal((span, span, span, 1.0)))


def _overlaps(obj_a, obj_b, skip_axis=None, skip_r=0.0):
    """Face pairs of two objects that intersect (BVH overlap), ignoring faces within skip_r of the hinge axis."""
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    ba, bb = world_bmesh(obj_a), world_bmesh(obj_b)
    try:
        ta, tb = BVHTree.FromBMesh(ba), BVHTree.FromBMesh(bb)
        pairs = ta.overlap(tb)
        if skip_axis is None:
            return len(pairs)
        p0, u = skip_axis

        def near(f):
            c = f.calc_center_median() - p0
            return (c - u * c.dot(u)).length <= skip_r
        return sum(1 for i, j in pairs if not (near(ba.faces[i]) or near(bb.faces[j])))
    finally:
        ba.free()
        bb.free()


def _swing(door, body, p0, u, skip_r, step=5.0, limit=180.0):
    """How far the door turns each way about the axis before it meets the body (degrees, to the last clear step)."""
    base = door.matrix_world.copy()
    out = []
    try:
        for sign in (1.0, -1.0):
            reached = 0.0
            a = step
            while a <= limit + 1e-9:
                rot = Matrix.Translation(p0) @ Matrix.Rotation(math.radians(a * sign), 4, u) @ Matrix.Translation(-p0)
                door.matrix_world = rot @ base
                bpy.context.view_layer.update()
                if _overlaps(door, body, (p0, u), skip_r):
                    break
                reached = a
                a += step
            out.append(reached * sign)
    finally:
        door.matrix_world = base
        bpy.context.view_layer.update()
    return out


def _seam_gap(part, body, skip=None):
    """The gap between part and body: the nearest any part vertex comes to the body's surface (world units), leaving out
    vertices within skip's radius of the hinge axis (skip = (p0, u, radius)). None when no vertex qualifies."""
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    bb = world_bmesh(body)
    try:
        tree = BVHTree.FromBMesh(bb)
    finally:
        bb.free()
    mw = part.matrix_world
    best = None
    for v in part.data.vertices:
        w = mw @ v.co
        if skip is not None:
            d = w - skip[0]
            if (d - skip[1] * d.dot(skip[1])).length <= skip[2]:
                continue
        hit = tree.find_nearest(w)
        if hit[0] is None:
            continue
        if best is None or hit[3] < best:
            best = hit[3]
    return best


def _loop_edges(obj, bm, loop, tail):
    """The edge indices a loop {edges | seam | vertexGroup} names on obj's mesh, and which of the three named them."""
    given = [k for k in ("edges", "seam", "vertexGroup") if loop.get(k) not in (None, False)]
    if len(given) != 1:
        raise MifOpError("loop names its edges ONE way: edges [indices], seam true (the edges marked seam) or "
                         "vertexGroup (the edges whose two vertices are both in it) - got %s. %s"
                         % (given or "none", tail))
    src = given[0]
    if src == "edges":
        raw = loop["edges"]
        if not isinstance(raw, (list, tuple)) or not raw:
            raise MifOpError("loop.edges is a list of edge indices, not %r. %s" % (raw, tail))
        n = len(bm.edges)
        out = set()
        for i in raw:
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n:
                raise MifOpError("loop.edges: %r is not an edge index of '%s' (0 to %d). %s" % (i, obj.name, n - 1, tail))
            out.add(i)
        return out, src
    if src == "seam":
        if loop["seam"] is not True:
            raise MifOpError("loop.seam is true or left out, not %r. %s" % (loop["seam"], tail))
        return {e.index for e in bm.edges if e.seam}, src
    gname = loop["vertexGroup"]
    vg = obj.vertex_groups.get(gname) if isinstance(gname, str) else None
    if vg is None:
        raise MifOpError("loop.vertexGroup '%s' is not a vertex group of '%s' (it has: %s). %s"
                         % (gname, obj.name, ", ".join(g.name for g in obj.vertex_groups) or "none", tail))
    inside = {v.index for v in obj.data.vertices if any(g.group == vg.index and g.weight > 0.0 for g in v.groups)}
    return {e.index for e in bm.edges if e.verts[0].index in inside and e.verts[1].index in inside}, src


def _cutter_from_loop(obj, loop, gap_mm, mpu, tail):
    """A closed slab over the surface region a loop of edges bounds, through the shell: (temporary object, report).

    The faces are split into regions along the loop's edges (a flood fill that never crosses one). The part's region is
    the one holding loop.partFace, else the smallest by area of the regions the loop touches - a door is smaller than
    the body around it. The slab is that region moved out along its vertex normals by a margin and in by the depth, its
    walls standing on the loop along the surface normal, so the seam the cutter's offset copies cut follows the drawn
    line. The depth is loop.depthMm, else MEASURED: a ray from every region face inward along its normal, the farthest
    first hit - the wall's thickness on a hollow shell, the whole model's depth on a solid one."""
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    bm = world_bmesh(obj)
    try:
        bm.faces.ensure_lookup_table()
        loop_set, src = _loop_edges(obj, bm, loop, tail)
        if not loop_set:
            raise MifOpError("loop.%s names no edge of '%s'. %s" % (src, obj.name, tail))
        region_of = {}
        regions = []
        for f in bm.faces:
            if f.index in region_of:
                continue
            rid = len(regions)
            stack, faces = [f], []
            region_of[f.index] = rid
            while stack:
                g = stack.pop()
                faces.append(g)
                for e in g.edges:
                    if e.index in loop_set:
                        continue
                    for h in e.link_faces:
                        if h.index not in region_of:
                            region_of[h.index] = rid
                            stack.append(h)
            regions.append(faces)
        touching = sorted({region_of[f.index] for i in loop_set for f in bm.edges[i].link_faces})
        ends = sum(1 for v in {v for i in loop_set for v in bm.edges[i].verts}
                   if sum(1 for e in v.link_edges if e.index in loop_set) % 2)
        # A LOOP THAT DOES NOT CLOSE leaves both sides of every edge in one region: nothing is bounded.
        bounded = [r for r in touching
                   if any(len([h for h in bm.edges[i].link_faces if region_of[h.index] == r]) == 1 for i in loop_set)]
        if len(bounded) < 2:
            raise MifOpError("the loop's %d edge(s) bound no region of '%s' - the faces on both sides of it stay joined "
                             "(%d loop end(s) left open). Name a closed loop. %s" % (len(loop_set), obj.name, ends, tail))
        pf = loop.get("partFace")
        if pf is not None:
            if isinstance(pf, bool) or not isinstance(pf, int) or not 0 <= pf < len(bm.faces):
                raise MifOpError("loop.partFace is a face index of '%s' (0 to %d), not %r. %s"
                                 % (obj.name, len(bm.faces) - 1, pf, tail))
            rid = region_of[pf]
            if rid not in bounded:
                raise MifOpError("loop.partFace %d lies in no region the loop bounds. %s" % (pf, tail))
        else:
            rid = min(bounded, key=lambda r: sum(f.calc_area() for f in regions[r]))
        part_faces = regions[rid]
        depth_explicit = loop.get("depthMm")
        hits = []
        if depth_explicit is not None:
            if isinstance(depth_explicit, bool) or not isinstance(depth_explicit, (int, float)) \
                    or not 0.0 < float(depth_explicit) <= 1e6:
                raise MifOpError("loop.depthMm is a positive number of mm, not %r. %s" % (depth_explicit, tail))
            depth = float(depth_explicit) / mpu
            basis = "loop.depthMm"
        else:
            tree = BVHTree.FromBMesh(bm)
            eps = 1e-6 * max(1.0, max((v.co.length for v in bm.verts), default=1.0))
            for f in part_faces:
                n = f.normal
                if n.length < 0.5:
                    continue
                hit = tree.ray_cast(f.calc_center_median() - n * eps, -n)
                if hit[0] is not None:
                    hits.append(hit[3] + eps)
            if not hits:
                raise MifOpError("no ray from the loop's region went into '%s' - give loop.depthMm. %s" % (obj.name, tail))
            depth = max(hits)
            basis = "measured: the farthest first hit of a ray from each region face inward along its normal"
        margin = max(1.0, 2.0 * gap_mm) / mpu
        vnorm = {}
        for f in part_faces:
            for v in f.verts:
                vnorm[v.index] = vnorm.get(v.index, Vector()) + f.normal * f.calc_area()
        cb = bmesh.new()
        top, bot = {}, {}
        for vi, n in vnorm.items():
            n = n.normalized() if n.length > 0.0 else Vector((0.0, 0.0, 1.0))
            co = bm.verts[vi].co
            top[vi] = cb.verts.new(co + n * margin)
            bot[vi] = cb.verts.new(co - n * (depth + margin))
        in_part = {f.index for f in part_faces}
        for f in part_faces:
            ids = [v.index for v in f.verts]
            cb.faces.new([top[i] for i in ids])
            cb.faces.new([bot[i] for i in reversed(ids)])
            for lp in f.loops:
                e = lp.edge
                if any(h.index in in_part for h in e.link_faces if h is not f):
                    continue
                a, b = lp.vert.index, lp.link_loop_next.vert.index
                cb.faces.new([top[b], top[a], bot[a], bot[b]])
        bmesh.ops.recalc_face_normals(cb, faces=list(cb.faces))
        me = bpy.data.meshes.new("_mif_loop_cutter")
        cb.to_mesh(me)
        cb.free()
        report = {"source": src, "edges": len(loop_set), "openEnds": ends, "regions": len(bounded),
                  "partFaces": len(part_faces), "partFaceChosen": "loop.partFace" if pf is not None
                  else "the smallest region the loop bounds", "depthMm": round(depth * mpu, 4), "depthBasis": basis}
        if hits:
            report["depthRangeMm"] = [round(min(hits) * mpu, 4), round(max(hits) * mpu, 4)]
        return _temp_object("_mif_loop_cutter", me), report
    finally:
        bm.free()


def op_print_openings(params):
    """Split a body into an opening part (a door, hood, trunk, lid) and the body, with a gap and an optional pin hinge.

    ALONG A DRAWN LINE (2026-12-02; FOUND 2026-11-29 building this op: a car body's door is drawn as a panel line on the
    surface, and the opening needed a closed cutter mesh around it or a plane): loop {edges | seam | vertexGroup,
    partFace, depthMm} names the line - edge indices, the edges marked seam, or the edges whose two vertices are in a
    vertex group - and the cutter is built from it (_cutter_from_loop): the faces the loop bounds, the smallest region
    unless partFace picks one, made into a slab through the shell's thickness (measured by rays, or depthMm), walls on
    the loop along the surface normal. The same gap and hinge then apply as for a cutter mesh. The reply's loop block
    says which edges, the region, and the depth with its basis. A loop that bounds nothing is refused with its open ends.

    params:
      object (str)        required, a closed mesh
      cutter (str)        a closed mesh object covering the part to open: part = body inside it, body = the rest.
                          Or plane {pointMm, normal}: the part is the side the normal points to. Or loop {edges, seam,
                          vertexGroup, partFace, depthMm}: the line drawn on the surface round the part
      fit (str)           press, slide (default: a hinge turns, a lid comes off) or loose - DIAMETRAL clearance 0.0,
                          0.2, 0.4 mm for FDM PLA (press measured, slide and loose design starting points), used for
                          the seam and for the hinge's pin. Converted to per side (half): the seam gap and the gap
                          round the pin. press is refused with a hinge
      gapMm (float)       overrides the fit for the seam: the gap between the part's face and the body's, PER SIDE
                          (across a plug lid the clearance on the width is 2 x gapMm); each side of the cut gives half
      partName (str)      the new part's name, default '<object>_Opening'
      hinge {fromMm, toMm, pinMm, clearanceMm, knuckles, knuckleMm, style}   a pin hinge along the axis fromMm -> toMm
                          (mm from the world origin): knuckles (default 3) alternate body, part, body; pinMm the pin's
                          diameter (default 2), clearanceMm overrides the fit for the hinge: PER SIDE, round the pin
                          (the bore is the pin's diameter plus 2 x clearanceMm) and between knuckles, 0.05 to 3,
                          knuckleMm the knuckle's diameter (default pin + 2.4 mm wall + 2 x clearance), style
                          print_in_place (default: the pin is part of the body's knuckles, the part's knuckles are
                          bored round it) or pin (every knuckle bored; a separate pin object to push through)
      keepCutter (bool)   default true: the cutter object is left as it was
    replies part and body (watertight, volumeMm3, faces), gapMm, fit {seam, hinge}: each the fit used, its basis, and
    the clearance on the diameter and per side READ OFF THE BUILT MESH (the seam: the nearest part vertex to the body,
    away from the hinge; the hinge: the bore's radius less the pin's), hinge (axis, knuckles with owner and span, pin), swing
    [opens one way, the other] in degrees - turned in 5 degree steps about the hinge axis until the part meets the
    body (knuckles excepted) - and the swing is measured only with a hinge.
    """
    reject_unknown(params, PRINT_OPENINGS_PARAMS, "print_openings")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    cutter_name = take(params, "cutter", default=None, kind=str)
    plane = params.get("plane")
    loop = params.get("loop")
    if sum(x is not None for x in (cutter_name, plane, loop)) != 1:
        raise MifOpError("give cutter (a closed mesh over the opening), plane {pointMm, normal} or loop {edges | seam | "
                         "vertexGroup} (a line drawn on the surface), one of them. %s" % tail)
    if loop is not None:
        if not isinstance(loop, dict):
            raise MifOpError("loop is {edges | seam | vertexGroup, partFace, depthMm}, not %r. %s" % (loop, tail))
        _sub_keys(loop, _LOOP_KEYS, "print_openings loop", tail)
    fit = take_fit(params, "", tail)
    gap_explicit = take_float(params, "gapMm", default=None)
    if gap_explicit is not None and not 0.0 <= gap_explicit <= 50.0:
        raise MifOpError("gapMm (per side) is 0 to 50, not %r. %s" % (gap_explicit, tail))
    seam_fit, gap = resolve_fit(fit, gap_explicit, OPENINGS_DEFAULT_FIT, "gapMm", tail)
    part_name = take(params, "partName", default="%s_Opening" % obj.name, kind=str)
    if not part_name.strip():
        raise MifOpError("partName is empty. %s" % tail)
    keep_cutter = take_bool(params, "keepCutter", default=True)
    mpu = mm_per_unit()
    if obj.modifiers:
        raise MifOpError("'%s' has modifiers (%s) - apply or remove them first. %s"
                         % (obj.name, ", ".join(m.name for m in obj.modifiers), tail))
    _closed_or_refuse(obj, tail)
    cutter = None
    if cutter_name is not None:
        cutter = get_object(cutter_name, want_mesh=True)
        if cutter == obj:
            raise MifOpError("the cutter is the object itself. %s" % tail)
        _closed_or_refuse(cutter, tail)
    elif plane is not None:
        if not isinstance(plane, dict):
            raise MifOpError("plane is {pointMm, normal}, not %r. %s" % (plane, tail))
        _sub_keys(plane, _PLANE_KEYS, "print_openings plane", tail)
        ppoint = _mm_point(plane.get("pointMm"), "plane.pointMm", mpu, tail)
        pnorm = parse_direction(plane.get("normal"), "plane.normal", tail)
    hinge = params.get("hinge")
    hs = None
    if hinge is not None:
        if not isinstance(hinge, dict):
            raise MifOpError("hinge is {fromMm, toMm, pinMm, clearanceMm, knuckles, knuckleMm, style}. %s" % tail)
        _sub_keys(hinge, _HINGE_KEYS, "print_openings hinge", tail)
        h0 = _mm_point(hinge.get("fromMm"), "hinge.fromMm", mpu, tail)
        h1 = _mm_point(hinge.get("toMm"), "hinge.toMm", mpu, tail)
        if (h1 - h0).length * mpu < 2.0:
            raise MifOpError("the hinge axis is under 2 mm long. %s" % tail)
        pin = _positive_mm(hinge, "pinMm", 2.0, tail)
        clr_explicit = take_float(hinge, "clearanceMm", default=None)
        if clr_explicit is not None and not _HINGE_MIN_CLR <= clr_explicit <= 3.0:
            raise MifOpError("hinge.clearanceMm (per side) is %g to 3, not %r. %s" % (_HINGE_MIN_CLR, clr_explicit, tail))
        hinge_fit, clr = resolve_fit(fit, clr_explicit, OPENINGS_DEFAULT_FIT, "hinge.clearanceMm", tail)
        if clr < _HINGE_MIN_CLR:
            raise MifOpError("fit %s leaves the hinge pin %g mm per side - a hinge must turn: use slide or loose, or "
                             "hinge.clearanceMm %g or more. %s" % (hinge_fit, clr, _HINGE_MIN_CLR, tail))
        knuckles = take_int(hinge, "knuckles", default=3)
        if not 2 <= knuckles <= 15:
            raise MifOpError("hinge.knuckles is 2 to 15, not %r. %s" % (knuckles, tail))
        kdia = _positive_mm(hinge, "knuckleMm", pin + 2.4 + 2.0 * clr, tail)
        if kdia <= pin + 2.0 * clr + 0.8:
            raise MifOpError("hinge.knuckleMm %g leaves under 0.4 mm round a %g mm pin with %g mm clearance. %s"
                             % (kdia, pin, clr, tail))
        style = str(hinge.get("style", "print_in_place")).lower()
        if style not in ("print_in_place", "pin"):
            raise MifOpError("hinge.style is print_in_place or pin, not %r. %s" % (hinge.get("style"), tail))
        seg = (h1 - h0).length * mpu / knuckles
        if seg <= 2.0 * clr + 0.8:
            raise MifOpError("%d knuckles on a %g mm axis are %g mm each - too short for %g mm gaps. %s"
                             % (knuckles, (h1 - h0).length * mpu, seg, clr, tail))
        hs = {"p0": h0, "p1": h1, "pin": pin, "clr": clr, "n": knuckles, "kd": kdia, "style": style, "fit": hinge_fit}
    if bpy.data.objects.get(part_name) is not None:
        raise MifOpError("an object named '%s' exists - give partName. %s" % (part_name, tail))
    before = _mesh_report(obj, mpu)
    half = gap * 0.5 / mpu
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    lo, hi = _bounds(pts)
    temps = []
    loop_report = None
    try:
        if loop is not None:
            made, loop_report = _cutter_from_loop(obj, loop, gap, mpu, tail)
            temps.append(made)
            _closed_or_refuse(made, "The slab built from the loop is not closed - the region it bounds touches itself "
                                    "at a vertex; name a simpler loop or use a cutter mesh. %s" % tail)
            inner = _offset_copy(made, -half, "_mif_cut_in")
            outer = _offset_copy(made, half, "_mif_cut_out")
        elif cutter is not None:
            inner = _offset_copy(cutter, -half, "_mif_cut_in")
            outer = _offset_copy(cutter, half, "_mif_cut_out")
        else:
            inner = _half_space(lo, hi, ppoint, pnorm, half)
            outer = _half_space(lo, hi, ppoint, pnorm, -half)
        temps += [inner, outer]
        part_mesh = boolean_into(obj.data, obj.matrix_world, [inner], "INTERSECT")
        body_mesh = boolean_into(obj.data, obj.matrix_world, [outer], "DIFFERENCE")
    finally:
        _drop(temps)
    if not len(part_mesh.polygons):
        bpy.data.meshes.remove(part_mesh)
        bpy.data.meshes.remove(body_mesh)
        raise MifOpError("the cutter or plane holds none of '%s' - nothing to open. %s" % (obj.name, tail))
    _swap_mesh(obj, body_mesh)
    part_mesh.name = part_name
    part = bpy.data.objects.new(part_name, part_mesh)
    part.matrix_world = obj.matrix_world.copy()
    for c in obj.users_collection:
        c.objects.link(part)
    hinge_out = None
    hinge_fit_out = None
    swing = None
    if hs is not None:
        u = (hs["p1"] - hs["p0"]).normalized()
        total = (hs["p1"] - hs["p0"]).length
        clr_bu = hs["clr"] / mpu
        rk = hs["kd"] * 0.5 / mpu
        rp = hs["pin"] * 0.5 / mpu
        seg = total / hs["n"]
        rows = []
        add_body, add_part, cut_body, cut_part = [], [], [], []
        try:
            for i in range(hs["n"]):
                a = hs["p0"] + u * (seg * i + (clr_bu * 0.5 if i else 0.0))
                b = hs["p0"] + u * (seg * (i + 1) - (clr_bu * 0.5 if i < hs["n"] - 1 else 0.0))
                owner = "body" if i % 2 == 0 else "part"
                knuckle = _cylinder("_mif_knuckle", a, b, rk)
                room = _cylinder("_mif_room", a - u * clr_bu, b + u * clr_bu, bore_circumradius(rk + clr_bu, 32))
                (add_body if owner == "body" else add_part).append(knuckle)
                (cut_part if owner == "body" else cut_body).append(room)
                rows.append({"owner": owner, "fromMm": _r(a * mpu), "toMm": _r(b * mpu)})
            bore_r = bore_circumradius(rp + clr_bu, _HINGE_SEGMENTS)
            if hs["style"] == "print_in_place":
                cut_part.append(_cylinder("_mif_bore", hs["p0"] - u * clr_bu, hs["p1"] + u * clr_bu, bore_r, _HINGE_SEGMENTS))
                add_body_after = [_cylinder("_mif_pin", hs["p0"], hs["p1"], rp, _HINGE_SEGMENTS)]
                cut_body_after = []
            else:
                cut_part.append(_cylinder("_mif_bore", hs["p0"] - u * clr_bu, hs["p1"] + u * clr_bu, bore_r, _HINGE_SEGMENTS))
                cut_body_after = [_cylinder("_mif_bore", hs["p0"] - u * clr_bu, hs["p1"] + u * clr_bu, bore_r, _HINGE_SEGMENTS)]
                add_body_after = []
            # body: room for the part's knuckles cut first, then its own knuckles added, then pin or bore
            for o, adds, cuts, adds2, cuts2 in ((obj, add_body, cut_body, add_body_after, cut_body_after),
                                                (part, add_part, cut_part, [], [])):
                if cuts:
                    _swap_mesh(o, boolean_into(o.data, o.matrix_world, cuts, "DIFFERENCE"))
                if adds:
                    _swap_mesh(o, boolean_into(o.data, o.matrix_world, adds, "UNION"))
                if adds2:
                    _swap_mesh(o, boolean_into(o.data, o.matrix_world, adds2, "UNION"))
                if cuts2:
                    _swap_mesh(o, boolean_into(o.data, o.matrix_world, cuts2, "DIFFERENCE"))
            # the part's knuckles were added after its bore cut: bore them now
            bore_again = [_cylinder("_mif_bore", hs["p0"] - u * clr_bu, hs["p1"] + u * clr_bu, bore_r, _HINGE_SEGMENTS)]
            try:
                _swap_mesh(part, boolean_into(part.data, part.matrix_world, bore_again, "DIFFERENCE"))
            finally:
                _drop(bore_again)
        finally:
            _drop(add_body + add_part + cut_body + cut_part + add_body_after + cut_body_after)
        pin_obj = None
        if hs["style"] == "pin":
            pin_obj = _cylinder("%s_HingePin" % obj.name, hs["p0"] - u * clr_bu, hs["p1"] + u * clr_bu, rp,
                                _HINGE_SEGMENTS)
            for c in list(pin_obj.users_collection):
                c.objects.unlink(pin_obj)
            for c in obj.users_collection:
                c.objects.link(pin_obj)
        bpy.context.view_layer.update()
        swing = _swing(part, obj, hs["p0"], u, rk + 2.0 * clr_bu)
        # READ BACK: the bore is its narrowest (the nearest bore-wall plane to the axis, on every bored side), the pin
        # its widest (the farthest vertex of the body's own pin, or of the pin object); within the knuckle's radius less
        # 0.2 mm only the pin and bores lie round the axis. The body's pin is read inside the axis's ends, where its cap
        # merges with the end knuckle's face
        near_r = rk - 0.2 / mpu
        inset = 0.01 / mpu
        bored = [part] if hs["style"] == "print_in_place" else [part, obj]
        bores_m = [b for b in (bore_inradius(o, hs["p0"], u, 0.0, total, near_r) for o in bored) if b is not None]
        bore_m = min(bores_m) if len(bores_m) == len(bored) else None
        if hs["style"] == "print_in_place":
            pin_m = pin_circumradius(obj, hs["p0"], u, inset, total - inset, near_r)
        else:
            pin_m = pin_circumradius(pin_obj, hs["p0"], u, -clr_bu, total + clr_bu, near_r)
        hinge_clr = None if bore_m is None or pin_m is None else (bore_m - pin_m) * mpu
        hinge_fit_out = fit_report(hs["fit"], hs["clr"], hinge_clr, {
            "where": "hinge pin: bore diameter less pin diameter",
            "boreDiameterMm": None if bore_m is None else round(bore_m * 2.0 * mpu, 4),
            "pinDiameterMm": None if pin_m is None else round(pin_m * 2.0 * mpu, 4)})
        if hs["style"] == "print_in_place":
            hinge_fit_out["note"] = _PRINT_IN_PLACE_NOTE
        hinge_out = {"axisFromMm": _r(hs["p0"] * mpu), "axisToMm": _r(hs["p1"] * mpu), "style": hs["style"],
                     "pinMm": hs["pin"], "clearanceMm": hs["clr"], "knuckleMm": hs["kd"], "knuckles": rows,
                     "pinObject": pin_obj.name if pin_obj else None}
    if cutter is not None and not keep_cutter:
        _drop([cutter])
    bpy.context.view_layer.update()
    skip = None if hs is None else (hs["p0"], (hs["p1"] - hs["p0"]).normalized(), hs["kd"] * 0.5 / mpu + 2.0 * hs["clr"] / mpu)
    seam_m = _seam_gap(part, obj, skip)
    out = {"object": obj.name, "part": part.name, "gapMm": gap, "mmPerUnit": round(mpu, 6), "before": before,
           "body": _mesh_report(obj, mpu), "partReport": _mesh_report(part, mpu), "hinge": hinge_out,
           "fit": {"seam": fit_report(seam_fit, gap, None if seam_m is None else seam_m * mpu,
                                      {"where": "seam: the part's nearest vertex to the body, away from the hinge, per "
                                                "side; on the diameter is across a plug lid"}),
                   "hinge": hinge_fit_out if hs is not None else None},
           "swingDegrees": swing, "cutterKept": cutter is None or keep_cutter}
    if loop_report is not None:
        out["loop"] = loop_report
    if swing is not None:
        out["swingNote"] = ("turned in 5 degree steps about the hinge axis until the part met the body, the knuckles "
                            "aside: positive is the right-hand turn about fromMm -> toMm")
    return out


# ------------------------------------------------------------------------------------------------- moving parts

PRINT_MOTION_PARAMS = ("parts", "others", "fit", "clearanceMm", "carryChildren")
_MOTION_PART_KEYS = ("object", "pivot", "slide", "range", "steps")
_MOTION_PIVOT_KEYS = ("fromMm", "toMm", "skipRadiusMm")
_MOTION_SLIDE_KEYS = ("direction",)
# DEFAULT FIT slide: a moving part must move, so the smallest fit that moves is the one its gaps are held to (as
# print_openings). press is allowed here - a check, not a build - and then only contact fails.
MOTION_DEFAULT_FIT = "slide"
_MOTION_STEPS_DEFAULT = 25
_MOTION_STEPS_MAX = 721
_MOTION_PARTS_MAX = 32
_MOTION_GAP_EPS_MM = 1e-6          # a gap within a nanometre of the fit passes (float noise, not a tight part)


def _motion_geometry(obj, depsgraph):
    """(world vertex positions, polygon vertex lists) of obj's EVALUATED mesh at its evaluated world transform - what
    its modifiers, constraints and drivers make, which is what prints and what moves."""
    ev = obj.evaluated_get(depsgraph)
    mw = ev.matrix_world.copy()
    me = ev.to_mesh()
    try:
        verts = [mw @ v.co for v in me.vertices]
        polys = [tuple(p.vertices) for p in me.polygons]
    finally:
        ev.to_mesh_clear()
    return verts, polys


def _transform_record(obj):
    rot = {"QUATERNION": tuple(obj.rotation_quaternion), "AXIS_ANGLE": tuple(obj.rotation_axis_angle)}.get(
        obj.rotation_mode, tuple(obj.rotation_euler))
    return (tuple(obj.location), rot, obj.rotation_mode, tuple(obj.scale),
            tuple(tuple(r) for r in obj.matrix_world))


def _parse_motion_part(raw, i, mpu, tail):
    where = "parts[%d]" % i
    if not isinstance(raw, dict):
        raise MifOpError("%s is {object, pivot | slide, range, steps}, not %r. %s" % (where, raw, tail))
    _sub_keys(raw, _MOTION_PART_KEYS, "print_motion " + where, tail)
    name = take(raw, "object", required=True, kind=str)
    obj = get_object(name)
    pivot, slide = raw.get("pivot"), raw.get("slide")
    if (pivot is None) == (slide is None):
        raise MifOpError("%s ('%s') takes pivot {fromMm, toMm} (a hinge: range in degrees) or slide {direction} (range "
                         "in mm), one of them. %s" % (where, name, tail))
    spec = {"obj": obj, "where": where}
    if pivot is not None:
        if not isinstance(pivot, dict):
            raise MifOpError("%s.pivot is {fromMm, toMm, skipRadiusMm}, not %r. %s" % (where, pivot, tail))
        _sub_keys(pivot, _MOTION_PIVOT_KEYS, "print_motion %s.pivot" % where, tail)
        p0 = _mm_point(pivot.get("fromMm"), where + ".pivot.fromMm", mpu, tail)
        p1 = _mm_point(pivot.get("toMm"), where + ".pivot.toMm", mpu, tail)
        if (p1 - p0).length * mpu < 1e-3:
            raise MifOpError("%s.pivot fromMm and toMm are the same point - an axis needs two. %s" % (where, tail))
        skip = take_float(pivot, "skipRadiusMm", default=0.0)
        if not 0.0 <= skip <= 1e5:
            raise MifOpError("%s.pivot.skipRadiusMm is 0 or more mm, not %r. %s" % (where, skip, tail))
        spec.update(kind="pivot", p0=p0, u=(p1 - p0).normalized(), skip=skip / mpu, unit="degrees", lim=360.0)
    else:
        if not isinstance(slide, dict):
            raise MifOpError("%s.slide is {direction}, not %r. %s" % (where, slide, tail))
        _sub_keys(slide, _MOTION_SLIDE_KEYS, "print_motion %s.slide" % where, tail)
        if slide.get("direction") is None:
            raise MifOpError("%s.slide.direction is required: an axis word (+X) or [x, y, z]. %s" % (where, tail))
        spec.update(kind="slide", u=parse_direction(slide.get("direction"), where + ".slide.direction", tail),
                    skip=0.0, unit="mm", lim=1e5)
    rng = raw.get("range")
    if not isinstance(rng, (list, tuple)) or len(rng) != 2:
        raise MifOpError("%s.range is [from, to] in %s from the pose the part is in now, swept in that order, not %r. "
                         "%s" % (where, spec["unit"], rng, tail))
    a, b = finite_floats(list(rng), where + ".range")
    if a == b or abs(a) > spec["lim"] or abs(b) > spec["lim"]:
        raise MifOpError("%s.range [%g, %g] must be two different values within +-%g %s. %s"
                         % (where, a, b, spec["lim"], spec["unit"], tail))
    steps = take_int(raw, "steps", default=_MOTION_STEPS_DEFAULT)
    if not 2 <= steps <= _MOTION_STEPS_MAX:
        raise MifOpError("%s.steps is the number of poses measured, both ends counted, 2 to %d, not %r. %s"
                         % (where, _MOTION_STEPS_MAX, steps, tail))
    spec.update(a=a, b=b, steps=steps)
    return spec


def _motion_matrix(spec, value, mpu):
    if spec["kind"] == "pivot":
        p0 = spec["p0"]
        return Matrix.Translation(p0) @ Matrix.Rotation(math.radians(value), 4, spec["u"]) @ Matrix.Translation(-p0)
    return Matrix.Translation(spec["u"] * (value / mpu))


def _box_gap(ba, bb):
    """The distance between two axis-aligned boxes ((lo, hi) each); 0 when they meet."""
    d = [max(0.0, ba[0][k] - bb[1][k], bb[0][k] - ba[1][k]) for k in range(3)]
    return math.sqrt(sum(x * x for x in d))


def _sweep_part(spec, moving, others, per_side, mpu):
    """Every pose of one part against every other: collisions, the gap, and which other it is to."""
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    from .ops_query import _inside_parity                  # noqa: PLC0415
    rest_v, polys = moving
    skip_r = spec["skip"]
    p0 = spec.get("p0")
    u = spec["u"]

    def near_axis(w):
        if skip_r <= 0.0:
            return False
        d = w - p0
        return (d - u * d.dot(u)).length <= skip_r
    other_keep = []
    for o in others:
        keep = [w for w in o["verts"] if not near_axis(w)]
        other_keep.append(keep)
    tol = 1e-6 / mpu
    rows = []
    n = spec["steps"]
    for i in range(n):
        value = spec["a"] + (spec["b"] - spec["a"]) * i / (n - 1)
        m = _motion_matrix(spec, value, mpu)
        mv = [m @ v for v in rest_v]
        tree_m = BVHTree.FromPolygons(mv, polys)
        box_m = _bounds(mv)
        keep_m = [w for w in mv if not near_axis(w)]
        m_centres = None
        colliding = []
        best, best_name = None, None
        order = sorted(range(len(others)), key=lambda k: _box_gap(box_m, others[k]["box"]))
        for k in order:
            o = others[k]
            bgap = _box_gap(box_m, o["box"])
            hit = False
            if bgap <= tol:
                pairs = tree_m.overlap(o["tree"])
                if pairs and skip_r > 0.0:
                    if m_centres is None:
                        m_centres = [sum((mv[j] for j in p), Vector()) / len(p) for p in polys]
                    pairs = [(x, y) for x, y in pairs if not (near_axis(m_centres[x]) or near_axis(o["centres"][y]))]
                if pairs:
                    hit = True
                elif keep_m and _inside_parity(o["tree"], keep_m[0], tol, o["box"]):
                    hit = True                     # the part wholly inside the other: no face crosses
                elif other_keep[k]:
                    inner = [w for w in other_keep[k] if all(box_m[0][c] <= w[c] <= box_m[1][c] for c in range(3))]
                    if inner and _inside_parity(tree_m, inner[0], tol, box_m):
                        hit = True                 # the other wholly inside the part
            if hit:
                colliding.append(o["name"])
                best, best_name = 0.0, (best_name if best == 0.0 else o["name"])
                continue
            if best is not None and bgap >= best:
                continue                           # this one's box is farther than the nearest gap found
            gap = None
            for w in keep_m:
                h = o["tree"].find_nearest(w) if gap is None else o["tree"].find_nearest(w, gap)
                if h[0] is not None and (gap is None or h[3] < gap):
                    gap = h[3]
            reach = gap if gap is not None else None
            for w in other_keep[k]:
                if reach is not None and any(w[c] < box_m[0][c] - reach or w[c] > box_m[1][c] + reach
                                             for c in range(3)):
                    continue
                h = tree_m.find_nearest(w) if gap is None else tree_m.find_nearest(w, gap)
                if h[0] is not None and (gap is None or h[3] < gap):
                    gap = h[3]
                    reach = gap
            if gap is not None and (best is None or gap < best):
                best, best_name = gap, o["name"]
        gap_mm = None if best is None else best * mpu
        rows.append({"at": round(value, 4), "minGapMm": None if gap_mm is None else round(gap_mm, 4),
                     "nearest": best_name, "colliding": colliding,
                     "underFit": bool(colliding) or (gap_mm is not None
                                                     and gap_mm < per_side - _MOTION_GAP_EPS_MM)})
    return rows


def _motion_verdict(spec, rows):
    first = next((i for i, r in enumerate(rows) if r["colliding"]), None)
    measured = [r for r in rows if r["minGapMm"] is not None]
    low = min(measured, key=lambda r: r["minGapMm"]) if measured else None
    under = [r for r in rows if r["underFit"]]
    out = {"firstCollision": None if first is None else {
               "at": rows[first]["at"], "with": rows[first]["colliding"],
               "lastClearAt": rows[first - 1]["at"] if first > 0 else None},
           "clearTo": rows[-1]["at"] if first is None else (rows[first - 1]["at"] if first > 0 else None),
           "reachedEnd": first is None,
           "minGapMm": None if low is None else low["minGapMm"], "minGapAt": None if low is None else low["at"],
           "minGapWith": None if low is None else low["nearest"],
           "firstUnderFitAt": under[0]["at"] if under else None, "underFitSteps": len(under)}
    if first == 0:
        out["locked"], out["lockedReason"] = True, ("in contact with %s at its starting pose (%g %s)"
                                                    % (", ".join(rows[0]["colliding"]), rows[0]["at"], spec["unit"]))
    elif first == 1:
        out["locked"], out["lockedReason"] = True, ("meets %s within the first step (%g to %g %s)"
                                                    % (", ".join(rows[1]["colliding"]), rows[0]["at"], rows[1]["at"],
                                                       spec["unit"]))
    else:
        out["locked"], out["lockedReason"] = False, None
    return out


def op_print_motion(params):
    """Sweep moving parts - a hinged lid, a lever, a slider - through their range and say where each one hits or binds.

    WHY THIS EXISTS (2026-12-02). An AI-designed printable mechanism printed cleanly and did not work: every print check
    here said whether a PART prints (print_wall_thickness, print_overhangs, mesh_quality printReady), none whether the
    ASSEMBLY moves. print_openings measures the swing of the one part it has just cut, at 5 degree steps against one
    body; this op takes parts that already exist, several at once, turning or sliding, and holds every step to the fit.
    A new op rather than a key on one of those: each of them reads one object or builds one, and this reads a set of
    objects and changes nothing.

    METHOD. Each part's EVALUATED mesh (modifiers, constraints and drivers in force) is moved as a copy, in `steps` even
    poses from range[0] to range[1] in that order - the objects themselves are never written, and every transform is read
    back after (transformsReadBack). At each pose, against each other object: a collision is faces that cross (BVH
    overlap) or one wholly inside the other (ray parity); otherwise the gap is the nearest any vertex of one comes to the
    other's surface, both ways, in mm - a vertex sample, so an edge passing an edge can read a little wide. Other parts
    stay at the pose they are in while one sweeps.

    params:
      parts [ {object, pivot | slide, range, steps} ]   1 to 32 moving parts:
          object (str)     the part: a mesh, or any object whose mesh children move with it
          pivot {fromMm, toMm, skipRadiusMm}   a hinge axis, mm from the world origin; range in DEGREES, positive the
                           right-hand turn about fromMm -> toMm (print_openings' convention). skipRadiusMm leaves out
                           faces and vertices within that radius of the axis - the pin and knuckles, which touch by design
          slide {direction}   an axis word (+X) or [x, y, z]; range in MM along it
          range [from, to]  relative to the pose the part is in now, swept in that order: give the pose it starts from
                           first (a closed lid, 0)
          steps (int)      poses measured, both ends counted, 2 to 721, default 25 (range [0, 180] at 181 is 1 degree)
      others [str]       what the parts are tested against; default every visible mesh object that is not the part
      fit (str)          press, slide (default) or loose - DIAMETRAL clearance 0.0, 0.2, 0.4 mm for FDM PLA (FITS_MM), held
                         PER SIDE (half) against each gap: under it the step is underFit, the part will bind or fuse
      clearanceMm (float)   overrides the fit: the per-side gap required, mm
      carryChildren (bool)  default true: a part's mesh descendants move with it
    replies fit {fit, basis, diameterMm, perSideMm}, parts [{object, moving (the objects that move), kind, axis, unit,
    range, stepSize, steps [{at, minGapMm, nearest, colliding, underFit}], firstCollision {at, with, lastClearAt} | null,
    clearTo, reachedEnd, minGapMm, minGapAt, minGapWith, firstUnderFitAt, underFitSteps, locked, lockedReason}],
    allClear (no collision, no step under the fit, nothing locked), failures (one line per part that fails, naming it
    and the angle or distance), transformsReadBack {objects, unchanged, changed}, mmPerUnit.
    locked: in contact at the starting pose, or meeting something within the first step - the part cannot move.
    """
    reject_unknown(params, PRINT_MOTION_PARAMS, "print_motion")
    tail = "NOTHING was measured."
    mpu = mm_per_unit()
    raw_parts = params.get("parts")
    if not isinstance(raw_parts, (list, tuple)) or not raw_parts:
        raise MifOpError("parts is a list of {object, pivot | slide, range, steps}, at least one. %s" % tail)
    if len(raw_parts) > _MOTION_PARTS_MAX:
        raise MifOpError("parts holds %d - at most %d per call. %s" % (len(raw_parts), _MOTION_PARTS_MAX, tail))
    specs = [_parse_motion_part(p, i, mpu, tail) for i, p in enumerate(raw_parts)]
    seen = {}
    for s in specs:
        if s["obj"].name in seen:
            raise MifOpError("'%s' is in parts twice (%s and %s). %s" % (s["obj"].name, seen[s["obj"].name], s["where"],
                                                                        tail))
        seen[s["obj"].name] = s["where"]
    fit = take_fit(params, "", tail)
    explicit = take_float(params, "clearanceMm", default=None)
    if explicit is not None and not 0.0 <= explicit <= 50.0:
        raise MifOpError("clearanceMm (per side) is 0 to 50, not %r. %s" % (explicit, tail))
    fit_name, per_side = resolve_fit(fit, explicit, MOTION_DEFAULT_FIT, "clearanceMm", tail)
    carry = take_bool(params, "carryChildren", default=True)
    raw_others = params.get("others")
    if raw_others is not None:
        if not isinstance(raw_others, (list, tuple)) or not raw_others or not all(isinstance(x, str) for x in raw_others):
            raise MifOpError("others is a list of object names, at least one, not %r. %s" % (raw_others, tail))
        other_objs = []
        for nm in raw_others:
            o = get_object(nm)
            if o.type != "MESH":
                raise MifOpError("others: '%s' is a %s - only meshes have a surface to meet. %s" % (nm, o.type, tail))
            other_objs.append(o)
    else:
        other_objs = [o for o in bpy.context.view_layer.objects if o.type == "MESH" and o.visible_get()]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for s in specs:
        objs = [s["obj"]] if s["obj"].type == "MESH" else []
        if carry:
            objs += [c for c in s["obj"].children_recursive if c.type == "MESH"]
        if not objs:
            raise MifOpError("%s '%s' is a %s with no mesh%s - nothing to move. %s"
                             % (s["where"], s["obj"].name, s["obj"].type,
                                " children" if carry else " (carryChildren is false)", tail))
        s["moving"] = objs
    involved = {}
    for o in other_objs + [m for s in specs for m in s["moving"]]:
        involved[o.name] = o
    before = {nm: _transform_record(o) for nm, o in involved.items()}
    geo, faces = {}, 0
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    for nm, o in involved.items():
        verts, polys = _motion_geometry(o, depsgraph)
        faces += len(polys)
        if faces > _FACE_CAP:
            raise MifOpError("the parts and what they are tested against hold over %d faces - name fewer in others. %s"
                             % (_FACE_CAP, tail))
        geo[nm] = (verts, polys)
    for s in specs:
        if not any(geo[m.name][1] for m in s["moving"]):
            raise MifOpError("%s '%s' has no faces after its modifiers - nothing to collide. %s"
                             % (s["where"], s["obj"].name, tail))
    trees = {}
    out_parts, failures = [], []
    started = time.time()
    for s in specs:
        moving_names = {m.name for m in s["moving"]}
        verts, polys = [], []
        for m in s["moving"]:
            mv, mp = geo[m.name]
            off = len(verts)
            verts += mv
            polys += [tuple(j + off for j in p) for p in mp]
        others = []
        for o in other_objs:
            if o.name in moving_names or not geo[o.name][1]:
                continue
            if o.name not in trees:
                ov, op_ = geo[o.name]
                trees[o.name] = {"name": o.name, "verts": ov, "tree": BVHTree.FromPolygons(ov, op_),
                                 "box": _bounds(ov),
                                 "centres": [sum((ov[j] for j in p), Vector()) / len(p) for p in op_]}
            others.append(trees[o.name])
        if not others:
            raise MifOpError("%s '%s' has nothing to be tested against: others %s no mesh with faces besides the part. "
                             "%s" % (s["where"], s["obj"].name, "holds" if raw_others is not None else
                                     "(every visible mesh) has", tail))
        rows = _sweep_part(s, (verts, polys), others, per_side, mpu)
        row = {"object": s["obj"].name, "moving": sorted(moving_names), "kind": s["kind"], "unit": s["unit"],
               "range": [s["a"], s["b"]], "stepSize": round((s["b"] - s["a"]) / (s["steps"] - 1), 6),
               "against": [o["name"] for o in others]}
        if s["kind"] == "pivot":
            row["axis"] = {"fromMm": _r(s["p0"] * mpu), "direction": _r(s["u"], 6),
                           "skipRadiusMm": round(s["skip"] * mpu, 6)}
        else:
            row["axis"] = {"direction": _r(s["u"], 6)}
        row.update(_motion_verdict(s, rows))
        row["steps"] = rows
        out_parts.append(row)
        u = s["unit"]
        if row["locked"]:
            failures.append("%s is locked: %s" % (row["object"], row["lockedReason"]))
        elif row["firstCollision"] is not None:
            fc = row["firstCollision"]
            failures.append("%s hits %s at %g %s (clear to %g %s)" % (row["object"], ", ".join(fc["with"]), fc["at"], u,
                                                                      fc["lastClearAt"], u))
        if row["firstUnderFitAt"] is not None and not row["locked"]:
            low = [r for r in rows if r["underFit"] and not r["colliding"]]
            if low:
                worst = min(low, key=lambda r: r["minGapMm"])
                failures.append("%s is under the %s fit (%g mm per side) from %g %s: %g mm to %s at %g %s"
                                % (row["object"], fit_name, per_side, low[0]["at"], u, worst["minGapMm"],
                                   worst["nearest"], worst["at"], u))
    # READ BACK: the sweep moved copies, never the objects; every transform is read again and compared
    changed = [nm for nm, o in involved.items() if _transform_record(o) != before[nm]]
    out = {"fit": {"fit": fit_name, "basis": FIT_BASIS.get(fit_name, FIT_BASIS["custom"]),
                   "diameterMm": round(per_side * 2.0, 6), "perSideMm": round(per_side, 6)},
           "parts": out_parts, "allClear": not failures, "failures": failures,
           "transformsReadBack": {"objects": len(involved), "unchanged": not changed, "changed": changed},
           "mmPerUnit": round(mpu, 6), "seconds": round(time.time() - started, 3),
           "note": ("the gap is the nearest any vertex comes to the other surface, both ways (an edge passing an edge "
                    "can read a little wide); underFit is a gap under the fit's per-side clearance, which binds or "
                    "fuses in print")}
    return out


# ------------------------------------------------------------------------------------------------------------ 3MF

_3MF_KEYS = ("file", "filepath", "path", "objects", "object", "name", "selectedOnly", "applyModifiers", "overwrite",
             "replaceExisting")
_3MF_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"


def _xml_attr(s):
    return (str(s).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;"))


def export_3mf(params, path, raw):
    """export_scene's .3mf writer: a 3MF package (a zip of XML) in millimetres, one object per mesh, kept apart.

    Blender has no 3MF exporter of its own, so this writes the core specification's minimum: [Content_Types].xml,
    _rels/.rels and 3D/3dmodel.model with unit="millimeter", each mesh object as its own <object> of triangles (its
    world transform baked in, in mm) and a <build> item for each. The file is read back from the zip and its triangle
    and vertex counts and bounds compared with what was written."""
    tail = "NOTHING was written."
    extra = sorted(k for k in params if k not in _3MF_KEYS)
    if extra:
        raise MifOpError("%s are other formats' options; a .3mf takes objects or selectedOnly, applyModifiers (default "
                         "true) and overwrite. %s" % (extra, tail))
    names = take(params, "objects", "object", "name")
    if isinstance(names, str):
        names = [names]
    selected_only = take_bool(params, "selectedOnly", default=False)
    if names is not None and selected_only:
        raise MifOpError("pass objects OR selectedOnly, not both. %s" % tail)
    apply_mods = take_bool(params, "applyModifiers", default=True)
    overwrite = take_bool(params, "overwrite", "replaceExisting", default=True)
    if os.path.exists(path) and not overwrite:
        raise MifOpError("%s already exists and overwrite:false. %s" % (path, tail))
    folder = os.path.dirname(path) or "."
    if not os.path.isdir(folder):
        raise MifOpError("the folder '%s' does not exist. %s" % (folder, tail))
    if names:
        objs = [get_object(n) for n in names]
    elif selected_only:
        objs = [o for o in bpy.context.view_layer.objects if o.select_get()]
    else:
        objs = list(bpy.context.view_layer.objects)
    meshes = [o for o in objs if o.type == "MESH"]
    skipped = sorted(o.name for o in objs if o.type != "MESH")
    if not meshes:
        raise MifOpError("no mesh object in scope (%d object(s)) - a 3MF holds meshes. %s" % (len(objs), tail))
    mpu = mm_per_unit()
    dg = bpy.context.evaluated_depsgraph_get()
    rows, body = [], []
    lo_all, hi_all = [1e30] * 3, [-1e30] * 3
    for oid, o in enumerate(meshes, start=1):
        src = o.evaluated_get(dg) if apply_mods else o
        me = src.to_mesh()
        try:
            me.calc_loop_triangles()
            m = o.matrix_world
            verts = [(m @ v.co) * mpu for v in me.vertices]
            flip = m.determinant() < 0.0
            tris = [tuple(t.vertices) for t in me.loop_triangles]
        finally:
            src.to_mesh_clear()
        if not tris:
            skipped.append(o.name)
            continue
        for v in verts:
            for k in range(3):
                lo_all[k] = min(lo_all[k], v[k])
                hi_all[k] = max(hi_all[k], v[k])
        vx = "".join('<vertex x="%.6f" y="%.6f" z="%.6f"/>' % (v[0], v[1], v[2]) for v in verts)
        tx = "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % ((a, c, b) if flip else (a, b, c)) for a, b, c in tris)
        body.append('<object id="%d" name="%s" type="model"><mesh><vertices>%s</vertices><triangles>%s</triangles>'
                    '</mesh></object>' % (oid, _xml_attr(o.name), vx, tx))
        rows.append({"id": oid, "object": o.name, "vertices": len(verts), "triangles": len(tris)})
    if not rows:
        raise MifOpError("every mesh in scope has no faces. %s" % tail)
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="%s">'
             '<metadata name="Application">MifBlender</metadata><resources>%s</resources><build>%s</build></model>'
             % (_3MF_NS, "".join(body), "".join('<item objectid="%d"/>' % r["id"] for r in rows)))
    ctypes = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
              'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
              'relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-'
              '3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/'
            '2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/'
            '3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    before = file_before(path)
    started = time.time()
    tmp = path + ".mif_tmp"
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", ctypes)
            z.writestr("_rels/.rels", rels)
            z.writestr("3D/3dmodel.model", model)
        os.replace(tmp, path)
    except OSError as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise MifOpError("the 3MF could not be written at %s: %s. %s" % (path, exc, tail))
    # READ BACK: the counts and the unit off the file written, not off what was meant
    import re as _re                                         # noqa: PLC0415
    with zipfile.ZipFile(path) as z:
        text = z.read("3D/3dmodel.model").decode("utf-8")
        names_in = z.namelist()
    read_tris = len(_re.findall(r"<triangle ", text))
    read_verts = len(_re.findall(r"<vertex ", text))
    unit = (_re.search(r'unit="([^"]+)"', text) or [None, None])[1]
    out = {"file": path, "format": "3MF", "unit": unit, "mmPerUnit": round(mpu, 6), "objects": rows,
           "objectCount": len(rows), "triangles": read_tris, "vertices": read_verts, "bytes": os.path.getsize(path),
           "sizeMm": _r([hi_all[k] - lo_all[k] for k in range(3)], 4), "boundsMinMm": _r(lo_all, 4),
           "boundsMaxMm": _r(hi_all, 4), "parts": names_in, "modifiersApplied": apply_mods,
           "seconds": round(time.time() - started, 3)}
    if read_tris != sum(r["triangles"] for r in rows) or read_verts != sum(r["vertices"] for r in rows):
        raise MifOpError("the 3MF at %s reads back %d triangles and %d vertices, not the %d and %d written."
                         % (path, read_tris, read_verts, sum(r["triangles"] for r in rows),
                            sum(r["vertices"] for r in rows)))
    if skipped:
        out["notCarried"] = skipped
        out["notCarriedNote"] = "a 3MF holds meshes: %d object(s) left out (%s)" % (len(skipped), ", ".join(skipped[:8]))
    out.update(replaced_fields(before))
    return out


OPS = {
    "print_wall_thickness": op_print_wall_thickness,
    "print_overhangs": op_print_overhangs,
    "print_orient": op_print_orient,
    "print_scale": op_print_scale,
    "print_shell": op_print_shell,
    "print_split": op_print_split,
    "print_mounts": op_print_mounts,
    "print_openings": op_print_openings,
    "print_motion": op_print_motion,
}
