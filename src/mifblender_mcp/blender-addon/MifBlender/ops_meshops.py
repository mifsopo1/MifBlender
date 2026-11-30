"""Mesh editing operations the topology ops did not reach - poke, rotate edges, beautify, make planar (2026-11-29).

WHAT THIS IS FOR. Four of Blender's Face and Edge menu edits had no typed call: Poke Faces (a vertex at each face's
centre, fanned to its corners), Rotate Edge (an edge between two faces turned to the other diagonal), Beautify Faces
(a triangulated region's edges turned until its triangles are as even as they get) and Make Planar Faces (each face's
corners moved onto one plane). Each is one bmesh operator, stable from 3.6 to 5.2, so it runs headless like the ops in
ops_topology.py - no edit mode, no selection state, no view.

THE CONTRACT IS ops_topology.py's, and its helpers do the reading: the elements are named by INDEX (select_faces,
select_edges or vertex_info give them) and validated by its _elements before anything is written; the work happens on
a scratch bmesh written once at the end, so a refusal leaves the mesh as it was; a mesh with shape keys is refused (the
keys would pull the base back); every reply carries the counts before and after and the indices of what was made, in
the order the mesh holds them after the write.

UNITS. Lengths (poke's offset) are in the mesh's own units, or world units with space WORLD (ops_topology._length: a
uniform scale only). The measures in the replies (planarity, triangle angles) read the mesh's own coordinates, so a
deviation is in mesh units and an angle in degrees.

DATA PATH. obj.data -> bmesh (ops_topology._open) -> one bmesh.ops call -> measured on the bmesh -> obj.data
(ops_topology._commit, which refreshes the indices first) -> counts read back off obj.data (mesh_counts).
"""
from __future__ import annotations

import math

import bmesh

from .ops_common import MifOpError, mesh_counts, reject_unknown, shared_data_note, take, take_bool, take_float, take_int
from .ops_topology import _commit, _elements, _idx, _length, _open, _space, _target

# ---------------------------------------------------------------------------------------------------- shared helpers


def _faces_or_all(params, bm, obj):
    """The faces named by `faces` (ops_topology._elements reads them), or every face when it is omitted."""
    faces = _elements(params, "faces", bm.faces, "face", obj, required=False)
    if faces is None:
        if not bm.faces:
            raise MifOpError("'%s' has no faces. NOTHING was changed." % obj.name)
        return list(bm.faces), True
    return faces, False


def _corner_angles(face):
    """Every corner angle of a face, in degrees."""
    loops = list(face.loops)
    out = []
    for lp in loops:
        a = lp.link_loop_prev.vert.co - lp.vert.co
        b = lp.link_loop_next.vert.co - lp.vert.co
        if a.length < 1e-12 or b.length < 1e-12:
            out.append(0.0)
        else:
            out.append(math.degrees(a.angle(b)))
    return out


def _tri_quality(faces):
    """The smallest and the mean of the smallest corner angle of each triangle (degrees) - 60 is an even triangle -
    and the largest fold: the angle between the normals of two of these triangles that share an edge (0 is flat)."""
    tris = [f for f in faces if f.is_valid and len(f.verts) == 3]
    mins = [min(_corner_angles(f)) for f in tris]
    if not mins:
        return {"triangles": 0, "minAngleDeg": None, "meanMinAngleDeg": None, "maxFoldDeg": None}
    tset = set(tris)
    folds = [math.degrees(e.link_faces[0].normal.angle(e.link_faces[1].normal, 0.0))
             for e in {e for f in tris for e in f.edges}
             if len(e.link_faces) == 2 and all(g in tset for g in e.link_faces)]
    return {"triangles": len(mins), "minAngleDeg": round(min(mins), 4),
            "meanMinAngleDeg": round(sum(mins) / len(mins), 4),
            "maxFoldDeg": round(max(folds), 4) if folds else None}


def _deviation(face):
    """How far a face's corners stand off its plane (its normal through its median centre), in mesh units."""
    if len(face.verts) < 4:
        return 0.0
    n = face.normal
    if n.length < 0.5:
        return 0.0
    c = face.calc_center_median()
    return max(abs((v.co - c).dot(n)) for v in face.verts)


# --------------------------------------------------------------------------------------------------------- poke

def _mesh_target(params, op_name):
    """ops_topology's _target, with the object's alias read here too: param_reach maps an op's aliases from its own
    module's take() calls, and _target's live in ops_topology."""
    take(params, "object", "name", required=True, kind=str)
    return _target(params, op_name)


POKE_FACES_PARAMS = ("object", "name", "faces", "offset", "centerMode", "relativeOffset", "space")
_POKE_CENTERS = ("MEAN_WEIGHTED", "MEAN", "BOUNDS")


def op_poke_faces(params):
    """Poke faces: a new vertex at each face's centre, joined to its corners, so a face of n sides becomes n triangles.

    params:
      object (str)          required, a mesh
      faces ([int])         the faces to poke (select_faces gives them); omitted, every face
      offset (float)        how far each new vertex moves along its face's normal, default 0 (mesh units; world units
                            with space WORLD). Negative pokes in
      centerMode (str)      MEAN_WEIGHTED (default: the mean of the corners weighted by edge length), MEAN or BOUNDS
                            (the middle of the face's bounding box) - Blender's own three
      relativeOffset (bool) offset is a multiple of the face's mean edge length, not a length (default false)
      space (str)           LOCAL (default) or WORLD, for offset
    A face of n corners gains 1 vertex and n edges and becomes n faces. Reply: centerVertices and newFaces (indices after
    the write), facesPoked, counts before and after.
    """
    reject_unknown(params, POKE_FACES_PARAMS, "poke_faces")
    obj = _mesh_target(params, "poke_faces")
    space = _space(params)
    offset = take_float(params, "offset", default=0.0)
    relative = take_bool(params, "relativeOffset", default=False)
    if relative and space == "WORLD":
        raise MifOpError("relativeOffset makes offset a multiple of each face's edge length, which has no space - pass "
                         "space LOCAL or leave relativeOffset off. NOTHING was changed.")
    mode = str(take(params, "centerMode", default="MEAN_WEIGHTED", kind=str)).upper()
    if mode not in _POKE_CENTERS:
        raise MifOpError("centerMode must be %s, got %r. NOTHING was changed." % (", ".join(_POKE_CENTERS), mode))
    off_l = offset if relative else _length(obj, offset, space, "offset")
    before = mesh_counts(obj)
    bm = _open(obj)
    try:
        faces, every = _faces_or_all(params, bm, obj)
        sides = sum(len(f.verts) for f in faces)
        r = bmesh.ops.poke(bm, faces=faces, offset=off_l, center_mode=mode, use_relative_offset=relative)
        centers, made = list(r.get("verts") or []), list(r.get("faces") or [])
        if not centers:
            raise MifOpError("poke made no vertex on those %d face(s). NOTHING was changed." % len(faces))
        bm.normal_update()
        _commit(bm, obj)
        out = {"object": obj.name, "facesPoked": len(faces), "allFaces": every, "centerMode": mode,
               "offset": offset, "relativeOffset": relative, "space": space,
               "centerVertices": _idx(centers), "newFaces": _idx(made), "expectedNewFaces": sides}
    finally:
        bm.free()
    out["before"] = before
    out["after"] = mesh_counts(obj)
    out.update(shared_data_note(obj))
    return out


# ------------------------------------------------------------------------------------------------- rotate edges

ROTATE_EDGES_PARAMS = ("object", "name", "edges", "counterClockwise")


def op_rotate_edges(params):
    """Rotate edges: each edge between two faces is turned to join the two corners next along those faces - a quad's
    diagonal flips to the other one - with the vertex, edge and face counts unchanged.

    params:
      object (str)              required, a mesh
      edges ([int])             required, the edges to turn (select_edges gives them); each must have exactly two faces
      counterClockwise (bool)   turn the other way round the two faces (default false, Blender's default)
    An edge whose turn would duplicate an existing edge or fold a face is left as it is, and named. Reply: rotated (each
    new edge's index and its two vertices), notRotated (the old edges left, by index after the write), counts before
    and after.
    """
    reject_unknown(params, ROTATE_EDGES_PARAMS, "rotate_edges")
    obj = _mesh_target(params, "rotate_edges")
    ccw = take_bool(params, "counterClockwise", default=False)
    before = mesh_counts(obj)
    bm = _open(obj)
    try:
        edges = _elements(params, "edges", bm.edges, "edge", obj)
        open_e = [e.index for e in edges if len(e.link_faces) != 2]
        if open_e:
            raise MifOpError("edges %s do not have exactly two faces (a boundary, wire or non-manifold edge) - an edge "
                             "turns inside the two faces it parts. NOTHING was changed." % open_e[:10])
        was = {e: sorted(v.index for v in e.verts) for e in edges}
        r = bmesh.ops.rotate_edges(bm, edges=edges, use_ccw=ccw)
        made = [e for e in (r.get("edges") or []) if e.is_valid]
        if not made:
            raise MifOpError("none of those %d edge(s) could turn - each turn would duplicate an edge or fold a face. "
                             "NOTHING was changed." % len(edges))
        left = [e for e in edges if e.is_valid]
        left_was = [was[e] for e in left]
        bm.normal_update()
        _commit(bm, obj)
        rotated = [{"edge": e.index, "vertices": sorted(v.index for v in e.verts)} for e in made]
        out = {"object": obj.name, "counterClockwise": ccw, "edgesAsked": len(edges), "rotatedCount": len(rotated),
               "rotated": rotated, "notRotated": [{"edge": e.index, "vertices": w} for e, w in zip(left, left_was)]}
    finally:
        bm.free()
    out["before"] = before
    out["after"] = mesh_counts(obj)
    out.update(shared_data_note(obj))
    return out


# ------------------------------------------------------------------------------------------------------ beautify

BEAUTIFY_FACES_PARAMS = ("object", "name", "faces", "method")
_BEAUTIFY_METHODS = ("AREA", "ANGLE")


def op_beautify_faces(params):
    """Beautify triangles: the edges inside a triangulated region are turned until its triangles are as even as they
    get, the region's outline and every vertex staying where they are.

    params:
      object (str)    required, a mesh
      faces ([int])   the triangles (select_faces gives them); omitted, every triangle of the mesh. A face of more
                      than three corners in the list is refused - triangulate it first (clean_mesh triangulate)
      method (str)    AREA (default: turn an edge where the two triangles come out more even) or ANGLE (turn it only
                      where the surface across it folds less - the angle between the two triangles' normals). Measured:
                      a flat sliver pair turns under AREA and not under ANGLE, which sees no fold either way
    Only an edge between two of these triangles turns. Reply: edgesRotated, and before and after the smallest corner
    angle of any triangle, the mean of each triangle's smallest (degrees; 60 is an even triangle) and maxFoldDeg (the
    largest angle between two neighbours' normals; 0 is flat), counts before and after. When no edge turns the mesh is
    not written and changed is false.
    """
    reject_unknown(params, BEAUTIFY_FACES_PARAMS, "beautify_faces")
    obj = _mesh_target(params, "beautify_faces")
    method = str(take(params, "method", default="AREA", kind=str)).upper()
    if method not in _BEAUTIFY_METHODS:
        raise MifOpError("method must be AREA or ANGLE, got %r. NOTHING was changed." % method)
    before = mesh_counts(obj)
    bm = _open(obj)
    try:
        faces, every = _faces_or_all(params, bm, obj)
        skipped = 0
        if every:
            tris = [f for f in faces if len(f.verts) == 3]
            skipped = len(faces) - len(tris)
            faces = tris
        else:
            big = [f.index for f in faces if len(f.verts) != 3]
            if big:
                raise MifOpError("faces %s are not triangles - beautify turns the edges between triangles. Triangulate "
                                 "them first (clean_mesh triangulate). NOTHING was changed." % big[:10])
        if not faces:
            raise MifOpError("'%s' has no triangles to beautify (%d face(s) of four or more corners - clean_mesh "
                             "triangulate first). NOTHING was changed." % (obj.name, skipped))
        fset = set(faces)
        inner = [e for e in bm.edges if len(e.link_faces) == 2 and all(f in fset for f in e.link_faces)]
        if not inner:
            raise MifOpError("those %d triangle(s) share no edge, so there is nothing to turn. NOTHING was changed."
                             % len(faces))
        q0 = _tri_quality(faces)
        old_edges = set(inner)
        r = bmesh.ops.beautify_fill(bm, faces=faces, edges=inner, use_restrict_tag=False, method=method)
        geom = list(r.get("geom") or [])
        new_faces = [g for g in geom if isinstance(g, bmesh.types.BMFace) and g.is_valid]
        turned = sum(1 for e in old_edges if not e.is_valid)
        region = [f for f in fset if f.is_valid] + [f for f in new_faces if f not in fset]
        q1 = _tri_quality(region)
        changed = turned > 0
        if changed:
            bm.normal_update()
            _commit(bm, obj)
        out = {"object": obj.name, "method": method, "allFaces": every, "triangles": len(faces),
               "nonTrianglesSkipped": skipped, "innerEdges": len(inner), "edgesRotated": turned, "changed": changed,
               "qualityBefore": q0, "qualityAfter": q1,
               "newFaces": _idx(new_faces) if changed else []}
    finally:
        bm.free()
    if not changed:
        out["note"] = ("no edge turned - %s finds no better diagonal here (ANGLE sees no fold on a flat region); nothing "
                       "was written" % method)
    out["before"] = before
    out["after"] = mesh_counts(obj)
    out.update(shared_data_note(obj))
    return out


# ------------------------------------------------------------------------------------------------- make planar

MAKE_FACES_PLANAR_PARAMS = ("object", "name", "faces", "iterations", "factor", "tolerance")


def op_make_faces_planar(params):
    """Make faces planar: each face's corners are moved toward the face's own plane, a step at a time, so a warped quad
    or n-gon lies flat - faces that share corners are evened out together.

    params:
      object (str)        required, a mesh
      faces ([int])       the faces to flatten (select_faces gives them); omitted, every face
      iterations (int)    steps, 1-10000, default 10 (Blender's operator default is 1; a shared corner needs several)
      factor (float)      how far each step moves, 0-1 (more than 0), default 1
      tolerance (float)   the deviation, in mesh units, at which a face counts as planar, default 1e-6 (a design choice:
                          float32 noise on a mesh a few units across)
    A face's deviation is how far its farthest corner stands off the plane through its median centre along its normal.
    Reply: maxDeviation and nonPlanarFaces (over tolerance), before and after, the faces measured, the vertices moved,
    counts before and after. Triangles are always planar and are counted but not moved. When every face is already
    within tolerance the mesh is not written and changed is false.
    """
    reject_unknown(params, MAKE_FACES_PLANAR_PARAMS, "make_faces_planar")
    obj = _mesh_target(params, "make_faces_planar")
    iters = take_int(params, "iterations", default=10)
    if not 1 <= iters <= 10000:
        raise MifOpError("iterations must be 1-10000, got %d. NOTHING was changed." % iters)
    factor = take_float(params, "factor", default=1.0)
    if not 0.0 < factor <= 1.0:
        raise MifOpError("factor must be more than 0 and at most 1, got %g. NOTHING was changed." % factor)
    tol = take_float(params, "tolerance", default=1e-6)
    if not tol >= 0.0:
        raise MifOpError("tolerance must be 0 or more. NOTHING was changed.")
    before = mesh_counts(obj)
    bm = _open(obj)
    try:
        faces, every = _faces_or_all(params, bm, obj)
        dev0 = [_deviation(f) for f in faces]
        warped = [f for f, d in zip(faces, dev0) if d > tol]
        out = {"object": obj.name, "allFaces": every, "facesMeasured": len(faces),
               "triangles": sum(1 for f in faces if len(f.verts) == 3), "iterations": iters, "factor": factor,
               "tolerance": tol, "units": "mesh",
               "maxDeviationBefore": round(max(dev0), 9), "nonPlanarFacesBefore": len(warped)}
        if not warped:
            out.update(changed=False, maxDeviationAfter=out["maxDeviationBefore"], nonPlanarFacesAfter=0,
                       verticesMoved=0, note="every face is within tolerance already; nothing was written")
        else:
            co0 = {v: v.co.copy() for f in faces for v in f.verts}
            bmesh.ops.planar_faces(bm, faces=faces, iterations=iters, factor=factor)
            bm.normal_update()
            dev1 = [_deviation(f) for f in faces]
            moved = [v for v, c in co0.items() if (v.co - c).length > 0.0]
            warped1 = [f.index for f, d in zip(faces, dev1) if d > tol]
            _commit(bm, obj)
            out.update(changed=bool(moved), maxDeviationAfter=round(max(dev1), 9), nonPlanarFacesAfter=len(warped1),
                       verticesMoved=len(moved), stillNonPlanar=warped1[:50] or None)
            if warped1:
                out["note"] = ("%d face(s) are still over tolerance after %d step(s) - faces that share corners pull "
                               "them different ways; more iterations get closer" % (len(warped1), iters))
    finally:
        bm.free()
    out["before"] = before
    out["after"] = mesh_counts(obj)
    out.update(shared_data_note(obj))
    return out


OPS = {
    "poke_faces": op_poke_faces,
    "rotate_edges": op_rotate_edges,
    "beautify_faces": op_beautify_faces,
    "make_faces_planar": op_make_faces_planar,
}
