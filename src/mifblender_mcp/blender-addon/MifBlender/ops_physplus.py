"""Simulation setup checks and edits: cloth sewing, a cloth's start-frame intersections, a fluid domain's grid and its
flows, every simulation cache and where it lives, and a force field on any object (2026-11-29).

WHAT THIS IS FOR. A simulation goes wrong before its first frame more often than during it: a cloth that starts inside
its collider is thrown off on frame 1, a flow object outside its domain or thinner than one grid cell emits nothing, a
liquid flow in a smoke domain does nothing at all, two domains baking into one folder overwrite each other, a disk
cache on an unsaved file has nowhere to go. Each read op here measures one of those on the scene as it is and names
what it found; the two writers (cloth_sewing, set_force_field) read every value back.

UNITS. Lengths are Blender units (world space, before the scene's unit scale) unless a key says otherwise - the
units a collision distance and a domain size are stored in. Angles are not used.

THE DATA PATH.
  cloth_sewing      obj.data edges (bmesh, loose edges added between vertex pairs) and the CLOTH modifier's settings
                    (use_sewing_springs, sewing_force_max); read back from the mesh and the settings.
  cloth_intersection_report  the evaluated cloth mesh at the current frame (world space) against each collider's
                    evaluated triangles (a BVH), signed by the collider's face normal, and against its own triangles.
  fluid_domain_report  the FLUID modifier's domain_settings, the domain mesh's own bounds times its object scale (the
                    size Mantaflow builds its grid from), and every FLOW and EFFECTOR's world bounding box.
  sim_cache_report  every point cache (rigid body world, cloth, soft body, particles, dynamic paint surfaces) and
                    every fluid domain's cache folder, with the files those caches hold on disk.
  set_force_field   Object.field (FieldSettings), attached by Blender's forcefield_toggle when the object has none.
"""
import math
import os
import re

import bmesh
import bpy

from .ops_common import (MifOpError, fluid_frame_numbers, get_object, reject_unknown, require_editable, take,
                         take_bool, take_float, take_int, write_rna_property)

_CHANGED = "NOTHING was changed."
_MEASURED = "NOTHING was measured."
_LIST_DEFAULT = 50                    # design choice: rows listed per finding; the counts always cover everything


def _list_limit(params, tail, key="listLimit", default=_LIST_DEFAULT):
    n = take_int(params, key, default=default)
    if not 0 <= n <= 10000:
        raise MifOpError("%s is a whole number from 0 to 10000, not %r. %s" % (key, n, tail))
    return n


def _r(v, places=6):
    return [round(float(x), places) for x in v]


def _cloth_mod(obj):
    return next((m for m in obj.modifiers if m.type == "CLOTH"), None)


def _world_tris(obj, deps):
    """(world vertex list, triangle index triples) of an object's evaluated mesh."""
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    try:
        mw = obj.matrix_world
        verts = [mw @ v.co for v in me.vertices]
        me.calc_loop_triangles()
        tris = [tuple(t.vertices) for t in me.loop_triangles]
    finally:
        ev.to_mesh_clear()
    return verts, tris


# ----------------------------------------------------------------------------------------------------- cloth_sewing

CLOTH_SEWING_PARAMS = ("object", "groupA", "groupB", "verticesA", "verticesB", "pairing", "maxDistance", "forceMax",
                       "remove")


def _side(obj, params, gkey, vkey, tail):
    group = take(params, gkey, kind=str)
    verts = params.get(vkey)
    if (group is None) == (verts is None):
        raise MifOpError("give one of %s (a vertex group) or %s (vertex indices) for that side of the seam. %s"
                         % (gkey, vkey, tail))
    n = len(obj.data.vertices)
    if group is not None:
        vg = obj.vertex_groups.get(group)
        if vg is None:
            have = sorted(g.name for g in obj.vertex_groups)
            raise MifOpError("'%s' has no vertex group '%s' (it has: %s). %s"
                             % (obj.name, group, ", ".join(have) or "none", tail))
        out = []
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group == vg.index and g.weight > 0.0:
                    out.append(v.index)
                    break
        if not out:
            raise MifOpError("vertex group '%s' holds no vertex with a weight above 0. %s" % (group, tail))
        return out, "group"
    if (not isinstance(verts, list) or not verts
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in verts)):
        raise MifOpError("%s is a non-empty list of vertex indices, not %r. %s" % (vkey, verts, tail))
    bad = [i for i in verts if not 0 <= i < n]
    if bad:
        raise MifOpError("%s holds indices outside 0-%d: %s. %s" % (vkey, n - 1, bad[:10], tail))
    if len(set(verts)) != len(verts):
        raise MifOpError("%s names a vertex twice. %s" % (vkey, tail))
    return list(verts), "indices"


def _loose_edges(me):
    used = set()
    for p in me.polygons:
        used.update(p.edge_keys)
    return [e for e in me.edges if tuple(sorted(e.vertices)) not in used]


def op_cloth_sewing(params):
    """Sew two edges of a cloth together: a loose edge between each pair of vertices, and Blender's sewing springs on,
    so the cloth pulls each pair together while it simulates - two garment panels closed into a seam.

    params:
      object (str)              required, a mesh with a CLOTH modifier (add_cloth)
      groupA / verticesA        one side of the seam: a vertex group (its vertices with a weight above 0) or indices
      groupB / verticesB        the other side
      pairing (str)             NEAREST (default): the closest pairs first, each vertex used once, so the shorter side's
                                count of pairs; ORDER: verticesA[i] with verticesB[i] (two index lists of one length)
      maxDistance (float)       refuse when a pair is farther apart than this (world units)
      forceMax (float)          the cloth's sewing_force_max, 0 or more (Blender's default 0)
      remove (bool)             instead: delete every loose edge of the mesh (an edge no face uses - the sewing edges)
                                and turn sewing springs off
    Refused, nothing changed: no CLOTH modifier, a group or index that does not exist, a vertex on both sides, a pair
    already joined by an edge, a pair past maxDistance, ORDER with unequal or group sides.
    Reply: pairs, lengths {min, max, mean} (world units), unpairedA / unpairedB, edgesBefore / edgesAfter, looseEdges,
    useSewingSprings and sewingForceMax read back from the cloth.
    """
    reject_unknown(params, CLOTH_SEWING_PARAMS, "cloth_sewing")
    tail = _CHANGED
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    require_editable(obj)
    cloth = _cloth_mod(obj)
    if cloth is None:
        raise MifOpError("'%s' has no CLOTH modifier - sewing springs are a cloth setting. add_cloth first. %s"
                         % (obj.name, tail))
    me = obj.data
    st = cloth.settings
    if take_bool(params, "remove", default=False):
        extra = sorted(k for k in params if k not in ("object", "remove") and params.get(k) is not None)
        if extra:
            raise MifOpError("remove takes only object, not %s. %s" % (", ".join(extra), tail))
        loose = _loose_edges(me)
        before = len(me.edges)
        bm = bmesh.new()
        try:
            bm.from_mesh(me)
            bm.edges.ensure_lookup_table()
            keys = {tuple(sorted(e.vertices)) for e in loose}
            doomed = [e for e in bm.edges if tuple(sorted(v.index for v in e.verts)) in keys]
            bmesh.ops.delete(bm, geom=doomed, context="EDGES")
            bm.to_mesh(me)
        finally:
            bm.free()
        me.update()
        st.use_sewing_springs = False
        return {"object": obj.name, "removed": before - len(me.edges), "edgesBefore": before,
                "edgesAfter": len(me.edges), "looseEdges": len(_loose_edges(me)),
                "useSewingSprings": bool(st.use_sewing_springs)}

    a, a_kind = _side(obj, params, "groupA", "verticesA", tail)
    b, b_kind = _side(obj, params, "groupB", "verticesB", tail)
    both = sorted(set(a) & set(b))
    if both:
        raise MifOpError("vertices %s are on both sides of the seam. %s" % (both[:10], tail))
    pairing = str(take(params, "pairing", default="NEAREST", kind=str)).upper()
    if pairing not in ("NEAREST", "ORDER"):
        raise MifOpError("pairing is NEAREST or ORDER, not %r. %s" % (params.get("pairing"), tail))
    max_d = take_float(params, "maxDistance", default=None)
    if max_d is not None and not (math.isfinite(max_d) and max_d > 0):
        raise MifOpError("maxDistance is a number above 0, not %r. %s" % (max_d, tail))
    force = take_float(params, "forceMax", default=None)
    if force is not None and not (math.isfinite(force) and force >= 0):
        raise MifOpError("forceMax is a number 0 or more, not %r. %s" % (force, tail))
    mw = obj.matrix_world
    world = {i: mw @ me.vertices[i].co for i in set(a) | set(b)}
    if pairing == "ORDER":
        if a_kind != "indices" or b_kind != "indices":
            raise MifOpError("ORDER pairs verticesA[i] with verticesB[i]; a vertex group has no order - pass index "
                             "lists, or use NEAREST. %s" % tail)
        if len(a) != len(b):
            raise MifOpError("ORDER needs two lists of one length, not %d and %d. %s" % (len(a), len(b), tail))
        pairs = list(zip(a, b))
    else:
        cand = sorted(((world[i] - world[j]).length, i, j) for i in a for j in b)
        used_a, used_b, pairs = set(), set(), []
        for _d, i, j in cand:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j))
            if len(pairs) == min(len(a), len(b)):
                break
    existing = {tuple(sorted(e.vertices)) for e in me.edges}
    joined = [list(p) for p in pairs if tuple(sorted(p)) in existing]
    if joined:
        raise MifOpError("%d pair(s) are already joined by an edge: %s. %s" % (len(joined), joined[:10], tail))
    lengths = [(world[i] - world[j]).length for i, j in pairs]
    if max_d is not None:
        far = [[i, j, round(d, 6)] for (i, j), d in zip(pairs, lengths) if d > max_d]
        if far:
            raise MifOpError("%d pair(s) are farther apart than maxDistance %g: %s. %s"
                             % (len(far), max_d, far[:10], tail))
    before = len(me.edges)
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        for i, j in pairs:
            bm.edges.new((bm.verts[i], bm.verts[j]))
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    st.use_sewing_springs = True
    if force is not None:
        st.sewing_force_max = force
    # READ BACK: every pair is an edge of the mesh now, and a loose one.
    now = {tuple(sorted(e.vertices)) for e in _loose_edges(me)}
    landed = sum(1 for p in pairs if tuple(sorted(p)) in now)
    used_a = {i for i, _j in pairs}
    used_b = {j for _i, j in pairs}
    return {"object": obj.name, "modifier": cloth.name, "pairing": pairing, "pairs": len(pairs),
            "pairsWritten": landed, "pairList": [list(p) for p in pairs[:_LIST_DEFAULT]],
            "lengths": {"min": round(min(lengths), 6), "max": round(max(lengths), 6),
                        "mean": round(sum(lengths) / len(lengths), 6)},
            "unpairedA": sorted(set(a) - used_a)[:_LIST_DEFAULT], "unpairedB": sorted(set(b) - used_b)[:_LIST_DEFAULT],
            "edgesBefore": before, "edgesAfter": len(me.edges), "looseEdges": len(now),
            "useSewingSprings": bool(st.use_sewing_springs), "sewingForceMax": round(float(st.sewing_force_max), 6),
            "note": "the cloth pulls each pair together as it steps from its cache's first frame - cloth_settle or "
                    "step_simulation runs it; remove: true deletes the sewing edges again"}


# ------------------------------------------------------------------------------------------ cloth_intersection_report

CLOTH_INTERSECTION_REPORT_PARAMS = ("object", "colliders", "tolerance", "selfIntersection", "listLimit")


def _colliders(sc, names, obj, tail):
    if names is None:
        return [o for o in sc.objects if o is not obj and o.type == "MESH"
                and any(m.type == "COLLISION" for m in o.modifiers)]
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise MifOpError("colliders is a non-empty list of mesh names, not %r. %s" % (names, tail))
    out = []
    for n in names:
        o = bpy.data.objects.get(n)
        if o is None or o.type != "MESH":
            raise MifOpError("'%s' is not a mesh in this file. %s" % (n, tail))
        if o is obj:
            raise MifOpError("'%s' is the cloth itself - selfIntersection covers that. %s" % (n, tail))
        out.append(o)
    return out


def op_cloth_intersection_report(params):
    """Where a cloth starts inside or too close to what it collides with, and where it passes through itself - the
    vertices a simulation throws off on its first frames. Read-only.

    params:
      object (str)             required, a mesh (normally one with a CLOTH modifier)
      colliders [str]          the meshes to test against (default every mesh in the scene with a Collision modifier)
      tolerance (float)        how far behind a collider's surface a vertex must be to count as inside (default 1e-4)
      selfIntersection (bool)  test the cloth's own triangles against each other (default true)
      listLimit (int)          vertices and face pairs listed per finding (default 50)
    THE TEST, at the current frame on the evaluated meshes in world space: each cloth vertex against the nearest point
    of each collider's surface, signed by that face's normal (negative is inside, or behind a one-sided plane);
    closer is under the cloth's collision distance plus the collider's outer thickness, the gap the solver keeps -
    a vertex there is pushed at the first step. Self: triangle pairs that cross and share no vertex.
    Reply: frame, cacheFrameStart, vertices, collisionDistance, colliders [{object, hasCollision, thickness, inside,
    closer, deepest {vertex, depth}, insideVertices, closerVertices}], self {tested, pairs, facePairs}, clean.
    """
    reject_unknown(params, CLOTH_INTERSECTION_REPORT_PARAMS, "cloth_intersection_report")
    tail = _MEASURED
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    sc = bpy.context.scene
    cols = _colliders(sc, params.get("colliders"), obj, tail)
    tol = take_float(params, "tolerance", default=1e-4)
    if not (math.isfinite(tol) and tol >= 0):
        raise MifOpError("tolerance is a number 0 or more, not %r. %s" % (tol, tail))
    do_self = take_bool(params, "selfIntersection", default=True)
    limit = _list_limit(params, tail)
    from mathutils.bvhtree import BVHTree              # here, not at the top: the offline gate's stub has no submodule
    cloth = _cloth_mod(obj)
    dist = float(cloth.collision_settings.distance_min) if cloth is not None else 0.0
    deps = bpy.context.evaluated_depsgraph_get()
    verts, tris = _world_tris(obj, deps)
    rows = []
    for col in cols:
        cverts, ctris = _world_tris(col, deps)
        cm = next((m for m in col.modifiers if m.type == "COLLISION"), None)
        thick = float(cm.settings.thickness_outer) if cm is not None else 0.0
        row = {"object": col.name, "hasCollision": cm is not None, "thickness": round(thick, 6),
               "inside": 0, "closer": 0, "deepest": None, "insideVertices": [], "closerVertices": []}
        if not ctris:
            row["note"] = "no faces: nothing to collide with"
            rows.append(row)
            continue
        tree = BVHTree.FromPolygons(cverts, ctris)
        gap = dist + thick
        worst = 0.0
        for i, p in enumerate(verts):
            hit = tree.find_nearest(p)
            if hit[0] is None:
                continue
            loc, nrm = hit[0], hit[1]
            signed = (p - loc).dot(nrm)
            if signed < -tol:
                row["inside"] += 1
                if len(row["insideVertices"]) < limit:
                    row["insideVertices"].append(i)
                if -signed > worst:
                    worst = -signed
                    row["deepest"] = {"vertex": i, "depth": round(-signed, 6), "at": _r(p)}
            elif (p - loc).length < gap:
                row["closer"] += 1
                if len(row["closerVertices"]) < limit:
                    row["closerVertices"].append(i)
        if cm is None:
            row["note"] = "no Collision modifier: the cloth does not collide with it (add_collision)"
        rows.append(row)
    self_row = {"tested": do_self}
    if do_self and tris:
        tree = BVHTree.FromPolygons(verts, tris)
        pairs = sorted({(min(i, j), max(i, j)) for i, j in tree.overlap(tree)
                        if i != j and not set(tris[i]) & set(tris[j])})
        self_row.update({"pairs": len(pairs), "facePairs": [list(p) for p in pairs[:limit]],
                         "faceIndex": "loop triangles of the evaluated mesh"})
    out = {"object": obj.name, "frame": int(sc.frame_current), "vertices": len(verts), "hasCloth": cloth is not None,
           "collisionDistance": round(dist, 6), "colliders": rows,
           "clean": all(r["inside"] == 0 and r["closer"] == 0 for r in rows) and not self_row.get("pairs")}
    out["self"] = self_row
    if cloth is not None:
        start = int(cloth.point_cache.frame_start)
        out["cacheFrameStart"] = start
        if int(sc.frame_current) != start:
            out["frameNote"] = ("measured at frame %d; the cloth starts from its shape at the cache's first frame (%d)"
                                % (sc.frame_current, start))
    if not cols:
        out["collidersNote"] = "no collider was tested: no mesh in the scene has a Collision modifier"
    return out


# ------------------------------------------------------------------------------------------------ fluid_domain_report

FLUID_DOMAIN_REPORT_PARAMS = ("object", "minCells", "listLimit")
_FLOW_MATCH = {"GAS": ("SMOKE", "FIRE", "BOTH"), "LIQUID": ("LIQUID",)}


def _domains(sc):
    return [(o, m) for o in sc.objects for m in o.modifiers
            if m.type == "FLUID" and getattr(m, "fluid_type", None) == "DOMAIN"]


def _local_size(obj):
    """The size Mantaflow builds a domain's grid from: the mesh's own vertex bounds times the object's scale."""
    vs = [v.co for v in obj.data.vertices]
    if not vs:
        return [0.0, 0.0, 0.0]
    sc = obj.matrix_world.to_scale()
    return [(max(v[i] for v in vs) - min(v[i] for v in vs)) * abs(sc[i]) for i in range(3)]


def _world_box(obj, deps):
    ev = obj.evaluated_get(deps)
    mw = obj.matrix_world
    try:
        me = ev.to_mesh()
    except RuntimeError:
        me = None
    try:
        pts = [mw @ v.co for v in me.vertices] if me is not None and len(me.vertices) else [mw.translation.copy()]
    finally:
        if me is not None:
            ev.to_mesh_clear()
    return [min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]


def _inside_share(box, dom):
    vol = 1.0
    inter = 1.0
    for i in range(3):
        a0, a1 = box[0][i], box[1][i]
        lo, hi = max(a0, dom[0][i]), min(a1, dom[1][i])
        vol *= max(a1 - a0, 0.0)
        inter *= max(hi - lo, 0.0)
    if vol <= 0.0:          # a flat or point-like object: inside when its box lies within the domain's
        return 1.0 if all(dom[0][i] <= box[0][i] and box[1][i] <= dom[1][i] for i in range(3)) else 0.0
    return inter / vol


def op_fluid_domain_report(params):
    """A fluid domain's simulation grid and the flows and obstacles it will see, before a bake: the cell size, the
    cells per axis, flows outside it or of the wrong kind, and objects thinner than its cells. Read-only.

    params:
      object (str)        the DOMAIN (default the scene's only one)
      minCells (float)    a flow or effector thinner than this many cells is listed (default 2 - a design choice: the
                          grid holds no feature smaller than a cell)
      listLimit (int)     participant rows listed (default 50)
    THE GRID, as Mantaflow sizes it (fluid.cc, the domain's base resolution): the domain's longest side gets
    resolutionMax cells, each other side its length over the cell size rounded, at least 4; cells = the product.
    Sizes are the domain mesh's bounds times its object scale.
    Reply: domainType, resolutionMax, cellSize, grid [x, y, z], cells, domainSize, useAdaptiveDomain, useNoise and
    noiseScale (gas), useMesh (liquid), cacheType, cacheDirectory, cacheFrames vs sceneFrames, participants [{object,
    role, kind, behavior, source, insideShare, thinnestCells, use}], findings [{kind, object, detail}], clean.
    """
    reject_unknown(params, FLUID_DOMAIN_REPORT_PARAMS, "fluid_domain_report")
    tail = _MEASURED
    sc = bpy.context.scene
    name = take(params, "object", kind=str)
    if name is not None:
        obj = get_object(name)
        mod = next((m for m in obj.modifiers if m.type == "FLUID" and getattr(m, "fluid_type", None) == "DOMAIN"),
                   None)
        if mod is None:
            raise MifOpError("'%s' is not a fluid DOMAIN - add_fluid type DOMAIN makes one. %s" % (obj.name, tail))
    else:
        found = _domains(sc)
        if len(found) != 1:
            raise MifOpError("the scene has %d fluid domains (%s) - name one with object. %s"
                             % (len(found), ", ".join(o.name for o, _m in found) or "none", tail))
        obj, mod = found[0]
    min_cells = take_float(params, "minCells", default=2.0)
    if not (math.isfinite(min_cells) and min_cells > 0):
        raise MifOpError("minCells is a number above 0, not %r. %s" % (min_cells, tail))
    limit = _list_limit(params, tail)
    ds = mod.domain_settings
    res = int(ds.resolution_max)
    size = _local_size(obj)
    longest = max(size)
    if longest <= 0.0:
        raise MifOpError("domain '%s' has no size (its mesh is flat or empty). %s" % (obj.name, tail))
    cell = longest / res
    grid = [res if s == longest else max(int(s / cell + 0.5), 4) for s in size]
    deps = bpy.context.evaluated_depsgraph_get()
    dbox = _world_box(obj, deps)
    findings, parts = [], []
    for o in sc.objects:
        if o is obj:
            continue
        for m in o.modifiers:
            if m.type != "FLUID" or getattr(m, "fluid_type", None) not in ("FLOW", "EFFECTOR"):
                continue
            box = _world_box(o, deps)
            share = _inside_share(box, dbox)
            dims = [box[1][i] - box[0][i] for i in range(3)]
            thin = min(dims) / cell
            row = {"object": o.name, "role": m.fluid_type, "insideShare": round(share, 4),
                   "thinnestCells": round(thin, 3)}
            if m.fluid_type == "FLOW":
                fs = m.flow_settings
                row.update({"kind": fs.flow_type, "behavior": fs.flow_behavior, "source": fs.flow_source,
                            "use": bool(fs.use_flow) if hasattr(fs, "use_flow") else True})
                if fs.flow_type not in _FLOW_MATCH.get(ds.domain_type, ()):
                    findings.append({"kind": "wrongFlowType", "object": o.name,
                                     "detail": "a %s flow in a %s domain emits nothing: a GAS domain takes SMOKE, FIRE "
                                               "or BOTH, a LIQUID domain LIQUID" % (fs.flow_type, ds.domain_type)})
                if fs.flow_behavior == "GEOMETRY":
                    findings.append({"kind": "emitsOnce", "object": o.name,
                                     "detail": "flow behavior GEOMETRY turns the mesh into fluid once; INFLOW emits "
                                               "every frame"})
            else:
                es = m.effector_settings
                row.update({"kind": es.effector_type, "use": bool(es.use_effector)})
            if share <= 0.0:
                findings.append({"kind": "outsideDomain", "object": o.name,
                                 "detail": "its bounding box does not reach into the domain's, so the simulation never "
                                           "sees it"})
            elif share < 1.0:
                row["partlyOutside"] = True
            if share > 0.0 and thin < min_cells:
                findings.append({"kind": "thinnerThanCells", "object": o.name,
                                 "detail": "its thinnest side is %.3g cells (cell %.4g); the grid holds nothing "
                                           "smaller than a cell - raise resolutionMax or thicken it" % (thin, cell)})
            parts.append(row)
    root = bpy.path.abspath(ds.cache_directory) if ds.cache_directory else ""
    others = [o.name for o, m in _domains(sc) if o is not obj and m.domain_settings.cache_directory
              and os.path.normcase(os.path.abspath(bpy.path.abspath(m.domain_settings.cache_directory)))
              == os.path.normcase(os.path.abspath(root))]
    if others:
        findings.append({"kind": "sharedCacheDirectory", "object": obj.name,
                         "detail": "domain(s) %s bake into the same folder, so each bake overwrites the other's frames"
                                   % ", ".join(others)})
    if not parts:
        findings.append({"kind": "noFlow", "object": obj.name,
                         "detail": "no FLOW or EFFECTOR object in the scene: the domain has nothing to simulate"})
    out = {"object": obj.name, "domainType": ds.domain_type, "resolutionMax": res, "cellSize": round(cell, 6),
           "grid": grid, "cells": grid[0] * grid[1] * grid[2], "domainSize": _r(size),
           "useAdaptiveDomain": bool(ds.use_adaptive_domain), "cacheType": ds.cache_type,
           "cacheDirectory": root or None, "cacheFrames": [int(ds.cache_frame_start), int(ds.cache_frame_end)],
           "sceneFrames": [int(sc.frame_start), int(sc.frame_end)],
           "participants": parts[:limit], "participantCount": len(parts), "findings": findings,
           "clean": not findings}
    if ds.domain_type == "GAS":
        out["useNoise"] = bool(ds.use_noise)
        out["noiseScale"] = int(ds.noise_scale)
    else:
        out["useMesh"] = bool(ds.use_mesh)
    # BLENDER'S OWN GRID, on the EVALUATED domain only: the original's domain_resolution reads 0, 0, 0 even after a bake
    # (measured on 3.6.23), while the evaluated copy holds the grid Mantaflow built once it has simulated a frame.
    ev_mod = obj.evaluated_get(deps).modifiers.get(mod.name)
    ev_res = getattr(getattr(ev_mod, "domain_settings", None), "domain_resolution", None)
    if ev_res is not None and any(int(v) for v in ev_res):
        out["bakedGrid"] = [int(v) for v in ev_res]
    return out


# -------------------------------------------------------------------------------------------------- sim_cache_report

SIM_CACHE_REPORT_PARAMS = ("objects", "listLimit")
_BPHYS = re.compile(r"^(.+)_(\d{6})_(\d{2})\.bphys$")


def _id_hex(name):
    return "".join("%02X" % b for b in name.encode("utf-8"))


def _disk_dir(pc):
    """Where a point cache's files are, or None: its external folder, or blendcache_<file> beside the saved .blend."""
    if getattr(pc, "use_external", False):
        return bpy.path.abspath(pc.filepath) if pc.filepath else None
    blend = bpy.data.filepath
    if not blend:
        return None
    return os.path.join(os.path.dirname(blend), "blendcache_" + os.path.splitext(os.path.basename(blend))[0])


def _pc_row(pc, owner_id_name, kind, owner, label, sc):
    disk = bool(pc.use_disk_cache) or bool(getattr(pc, "use_external", False))
    row = {"kind": kind, "object": owner, "cache": label, "name": pc.name or None,
           "frames": [int(pc.frame_start), int(pc.frame_end)], "isBaked": bool(pc.is_baked),
           "isOutdated": bool(getattr(pc, "is_outdated", False)), "info": pc.info or None,
           "storage": "EXTERNAL" if getattr(pc, "use_external", False) else ("DISK" if disk else "MEMORY"),
           "coversSceneRange": pc.frame_start <= sc.frame_start and pc.frame_end >= sc.frame_end}
    if disk:
        folder = _disk_dir(pc)
        row["directory"] = folder
        prefix = pc.name or _id_hex(owner_id_name)
        files, size, frames = 0, 0, []
        if folder and os.path.isdir(folder):
            for fn in os.listdir(folder):
                m = _BPHYS.match(fn)
                if m and m.group(1) == prefix and int(m.group(3)) == max(int(pc.index), 0):
                    files += 1
                    frames.append(int(m.group(2)))
                    try:
                        size += os.path.getsize(os.path.join(folder, fn))
                    except OSError:
                        pass
        row.update({"filePrefix": prefix, "filesOnDisk": files, "bytesOnDisk": size,
                    "framesOnDisk": [min(frames), max(frames)] if frames else None})
    return row


def op_sim_cache_report(params):
    """Every simulation cache in the scene and where it lives: memory, disk or an external folder, the files and bytes
    it holds on disk, whether it is baked, outdated or short of the scene's range - and two fluid domains baking into
    one folder. Read-only.

    params:
      objects [str]     only these objects' caches (the rigid body world's is listed whenever it exists)
      listLimit (int)   cache rows listed (default 50)
    Point caches: the rigid body world, each cloth and soft body, each particle system, each dynamic paint surface.
    A disk cache is the files <name or the owner's name in hex>_<frame>_<index>.bphys in blendcache_<file> beside the
    saved .blend (or the external folder). A fluid domain's cache is its cache directory, read per subfolder.
    Reply: caches [{kind, object, cache, storage, frames, isBaked, isOutdated, info, coversSceneRange, directory,
    filesOnDisk, bytesOnDisk, framesOnDisk}], totals {caches, baked, bytesOnDisk}, findings [{kind, cache, detail}],
    blendSaved.
    """
    reject_unknown(params, SIM_CACHE_REPORT_PARAMS, "sim_cache_report")
    tail = _MEASURED
    sc = bpy.context.scene
    names = params.get("objects")
    if names is not None:
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise MifOpError("objects is a non-empty list of object names, not %r. %s" % (names, tail))
        missing = [n for n in names if bpy.data.objects.get(n) is None]
        if missing:
            raise MifOpError("no object named %s. %s" % (", ".join(missing), tail))
        pool = [bpy.data.objects[n] for n in names]
    else:
        pool = list(sc.objects)
    limit = _list_limit(params, tail)
    rows = []
    rbw = getattr(sc, "rigidbody_world", None)
    if rbw is not None and rbw.point_cache is not None:
        rows.append(_pc_row(rbw.point_cache, sc.name, "rigidbody", None, "RigidBodyWorld", sc))
    fluid = []
    for o in pool:
        for m in o.modifiers:
            if m.type in ("CLOTH", "SOFT_BODY") and m.point_cache is not None:
                rows.append(_pc_row(m.point_cache, o.name, m.type.lower(), o.name, m.name, sc))
            elif m.type == "DYNAMIC_PAINT" and getattr(m, "canvas_settings", None) is not None:
                for surf in m.canvas_settings.canvas_surfaces:
                    if surf.point_cache is not None and surf.surface_format != "IMAGE":
                        rows.append(_pc_row(surf.point_cache, o.name, "dynamic_paint", o.name, surf.name, sc))
            elif m.type == "FLUID" and getattr(m, "fluid_type", None) == "DOMAIN":
                fluid.append((o, m.domain_settings))
        for ps in getattr(o, "particle_systems", ()):
            if getattr(ps.settings, "type", "EMITTER") in ("EMITTER", "HAIR") and ps.point_cache is not None:
                rows.append(_pc_row(ps.point_cache, o.name, "particles", o.name, ps.name, sc))
    dirs = {}
    for o, ds in fluid:
        root = bpy.path.abspath(ds.cache_directory) if ds.cache_directory else ""
        sub_rows, files, size, data_frames = {}, 0, 0, []
        if root and os.path.isdir(root):
            for sub in sorted(os.listdir(root)):
                path = os.path.join(root, sub)
                if not os.path.isdir(path):
                    continue
                names_in = os.listdir(path)
                fr = fluid_frame_numbers(names_in)
                sub_rows[sub] = [min(fr), max(fr), len(fr)] if fr else [None, None, 0]
                if sub == "data":
                    data_frames = fr
                for fn in names_in:
                    fp = os.path.join(path, fn)
                    if os.path.isfile(fp):
                        files += 1
                        try:
                            size += os.path.getsize(fp)
                        except OSError:
                            pass
        lo, hi = int(ds.cache_frame_start), int(ds.cache_frame_end)
        stored = len([f for f in data_frames if lo <= f <= hi])
        rows.append({"kind": "fluid", "object": o.name, "cache": "domain", "storage": "DISK",
                     "cacheType": ds.cache_type, "frames": [lo, hi], "isBaked": stored >= hi - lo + 1,
                     "framesStored": stored, "directory": root or None, "subfolders": sub_rows or None,
                     "filesOnDisk": files, "bytesOnDisk": size,
                     "coversSceneRange": lo <= sc.frame_start and hi >= sc.frame_end})
        if root:
            dirs.setdefault(os.path.normcase(os.path.abspath(root)), []).append(o.name)
    findings = []
    for owners in dirs.values():
        if len(owners) > 1:
            findings.append({"kind": "sharedFluidCache", "cache": ", ".join(owners),
                             "detail": "these domains bake into one folder, so each bake overwrites the other's frames"})
    for r in rows:
        label = "%s / %s" % (r["object"] or "scene", r["cache"])
        if r.get("isOutdated") and r.get("isBaked"):
            findings.append({"kind": "outdated", "cache": label,
                             "detail": "baked, and a setting changed since: the frames are from the old settings"})
        if r.get("isBaked") and not r["coversSceneRange"]:
            findings.append({"kind": "shortOfScene", "cache": label,
                             "detail": "baked %d-%d against the scene's %d-%d: frames past the bake show the rest "
                                       "state" % (r["frames"][0], r["frames"][1], sc.frame_start, sc.frame_end)})
        if r["storage"] == "DISK" and r["kind"] != "fluid" and not bpy.data.filepath:
            findings.append({"kind": "diskCacheUnsaved", "cache": label,
                             "detail": "a disk cache goes beside the saved .blend, and this file is not saved"})
        if r["storage"] in ("DISK", "EXTERNAL") and r["kind"] != "fluid" and r.get("isBaked") and not r.get(
                "filesOnDisk"):
            findings.append({"kind": "filesMissing", "cache": label,
                             "detail": "marked baked to disk, and no cache file is in %s" % r.get("directory")})
    totals = {"caches": len(rows), "baked": sum(1 for r in rows if r.get("isBaked")),
              "bytesOnDisk": sum(r.get("bytesOnDisk") or 0 for r in rows)}
    return {"scene": sc.name, "sceneFrames": [int(sc.frame_start), int(sc.frame_end)],
            "blendSaved": bool(bpy.data.filepath), "caches": rows[:limit], "cachesTruncated": len(rows) > limit,
            "totals": totals, "findings": findings, "clean": not findings}


# --------------------------------------------------------------------------------------------------- set_force_field

SET_FORCE_FIELD_PARAMS = ("object", "type", "remove", "strength", "flow", "noise", "seed", "shape", "falloffType",
                          "falloffPower", "minDistance", "maxDistance", "settings")
# THE CURATED NAMES, the same spellings create_force_field takes; min/maxDistance also switch their gate on.
_FIELD_CURATED = {"strength": "strength", "flow": "flow", "noise": "noise", "seed": "seed", "shape": "shape",
                  "falloffType": "falloff_type", "falloffPower": "falloff_power", "minDistance": "distance_min",
                  "maxDistance": "distance_max"}
_FIELD_DENY = ("type",)                # the type is its own key: changing it is a different field


def _static_check(key, value, tail):
    """Refuse a FieldSettings value this build cannot take, from the RNA definition alone - before a field exists."""
    rna = bpy.types.FieldSettings.bl_rna.properties.get(key)
    if rna is None or key.startswith("bl_") or key in _FIELD_DENY:
        have = sorted(p.identifier for p in bpy.types.FieldSettings.bl_rna.properties
                      if not p.is_readonly and not p.identifier.startswith("bl_") and p.identifier not in _FIELD_DENY)
        raise MifOpError("a force field has no writable setting '%s'. It has: %s. %s" % (key, ", ".join(have), tail))
    if rna.is_readonly:
        raise MifOpError("'%s' is read-only on a force field. %s" % (key, tail))
    t = rna.type
    if t == "ENUM" and not rna.is_enum_flag:
        valid = [i.identifier for i in rna.enum_items]
        if not isinstance(value, str) or value.upper() not in [v.upper() for v in valid]:
            raise MifOpError("'%s' is not a valid %s here. Available: %s. %s" % (value, key, ", ".join(valid), tail))
    elif t == "BOOLEAN" and getattr(rna, "array_length", 0) == 0:
        if not isinstance(value, bool):
            raise MifOpError("%s is true or false, not %r. %s" % (key, value, tail))
    elif t in ("FLOAT", "INT") and getattr(rna, "array_length", 0) == 0:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise MifOpError("%s is a finite number, not %r. %s" % (key, value, tail))
        if t == "INT" and float(value) != int(value):
            raise MifOpError("%s is a whole number, not %r. %s" % (key, value, tail))
    elif t == "POINTER":
        if value is not None and not isinstance(value, str):
            raise MifOpError("%s takes a datablock name or null, not %r. %s" % (key, value, tail))


def _field_state(f):
    return {"type": f.type, "shape": f.shape, "strength": round(float(f.strength), 6),
            "flow": round(float(f.flow), 6), "noise": round(float(f.noise), 6), "seed": int(f.seed),
            "falloffType": f.falloff_type, "falloffPower": round(float(f.falloff_power), 6),
            "useMinDistance": bool(f.use_min_distance), "minDistance": round(float(f.distance_min), 6),
            "useMaxDistance": bool(f.use_max_distance), "maxDistance": round(float(f.distance_max), 6)}


def op_set_force_field(params):
    """Make any object a force field, change the field it has, or take it off - wind from a mesh's surface, a vortex on
    an existing empty, a field's falloff and distances - every setting read back.

    params:
      object (str)           required: any object (a mesh's field can use its surface, shape SURFACE or POINTS)
      type (str)             WIND, FORCE, VORTEX, TURBULENCE ... (this build's list): attach a field or change its type
      remove (bool)          take the field off (type NONE); nothing else with it
      strength, flow, noise, seed, shape, falloffType, falloffPower   create_force_field's names
      minDistance / maxDistance (float)   also switch use_min_distance / use_max_distance on
      settings {identifier: value}        any other FieldSettings property by its RNA name (wind_factor,
                                          use_absorption, z_direction ...)
    Every value is checked against this build's FieldSettings definition before anything is written; an object
    with no field gets one from Blender's own forcefield_toggle. ALL OR NOTHING.
    Reply: object, attached (a field was added by this call), typeBefore, written {name: value read back}, field
    (type, shape, strength, flow, noise, seed, falloff, distances), before.
    """
    reject_unknown(params, SET_FORCE_FIELD_PARAMS, "set_force_field")
    tail = _CHANGED
    obj = get_object(take(params, "object", required=True, kind=str))
    require_editable(obj)
    remove = take_bool(params, "remove", default=False)
    has = obj.field is not None and obj.field.type != "NONE"
    if remove:
        extra = sorted(k for k in params if k not in ("object", "remove") and params.get(k) is not None)
        if extra:
            raise MifOpError("remove takes only object, not %s. %s" % (", ".join(extra), tail))
        if not has:
            raise MifOpError("'%s' has no force field to remove. %s" % (obj.name, tail))
        before = _field_state(obj.field)
        obj.field.type = "NONE"
        return {"object": obj.name, "removed": True, "typeBefore": before["type"], "type": obj.field.type,
                "before": before}
    ftype = take(params, "type", kind=str)
    valid_types = [i.identifier for i in bpy.types.FieldSettings.bl_rna.properties["type"].enum_items
                   if i.identifier != "NONE"]
    if ftype is not None:
        match = [v for v in valid_types if v == str(ftype).upper()]
        if not match:
            raise MifOpError("type '%s' is not a force field on Blender %s. Types: %s. %s"
                             % (ftype, bpy.app.version_string, ", ".join(valid_types), tail))
        ftype = match[0]
    elif not has:
        raise MifOpError("'%s' has no force field - pass type to add one (%s). %s"
                         % (obj.name, ", ".join(valid_types), tail))
    writes = []
    for key, attr in _FIELD_CURATED.items():
        if params.get(key) is not None:
            writes.append((key, attr, params[key]))
    settings = params.get("settings")
    if settings is not None:
        if not isinstance(settings, dict) or not settings:
            raise MifOpError("settings is a non-empty object of {identifier: value}. %s" % tail)
        curated_attrs = {a for _k, a, _v in writes}
        for k, v in settings.items():
            if k in curated_attrs:
                raise MifOpError("%s is given twice - by its name and in settings. %s" % (k, tail))
            writes.append((k, k, v))
    if ftype is None and not writes:
        raise MifOpError("nothing to set: pass type, a setting or remove. %s" % tail)
    for key, attr, value in writes:
        _static_check(attr, value, tail)
    for key in ("minDistance", "maxDistance", "falloffPower", "flow"):
        v = params.get(key)
        if v is not None and float(v) < 0:
            raise MifOpError("%s is 0 or more, not %r. %s" % (key, v, tail))
    type_before = obj.field.type if obj.field is not None else None
    before = _field_state(obj.field) if has else None
    attached = False
    if obj.field is None:
        win = bpy.context.window or next(iter(bpy.context.window_manager.windows), None)
        with bpy.context.temp_override(window=win, object=obj, active_object=obj, selected_objects=[obj],
                                       selected_editable_objects=[obj]):
            bpy.ops.object.forcefield_toggle()
        if obj.field is None:
            raise MifOpError("Blender's forcefield_toggle gave '%s' no field. %s" % (obj.name, tail))
        attached = True
    f = obj.field
    snap = {}
    for _key, attr, _v in writes:
        val = getattr(f, attr)
        snap[attr] = val if not hasattr(val, "__len__") or isinstance(val, str) else list(val)
    snap_type = f.type
    written = {}
    try:
        if ftype is not None:
            f.type = ftype
            if not has:
                attached = True
        for key, attr, value in writes:
            if attr in ("distance_min", "distance_max"):
                setattr(f, "use_min_distance" if attr == "distance_min" else "use_max_distance", True)
            written[key] = write_rna_property(f, attr, value, tail, "force field on '%s'" % obj.name, "force field",
                                              _FIELD_DENY)
    except MifOpError:
        for attr, val in snap.items():
            try:
                setattr(f, attr, val)
            except (TypeError, ValueError, AttributeError):
                pass
        f.type = snap_type if not attached else "NONE"
        raise
    return {"object": obj.name, "attached": attached and not has, "typeBefore": type_before,
            "written": written, "field": _field_state(f), "before": before}


OPS = {
    "cloth_sewing": op_cloth_sewing,
    "cloth_intersection_report": op_cloth_intersection_report,
    "fluid_domain_report": op_fluid_domain_report,
    "sim_cache_report": op_sim_cache_report,
    "set_force_field": op_set_force_field,
}
