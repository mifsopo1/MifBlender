# Copyright 2026 Mifsopo. All Rights Reserved.
"""Terrain shaping over the voxels: fractal-noise ground, building pads, roads, slope paint,
rivers, lakes, caves and an export to image files. The composites of domain_world.py (the heightmap writer, the
chunked voxel reader and writer, the write gate, the surface convention) do every Studio call; this module only plans.

THE COLUMN MODEL. A region is read whole (domain_world._read_block, one byte a cell on plugin 0.15.0+), and each
4-stud column's ground is the surface Studio draws over its top non-empty cell j with occupancy o:
    drawn = 4 (y0 + j) + 2 + 4 o           (domain_world.SURFACE_LIFT, RB1150: half a cell above the solid)
A column is set to a drawn height h by filling solid to h - 2: cells under both the old and the new top are left as they
are (a cave under a pad stays a cave), cells above the new top are emptied, the cell the new top lands in holds the
fraction. Water is drawn differently (RB3120, measured on 0.748): the water surface is the top of the liquid itself,
4 (y0 + j) + 4 l for the top liquid cell's LiquidOccupancy l, with no lift, so a level L fills liquid 1 in every cell
under L and (L - bottom) / 4 in the cell L lands in.

EVERY WRITE: a dry run first (dry_run true answers the plan and writes nothing), then one domain_world._write_block of
the smallest box holding every changed cell - one undo step (the write's own undo group; RB3121: a two-chunk water
write was taken back whole by one rbx_undo) - then that box read back cell by cell, and the drawn surface read back
by terrain-only rays where the tool promised a height. Writes go through domain_world's gate (decision 6).

NEVER RAISE: every failure is {"ok": False, ...}.
"""
import functools
import heapq
import math
import os
import hashlib
from typing import Any

from mif_roblox import domain_world as W  # noqa: E402 - tools.py imports this module after domain_world
from mif_roblox import tools as T  # noqa: E402

__all__ = []

# domain_world's constants as literals: this module may load mid-import of domain_world (a suite that imports it
# first starts tools.py, which imports this); test_roblox_terrain2 RT100 checks they agree.
VOXEL = 4
LIFT = 2.0
OCC_TOL = 0.01
DEFAULT_Y = [-128, 256]            # studs: the height read when y_range is not given (the scratch box's middle)
MAX_READ = 1 << 20                 # cells one tool reads
MAX_POINTS = 200                   # polyline points
RAY_SAMPLES = 64                   # surface rays a write reads back at most
GRADE_BASE = 16                    # studs of line a road's read-back grade is measured over (RB3124)
FLAT_TOL = 0.25                    # studs: a flat interior column's drawn height read back (RB3122)
EDGE_TOL = 1.0            # studs: outside the 3x3 neighbourhood's range, as rbx_terrain_heightmap judges
WATER_TOL = 0.1                    # studs: a water level read back by a ray that sees water (RB3120: 16.0 and 13.98)
# How far from the occupancy rule Studio draws a flat patch's top, by its material (RB3122, measured on 0.748: patches
# of 5 x 5 columns with the top cell at occupancy 0.1, 0.3, 0.6 and 0.9, the worst gap rounded up). Asphalt, Glacier,
# Grass, Ground, LeafyGrass, Limestone, Mud, Salt, Sand, Sandstone and Snow draw the rule within 0.01 stud; Brick and
# WoodPlanks draw every top at the cell's top (up to 2 studs off the rule), Concrete and Pavement in steps, the rough
# ones with relief. A read-back ray is judged within this of its plan when its hit carries the material.
RELIEF = {"Basalt": 0.75, "Brick": 2.0, "Cobblestone": 0.25, "Concrete": 1.0, "CrackedLava": 0.25, "Ice": 0.3,
          "Pavement": 0.5, "Rock": 1.25, "Slate": 0.25, "WoodPlanks": 2.0}
# Smooth terrain's own materials: WriteVoxels refuses the part-only ones, and Water is liquid, never a solid material.
TERRAIN_MATERIALS = ("Asphalt", "Basalt", "Brick", "Cobblestone", "Concrete", "CrackedLava", "Glacier", "Grass",
                     "Ground", "Ice", "LeafyGrass", "Limestone", "Mud", "Pavement", "Rock", "Salt", "Sand",
                     "Sandstone", "Slate", "Snow", "WoodPlanks")


def _tool(fn):
    """Export fn, never raise, and post its verdict to the panel's journal as tools._reports does."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        T._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


def _num(x):
    return W._num(x)


def _r(x, n=3):
    return None if x is None else round(x, n)


def _material(name, what="material"):
    """None when name is a solid terrain material, else the refusal."""
    if name == "Water":
        return _no("%s Water: water is liquid, not a solid material (a river or lake fills it)" % what)
    if name not in TERRAIN_MATERIALS:
        return _no("%s %r is not a terrain material; one of %s" % (what, name, ", ".join(TERRAIN_MATERIALS)),
                   refusedRule="type")
    return W._valid_material(name)


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- noise (2D gradient, 3D value), seeded
def _hash(*ints):
    h = 2166136261
    for v in ints:
        h = ((h ^ (v & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 2246822519) & 0xFFFFFFFF
    h ^= h >> 13
    return h


_GRAD2 = [(math.cos(a * math.pi / 8), math.sin(a * math.pi / 8)) for a in range(16)]


def perlin2(x, z, seed):
    """2D gradient noise, about -1..1, 0 on the lattice; the same for the same seed."""
    i, k = math.floor(x), math.floor(z)
    fx, fz = x - i, z - k
    u, v = fx * fx * fx * (fx * (fx * 6 - 15) + 10), fz * fz * fz * (fz * (fz * 6 - 15) + 10)

    def g(a, b, dx, dz):
        gx, gz = _GRAD2[_hash(a, b, seed) & 15]
        return gx * dx + gz * dz
    n00, n10 = g(i, k, fx, fz), g(i + 1, k, fx - 1, fz)
    n01, n11 = g(i, k + 1, fx, fz - 1), g(i + 1, k + 1, fx - 1, fz - 1)
    a = n00 + (n10 - n00) * u
    b = n01 + (n11 - n01) * u
    return (a + (b - a) * v) * 1.4142


def value3(x, y, z, seed):
    """3D value noise, 0..1, trilinear with a smoothstep; the same for the same seed."""
    i, j, k = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - i, y - j, z - k
    u, v, w = _smooth(fx), _smooth(fy), _smooth(fz)

    def c(a, b, d):
        return (_hash(a, b, d, seed) & 0xFFFF) / 65535.0
    x00 = c(i, j, k) + (c(i + 1, j, k) - c(i, j, k)) * u
    x10 = c(i, j + 1, k) + (c(i + 1, j + 1, k) - c(i, j + 1, k)) * u
    x01 = c(i, j, k + 1) + (c(i + 1, j, k + 1) - c(i, j, k + 1)) * u
    x11 = c(i, j + 1, k + 1) + (c(i + 1, j + 1, k + 1) - c(i, j + 1, k + 1)) * u
    y0 = x00 + (x10 - x00) * v
    y1 = x01 + (x11 - x01) * v
    return y0 + (y1 - y0) * w


def fbm2(x, z, seed, octaves, persistence, lacunarity, ridged):
    """Fractal sum of perlin2 octaves, 0..1: (1 - ridged) of the plain sum and ridged of the ridge form (1 - |n|)^2."""
    amp, freq, total, norm, ridge = 1.0, 1.0, 0.0, 0.0, 0.0
    for o in range(octaves):
        n = perlin2(x * freq, z * freq, seed + 101 * o)
        total += amp * (n * 0.5 + 0.5)
        ridge += amp * (1 - abs(n)) ** 2
        norm += amp
        amp *= persistence
        freq *= lacunarity
    plain, rid = total / norm, ridge / norm
    return min(1.0, max(0.0, (1 - ridged) * plain + ridged * rid))


def noise_heights(nx, nz, origin, base, amplitude, scale, octaves, persistence, lacunarity, ridged, seed):
    """[z][x] heights in studs above origin's y, one per 4-stud column, sampled at the column centres in world x, z (so
    two tiles side by side meet)."""
    out = []
    for k in range(nz):
        wz = origin[2] + (k + 0.5) * VOXEL
        out.append([base + amplitude * fbm2((origin[0] + (i + 0.5) * VOXEL) / scale, wz / scale, seed, octaves,
                                            persistence, lacunarity, ridged) for i in range(nx)])
    return out


# ---------------------------------------------------------------- regions, columns
def _y_cells(y_range):
    yr = DEFAULT_Y if y_range is None else y_range
    if not W._vec(yr, 2) or yr[1] <= yr[0]:
        return None, None, "y_range is [low, high] in studs, high above low"
    return int(math.floor(yr[0] / VOXEL)), int(math.ceil(yr[1] / VOXEL)), None


def _xz_cells(lo, hi):
    """Studs [x, z] min and max -> cell ranges, aligned outward."""
    return ([int(math.floor(lo[0] / VOXEL)), int(math.floor(lo[1] / VOXEL))],
            [int(math.ceil(hi[0] / VOXEL)), int(math.ceil(hi[1] / VOXEL))])


def _read(c0, c1, water=False):
    n = W._count(c0, c1)
    if n > MAX_READ:
        return None, _no("the region is %d cells, over %d a call: make it smaller or narrow y_range" % (n, MAX_READ),
                         refusedRule="budget", region=W._studs(c0, c1))
    block, err = W._read_block(c0, c1, water=water)
    if err:
        return None, dict(err, ok=False, error="reading the terrain: %s" % err.get("error"))
    return block, None


def _copy(block):
    out = {"mat": [[col[:] for col in plane] for plane in block["mat"]],
           "occ": [[col[:] for col in plane] for plane in block["occ"]]}
    out["liq"] = None if block.get("liq") is None else [[col[:] for col in plane] for plane in block["liq"]]
    return out


def _solid(m, o):
    """A solid cell: ReadVoxels names a water cell Water with its liquid as occupancy, and that is not ground."""
    return m != "Air" and m != "Water" and (o or 0) > 0


def top_cell(block, i, k):
    """The index of column (i, k)'s top non-empty cell, or None."""
    mat, occ = block["mat"][i], block["occ"][i]
    for j in range(len(mat) - 1, -1, -1):
        if _solid(mat[j][k], occ[j][k]):
            return j
    return None


def ground(block, c0, i, k):
    """(drawn height, material, top edge) of column (i, k): where Studio draws its ground; (None, None, False) empty."""
    j = top_cell(block, i, k)
    if j is None:
        return None, None, False
    o = block["occ"][i][j][k]
    edge = j == len(block["mat"][i]) - 1 and o >= 1 - OCC_TOL
    return (c0[1] + j) * VOXEL + LIFT + VOXEL * o, block["mat"][i][j][k], edge


def heights(block, c0):
    """[x][z] drawn heights (None where empty) and the columns whose ground reaches the region's top."""
    n = W._dims(block["mat"])
    hs, edges = [[None] * n[2] for _ in range(n[0])], []
    for i in range(n[0]):
        for k in range(n[2]):
            h, _m, edge = ground(block, c0, i, k)
            hs[i][k] = h
            if edge:
                edges.append([(c0[0] + i + 0.5) * VOXEL, (c0[2] + k + 0.5) * VOXEL])
    return hs, edges


def set_height(block, c0, i, k, h, fill=None):
    """Column (i, k) drawn at h: solid to h - 2. Cells under both the old and the new top stay as they are; cells over
    the new top are emptied; raised cells take fill (default the column's own top material, else Ground). Returns
    False when h - 2 falls under the region's bottom (the region must reach lower)."""
    mat, occ = block["mat"][i], block["occ"][i]
    ny = len(mat)
    s = h - LIFT
    if s < c0[1] * VOXEL:
        return False
    jt = top_cell(block, i, k)
    own = mat[jt][k] if jt is not None else None
    for j in range(ny):
        yb = (c0[1] + j) * VOXEL
        want = min(1.0, max(0.0, (s - yb) / VOXEL))
        if want < W.MIN_OCC:
            want = 0.0
        m, o = mat[j][k], occ[j][k]
        if jt is not None and j < jt and want >= 1.0:
            continue
        if want == 0.0:
            if _solid(m, o):
                mat[j][k], occ[j][k] = "Air", 0.0
            continue
        if _solid(m, o):
            occ[j][k] = 1.0 if want >= 1.0 else round(want, 4)
        else:
            mat[j][k], occ[j][k] = fill or own or "Ground", 1.0 if want >= 1.0 else round(want, 4)
    return True


def paint_top(block, i, k, material, depth=2):
    """The top depth non-empty cells of column (i, k) take material; occupancy kept. How many cells changed."""
    mat, occ = block["mat"][i], block["occ"][i]
    done, changed = 0, 0
    for j in range(len(mat) - 1, -1, -1):
        if done >= depth:
            break
        if _solid(mat[j][k], occ[j][k]):
            if mat[j][k] != material:
                mat[j][k] = material
                changed += 1
            done += 1
        elif done:
            break
    return changed


def _changes(before, after):
    """(cells changed, box [a, b) of them in block indexes or None, materials gained by count)."""
    n = W._dims(before["mat"])
    lo, hi, count, gained = [n[0], n[1], n[2]], [-1, -1, -1], 0, {}
    bl, al = before.get("liq"), after.get("liq")
    for i in range(n[0]):
        bm, bo, am, ao = before["mat"][i], before["occ"][i], after["mat"][i], after["occ"][i]
        for j in range(n[1]):
            for k in range(n[2]):
                same = W._same_cell(am[j][k], ao[j][k], bm[j][k], bo[j][k],
                                    None if al is None else al[i][j][k], None if bl is None else bl[i][j][k])
                if not same:
                    count += 1
                    for d, v in enumerate((i, j, k)):
                        lo[d], hi[d] = min(lo[d], v), max(hi[d], v)
                    if _solid(am[j][k], ao[j][k]):
                        gained[am[j][k]] = gained.get(am[j][k], 0) + 1
                    elif al is not None and al[i][j][k] > 0:
                        gained["Water"] = gained.get("Water", 0) + 1
                    else:
                        gained["Air"] = gained.get("Air", 0) + 1
    if not count:
        return 0, None, {}
    return count, (lo, [h + 1 for h in hi]), dict(sorted(gained.items(), key=lambda kv: -kv[1]))


def _grid_of(block, a, b, key):
    return [[[block[key][x][y][z] for z in range(a[2], b[2])] for y in range(a[1], b[1])] for x in range(a[0], b[0])]


def commit(c0, before, after, label, what):
    """Write the smallest box holding every change as one undo step, then read it back cell by cell. (reply, None) or
    (None, failure). Nothing changed is a failure: the plan found nothing to do."""
    count, box, gained = _changes(before, after)
    if not count:
        return None, _no("%s: the plan changes no cell, so nothing was written" % what, cellsChanged=0)
    a, b = box
    w0 = [c0[d] + a[d] for d in range(3)]
    w1 = [c0[d] + b[d] for d in range(3)]
    gate = W._terrain_gate(w0, w1, what)
    if gate:
        return None, gate
    water = after.get("liq") is not None
    sent = {"mat": _grid_of(after, a, b, "mat"), "occ": _grid_of(after, a, b, "occ"),
            "liq": _grid_of(after, a, b, "liq") if water else None}
    w = W._write_block(w0, sent["mat"], sent["occ"], sent["liq"], label=label)
    if not w.get("ok"):
        return None, dict(w, ok=False, written=W._studs(w0, w1))
    got, err = W._read_block(w0, w1, water=water)
    if err:
        return None, dict(err, ok=False, writeCalls=w.get("calls"), undoGroup=w.get("undoGroup"),
                          error="written, but the voxel read-back failed: %s" % err.get("error"))
    bad, nbad = W._compare(w0, sent, got)
    return {"written": W._studs(w0, w1), "cellsChanged": count, "cellsWritten": W._count(w0, w1), "gained": gained,
            "writeCalls": w.get("calls"), "undoGroup": w.get("undoGroup"), "undoSteps": 1 if w.get("undoGroup") else None,
            "voxelsReadBack": nbad == 0, "voxelMismatches": nbad, "firstMismatches": bad[:10]}, None


def plan_reply(c0, before, after):
    count, box, gained = _changes(before, after)
    out = {"cellsChanged": count, "gained": gained}
    if box:
        out["wouldWrite"] = W._studs([c0[d] + box[0][d] for d in range(3)], [c0[d] + box[1][d] for d in range(3)])
    return out


# ---------------------------------------------------------------- read-back rays
def _ray(x, z, top, depth, water):
    """Straight down, terrain only. water true: the ray stops on water (ignoreWater false). (hit, None) or (None, err)."""
    if not water:
        return W._raycast_down(x, z, top, depth)
    params = {"$t": "RaycastParams", "filterType": "Include", "filter": [{"$t": "Instance", "path": W.TERRAIN}],
              "ignoreWater": False}
    r = W._call("Raycast", [W._w3([x, top, z]), W._w3([0, -depth, 0]), params], True, target=["Workspace"],
                cls="Workspace")
    if not r.get("ok"):
        return None, r
    hit = (r.get("returns") or [None])[0]
    if not isinstance(hit, dict) or hit.get("$t") != "RaycastResult":
        return {"hit": False}, None
    pos = W.V.decode(hit.get("position")) or {}
    return {"hit": True, "position": [pos.get("x"), pos.get("y"), pos.get("z")],
            "material": W._unwire(hit.get("material"))}, None


def _within(cols, material):
    """want_material for surface_check: material on a column whose 3x3 neighbourhood was all painted it (a column by the
    edge of a painted patch draws its neighbours' material blended in: a pad's edge read Grass, RB3122), else None."""
    cols = set(cols)
    return lambda i, k: material if all((a, b) in cols for a in (i - 1, i, i + 1) for b in (k - 1, k, k + 1)) else None


def _spread(items, limit):
    if len(items) <= limit:
        return list(items)
    step = len(items) / float(limit)
    return [items[int(s * step)] for s in range(limit)]


def surface_check(c0, targets, cols, top, tol_flat=FLAT_TOL, water=False, want_material=None):
    """Rays down at cols [(i, k)] (block indexes); each column's expected drawn height is targets[i][k]. A column whose
    3x3 neighbourhood all share its target must read within tol_flat of it; any other within EDGE_TOL of the
    neighbourhood's range (smooth terrain blends a column toward its neighbours, as rbx_terrain_heightmap judges it).
    want_material(i, k) -> a material the hit must carry, or None. (report, None) or (None, failure)."""
    nx, nz = len(targets), len(targets[0])
    samples, bad, worst = [], [], 0.0
    for i, k in cols:
        h = targets[i][k]
        if h is None:
            continue
        x, z = (c0[0] + i + 0.5) * VOXEL, (c0[2] + k + 0.5) * VOXEL
        hit, err = _ray(x, z, top, top - c0[1] * VOXEL + 8, water)
        if err:
            return None, dict(err, ok=False, error="the surface ray read-back failed: %s" % err.get("error"))
        near = [targets[a][b] for a in range(max(0, i - 1), min(nx, i + 2)) for b in range(max(0, k - 1), min(nz, k + 2))]
        near = [v for v in near if v is not None]
        flat = len(near) == 9 and max(near) - min(near) < 1e-6
        got = hit["position"][1] if hit.get("hit") else None
        s = {"x": x, "z": z, "expected": _r(h), "read": _r(got), "material": hit.get("material"), "flat": flat}
        if got is None:
            s["off"] = None
        elif flat:
            s["off"] = _r(abs(got - h))
        else:
            s["off"] = _r(max(0.0, min(near) - got, got - max(near)))
        relief = RELIEF.get(hit.get("material"), 0.0)
        ok = s["off"] is not None and s["off"] <= max(relief, tol_flat if flat else EDGE_TOL)
        if ok and want_material:
            m = want_material(i, k)
            if m and hit.get("material") != m:
                ok, s["wantMaterial"] = False, m
        if s["off"] is not None:
            worst = max(worst, s["off"])
        samples.append(s)
        if not ok:
            bad.append(s)
    rep = {"rays": len(samples), "flat": sum(1 for s in samples if s["flat"]), "worstOff": _r(worst),
           "reads": [[s["x"], s["z"], s["read"]] for s in samples][:RAY_SAMPLES],
           "tolerance": {"flat": tol_flat, "edge": EDGE_TOL, "relief": "RELIEF by the hit's material (RB3122)"}, "water": water, "failed": bad[:20], "verified": False}
    if not samples:
        rep["error"] = "no column with a promised height was sampled: nothing verified"
    elif bad:
        rep["error"] = "%d of %d rays read the surface off its plan" % (len(bad), len(samples))
    else:
        rep["verified"] = True
    return rep, None


def _finish(out, wrote, rays):
    out.update(wrote)
    out["surfaceReadBack"] = rays
    out["verified"] = bool(wrote.get("voxelsReadBack")) and bool(rays.get("verified"))
    out["ok"] = out["verified"]
    if not out["ok"]:
        out["error"] = "; ".join(e for e in (
            None if wrote.get("voxelsReadBack") else "%d cell(s) read back unlike the plan" % wrote.get("voxelMismatches"),
            rays.get("error")) if e)
    return out


# ---------------------------------------------------------------- polylines
def _polyline(points, need_y=False):
    if not isinstance(points, list) or not 2 <= len(points) <= MAX_POINTS:
        return None, "points is a list of 2-%d [x, z] (or [x, y, z]) in studs" % MAX_POINTS
    out = []
    for p in points:
        if W._vec(p, 2):
            out.append((float(p[0]), None, float(p[1])))
        elif W._vec(p, 3):
            out.append((float(p[0]), float(p[1]), float(p[2])))
        else:
            return None, "each point is [x, z] or [x, y, z] in studs"
    cum = [0.0]
    for a, b in zip(out, out[1:]):
        d = math.hypot(b[0] - a[0], b[2] - a[2])
        if d < 1e-6:
            return None, "two points in a row are the same place"
        cum.append(cum[-1] + d)
    return {"pts": out, "cum": cum, "length": cum[-1]}, None


def nearest(poly, x, z):
    """(distance, arc length) from (x, z) to the polyline."""
    best = (float("inf"), 0.0)
    pts, cum = poly["pts"], poly["cum"]
    for n in range(len(pts) - 1):
        ax, az, bx, bz = pts[n][0], pts[n][2], pts[n + 1][0], pts[n + 1][2]
        dx, dz = bx - ax, bz - az
        L2 = dx * dx + dz * dz
        t = min(1.0, max(0.0, ((x - ax) * dx + (z - az) * dz) / L2))
        d = math.hypot(x - (ax + t * dx), z - (az + t * dz))
        if d < best[0]:
            best = (d, cum[n] + t * math.sqrt(L2))
    return best


def _at(poly, s):
    """(x, z) at arc length s."""
    pts, cum = poly["pts"], poly["cum"]
    for n in range(len(pts) - 1):
        if s <= cum[n + 1] or n == len(pts) - 2:
            t = 0.0 if cum[n + 1] == cum[n] else min(1.0, max(0.0, (s - cum[n]) / (cum[n + 1] - cum[n])))
            return pts[n][0] + t * (pts[n + 1][0] - pts[n][0]), pts[n][2] + t * (pts[n + 1][2] - pts[n][2])
    return pts[-1][0], pts[-1][2]


def _interp(xs, ys, s):
    if s <= xs[0]:
        return ys[0]
    for n in range(len(xs) - 1):
        if s <= xs[n + 1]:
            t = (s - xs[n]) / (xs[n + 1] - xs[n]) if xs[n + 1] > xs[n] else 0.0
            return ys[n] + t * (ys[n + 1] - ys[n])
    return ys[-1]


def grade_profile(stations, hs, pinned, grade):
    """Heights along stations (arc lengths) limited to |dh/ds| <= grade, pinned stations held: forward and backward
    passes until nothing moves. (heights, the steepest grade left)."""
    h = list(hs)
    for _ in range(len(h) + 2):
        moved = False
        for order in (range(1, len(h)), range(len(h) - 2, -1, -1)):
            for n in order:
                m = n - 1 if order.start < order.stop else n + 1
                ds = abs(stations[n] - stations[m])
                lo, hi = h[m] - grade * ds, h[m] + grade * ds
                if not pinned[n] and not lo - 1e-9 <= h[n] <= hi + 1e-9:
                    h[n] = min(hi, max(lo, h[n]))
                    moved = True
        if not moved:
            break
    steep = max((abs(h[n + 1] - h[n]) / (stations[n + 1] - stations[n]) for n in range(len(h) - 1)
                 if stations[n + 1] > stations[n]), default=0.0)
    return h, steep


def _box_around(poly, reach, y_range):
    xs = [p[0] for p in poly["pts"]]
    zs = [p[2] for p in poly["pts"]]
    lo, hi = _xz_cells([min(xs) - reach, min(zs) - reach], [max(xs) + reach, max(zs) + reach])
    y0, y1, why = _y_cells(y_range)
    if why:
        return None, None, why
    return [lo[0], y0, lo[1]], [hi[0], y1, hi[1]], None


def _column_of(c0, n, x, z):
    i, k = int(math.floor(x / VOXEL)) - c0[0], int(math.floor(z / VOXEL)) - c0[2]
    return (i, k) if 0 <= i < n[0] and 0 <= k < n[2] else None


def _ground_or_fail(hs, edges, c0, cols, what):
    """A failure when any of the columns needed has its ground at the region's top (read taller)."""
    want = {(round((c0[0] + i + 0.5) * VOXEL, 3), round((c0[2] + k + 0.5) * VOXEL, 3)) for i, k in cols}
    hit = [e for e in edges if (round(e[0], 3), round(e[1], 3)) in want]
    if hit:
        return _no("%s: %d column(s) have ground up to the region's top, so their surface is above what was read: "
                   "raise y_range" % (what, len(hit)), topEdge=hit[:20])
    return None


# ================================================================ rbx_terrain_noise
@_tool
def rbx_terrain_noise(origin: list, size: list, base: float = 8.0, amplitude: float = 32.0, scale: float = 96.0,
                      octaves: int = 4, persistence: float = 0.5, lacunarity: float = 2.0, ridged: float = 0.0,
                      seed: int = 1, material: str = "Grass", bands: list = None, cliff: dict = None,
                      air_above: Any = None, verify_points: int = 64, dry_run: bool = False) -> dict:
    "Roblox Studio terrain: procedural ground from fractal noise, written through rbx_terrain_heightmap (one undo step, the drawn surface read back by its rays). origin [x, y, z] on the 4-stud grid is the minimum corner and size [x, z] the footprint in studs (one height per 4-stud column, at most 256 x 256 columns). Each column's drawn height above origin's y is base + amplitude x n, where n (0-1; with several octaves it gathers round 0.5, about 0.3-0.7 at 4) sums octaves (1-8) of seeded 2D gradient noise at world x, z over scale studs (the size of the largest feature), each next octave lacunarity times finer and persistence times weaker; ridged (0-1) blends in the ridge form (1 - |noise|) squared, sharp crests. seed picks the pattern: the same seed and world position give the same heights, so tiles side by side meet. bands [{material, below}] paint by height above origin's y (the first band whose below is over the column's height wins; material is above every band), and cliff {material, min_slope} paints slopes steeper than min_slope degrees first; they become the heightmap's paint rules. air_above as rbx_terrain_heightmap's (true or a height: empty the footprint above the new ground in the same undo step). verify_points is how many columns the heightmap's rays read back. dry_run true writes nothing and answers the heights (min, max, mean), the columns each material would get and the block the write would take. The reply carries the heightmap's own reply under heightmap."
    if not W._vec(origin) or any(float(v) % VOXEL for v in origin):
        return _no("origin is [x, y, z] in studs on the 4-stud grid")
    if not W._vec(size, 2) or min(size) < VOXEL:
        return _no("size is [x, z] in studs, at least 4 each")
    nx, nz = int(round(size[0] / VOXEL)), int(round(size[1] / VOXEL))
    if nx > 256 or nz > 256:
        return _no("size is at most 1024 x 1024 studs (256 x 256 columns) a call: write tiles")
    for name, v, lo, hi in (("base", base, -4096, 4096), ("amplitude", amplitude, 0, 2048), ("scale", scale, 4, 8192),
                            ("persistence", persistence, 0, 1), ("lacunarity", lacunarity, 1, 8), ("ridged", ridged, 0, 1)):
        if not _num(v) or not lo <= v <= hi:
            return _no("%s is a number from %g to %g" % (name, lo, hi))
    if not isinstance(octaves, int) or isinstance(octaves, bool) or not 1 <= octaves <= 8:
        return _no("octaves is a whole number from 1 to 8")
    if not isinstance(seed, int) or isinstance(seed, bool):
        return _no("seed is a whole number")
    bad = _material(material)
    if bad:
        return bad
    paint = []
    if cliff is not None:
        if not isinstance(cliff, dict) or set(cliff) - {"material", "min_slope"} or not _num(cliff.get("min_slope")):
            return _no("cliff is {material, min_slope} (degrees)")
        bad = _material(cliff.get("material"), "cliff material")
        if bad:
            return bad
        paint.append({"material": cliff["material"], "min_slope": float(cliff["min_slope"])})
    if bands is not None:
        if not isinstance(bands, list) or not bands:
            return _no("bands is a list of {material, below}")
        for b in bands:
            if not isinstance(b, dict) or set(b) - {"material", "below"} or not _num(b.get("below")):
                return _no("a band is {material, below} (studs above origin's y)")
            bad = _material(b.get("material"), "band material")
            if bad:
                return bad
        for b in sorted(bands, key=lambda b: b["below"]):
            paint.append({"material": b["material"], "max_height": float(b["below"])})
    hm = noise_heights(nx, nz, origin, base, amplitude, scale, octaves, persistence, lacunarity, ridged, seed)
    flat = [v for row in hm for v in row]
    out = {"origin": list(origin), "columns": [nx, nz], "seed": seed,
           "heights": {"min": _r(min(flat)), "max": _r(max(flat)), "mean": _r(sum(flat) / len(flat))},
           "paint": paint or None}
    if max(flat) <= 0:
        return dict(out, ok=False, ran=False, error="every height is 0 or below: raise base or amplitude")
    if dry_run:
        counts = {}
        for k in range(nz):
            for i in range(nx):
                m = W._paint(paint, material, hm[k][i], W._slope_deg(hm, i, k))
                counts[m] = counts.get(m, 0) + 1
        ny = max(1, int(math.ceil((max(flat) - LIFT) / VOXEL)))
        c0 = [int(v) // VOXEL for v in origin]
        return dict(out, ok=True, dryRun=True, written=False, painted=counts,
                    wouldWrite=W._studs(c0, [c0[0] + nx, c0[1] + ny, c0[2] + nz]))
    r = W.rbx_terrain_heightmap(list(origin), heights=hm, material=material, paint=paint or None,
                                verify_points=verify_points, air_above=air_above)
    out.update(ok=bool(r.get("ok")), verified=bool(r.get("verified")), heightmap=r,
               undoSteps=1 if r.get("undoGroup") else None, surface="drawn", surfaceConvention=W.SURFACE_CONVENTION)
    if not r.get("ok"):
        out["error"] = "the heightmap write: %s" % r.get("error")
    return out


# ================================================================ rbx_terrain_pad
@_tool
def rbx_terrain_pad(center: list, size: list, height: float = None, skirt: float = 8.0, material: str = None,
                    fill: str = None, y_range: list = None, dry_run: bool = False) -> dict:
    "Roblox Studio terrain: a flat building pad. center [x, z] and size [x, z] in studs give the pad's rectangle; height is the world height its surface is DRAWN at (default the median drawn ground under it now). Every column whose centre is inside the rectangle is set to height (filled up with fill, default each column's own top material, or cut down); in the skirt, skirt studs wide round it (0-64, default 8), a column's height blends from the pad's to its own by smoothstep of its distance out, so the edge meets the ground with no step. material paints the pad's top two cells (default: left as it is). y_range [low, high] in studs is the height read (default -128 to 256): a column whose ground reaches its top refuses (read taller), and the pad must stand over its bottom. Read back: the written box cell by cell, and terrain-only rays at up to 64 pad and skirt columns: a column inside the flat pad within 0.25 stud of height, a column by the edge within 1 stud of its neighbourhood's planned range, or within the drawing relief of the material the ray hits where that is more (Studio draws Brick and WoodPlanks tops at the cell's top, up to 2 studs off, Concrete and Pavement in steps, Rock and Basalt rough; measured, RB3122), and the pad's material on a column whose neighbours all took it (an edge column draws its neighbours' material blended in) when material is given. One undo step. dry_run true writes nothing and answers the height, columns raised and cut, and the cells and box the write would take."
    if not W._vec(center, 2) or not W._vec(size, 2) or min(size) < VOXEL:
        return _no("center is [x, z] and size [x, z] in studs, size at least 4 each")
    if not _num(skirt) or not 0 <= skirt <= 64:
        return _no("skirt is 0-64 studs")
    if height is not None and not _num(height):
        return _no("height is a world height in studs")
    for name, m in (("material", material), ("fill", fill)):
        if m is not None:
            bad = _material(m, name)
            if bad:
                return bad
    hx, hz = size[0] / 2.0, size[1] / 2.0
    lo, hi = _xz_cells([center[0] - hx - skirt, center[1] - hz - skirt], [center[0] + hx + skirt, center[1] + hz + skirt])
    y0, y1, why = _y_cells(y_range)
    if why:
        return _no(why)
    c0, c1 = [lo[0], y0, lo[1]], [hi[0], y1, hi[1]]
    before, err = _read(c0, c1)
    if err:
        return err
    n = W._dims(before["mat"])
    hs, edges = heights(before, c0)
    inside, ring = [], []
    for i in range(n[0]):
        for k in range(n[2]):
            x, z = (c0[0] + i + 0.5) * VOXEL, (c0[2] + k + 0.5) * VOXEL
            dx, dz = max(0.0, abs(x - center[0]) - hx), max(0.0, abs(z - center[1]) - hz)
            d = math.hypot(dx, dz)
            if d == 0:
                inside.append((i, k))
            elif d <= skirt:
                ring.append((i, k, d))
    if not inside:
        return _no("no column centre lies inside the pad: make it at least one 4-stud column")
    bad = _ground_or_fail(hs, edges, c0, inside + [(i, k) for i, k, _d in ring], "rbx_terrain_pad")
    if bad:
        return bad
    if height is None:
        under = sorted(hs[i][k] for i, k in inside if hs[i][k] is not None)
        if not under:
            return _no("no ground under the pad in y_range to take a height from: give height")
        height = under[len(under) // 2]
    after = _copy(before)
    targets = [[None] * n[2] for _ in range(n[0])]
    raised = cut = 0
    for i, k in inside:
        cur = hs[i][k]
        if not set_height(after, c0, i, k, height, fill):
            return _no("the pad's height %g is under y_range's bottom %g: lower y_range" % (height, c0[1] * VOXEL))
        targets[i][k] = height
        raised += cur is None or cur < height - 1e-6
        cut += cur is not None and cur > height + 1e-6
        if material:
            paint_top(after, i, k, material)
    blended = 0
    for i, k, d in ring:
        cur = hs[i][k]
        if cur is None:
            continue
        t = height + (cur - height) * _smooth(d / skirt) if skirt else cur
        if abs(t - cur) > 1e-3:
            set_height(after, c0, i, k, t, fill)
            blended += 1
        targets[i][k] = t
    out = {"center": list(center), "size": list(size), "height": _r(height), "skirt": skirt, "padColumns": len(inside),
           "raised": raised, "cut": cut, "skirtBlended": blended, "surface": "drawn",
           "surfaceConvention": W.SURFACE_CONVENTION}
    if dry_run:
        return dict(out, **plan_reply(c0, before, after), ok=True, dryRun=True, written=False)
    wrote, err = commit(c0, before, after, "terrain pad", "rbx_terrain_pad")
    if err:
        return dict(err, **out)
    cols = _spread(sorted(inside), RAY_SAMPLES * 3 // 4) + _spread([(i, k) for i, k, _d in ring], RAY_SAMPLES // 4)
    top = max(v for row in targets for v in row if v is not None) + 64
    rays, err = surface_check(c0, targets, cols, top, want_material=_within(inside, material) if material else None)
    if err:
        return dict(err, **out, **wrote)
    return _finish(out, wrote, rays)


# ================================================================ rbx_terrain_road
@_tool
def rbx_terrain_road(points: list, width: float = 12.0, material: str = "Asphalt", max_grade: float = 10.0,
                     shoulder: float = 6.0, ditch: dict = None, fill: str = None, y_range: list = None,
                     dry_run: bool = False) -> dict:
    "Roblox Studio terrain: cut a road or path along a polyline. points [[x, z] or [x, y, z], ...] (2-200) in studs; a point with y pins the road's drawn surface there, one without takes the ground under it. The heights are graded along the road so no stretch climbs more than max_grade percent (0-100, default 10; pinned points are held, and gradeLeft says the steepest left when they force more). Across the road the surface is flat: every column within width / 2 (4-64 studs wide, default 12) of the line is set to the road's height at its nearest point and its top two cells painted material (default Asphalt); ditch {depth, width} adds a rounded ditch depth studs deep (1-16) and width studs wide (4-32) along each edge; past the edge (or the ditch) a shoulder shoulder studs wide (0-32, default 6) blends to the ground by smoothstep. fill is the material raised ground takes (default each column's own top material). y_range [low, high] in studs is the height read (default -128 to 256). Read back: the written box cell by cell, and terrain-only rays along the centre line (up to 64): each within 0.25 stud of its height where the road is level round it, within 1 stud of its neighbourhood's planned range on a grade (more on a material Studio draws stepped or rough, RB3122), and its material the road's where the columns round it are road; gradeRead is the steepest grade between those rays 16 studs or more apart along the line (column to column a drawn slope steps). One undo step. dry_run true writes nothing and answers the length, the graded profile's ends and steepest grade, the columns of road, ditch and shoulder, and the cells and box the write would take."
    poly, why = _polyline(points)
    if why:
        return _no(why)
    if not _num(width) or not 4 <= width <= 64:
        return _no("width is 4-64 studs")
    if not _num(max_grade) or not 0 <= max_grade <= 100:
        return _no("max_grade is 0-100 percent")
    if not _num(shoulder) or not 0 <= shoulder <= 32:
        return _no("shoulder is 0-32 studs")
    bad = _material(material)
    if bad:
        return bad
    if fill is not None:
        bad = _material(fill, "fill")
        if bad:
            return bad
    dd = dw = 0.0
    if ditch is not None:
        if not isinstance(ditch, dict) or set(ditch) - {"depth", "width"} or not _num(ditch.get("depth")) \
                or not _num(ditch.get("width")) or not 1 <= ditch["depth"] <= 16 or not 4 <= ditch["width"] <= 32:
            return _no("ditch is {depth: 1-16, width: 4-32} in studs")
        dd, dw = float(ditch["depth"]), float(ditch["width"])
    half = width / 2.0
    reach = half + dw + shoulder + VOXEL
    c0, c1, why = _box_around(poly, reach, y_range)
    if why:
        return _no(why)
    before, err = _read(c0, c1)
    if err:
        return err
    n = W._dims(before["mat"])
    hs, edges = heights(before, c0)
    # the profile: a station every 4 studs, ground under each, pinned where a point gave y
    L = poly["length"]
    st = [min(L, s * VOXEL) for s in range(int(math.ceil(L / VOXEL)) + 1)]
    cs = [0.0] + poly["cum"][1:]
    pins = {}
    for p, s in zip(poly["pts"], cs):
        if p[1] is not None:
            pins[round(s, 6)] = p[1]
    st = sorted(set([round(s, 6) for s in st] + list(pins)))
    raw, pinned, missing = [], [], []
    for s in st:
        if s in pins:
            raw.append(pins[s])
            pinned.append(True)
            continue
        x, z = _at(poly, s)
        col = _column_of(c0, n, x, z)
        g = hs[col[0]][col[1]] if col else None
        if g is None:
            missing.append([_r(x), _r(z)])
        raw.append(g)
        pinned.append(False)
    if missing:
        return _no("no ground in y_range under %d station(s) of the road: give those points a y, or widen y_range"
                   % len(missing), noGround=missing[:20])
    prof, steep = grade_profile(st, raw, pinned, max_grade / 100.0)
    road, ditched, shouldered, cols = [], 0, 0, []
    after = _copy(before)
    targets = [[None] * n[2] for _ in range(n[0])]
    for i in range(n[0]):
        for k in range(n[2]):
            x, z = (c0[0] + i + 0.5) * VOXEL, (c0[2] + k + 0.5) * VOXEL
            d, s = nearest(poly, x, z)
            if d > half + dw + shoulder:
                continue
            hr = _interp(st, prof, s)
            cur = hs[i][k]
            if d <= half:
                t = hr
                road.append((i, k))
            elif d <= half + dw:
                t = hr - dd * math.sin(math.pi * (d - half) / dw)
                ditched += 1
            else:
                if cur is None:
                    continue
                t = hr + (cur - hr) * _smooth((d - half - dw) / shoulder) if shoulder else cur
                if abs(t - cur) <= 1e-3:
                    targets[i][k] = cur
                    continue
                shouldered += 1
            if not set_height(after, c0, i, k, t, fill):
                return _no("the road's height %g is under y_range's bottom %g: lower y_range" % (t, c0[1] * VOXEL))
            targets[i][k] = t
            cols.append((i, k))
    if not road:
        return _no("no column centre lies on the road: widen it")
    bad = _ground_or_fail(hs, edges, c0, cols, "rbx_terrain_road")
    if bad:
        return bad
    for i, k in road:
        paint_top(after, i, k, material)
    out = {"length": _r(L), "width": width, "material": material, "stations": len(st), "pinned": sum(pinned),
           "profile": {"start": _r(prof[0]), "end": _r(prof[-1]), "low": _r(min(prof)), "high": _r(max(prof))},
           "maxGrade": max_grade, "gradeLeft": _r(100 * steep, 2), "roadColumns": len(road), "ditchColumns": ditched,
           "shoulderColumns": shouldered, "surface": "drawn", "surfaceConvention": W.SURFACE_CONVENTION}
    if steep * 100 > max_grade + 1e-6:
        out["warning"] = "the pinned points force a grade of %.2f%%, over max_grade" % (100 * steep)
    if dry_run:
        return dict(out, **plan_reply(c0, before, after), ok=True, dryRun=True, written=False)
    wrote, err = commit(c0, before, after, "terrain road", "rbx_terrain_road")
    if err:
        return dict(err, **out)
    line = []
    for s in _spread(st, RAY_SAMPLES):
        col = _column_of(c0, n, *_at(poly, s))
        if col and col not in line and targets[col[0]][col[1]] is not None:
            line.append(col)
    top = max(prof) + 64
    rays, err = surface_check(c0, targets, line, top, want_material=_within(road, material))
    if err:
        return dict(err, **out, **wrote)
    # The grade read back over GRADE_BASE studs of line or more: over one 4-stud column the drawn surface of a slope
    # steps (a road graded to 8% read 11% column to column, RB3124), over four it is the grade.
    reads = [r for r in rays.get("reads") or [] if r[2] is not None]
    steps = []
    for n, a in enumerate(reads):
        run = 0.0
        for m in range(n + 1, len(reads)):
            run += math.hypot(reads[m][0] - reads[m - 1][0], reads[m][1] - reads[m - 1][1])
            if run >= GRADE_BASE:
                steps.append(abs(reads[m][2] - a[2]) / run)
                break
    out["gradeRead"] = _r(100 * max(steps), 2) if steps else None
    return _finish(out, wrote, rays)


# ================================================================ rbx_terrain_slope_paint
@_tool
def rbx_terrain_slope_paint(region: dict, rules: list, depth: int = 2, keep: list = None, dry_run: bool = False) -> dict:
    "Roblox Studio terrain: paint the ground by slope and height. region {min, max} in studs (aligned outward to the 4-stud grid) is read whole; each column's ground is where Studio draws it, and its slope in degrees comes from its neighbours' heights. rules [{material, min_height, max_height, min_slope, max_slope}] (1-32; heights are world heights in studs, slopes degrees) are tried in order and the first that matches paints the column's top depth solid cells (1-8, default 2); a column no rule matches is left as it is, and so is one whose top material is in keep (a list of materials never repainted, such as a road's Asphalt). Occupancy never changes, so the surface stays where it is. A column whose ground reaches the region's top refuses (read taller). Read back: the written box cell by cell, and terrain-only rays at up to 64 painted columns whose 3x3 neighbourhood all took the same rule: each hit's material the rule's. One undo step. dry_run true writes nothing and answers the columns each rule would paint and the cells and box the write would take."
    c0, c1, why = W._region_cells(region)
    if why:
        return _no(why)
    if not isinstance(rules, list) or not 1 <= len(rules) <= 32:
        return _no("rules is a list of 1-32 {material, min_height, max_height, min_slope, max_slope}")
    keys = {"material", "min_height", "max_height", "min_slope", "max_slope"}
    for r in rules:
        if not isinstance(r, dict) or set(r) - keys or not all(_num(r[x]) for x in r if x != "material"):
            return _no("a rule is {material, min_height, max_height, min_slope, max_slope}; the bounds are numbers")
        bad = _material(r.get("material"), "rule material")
        if bad:
            return bad
    if not isinstance(depth, int) or isinstance(depth, bool) or not 1 <= depth <= 8:
        return _no("depth is 1-8 cells")
    keep = keep or []
    if not isinstance(keep, list) or not all(isinstance(m, str) for m in keep):
        return _no("keep is a list of material names")
    before, err = _read(c0, c1)
    if err:
        return err
    n = W._dims(before["mat"])
    hs, edges = heights(before, c0)
    if edges:
        return _no("rbx_terrain_slope_paint: %d column(s) have ground up to the region's top: raise region max y"
                   % len(edges), topEdge=edges[:20])
    if all(h is None for row in hs for h in row):
        return _no("no terrain in the region: nothing to paint")
    hm = [[hs[i][k] for i in range(n[0])] for k in range(n[2])]     # [z][x], as domain_world's slope reads it
    after = _copy(before)
    which = [[None] * n[2] for _ in range(n[0])]
    counts, slopes = {}, []
    for i in range(n[0]):
        for k in range(n[2]):
            h = hs[i][k]
            if h is None:
                continue
            j = top_cell(before, i, k)
            if before["mat"][i][j][k] in keep:
                continue
            sl = W._slope_deg(hm, i, k)
            slopes.append(sl)
            for ri, r in enumerate(rules):
                if ("min_height" in r and h < r["min_height"]) or ("max_height" in r and h > r["max_height"]):
                    continue
                if ("min_slope" in r and sl < r["min_slope"]) or ("max_slope" in r and sl > r["max_slope"]):
                    continue
                which[i][k] = ri
                paint_top(after, i, k, r["material"], depth)
                key = "%d:%s" % (ri, r["material"])
                counts[key] = counts.get(key, 0) + 1
                break
    out = {"region": W._studs(c0, c1), "columns": n[0] * n[2], "withGround": len(slopes), "byRule": counts,
           "slope": {"min": _r(min(slopes), 2), "max": _r(max(slopes), 2)} if slopes else None, "depth": depth}
    if dry_run:
        return dict(out, **plan_reply(c0, before, after), ok=True, dryRun=True, written=False)
    wrote, err = commit(c0, before, after, "terrain slope paint", "rbx_terrain_slope_paint")
    if err:
        return dict(err, **out)
    sure = [(i, k) for i in range(1, n[0] - 1) for k in range(1, n[2] - 1) if which[i][k] is not None
            and all(which[a][b] == which[i][k] for a in (i - 1, i, i + 1) for b in (k - 1, k, k + 1))]
    top = max(h for row in hs for h in row if h is not None) + 64
    rays, err = surface_check(c0, hs, _spread(sure, RAY_SAMPLES), top, tol_flat=EDGE_TOL,
                              want_material=lambda i, k: rules[which[i][k]]["material"])
    if err:
        return dict(err, **out, **wrote)
    if not sure:
        rays = dict(rays, verified=True, note="no painted column had its whole neighbourhood under one rule, so no "
                    "ray was judged; the voxels were read back", error=None)
    return _finish(out, wrote, rays)


# ================================================================ water: rivers and lakes
def set_water(block, c0, i, k, level):
    """Liquid in column (i, k) from its top solid cell up to level (1 under it, the fraction in the cell it lands in);
    liquid over level emptied. Cells under the top solid cell keep theirs, and a full solid cell holds none (RB3123: a
    cell sent solid 1 and liquid 1 read back liquid 0; one at solid 0.5 kept liquid 1, RB3120)."""
    liq = block["liq"][i]
    jt = top_cell(block, i, k)
    for j in range(len(liq)):
        if jt is not None and j < jt:
            continue
        yb = (c0[1] + j) * VOXEL
        want = min(1.0, max(0.0, (level - yb) / VOXEL))
        if _solid(block["mat"][i][j][k], block["occ"][i][j][k]) and block["occ"][i][j][k] >= 1.0:
            want = 0.0            # a full solid cell keeps no liquid: Studio reads it back 0 (RB3123)
        liq[j][k] = 0.0 if want < W.MIN_OCC else round(want, 4)


def _water_read(c0, c1, low, high):
    """The solids over [c0, c1) read compactly, then the y span [low, high] (studs) read again with water: (block, c0)
    of the water read, or (None, failure)."""
    y0, y1 = max(c0[1], int(math.floor(low / VOXEL))), min(c1[1], int(math.ceil(high / VOXEL)))
    if y1 <= y0:
        return None, None, _no("the water's height span lies outside y_range")
    w0, w1 = [c0[0], y0, c0[2]], [c1[0], y1, c1[2]]
    block, err = _read(w0, w1, water=True)
    return block, w0, err


@_tool
def rbx_terrain_river(points: list, width: float = 16.0, depth: float = 6.0, water_level: float = None,
                      bank: float = 6.0, bed: str = "Sand", y_range: list = None, dry_run: bool = False) -> dict:
    "Roblox Studio terrain: carve a river bed along a polyline and fill it with water. points [[x, z], ...] (2-200) in studs. water_level is the world height of the water's surface (default 1 stud under the lowest drawn ground along the line). Across the river a column d studs from the line, within width / 2 (12-128 studs wide, default 16), has its bed drawn at water_level - depth x (1 - (2d / width) squared) (depth 1-32, default 6), never raised: only ground over that is cut; the bed's top two cells are painted bed (default Sand). In the bank, bank studs (0-32, default 6) past the water's edge, ground over water_level + 1 is eased down toward it by smoothstep. Water fills every river column from its bed to water_level: Studio draws water at the top of the liquid itself, 4 x the cell's LiquidOccupancy over its bottom with no 2-stud lift (measured, RB3120), so the level lands where it is asked. Columns at the edge whose ground is under the level are named in lowBanks (water there stands against nothing). y_range [low, high] in studs is the height read (default -128 to 256). Read back: the written box cell by cell (solid and liquid), and rays along the centre line (up to 64): one that stops on water reads Water within 0.1 stud of water_level (a full solid cell holds no water, RB3123, so none is sent there), one that passes water reads the bed within 0.25 stud of its plan where level round it (1 stud of its neighbourhood's range elsewhere). One undo step. dry_run true writes nothing and answers the level, the deepest bed, the water columns and the cells and box the write would take."
    poly, why = _polyline(points)
    if why:
        return _no(why)
    if not _num(width) or not 12 <= width <= 128:
        return _no("width is 12-128 studs")
    if not _num(depth) or not 1 <= depth <= 32:
        return _no("depth is 1-32 studs")
    if not _num(bank) or not 0 <= bank <= 32:
        return _no("bank is 0-32 studs")
    if water_level is not None and not _num(water_level):
        return _no("water_level is a world height in studs")
    bad = _material(bed, "bed")
    if bad:
        return bad
    half = width / 2.0
    c0, c1, why = _box_around(poly, half + bank + VOXEL, y_range)
    if why:
        return _no(why)
    tall, err = _read(c0, c1)
    if err:
        return err
    n = W._dims(tall["mat"])
    hs, edges = heights(tall, c0)
    if water_level is None:
        line = []
        for s in [min(poly["length"], v * VOXEL) for v in range(int(poly["length"] // VOXEL) + 1)]:
            col = _column_of(c0, n, *_at(poly, s))
            if col and hs[col[0]][col[1]] is not None:
                line.append(hs[col[0]][col[1]])
        if not line:
            return _no("no ground under the river's line in y_range: give water_level or widen y_range")
        water_level = min(line) - 1.0
    low = water_level - depth - LIFT - 2 * VOXEL
    ground_top = max([h for row in hs for h in row if h is not None] + [water_level])
    before, w0, err = _water_read(c0, c1, low, ground_top + VOXEL)
    if err:
        return err
    hs2, edges2 = heights(before, w0)
    after = _copy(before)
    targets = [[None] * n[2] for _ in range(n[0])]
    water_cols, low_banks, eased, cols = [], [], 0, []
    deepest = None
    for i in range(n[0]):
        for k in range(n[2]):
            x, z = (c0[0] + i + 0.5) * VOXEL, (c0[2] + k + 0.5) * VOXEL
            d, _s = nearest(poly, x, z)
            cur = hs2[i][k]
            if d <= half:
                want = water_level - depth * (1 - (2 * d / width) ** 2)
                t = want if cur is None else min(cur, want)
                if not set_height(after, w0, i, k, t):
                    return _no("the bed's height %g is under the read's bottom: lower y_range" % t)
                paint_top(after, i, k, bed)
                set_water(after, w0, i, k, water_level)
                targets[i][k] = t
                deepest = t if deepest is None else min(deepest, t)
                water_cols.append((i, k, d))
                cols.append((i, k))
            elif d <= half + bank and cur is not None:
                if cur > water_level + 1:
                    t = (water_level + 1) + (cur - water_level - 1) * _smooth((d - half) / bank) if bank else cur
                    if abs(t - cur) > 1e-3:
                        set_height(after, w0, i, k, t)
                        eased += 1
                        cols.append((i, k))
                    targets[i][k] = t
                else:
                    targets[i][k] = cur
                    if cur < water_level and d <= half + VOXEL:
                        low_banks.append([_r(x), _r(z)])
    if not water_cols:
        return _no("no column centre lies in the river: widen it")
    bad = _ground_or_fail(hs2, edges2, w0, cols, "rbx_terrain_river")
    if bad:
        return bad
    out = {"length": _r(poly["length"]), "width": width, "waterLevel": _r(water_level), "deepestBed": _r(deepest),
           "waterColumns": len(water_cols), "bankEased": eased, "lowBanks": low_banks[:50], "bed": bed,
           "surface": "drawn", "surfaceConvention": W.SURFACE_CONVENTION, "waterSurface": "liquid top (RB3120)"}
    if dry_run:
        return dict(out, **plan_reply(w0, before, after), ok=True, dryRun=True, written=False)
    wrote, err = commit(w0, before, after, "terrain river", "rbx_terrain_river")
    if err:
        return dict(err, **out)
    line = []
    for s in _spread([min(poly["length"], v * VOXEL) for v in range(int(poly["length"] // VOXEL) + 1)], RAY_SAMPLES):
        col = _column_of(c0, n, *_at(poly, s))
        if col and col not in line and targets[col[0]][col[1]] is not None:
            line.append(col)
    water_t = [[water_level if targets[i][k] is not None and (i, k) in {(a, b) for a, b, _d in water_cols} else None
                for k in range(n[2])] for i in range(n[0])]
    wrays, err = surface_check(w0, water_t, line, water_level + 64, tol_flat=WATER_TOL, water=True,
                               want_material=lambda i, k: "Water")
    if err:
        return dict(err, **out, **wrote)
    brays, err = surface_check(w0, targets, line, water_level + 64)
    if err:
        return dict(err, **out, **wrote)
    rays = dict(brays, water=wrays, verified=bool(brays.get("verified")) and bool(wrays.get("verified")),
                error="; ".join(e for e in (wrays.get("error") and "water: " + wrays["error"],
                                            brays.get("error") and "bed: " + brays["error"]) if e) or None)
    return _finish(out, wrote, rays)


def spill_levels(hs):
    """Priority flood from the region's edge over [x][z] heights (None: no ground, treated as open): each column's
    spill level, the lowest height water over it can stand at before it reaches the edge."""
    nx, nz = len(hs), len(hs[0])
    spill = [[None] * nz for _ in range(nx)]
    heap = []
    for i in range(nx):
        for k in range(nz):
            if i in (0, nx - 1) or k in (0, nz - 1):
                h = hs[i][k] if hs[i][k] is not None else float("-inf")
                spill[i][k] = h
                heapq.heappush(heap, (h, i, k))
    while heap:
        h, i, k = heapq.heappop(heap)
        for a, b in ((i + 1, k), (i - 1, k), (i, k + 1), (i, k - 1)):
            if 0 <= a < nx and 0 <= b < nz and spill[a][b] is None:
                g = hs[a][b] if hs[a][b] is not None else float("-inf")
                spill[a][b] = max(g, h)
                heapq.heappush(heap, (spill[a][b], a, b))
    return spill


def flood(hs, seed, level):
    """Columns 4-connected to seed whose ground is under level."""
    nx, nz = len(hs), len(hs[0])
    seen, todo = set(), [seed]
    while todo:
        i, k = todo.pop()
        if (i, k) in seen or not (0 <= i < nx and 0 <= k < nz):
            continue
        if hs[i][k] is None or hs[i][k] >= level:
            continue
        seen.add((i, k))
        todo.extend([(i + 1, k), (i - 1, k), (i, k + 1), (i, k - 1)])
    return seen


@_tool
def rbx_terrain_lake(region: dict, seed: list, water_level: float = None, freeboard: float = 0.5,
                     shore: str = "Sand", shore_band: float = 2.0, dry_run: bool = False) -> dict:
    "Roblox Studio terrain: fill a basin with water. region {min, max} in studs (aligned outward to the 4-stud grid) is read whole and seed [x, z] is a point in the basin. A priority flood from the region's edge finds the basin's spill level: the lowest height water over seed could stand at before it runs out of the region (spillLevel, and spillAt, the column it would leave by). water_level is the world height of the water (default spillLevel - freeboard, 0-16 studs, default 0.5); one at or over spillLevel refuses (the water would reach the region's edge), and a seed with no basin round it (its ground at its own spill level) refuses. Every column 4-connected to seed whose drawn ground is under the level fills with water from its top solid cell to the level (Studio draws water at the top of the liquid, with no 2-stud lift, RB3120). shore paints the top two cells of every column within two columns of the water whose ground lies within shore_band studs (0-16, default 2) of the level, flooded or not (default Sand; null for none). A column whose ground reaches the region's top refuses (read taller). Read back: the written box cell by cell (solid and liquid), and rays that stop on water at up to 64 lake columns whose neighbours are all lake: Water within 0.1 stud of the level. One undo step. dry_run true writes nothing and answers the spill level, the level, the lake's columns, area and deepest point, the shore columns and the cells and box the write would take."
    c0, c1, why = W._region_cells(region)
    if why:
        return _no(why)
    if not W._vec(seed, 2):
        return _no("seed is [x, z] in studs, a point in the basin")
    if water_level is not None and not _num(water_level):
        return _no("water_level is a world height in studs")
    if not _num(freeboard) or not 0 <= freeboard <= 16 or not _num(shore_band) or not 0 <= shore_band <= 16:
        return _no("freeboard and shore_band are 0-16 studs")
    if shore is not None:
        bad = _material(shore, "shore")
        if bad:
            return bad
    tall, err = _read(c0, c1)
    if err:
        return err
    n = W._dims(tall["mat"])
    hs, edges = heights(tall, c0)
    if edges:
        return _no("rbx_terrain_lake: %d column(s) have ground up to the region's top: raise region max y" % len(edges),
                   topEdge=edges[:20])
    sc = _column_of(c0, n, seed[0], seed[1])
    if sc is None or sc[0] in (0, n[0] - 1) or sc[1] in (0, n[2] - 1):
        return _no("seed must lie inside the region, not on its edge columns")
    if hs[sc[0]][sc[1]] is None:
        return _no("no ground under seed in the region")
    spill = spill_levels(hs)
    sl = spill[sc[0]][sc[1]]
    g0 = hs[sc[0]][sc[1]]
    out = {"region": W._studs(c0, c1), "seed": list(seed), "seedGround": _r(g0), "spillLevel": _r(sl)}
    if sl <= g0 + 1e-6:
        return dict(out, ok=False, ran=False, error="seed's ground is at its own spill level: no basin holds water there")
    level = sl - freeboard if water_level is None else float(water_level)
    if level >= sl - 1e-6:
        return dict(out, ok=False, ran=False, waterLevel=_r(level),
                    error="water_level %g is at or over the spill level %g: the water would run out of the region"
                          % (level, sl))
    if level <= g0:
        return dict(out, ok=False, ran=False, waterLevel=_r(level), error="water_level is under seed's ground")
    lake = flood(hs, sc, level)
    # the pass: the lowest column next to the lake whose spill is the basin's
    rim = [(hs[a][b], a, b) for i, k in lake for a, b in ((i + 1, k), (i - 1, k), (i, k + 1), (i, k - 1))
           if (a, b) not in lake and 0 <= a < n[0] and 0 <= b < n[2] and hs[a][b] is not None]
    if rim:
        p = min(rim)
        out["spillAt"] = [(c0[0] + p[1] + 0.5) * VOXEL, (c0[2] + p[2] + 0.5) * VOXEL]
    low = min(hs[i][k] for i, k in lake) - LIFT - VOXEL
    before, w0, err = _water_read(c0, c1, low, level + shore_band + VOXEL)
    if err:
        return err
    after = _copy(before)
    for i, k in lake:
        set_water(after, w0, i, k, level)
    shores = []
    if shore:
        near = set()
        for i, k in lake:
            for a in range(i - 2, i + 3):
                for b in range(k - 2, k + 3):
                    if 0 <= a < n[0] and 0 <= b < n[2]:
                        near.add((a, b))
        for a, b in sorted(near):
            h = hs[a][b]
            if h is not None and abs(h - level) <= shore_band and top_cell(after, a, b) is not None:
                paint_top(after, a, b, shore)
                shores.append((a, b))
    deep = min(hs[i][k] for i, k in lake)
    out.update(waterLevel=_r(level), freeboard=freeboard if water_level is None else None, lakeColumns=len(lake),
               areaStuds=len(lake) * VOXEL * VOXEL, deepest=_r(level - deep), shoreColumns=len(shores),
               shore=shore, waterSurface="liquid top (RB3120)")
    if dry_run:
        return dict(out, **plan_reply(w0, before, after), ok=True, dryRun=True, written=False)
    wrote, err = commit(w0, before, after, "terrain lake", "rbx_terrain_lake")
    if err:
        return dict(err, **out)
    inner = sorted((i, k) for i, k in lake if all((a, b) in lake for a in (i - 1, i, i + 1) for b in (k - 1, k, k + 1)))
    if not inner:
        inner = sorted(lake)
    water_t = [[level if (i, k) in lake else None for k in range(n[2])] for i in range(n[0])]
    rays, err = surface_check(w0, water_t, _spread(inner, RAY_SAMPLES), level + 64, tol_flat=WATER_TOL, water=True,
                              want_material=lambda i, k: "Water")
    if err:
        return dict(err, **out, **wrote)
    return _finish(out, wrote, rays)


# ================================================================ rbx_terrain_cave
def floating_pieces(block, inner):
    """6-connected solid components of block that touch no cell outside inner ([a, b) in block indexes): the pieces
    the box leaves hanging with nothing under or beside them. [[cells]], largest first."""
    n = W._dims(block["mat"])
    mat, occ = block["mat"], block["occ"]
    seen = [[[False] * n[2] for _ in range(n[1])] for _ in range(n[0])]
    a, b = inner
    pieces = []
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                if seen[i][j][k] or not _solid(mat[i][j][k], occ[i][j][k]):
                    continue
                comp, anchored, todo = [], False, [(i, j, k)]
                seen[i][j][k] = True
                while todo:
                    x, y, z = todo.pop()
                    comp.append((x, y, z))
                    if not (a[0] <= x < b[0] and a[1] <= y < b[1] and a[2] <= z < b[2]):
                        anchored = True
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        p, q, r = x + dx, y + dy, z + dz
                        if 0 <= p < n[0] and 0 <= q < n[1] and 0 <= r < n[2] and not seen[p][q][r] \
                                and _solid(mat[p][q][r], occ[p][q][r]):
                            seen[p][q][r] = True
                            todo.append((p, q, r))
                if not anchored:
                    pieces.append(comp)
    return sorted(pieces, key=len, reverse=True)


def _piece_report(pieces, c0, limit=20):
    out = []
    for p in pieces[:limit]:
        lo = [min(c[d] for c in p) for d in range(3)]
        hi = [max(c[d] for c in p) + 1 for d in range(3)]
        out.append({"cells": len(p), "box": W._studs([c0[d] + lo[d] for d in range(3)], [c0[d] + hi[d] for d in range(3)])})
    return out


@_tool
def rbx_terrain_cave(box: dict, seed: int = 1, scale: float = 24.0, threshold: float = 0.6, octaves: int = 2,
                     squash: float = 1.5, roof: float = 8.0, remove_floating: bool = True, dry_run: bool = False) -> dict:
    "Roblox Studio terrain: carve caves and overhangs inside a box with 3D noise. box {min, max} in studs (aligned outward to the 4-stud grid; at most 262,144 cells) is read with one cell round it. Each solid cell inside is carved to Air where the noise at its centre is over threshold (0-1, default 0.6; higher carves less): octaves (1-4, default 2) of seeded 3D value noise over scale studs (4-512, default 24), its height squashed by squash (0.25-4, default 1.5: caves wider than tall), the same for the same seed. roof studs (0-64, default 8) under each column's ground are never carved, so a cave stays under a lid; 0 lets it break the surface into an overhang. Then the floating scan: every 6-connected piece of solid cells that touches no cell outside the box (nothing holds it up or beside it) is a floating piece; remove_floating (default true) empties them in the same write. Read back: the written box cell by cell, and the floating scan run again on the terrain as read back: with remove_floating none may be left (floatingAfter). One undo step. dry_run true writes nothing and answers the cells carved, the floating pieces found (cells and box each) and the cells and box the write would take."
    c0, c1, why = W._region_cells(box)
    if why:
        return _no(why)
    if W._count(c0, c1) > 1 << 18:
        return _no("box is at most 262,144 cells (64 x 64 x 64)", refusedRule="budget")
    if not isinstance(seed, int) or isinstance(seed, bool):
        return _no("seed is a whole number")
    if not isinstance(octaves, int) or isinstance(octaves, bool) or not 1 <= octaves <= 4:
        return _no("octaves is 1-4")
    for name, v, lo, hi in (("scale", scale, 4, 512), ("threshold", threshold, 0, 1), ("squash", squash, 0.25, 4),
                            ("roof", roof, 0, 64)):
        if not _num(v) or not lo <= v <= hi:
            return _no("%s is a number from %g to %g" % (name, lo, hi))
    if not isinstance(remove_floating, bool):
        return _no("remove_floating is true or false")
    r0, r1 = [c - 1 for c in c0], [c + 1 for c in c1]
    before, err = _read(r0, r1)
    if err:
        return err
    n = W._dims(before["mat"])
    if not any(_solid(before["mat"][i][j][k], before["occ"][i][j][k])
               for i in range(1, n[0] - 1) for j in range(1, n[1] - 1) for k in range(1, n[2] - 1)):
        return _no("no terrain inside the box: nothing to carve")
    hs, _e = heights(before, r0)
    after = _copy(before)
    carved = 0
    for i in range(1, n[0] - 1):
        for k in range(1, n[2] - 1):
            g = hs[i][k]
            for j in range(1, n[1] - 1):
                if not _solid(after["mat"][i][j][k], after["occ"][i][j][k]):
                    continue
                yc = (r0[1] + j + 0.5) * VOXEL
                if g is not None and yc + VOXEL / 2 > g - LIFT - roof:
                    continue
                x, z = (r0[0] + i + 0.5) * VOXEL, (r0[2] + k + 0.5) * VOXEL
                v, amp, norm, f = 0.0, 1.0, 0.0, 1.0
                for o in range(octaves):
                    v += amp * value3(x * f / scale, yc * f * squash / scale, z * f / scale, seed + 31 * o)
                    norm += amp
                    amp *= 0.5
                    f *= 2.0
                if v / norm > threshold:
                    after["mat"][i][j][k], after["occ"][i][j][k] = "Air", 0.0
                    carved += 1
    inner = ([1, 1, 1], [n[0] - 1, n[1] - 1, n[2] - 1])
    pieces = floating_pieces(after, inner)
    removed = 0
    if remove_floating:
        for p in pieces:
            for i, j, k in p:
                after["mat"][i][j][k], after["occ"][i][j][k] = "Air", 0.0
                removed += 1
    out = {"box": W._studs(c0, c1), "seed": seed, "carved": carved, "floatingPieces": len(pieces),
           "floatingCells": sum(len(p) for p in pieces), "floating": _piece_report(pieces, r0),
           "removedFloating": removed}
    if not carved:
        return dict(out, ok=False, ran=False, error="the noise carved no cell: lower threshold, lower roof or move the box "
                                                     "under the ground")
    if dry_run:
        return dict(out, **plan_reply(r0, before, after), ok=True, dryRun=True, written=False)
    wrote, err = commit(r0, before, after, "terrain cave", "rbx_terrain_cave")
    if err:
        return dict(err, **out)
    now, err = _read(r0, r1)
    if err:
        return dict(err, **out, **wrote)
    left = floating_pieces(now, inner)
    out.update(wrote)
    out["floatingAfter"] = len(left)
    out["floatingAfterPieces"] = _piece_report(left, r0)
    out["verified"] = bool(wrote.get("voxelsReadBack")) and (not remove_floating or not left)
    out["ok"] = out["verified"]
    if not out["ok"]:
        out["error"] = "; ".join(e for e in (
            None if wrote.get("voxelsReadBack") else "%d cell(s) read back unlike the plan" % wrote.get("voxelMismatches"),
            "%d floating piece(s) left after the write" % len(left) if remove_floating and left else None) if e)
    return out


# ================================================================ rbx_terrain_export
def material_color(name):
    """A fixed colour per material name for the material map: the same name, the same colour, in every export."""
    h = hashlib.sha256(name.encode("utf-8")).digest()
    return h[0], h[1], h[2]


@_tool
def rbx_terrain_export(region: dict, path: str, height_scale: float = None, raw: bool = True,
                       overwrite: bool = False) -> dict:
    "Roblox Studio terrain: write a region's ground to image files, for Blender, a terrain tool or rbx_terrain_heightmap and back. region {min, max} in studs (aligned outward to the 4-stud grid) is read whole; one pixel per 4-stud column, x to the right and z down, each the height Studio draws the column's ground at, above the region's minimum y. path is the heightmap .png to write (8-bit grey: 0-255 times height_scale / 255; 0 is no ground, as rbx_terrain_heightmap reads it); height_scale is the studs of 255 (default the tallest column, rounded up to a whole stud). raw (default true) also writes <path stem>.r16, 16-bit little-endian (0-65535 times height_scale / 65535), the exact copy; <stem>_materials.png is the material map (each column's top material as a fixed colour per name, black for none) and <stem>.json the legend (colour per material, origin, height_scale, columns) and rebuild, the rbx_terrain_heightmap arguments that rebuild it (origin, source, height_scale, width). overwrite false (default) refuses a path that exists. Read back: every file read again from disk - the PNG decoded, its heights within height_scale / 510 of the drawn ones, the RAW within height_scale / 131070. A region with no ground fails. Read only in Studio; it writes files on this machine."
    c0, c1, why = W._region_cells(region)
    if why:
        return _no(why)
    if not isinstance(path, str) or not path.lower().endswith(".png") or not os.path.isabs(path):
        return _no("path is an absolute path to the .png to write")
    if height_scale is not None and (not _num(height_scale) or height_scale <= 0):
        return _no("height_scale is a number above 0 (studs of 255)")
    stem = path[:-4]
    files = {"heightmap": path, "materials": stem + "_materials.png", "legend": stem + ".json"}
    if raw:
        files["raw"] = stem + ".r16"
    if not overwrite:
        there = [p for p in files.values() if os.path.exists(p)]
        if there:
            return _no("these files exist and overwrite is false: %s" % ", ".join(there), exists=there)
    folder = os.path.dirname(path)
    if not os.path.isdir(folder):
        return _no("the folder %s does not exist" % folder)
    block, err = _read(c0, c1)
    if err:
        return err
    hs, edges = heights(block, c0)
    n = W._dims(block["mat"])
    base = c0[1] * VOXEL
    rel = [[None if hs[i][k] is None else hs[i][k] - base for i in range(n[0])] for k in range(n[2])]   # [z][x]
    vals = [v for row in rel for v in row if v is not None]
    if not vals:
        return _no("no terrain in the region: nothing to export")
    scale = float(height_scale) if height_scale is not None else float(math.ceil(max(vals)))
    from mif_roblox import png as P
    import json
    import struct
    grey, cmap, legend, clipped = bytearray(), bytearray(), {}, 0
    for k in range(n[2]):
        for i in range(n[0]):
            v = rel[k][i]
            g = 0 if v is None else max(1, min(255, int(round(v / scale * 255))))
            clipped += v is not None and v > scale + 1e-6
            grey += bytes((g, g, g, 255))
            _h, m, _e = ground(block, c0, i, k)
            if m is None:
                cmap += b"\x00\x00\x00\xff"
            else:
                col = material_color(m)
                legend.setdefault(m, "#%02x%02x%02x" % col)
                cmap += bytes(col) + b"\xff"
    png = P.encode_rgba(n[0], n[2], bytes(grey))
    mpng = P.encode_rgba(n[0], n[2], bytes(cmap))
    r16 = struct.pack("<%dH" % (n[0] * n[2]), *[0 if rel[k][i] is None else max(1, min(65535, int(round(
        rel[k][i] / scale * 65535)))) for k in range(n[2]) for i in range(n[0])]) if raw else None
    origin = [c0[0] * VOXEL, base, c0[2] * VOXEL]
    doc = {"origin": origin, "columns": [n[0], n[2]], "heightScale": scale, "materials": legend,
           "pixel": "x to the right, z down; one 4-stud column each; 0 is no ground",
           "rebuild": {"tool": "rbx_terrain_heightmap", "origin": origin, "source": files.get("raw") or path,
                       "height_scale": scale, "width": n[0]}}
    try:
        with open(path, "wb") as f:
            f.write(png)
        with open(files["materials"], "wb") as f:
            f.write(mpng)
        if raw:
            with open(files["raw"], "wb") as f:
                f.write(r16)
        with open(files["legend"], "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
    except OSError as exc:
        return _no("writing the files: %s" % exc)
    # read back from disk
    worst8 = worst16 = 0.0
    try:
        w, h, rgba = P.decode_rgba(open(path, "rb").read())
        back16 = struct.unpack("<%dH" % (n[0] * n[2]), open(files["raw"], "rb").read()) if raw else None
        json.load(open(files["legend"], encoding="utf-8"))
        P.decode_rgba(open(files["materials"], "rb").read())
    except (OSError, ValueError, struct.error) as exc:
        return _no("written, but reading the files back failed: %s" % exc, files=files)
    for k in range(n[2]):
        for i in range(n[0]):
            v = rel[k][i]
            if v is None or v > scale:
                continue
            worst8 = max(worst8, abs(rgba[(k * w + i) * 4] / 255.0 * scale - v))
            if back16:
                worst16 = max(worst16, abs(back16[k * n[0] + i] / 65535.0 * scale - v))
    ok = (w, h) == (n[0], n[2]) and worst8 <= scale / 510 + 1e-9 and (not raw or worst16 <= scale / 131070 + 1e-9)
    out = {"ok": ok, "verified": ok, "region": W._studs(c0, c1), "columns": [n[0], n[2]], "withGround": len(vals),
           "heightScale": scale, "origin": origin, "heights": {"min": _r(min(vals)), "max": _r(max(vals))},
           "materials": legend, "files": {k: {"path": p, "bytes": os.path.getsize(p)} for k, p in files.items()},
           "readBack": {"pngWorst": _r(worst8, 4), "rawWorst": _r(worst16, 5) if raw else None,
                        "pngTolerance": _r(scale / 510, 4)}, "clipped": clipped, "topEdge": edges[:20],
           "rebuild": doc["rebuild"]}
    if edges:
        out["warning"] = "%d column(s) have ground up to the region's top: their heights are cut at it" % len(edges)
    if not ok:
        out["error"] = "the files read back unlike the terrain (png worst %s, raw worst %s)" % (worst8, worst16)
    return out


T._join_late(__all__, globals())
