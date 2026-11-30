# Copyright 2026 Mifsopo. All Rights Reserved.
"""The UCX_ collision hulls an FBX file holds, read from the file alone, and held against a static mesh's convex elements.

Standard library only, no Unreal and no Blender: ue_run_python's import collision check runs it in the MCP server after
the editor has answered, and a dev test runs it anywhere.

WHY SHAPES AND NOT ONLY A COUNT (1.3). On stock 5.8 an Interchange import of an FBX with NO UCX_ hull arrives with one
generated convex element, so a mesh whose file's single hull was dropped and replaced by a generated one read 1 against
1 and was never named. Each hull's size is read from its geometry and compared with the asset's convex elements.

THE COMPARISON IS BY SORTED EXTENTS. The importers turn the file's axes into Unreal's (a quarter turn and a mirror of Y),
which permutes a box's three sizes and does not change them; so each hull's three sizes, largest first, are compared
with each convex element's. The node's own scale (and its parents') and the file's unit are applied - FBX's
UnitScaleFactor is centimetres per file unit, the unit Unreal works in. A hull whose node, or a parent, is turned by
anything other than a multiple of 90 degrees has an axis-aligned box that depends on the turn, so it is not compared,
and said.
"""
import re
import struct
import zlib

TOLERANCE_FRACTION = 0.02    # 2% of the larger size
TOLERANCE_CM = 0.5           # and never tighter than half a centimetre


# ----------------------------------------------------------------------------------------------- binary FBX reading
def _read_props(buf, pos, n):
    props = []
    for _ in range(n):
        t = chr(buf[pos])
        pos += 1
        if t in "YCIFDL":
            fmt = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}[t]
            props.append(struct.unpack_from(fmt, buf, pos)[0])
            pos += struct.calcsize(fmt)
        elif t in "fdlib":
            length, enc, clen = struct.unpack_from("<III", buf, pos)
            pos += 12
            data = bytes(buf[pos:pos + clen])
            pos += clen
            raw = zlib.decompress(data) if enc else data
            code = {"f": "f", "d": "d", "l": "q", "i": "i", "b": "?"}[t]
            props.append(list(struct.unpack("<%d%s" % (length, code), raw[:length * struct.calcsize(code)])))
        elif t in "SR":
            (length,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            raw = bytes(buf[pos:pos + length])
            pos += length
            props.append(raw.decode("utf-8", "replace") if t == "S" else raw)
        else:
            raise ValueError("unknown FBX property type %r at byte %d" % (t, pos - 1))
    return props, pos


def _read_node(buf, pos, wide):
    if wide:
        end, nprops, _plen = struct.unpack_from("<QQQ", buf, pos)
        pos += 24
    else:
        end, nprops, _plen = struct.unpack_from("<III", buf, pos)
        pos += 12
    nlen = buf[pos]
    pos += 1
    if end == 0:
        return None, pos
    name = bytes(buf[pos:pos + nlen]).decode("ascii", "replace")
    pos += nlen
    props, pos = _read_props(buf, pos, nprops)
    children = []
    while pos < end:
        child, npos = _read_node(buf, pos, wide)
        if child is None:
            break
        children.append(child)
        pos = child["end"]
    return {"name": name, "props": props, "children": children, "end": end}, end


def _p70(node):
    """A node's Properties70 as {name: [values after the four header strings]}."""
    out = {}
    for c in node["children"]:
        if c["name"] == "Properties70":
            for p in c["children"]:
                if p["name"] == "P" and p["props"]:
                    out[p["props"][0]] = p["props"][4:]
    return out


def _binary_top(data):
    """The binary file's top-level nodes by name."""
    buf = memoryview(data)
    (version,) = struct.unpack_from("<I", buf, 23)
    wide = version >= 7500
    pos, top = 27, {}
    while pos < len(buf):
        node, pos = _read_node(buf, pos, wide)
        if node is None:
            break
        top[node["name"]] = node
    return top


def _binary_scene(data):
    top = _binary_top(data)
    models, geoms, links = {}, {}, []
    for n in (top.get("Objects") or {"children": []})["children"]:
        if n["name"] not in ("Model", "Geometry") or len(n["props"]) < 2:
            continue
        oid, name = n["props"][0], str(n["props"][1]).split("\x00\x01")[0]
        if n["name"] == "Model":
            p = _p70(n)
            models[oid] = {"name": name, "scale": p.get("Lcl Scaling"), "rotation": p.get("Lcl Rotation")}
        else:
            verts = next((c["props"][0] for c in n["children"] if c["name"] == "Vertices" and c["props"]), None)
            geoms[oid] = verts
    for c in (top.get("Connections") or {"children": []})["children"]:
        if c["name"] == "C" and len(c["props"]) >= 3 and c["props"][0] == "OO":
            links.append((c["props"][1], c["props"][2]))
    unit = (_p70(top["GlobalSettings"]).get("UnitScaleFactor") or [1.0])[0] if "GlobalSettings" in top else 1.0
    return models, geoms, links, unit


# ------------------------------------------------------------------------------------------------ ASCII FBX reading
_A_OBJ = re.compile(r'^\t(Model|Geometry): (-?\d+), "(?:Model|Geometry)::([^"]*)"', re.M)
_A_P = re.compile(r'P: "(Lcl Scaling|Lcl Rotation)",[^,]*,[^,]*,[^,]*,\s*([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)')
_A_VERTS = re.compile(r"Vertices: \*\d+ \{\s*a: ([^}]*)\}")
_A_LINK = re.compile(r'C: "OO",\s*(-?\d+),\s*(-?\d+)')
_A_UNIT = re.compile(r'P: "UnitScaleFactor",[^,]*,[^,]*,[^,]*,\s*([-\d.eE+]+)')


def _ascii_scene(text):
    models, geoms = {}, {}
    starts = list(_A_OBJ.finditer(text))
    for i, m in enumerate(starts):
        body = text[m.end():starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        oid = int(m.group(2))
        if m.group(1) == "Model":
            props = {k: [float(a), float(b), float(c)] for k, a, b, c in _A_P.findall(body)}
            models[oid] = {"name": m.group(3), "scale": props.get("Lcl Scaling"), "rotation": props.get("Lcl Rotation")}
        else:
            v = _A_VERTS.search(body)
            geoms[oid] = [float(x) for x in v.group(1).replace("\n", "").split(",") if x.strip()] if v else None
    links = [(int(a), int(b)) for a, b in _A_LINK.findall(text)]
    u = _A_UNIT.search(text)
    return models, geoms, links, float(u.group(1)) if u else 1.0


# --------------------------------------------------------------------------------------------------------- the hulls
def read_ucx_hulls(path):
    """{format, unitScaleCm, hulls: [{name, vertexCount, sizeCm [x, y, z] in the file's axes, extentsCm (largest
    first), comparable, note?}]} for every UCX_ model in the file. Raises OSError/ValueError on an unreadable file."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:18] == b"Kaydara FBX Binary":
        fmt = "binary"
        models, geoms, links, unit = _binary_scene(data)
    else:
        fmt = "ascii"
        models, geoms, links, unit = _ascii_scene(data.decode("utf-8", "replace"))
    parent = {}
    geom_of = {}
    for child, owner in links:
        if child in models and (owner in models or owner == 0):
            parent[child] = owner
        elif child in geoms and owner in models:
            geom_of.setdefault(owner, child)
    hulls = []
    for oid, mdl in sorted(models.items(), key=lambda kv: kv[1]["name"]):
        if not mdl["name"].upper().startswith("UCX_"):
            continue
        row = {"name": mdl["name"]}
        verts = geoms.get(geom_of.get(oid))
        if not verts or len(verts) < 9:
            row.update(vertexCount=0, comparable=False, note="no geometry under this model in the file")
            hulls.append(row)
            continue
        scale, turned, node, seen = [unit, unit, unit], False, oid, set()
        while node in models and node not in seen:          # the node and each parent: scale multiplies, a turn spoils
            seen.add(node)
            s = models[node]["scale"] or [1.0, 1.0, 1.0]
            scale = [scale[i] * abs(float(s[i])) for i in range(3)]
            r = models[node]["rotation"] or [0.0, 0.0, 0.0]
            if any(abs(((float(a) + 45.0) % 90.0) - 45.0) > 0.01 for a in r):
                turned = True
            node = parent.get(node)
        pts = [verts[i:i + 3] for i in range(0, len(verts) - 2, 3)]
        size = [(max(p[k] for p in pts) - min(p[k] for p in pts)) * scale[k] for k in range(3)]
        size = [round(v, 3) for v in size]
        row.update(vertexCount=len(pts), sizeCm=size, extentsCm=sorted(size, reverse=True), comparable=not turned)
        if turned:
            row["note"] = "this hull's node (or a parent) is turned by other than a multiple of 90 degrees, so its box " \
                          "depends on the turn - not compared"
        hulls.append(row)
    return {"format": fmt, "unitScaleCm": unit, "hulls": hulls}


AXIS_SETTINGS = ("UpAxis", "UpAxisSign", "FrontAxis", "FrontAxisSign", "CoordAxis", "CoordAxisSign")
_A_AXIS = re.compile(r'P: "(UpAxis|UpAxisSign|FrontAxis|FrontAxisSign|CoordAxis|CoordAxisSign)",[^,]*,[^,]*,[^,]*,\s*(-?\d+)')


def read_mesh_bounds(path):
    """{format, unitScaleCm, axisSettings {UpAxis, ...} or {}, meshes: [{name, vertexCount, min [x, y, z], max [x, y, z],
    nodeScale, nodeRotation}]} for every non-UCX_ model with geometry: the vertices as the file holds them (its own axes,
    file units), so an importer's axis mapping can be measured against them. Raises OSError/ValueError on an unreadable
    file."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:18] == b"Kaydara FBX Binary":
        fmt = "binary"
        models, geoms, links, unit = _binary_scene(data)
        top = _binary_top(data)
        gs = _p70(top["GlobalSettings"]) if "GlobalSettings" in top else {}
        axes = {k: int(gs[k][0]) for k in AXIS_SETTINGS if gs.get(k)}
    else:
        fmt = "ascii"
        text = data.decode("utf-8", "replace")
        models, geoms, links, unit = _ascii_scene(text)
        axes = {k: int(v) for k, v in _A_AXIS.findall(text)}
    geom_of = {}
    for child, owner in links:
        if child in geoms and owner in models:
            geom_of.setdefault(owner, child)
    meshes = []
    for oid, mdl in sorted(models.items(), key=lambda kv: kv[1]["name"]):
        verts = geoms.get(geom_of.get(oid))
        if mdl["name"].upper().startswith("UCX_") or not verts or len(verts) < 3:
            continue
        pts = [verts[i:i + 3] for i in range(0, len(verts) - 2, 3)]
        meshes.append({"name": mdl["name"], "vertexCount": len(pts),
                       "min": [min(p[k] for p in pts) for k in range(3)], "max": [max(p[k] for p in pts) for k in range(3)],
                       "nodeScale": [float(v) for v in mdl["scale"]] if mdl["scale"] else None,
                       "nodeRotation": [float(v) for v in mdl["rotation"]] if mdl["rotation"] else None})
    return {"format": fmt, "unitScaleCm": unit, "axisSettings": axes, "meshes": meshes}


def _close(a, b):
    tol = max(TOLERANCE_CM, TOLERANCE_FRACTION * max(abs(a), abs(b)))
    return abs(a - b) <= tol


def compare(hulls, elements):
    """Hold the file's hulls against a mesh's convex elements (get_collision's convexElements: each a size [x, y, z]).
    Each comparable hull takes the first unused element whose sizes, largest first, all agree. Returns {matched: [{hull,
    element}], notFound: [hull rows], notCompared: [names], extraElements: [element indices]}."""
    pool = []
    for e in elements or []:
        size = e.get("size") if isinstance(e, dict) else None
        if isinstance(size, list) and len(size) == 3:
            pool.append((e.get("index"), sorted((float(v) for v in size), reverse=True)))
    used, matched, missing, skipped = set(), [], [], []
    for h in hulls:
        if not h.get("comparable"):
            skipped.append(h["name"])
            continue
        hit = next((idx for idx, ext in pool if idx not in used
                    and all(_close(ext[k], h["extentsCm"][k]) for k in range(3))), None)
        if hit is None:
            missing.append({"name": h["name"], "extentsCm": h["extentsCm"], "vertexCount": h["vertexCount"]})
        else:
            used.add(hit)
            matched.append({"hull": h["name"], "element": hit})
    return {"matched": matched, "notFound": missing, "notCompared": skipped,
            "extraElements": [idx for idx, _ in pool if idx not in used]}
