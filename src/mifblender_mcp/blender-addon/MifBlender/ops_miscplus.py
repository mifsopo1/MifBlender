"""Volumes, metaballs and speakers edited after they exist; memory and evaluation cost measured; preferences for this
session; the add-ons installed; a subject captured from several views in one call (2026-11-29).

WHAT THIS IS FOR. create_volume, create_metaball and add_sound make their objects with every setting given up front,
and nothing could change one afterwards: a volume's display density or render step, a metaball's elements, a speaker's
distances. Each set_* op here edits an EXISTING object of its type, reads every value back off Blender, and with nothing
to write only reads. The measuring ops answer what a heavy scene costs: memory_report (Blender's own allocator total, the
process, and the image buffers and mesh attributes that make it up) and performance_profile (how long each object takes
to evaluate again, and how long a frame change takes). set_preferences and list_addons read and set the session's
preferences and list what is installed. capture_views renders a subject from named axis views in one call.

UNITS. Lengths are Blender units; times are milliseconds of wall clock in this Blender on this machine (time.perf_counter);
memory is bytes, with MiB (2^20 bytes) beside the totals. Every figure names its source in the reply.

THE DATA PATH. Every edit writes RNA properties on the object's own data (Volume.display / .render, MetaBall and its
elements, Speaker), checked against the property's own type and hard range on this build BEFORE the first write, so a
refusal leaves the file as it was. A value Blender would clamp is refused rather than stored as the nearest bound.

PREFERENCES ARE THIS SESSION'S. set_preferences never saves them: the preferences' dirty flag is put back after the
write (as undo_settings does), so this call alone never makes Blender write userpref.blend. The values hold until
Blender quits. The sections that hold script folders, the auto-run of scripts in opened files, extension repositories
and online access are not written here, nor MifBlender's own preferences (they are the bridge's switches).
"""
import os
import re
import struct
import time

import bpy
from mathutils import Vector

from .ops_common import (MifOpError, check_output_path, get_object, reject_unknown, require_editable, rnd, take,
                         take_bool, take_float, take_int)
from .ops_common import remove_objects

_NOTHING = "NOTHING was changed."
_MEASURED_NOTHING = "NOTHING was measured."


# ----------------------------------------------------------------------------------------------------- RNA helpers

def _writable_names(holder, deny=()):
    return sorted(p.identifier for p in holder.bl_rna.properties
                  if not p.is_readonly and p.identifier != "rna_type" and not p.identifier.startswith("bl_")
                  and p.identifier not in deny and p.type not in ("POINTER", "COLLECTION"))


def _is_password(prop):
    return prop.type == "STRING" and getattr(prop, "subtype", "") == "PASSWORD"


def _rna_check(holder, key, value, where, tail, deny=None):
    """`value` for holder.<key>, checked against the property's own type and hard range WITHOUT writing it. Returns the
    value to write. deny {key: why} refuses a key this op does not write."""
    deny = deny or {}
    if key in deny:
        raise MifOpError("%s.%s is not written here: %s %s" % (where, key, deny[key], tail))
    prop = holder.bl_rna.properties.get(key) if isinstance(key, str) else None
    if prop is None or key == "rna_type" or key.startswith("bl_"):
        import difflib                                             # noqa: PLC0415 - only a refusal needs it
        names = _writable_names(holder, deny)
        near = difflib.get_close_matches(str(key), names, n=4, cutoff=0.6)
        raise MifOpError("%s has no property %r.%s It has: %s. %s"
                         % (where, key, (" Near: %s." % ", ".join(near)) if near else "", ", ".join(names), tail))
    if prop.is_readonly:
        raise MifOpError("%s.%s is read-only - it reports state rather than setting it. %s" % (where, key, tail))
    kind = prop.type
    if kind == "BOOLEAN":
        n = int(getattr(prop, "array_length", 0) or 0)
        if n:
            if not isinstance(value, (list, tuple)) or len(value) != n or not all(isinstance(v, bool) for v in value):
                raise MifOpError("%s.%s is %d booleans, got %r. %s" % (where, key, n, value, tail))
            return [bool(v) for v in value]
        if not isinstance(value, bool):
            raise MifOpError("%s.%s is true or false, got %r. %s" % (where, key, value, tail))
        return value
    if kind in ("INT", "FLOAT"):
        n = int(getattr(prop, "array_length", 0) or 0)
        vals = list(value) if n and isinstance(value, (list, tuple)) else [value]
        if n and (not isinstance(value, (list, tuple)) or len(vals) != n):
            raise MifOpError("%s.%s is %d numbers, got %r. %s" % (where, key, n, value, tail))
        out = []
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
                raise MifOpError("%s.%s takes finite numbers, got %r. %s" % (where, key, value, tail))
            if kind == "INT":
                if float(v) != int(v):
                    raise MifOpError("%s.%s is a whole number, got %r. %s" % (where, key, v, tail))
                v = int(v)
            lo, hi = prop.hard_min, prop.hard_max
            if not lo <= v <= hi:
                raise MifOpError("%s.%s is %g to %g on this Blender (%s), got %g - Blender would store %g without a "
                                 "word. %s" % (where, key, lo, hi, bpy.app.version_string, v, min(max(v, lo), hi),
                                               tail))
            out.append(float(v) if kind == "FLOAT" else v)
        return out if n else out[0]
    if kind == "ENUM":
        items = [i.identifier for i in prop.enum_items]
        if prop.is_enum_flag:
            wanted = value if isinstance(value, (list, tuple)) else None
            if wanted is None or not all(isinstance(w, str) for w in wanted):
                raise MifOpError("%s.%s is a set of %s - pass a list, got %r. %s"
                                 % (where, key, ", ".join(items), value, tail))
            picked = set()
            for w in wanted:
                match = [i for i in items if i.upper() == w.upper()]
                if not match:
                    raise MifOpError("%s.%s: %r is not one of %s (this build's). %s"
                                     % (where, key, w, ", ".join(items), tail))
                picked.add(match[0])
            return picked
        if not isinstance(value, str):
            raise MifOpError("%s.%s is one of %s, got %r. %s" % (where, key, ", ".join(items), value, tail))
        match = [i for i in items if i.upper() == value.upper()]
        if items and not match:
            raise MifOpError("%s.%s is one of %s (this build's), got %r. %s"
                             % (where, key, ", ".join(items), value, tail))
        # a DYNAMIC enum lists nothing off the class: the write itself is the check, and a refused one is put back
        return match[0] if match else value
    if kind == "STRING":
        if _is_password(prop):
            raise MifOpError("%s.%s is a password field - type it into Blender's Preferences yourself; this bridge never "
                             "carries one. %s" % (where, key, tail))
        if not isinstance(value, str):
            raise MifOpError("%s.%s is text, got %r. %s" % (where, key, value, tail))
        cap = int(getattr(prop, "length_max", 0) or 0)
        if cap and len(value.encode("utf-8")) >= cap:
            raise MifOpError("%s.%s holds under %d bytes, got %d. %s"
                             % (where, key, cap, len(value.encode("utf-8")), tail))
        return value
    raise MifOpError("%s.%s is a %s, which this op does not write. %s" % (where, key, kind, tail))


def _rna_value(holder, key):
    """holder.<key> as JSON: floats rounded, arrays as lists, flag sets sorted, a datablock as its name, a password
    hidden."""
    prop = holder.bl_rna.properties.get(key)
    if prop is not None and _is_password(prop):
        return None
    v = getattr(holder, key)
    if isinstance(v, (set, frozenset)):
        return sorted(v)
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    if hasattr(v, "name") and hasattr(v, "bl_rna"):
        return v.name
    try:
        return [round(x, 6) if isinstance(x, float) else x for x in v]
    except TypeError:
        return str(v)


def _rna_rows(holder, limit=300):
    """Every property of a struct as {name, type, value, readOnly, ...}: numbers with their soft range, enums with this
    build's items, passwords hidden, nested structs and collections named and not opened."""
    rows = []
    for p in holder.bl_rna.properties:
        ident = p.identifier
        if ident == "rna_type" or ident.startswith("bl_"):
            continue
        row = {"name": ident, "type": p.type, "readOnly": bool(p.is_readonly)}
        if p.type == "COLLECTION":
            row["count"] = len(getattr(holder, ident))
        elif p.type == "POINTER" and getattr(p, "fixed_type", None) is not None \
                and not isinstance(getattr(holder, ident), bpy.types.ID):
            row["struct"] = p.fixed_type.identifier
        else:
            row["value"] = _rna_value(holder, ident)
            if _is_password(p):
                row["password"] = True
            if p.type in ("INT", "FLOAT"):
                row["min"], row["max"] = round(p.soft_min, 6), round(p.soft_max, 6)
            elif p.type == "ENUM":
                row["items"] = [i.identifier for i in p.enum_items][:40]
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows


def _rna_write(targets, tail):
    """targets [(holder, key, value)] written all together: snapshotted first, and every one put back if any write is
    refused (a dynamic enum is checked only by the write). Returns {(id(holder), key): value read back}."""
    snap = [(h, k, getattr(h, k)) for h, k, _v in targets]
    done = []
    try:
        for h, k, v in targets:
            setattr(h, k, v)
            done.append((h, k))
    except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
        for h, k, v in reversed(snap):
            try:
                setattr(h, k, v)
            except (TypeError, ValueError, AttributeError, RuntimeError):   # noqa: PERF203 - put back what can be
                pass
        raise MifOpError("Blender refused %s = %r (%s); every value written in this call was put back. %s"
                         % (targets[len(done)][1], targets[len(done)][2], exc, tail)) from None
    return {(id(h), k): _rna_value(h, k) for h, k in done}


def _dict_items(params, key, tail):
    raw = params.get(key)
    if raw is None:
        return []
    if not isinstance(raw, dict) or not raw:
        raise MifOpError("%s is a non-empty {property: value} dict, got %r. %s" % (key, raw, tail))
    return list(raw.items())


def _differs(a, b):
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - float(b)) > 1e-5 * max(1.0, abs(a))
    if isinstance(a, list) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return any(_differs(x, y) for x, y in zip(a, b))
    if isinstance(a, list) and isinstance(b, set):
        return set(a) != b
    return a != b


# ------------------------------------------------------------------------------------------------------- set_volume

SET_VOLUME_PARAMS = ("object", "display", "render", "activeGrid", "velocityGrid", "velocityScale", "velocityUnit",
                     "sequence")
_VOLUME_SEQUENCE_KEYS = ("frameStart", "frameOffset", "frameDuration", "mode")


def _volume_grids(vol):
    """The volume's own grids (a file's), loaded to be listed - a read of the file, not a change to the volume."""
    if not vol.filepath:
        return [], None
    try:
        vol.grids.load()
    except RuntimeError as exc:
        return [], str(exc)
    rows = []
    for g in vol.grids:
        mx = g.matrix_object
        rows.append({"name": g.name, "dataType": g.data_type, "channels": int(g.channels),
                     "voxelSize": [round(mx.col[i].to_3d().length, 6) for i in range(3)]})
    err = getattr(vol.grids, "error_message", "") or None
    return rows, err


def _evaluated_grid_names(obj):
    try:
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return [g.name for g in ev.data.grids]
    except (AttributeError, RuntimeError, ReferenceError):
        return None


def _volume_shader(vol):
    """[{material, volumeShader}] - whether each material's active output has its Volume input fed. A volume with no
    volume shader renders nothing."""
    out = []
    for m in vol.materials:
        if m is None:
            out.append({"material": None, "volumeShader": False})
            continue
        fed = False
        if m.use_nodes and m.node_tree is not None:
            outs = [n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL"]
            live = [n for n in outs if getattr(n, "is_active_output", False)] or outs[:1]
            for n in live:
                sock = n.inputs.get("Volume")
                fed = fed or bool(sock is not None and sock.is_linked)
        out.append({"material": m.name, "volumeShader": fed})
    return out


def _volume_object_state(obj):
    vol = obj.data
    grids, err = _volume_grids(vol)
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    corners = [obj.matrix_world @ Vector(c) for c in ev.bound_box]
    lo = [min(c[i] for c in corners) for i in range(3)]
    hi = [max(c[i] for c in corners) for i in range(3)]
    mats = _volume_shader(vol)
    out = {"object": obj.name, "volume": vol.name, "filepath": vol.filepath or None,
           "display": {p: _rna_value(vol.display, p) for p in _writable_names(vol.display)},
           "render": {p: _rna_value(vol.render, p) for p in _writable_names(vol.render)},
           "grids": grids, "gridCount": len(grids),
           "activeGrid": (vol.grids[vol.grids.active_index].name
                          if grids and 0 <= vol.grids.active_index < len(vol.grids) else None),
           "evaluatedGrids": _evaluated_grid_names(obj),
           "velocityGrid": vol.velocity_grid or None, "velocityScale": round(float(vol.velocity_scale), 6),
           "velocityUnit": vol.velocity_unit,
           "bboxWorld": {"min": rnd(lo), "max": rnd(hi), "size": rnd([hi[i] - lo[i] for i in range(3)])},
           "materials": mats,
           "rendersSomething": any(m["volumeShader"] for m in mats)}
    if err:
        out["gridError"] = err
    if vol.is_sequence:
        out["sequence"] = {"frameStart": int(vol.frame_start), "frameOffset": int(vol.frame_offset),
                           "frameDuration": int(vol.frame_duration), "mode": vol.sequence_mode}
    if not out["rendersSomething"]:
        out["renderNote"] = ("no material on this volume feeds a volume shader into its output's Volume input, so it "
                             "renders nothing - set_material_volume gives it one")
    return out


def op_set_volume(params):
    """Change an existing VOLUME object's display and render settings, its active and velocity grids and a file
    sequence's timing - and with nothing to write, read them, with the grids the file holds.

    params:
      object (str, required)   a VOLUME object
      display {property: value}   Volume.display by RNA name - density, wireframe_type, wireframe_detail,
                               interpolation_method, use_slice, slice_axis, slice_depth (this build's list)
      render {property: value}    Volume.render - precision, space, step_size, clipping
      activeGrid (str)         a grid of the file, by name: the one the viewport draws
      velocityGrid (str)       the grid motion blur reads velocity from ('' clears it); velocityScale (float),
                               velocityUnit (this build's Volume.velocity_unit item)
      sequence {frameStart, frameOffset, frameDuration, mode}   a file sequence's timing (not on a single file)
    Every value is checked against its property's type and hard range before the first write; one Blender would clamp
    is refused. Reply: every setting read back, the file's grids (name, data type, channels, voxel size), the grids the
    evaluated volume holds (a geometry-nodes volume has only these), the world box, each material and whether it feeds a
    volume shader (rendersSomething), before and changed.
    """
    reject_unknown(params, SET_VOLUME_PARAMS, "set_volume", notes={
        "filepath": "a new file is a new volume - create_volume filepath loads one",
        "material": "set_material_volume gives the volume its shader",
        "density": "display {density} is the viewport's; a render's density is its shader's (set_material_volume)",
    })
    obj = get_object(take(params, "object", required=True, kind=str))
    if obj.type != "VOLUME":
        raise MifOpError("'%s' is a %s, not a VOLUME - create_volume makes one. %s" % (obj.name, obj.type, _NOTHING))
    vol = obj.data
    targets = []
    for key, holder in (("display", vol.display), ("render", vol.render)):
        for k, v in _dict_items(params, key, _NOTHING):
            targets.append((holder, k, _rna_check(holder, k, v, key, _NOTHING)))
    grid_names = None
    if params.get("activeGrid") is not None or params.get("velocityGrid"):
        grid_names = [g["name"] for g in _volume_grids(vol)[0]] or (_evaluated_grid_names(obj) or [])
    active = take(params, "activeGrid", default=None, kind=str)
    active_index = None
    if active is not None:
        files = [g.name for g in vol.grids] if vol.filepath else []
        if active not in files:
            raise MifOpError("activeGrid %r is not a grid of this volume's file. Grids: %s. %s"
                             % (active, ", ".join(files) or "(none - no file is loaded)", _NOTHING))
        active_index = files.index(active)
    vgrid = take(params, "velocityGrid", default=None, kind=str)
    if vgrid is not None:
        if vgrid and grid_names is not None and grid_names and vgrid not in grid_names:
            raise MifOpError("velocityGrid %r is not one of this volume's grids: %s ('' clears it). %s"
                             % (vgrid, ", ".join(grid_names), _NOTHING))
        targets.append((vol, "velocity_grid", _rna_check(vol, "velocity_grid", vgrid, "velocityGrid", _NOTHING)))
    if params.get("velocityScale") is not None:
        targets.append((vol, "velocity_scale", _rna_check(vol, "velocity_scale", params["velocityScale"],
                                                          "velocityScale", _NOTHING)))
    unit = take(params, "velocityUnit", default=None, kind=str)
    if unit is not None:
        targets.append((vol, "velocity_unit", _rna_check(vol, "velocity_unit", unit, "velocityUnit", _NOTHING)))
    seq = params.get("sequence")
    if seq is not None:
        if not isinstance(seq, dict) or not seq:
            raise MifOpError("sequence is {frameStart, frameOffset, frameDuration, mode}, got %r. %s" % (seq, _NOTHING))
        bad = sorted(k for k in seq if k not in _VOLUME_SEQUENCE_KEYS)
        if bad:
            raise MifOpError("sequence: unknown key(s) %s. Accepted: %s. %s"
                             % (", ".join(bad), ", ".join(_VOLUME_SEQUENCE_KEYS), _NOTHING))
        if not vol.is_sequence:
            raise MifOpError("'%s' holds one file, not a sequence - create_volume sequence loads a numbered sequence. %s"
                             % (obj.name, _NOTHING))
        for k, attr in (("frameStart", "frame_start"), ("frameOffset", "frame_offset"),
                        ("frameDuration", "frame_duration"), ("mode", "sequence_mode")):
            if seq.get(k) is not None:
                targets.append((vol, attr, _rna_check(vol, attr, seq[k], "sequence.%s" % k, _NOTHING)))
    if targets or active_index is not None:
        require_editable(obj)
        require_editable(vol)
    before = _volume_object_state(obj)
    _rna_write(targets, _NOTHING)
    if active_index is not None:
        vol.grids.active_index = active_index
    out = _volume_object_state(obj)
    out["before"] = {k: before[k] for k in ("display", "render", "activeGrid", "velocityGrid", "velocityScale",
                                            "velocityUnit", "sequence") if k in before}
    out["changed"] = sorted(k for k in out["before"] if out["before"][k] != out.get(k))
    out["wrote"] = bool(targets or active_index is not None)
    return out


# ----------------------------------------------------------------------------------------------------- set_metaball

SET_METABALL_PARAMS = ("object", "edit", "add", "remove", "resolution", "renderResolution", "threshold",
                       "updateMethod")
_META_EDIT_KEYS = ("index", "type", "co", "radius", "stiffness", "size", "rotation", "negative")


def _meta_current(el):
    row = {"type": el.type, "co": list(el.co), "radius": float(el.radius), "stiffness": float(el.stiffness),
           "rotation": list(el.rotation), "negative": bool(el.use_negative)}
    if el.type != "BALL":
        row["size"] = [float(el.size_x), float(el.size_y), float(el.size_z)]
    return row


def _meta_rows(mb):
    return [{"index": i, "type": e.type, "co": rnd(list(e.co)), "radius": round(e.radius, 6),
             "stiffness": round(e.stiffness, 6), "size": rnd([e.size_x, e.size_y, e.size_z]),
             "rotation": rnd(list(e.rotation)), "negative": e.use_negative} for i, e in enumerate(mb.elements)]


def _meta_write(el, row):
    el.co = row["co"]
    el.radius = row["radius"]
    el.stiffness = row["stiffness"]
    if "size" in row:
        el.size_x, el.size_y, el.size_z = row["size"]
    if "rotation" in row:
        el.rotation = row["rotation"]
    el.use_negative = row["negative"]


def _index_list(raw, key, count, tail):
    if not isinstance(raw, list) or not raw:
        raise MifOpError("%s is a non-empty list of element indices, got %r. %s" % (key, raw, tail))
    out = []
    for i in raw:
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < count:
            raise MifOpError("%s: %r is not an element index - this metaball has %d (0 to %d). %s"
                             % (key, i, count, count - 1, tail))
        if i in out:
            raise MifOpError("%s names element %d twice. %s" % (key, i, tail))
        out.append(i)
    return out


def op_set_metaball(params):
    """Edit an existing metaball: its elements by index (move, resize, retype, negate), elements added or removed, and
    its resolution, threshold and update method - read back with the surface it polygonizes to.

    params:
      object (str, required)   a META object
      edit [{index, type, co, radius, stiffness, size, rotation, negative}]   each named element changed; the keys left
                               out keep their value. index is the element's place before this call
      remove [index, ...]      elements taken out (indices before this call; not ones in edit)
      add [{type, co, ...} | {type CHAIN, points, ...}]   new elements, as create_metaball's elements
      resolution / renderResolution (0.005-10000), threshold (0-5), updateMethod (this build's item)
    At least one element must remain: a metaball with none renders nothing. Every value is checked before the first
    write. Reply: the elements read back, before (count), the faces and vertices the family's basis polygonizes to,
    evaluatedBounds, and resolutionAdvice when the smallest element is under 4 cells across.
    """
    from .ops_create import (_META_RES_FLOOR, _evaluated_counts, _meta_bounds, _meta_elements, _meta_family,  # noqa: PLC0415
                             _meta_resolution_advice)
    reject_unknown(params, SET_METABALL_PARAMS, "set_metaball", notes={
        "elements": "edit, add and remove change the elements of a metaball that exists; create_metaball makes one",
        "name": "rename_object renames it - and a metaball's name decides its family",
    })
    obj = get_object(take(params, "object", required=True, kind=str))
    if obj.type != "META":
        raise MifOpError("'%s' is a %s, not a metaball (META) - create_metaball makes one. %s"
                         % (obj.name, obj.type, _NOTHING))
    mb = obj.data
    count = len(mb.elements)
    edits = []
    if params.get("edit") is not None:
        raw = params["edit"]
        if not isinstance(raw, list) or not raw:
            raise MifOpError("edit is a non-empty list of {index, ...}, got %r. %s" % (raw, _NOTHING))
        seen = []
        for n, ed in enumerate(raw):
            if not isinstance(ed, dict) or "index" not in ed:
                raise MifOpError("edit[%d] is {index, type, co, radius, stiffness, size, rotation, negative}, got %r. %s"
                                 % (n, ed, _NOTHING))
            bad = sorted(k for k in ed if k not in _META_EDIT_KEYS)
            if bad:
                raise MifOpError("edit[%d]: unknown key(s) %s. Accepted: %s. %s"
                                 % (n, ", ".join(bad), ", ".join(_META_EDIT_KEYS), _NOTHING))
            idx = _index_list([ed["index"]], "edit[%d].index" % n, count, _NOTHING)[0]
            if idx in seen:
                raise MifOpError("edit names element %d twice. %s" % (idx, _NOTHING))
            seen.append(idx)
            if str(ed.get("type") or "").upper() == "CHAIN":
                raise MifOpError("edit[%d]: a CHAIN is laid out as many balls - add it, and remove the element. %s"
                                 % (n, _NOTHING))
            merged = _meta_current(mb.elements[idx])
            merged.update({k: v for k, v in ed.items() if k != "index"})
            if str(merged.get("type")).upper() == "BALL" and "size" not in ed:
                merged.pop("size", None)
            row = _meta_elements({"elements": [merged]}, _NOTHING)[0]
            edits.append((idx, row))
    removes = _index_list(params["remove"], "remove", count, _NOTHING) if params.get("remove") is not None else []
    clash = sorted(set(removes) & {i for i, _r in edits})
    if clash:
        raise MifOpError("element(s) %s are both edited and removed. %s" % (clash, _NOTHING))
    adds = []
    if params.get("add") is not None:
        if not isinstance(params["add"], list) or not params["add"]:
            raise MifOpError("add is a non-empty list of elements, got %r. %s" % (params["add"], _NOTHING))
        adds = _meta_elements({"elements": params["add"]}, _NOTHING)
    if count - len(removes) + len(adds) < 1:
        raise MifOpError("that would leave '%s' with no element, and a metaball with none renders nothing - "
                         "delete_object removes the object. %s" % (obj.name, _NOTHING))
    if count - len(removes) + len(adds) > 1000:
        raise MifOpError("that would give '%s' %d elements, over 1000. %s"
                         % (obj.name, count - len(removes) + len(adds), _NOTHING))
    settings = []
    for key, attr in (("resolution", "resolution"), ("renderResolution", "render_resolution"),
                      ("threshold", "threshold")):
        if params.get(key) is not None:
            v = take_float(params, key)
            lo, hi = (0.0, 5.0) if key == "threshold" else (_META_RES_FLOOR, 10000.0)
            if not lo <= v <= hi:
                raise MifOpError("%s is %g to %g, got %g. %s" % (key, lo, hi, v, _NOTHING))
            settings.append((attr, v))
    if params.get("updateMethod") is not None:
        settings.append(("update_method", _rna_check(mb, "update_method", take(params, "updateMethod", kind=str),
                                                     "updateMethod", _NOTHING)))
    wrote = bool(edits or removes or adds or settings)
    if wrote:
        require_editable(obj)
        require_editable(mb)
    before = {"elementCount": count, "resolution": round(mb.resolution, 6),
              "renderResolution": round(mb.render_resolution, 6), "threshold": round(mb.threshold, 6),
              "updateMethod": mb.update_method}
    for attr, v in settings:
        setattr(mb, attr, v)
    # EDITS BEFORE REMOVALS: an index is the element's place before this call, and a removal moves every later one
    for idx, row in edits:
        el = mb.elements[idx]
        if el.type != row["type"]:
            el.type = row["type"]
        _meta_write(el, row)
    for idx in sorted(removes, reverse=True):
        mb.elements.remove(mb.elements[idx])
    for row in adds:
        _meta_write(mb.elements.new(type=row["type"]), row)
    mb.update_tag()
    fam = _meta_family(obj)
    basis = bpy.data.objects.get(fam["basis"])
    ev = _evaluated_counts(basis) if basis is not None else None
    return {"object": obj.name, "metaball": mb.name, "before": before, "elementCount": len(mb.elements),
            "elements": _meta_rows(mb)[:1000], "edited": sorted(i for i, _r in edits), "removed": sorted(removes),
            "added": len(adds), "resolution": round(mb.resolution, 6),
            "renderResolution": round(mb.render_resolution, 6), "threshold": round(mb.threshold, 6),
            "updateMethod": mb.update_method, "family": fam["family"], "basis": fam["basis"], "evaluated": ev,
            "isEmpty": (ev["faces"] == 0) if ev is not None else None,
            "evaluatedBounds": _meta_bounds(basis) if basis is not None else None,
            "resolutionAdvice": _meta_resolution_advice([{"radius": e.radius, "negative": e.use_negative}
                                                         for e in mb.elements], mb, ev),
            "wrote": wrote}


# ------------------------------------------------------------------------------------------------------ set_speaker

SET_SPEAKER_PARAMS = ("object", "volume", "pitch", "volumeMin", "volumeMax", "distanceReference", "distanceMax",
                      "attenuation", "coneAngleInner", "coneAngleOuter", "coneVolumeOuter", "muted", "frame")
_SPEAKER_ATTRS = (("volume", "volume"), ("pitch", "pitch"), ("volumeMin", "volume_min"), ("volumeMax", "volume_max"),
                  ("distanceReference", "distance_reference"), ("distanceMax", "distance_max"),
                  ("attenuation", "attenuation"), ("coneAngleInner", "cone_angle_inner"),
                  ("coneAngleOuter", "cone_angle_outer"), ("coneVolumeOuter", "cone_volume_outer"))


def op_set_speaker(params):
    """Change an existing speaker's level, pitch, distance falloff and cone, or mute it - read back with whether it
    plays.

    params:
      object (str, required)   a SPEAKER object (add_sound mode speaker makes one with its sound)
      volume (0-1), pitch (0.1-10), volumeMin / volumeMax (0-1: the level never falls under or rises over these),
      distanceReference (where the level is the speaker's own), distanceMax (beyond it no further falloff),
      attenuation (how fast the level falls), coneAngleInner / coneAngleOuter (degrees 0-360: full level inside the
      inner cone, coneVolumeOuter outside the outer), muted (bool)
      frame (int)              the frame the sound starts at: the speaker's NLA sound strip moved there, its length
                               kept (2026-12-02, found 2026-11-29 - only add_sound set it). Through the strip's
                               frame_start_ui, which moves a strip whole on every build (frame_start itself changes its
                               length on some); refused when the speaker has no sound strip or more than one, and undone
                               and refused when Blender would not put it there (a strip beside it on the track)
    Ranges are this build's own; a value Blender would clamp is refused, and the inner cone must not be wider than the
    outer, nor volumeMin above volumeMax. Reply: every value read back, before, changed, and plays with its cause when
    it does not (no_sound, muted, no_strip, not_loaded).
    """
    from .ops_audio import _speaker_plays, _speaker_readback          # noqa: PLC0415
    reject_unknown(params, SET_SPEAKER_PARAMS, "set_speaker", notes={
        "file": "add_sound places a sound file; a speaker plays it through the NLA sound strip add_sound makes",
        "sound": "add_sound places a sound file; a speaker plays it through the NLA sound strip add_sound makes",
        "location": "transform_object moves the speaker",
    })
    obj = get_object(take(params, "object", required=True, kind=str))
    if obj.type != "SPEAKER":
        raise MifOpError("'%s' is a %s, not a SPEAKER - add_sound mode speaker makes one. %s"
                         % (obj.name, obj.type, _NOTHING))
    spk = obj.data
    targets = []
    for key, attr in _SPEAKER_ATTRS:
        if params.get(key) is not None:
            targets.append((spk, attr, float(_rna_check(spk, attr, params[key], key, _NOTHING))))
    if params.get("muted") is not None:
        targets.append((spk, "muted", _rna_check(spk, "muted", params["muted"], "muted", _NOTHING)))
    want = {a: v for _h, a, v in targets}
    inner = want.get("cone_angle_inner", spk.cone_angle_inner)
    outer = want.get("cone_angle_outer", spk.cone_angle_outer)
    if inner > outer:
        raise MifOpError("coneAngleInner (%g) would be wider than coneAngleOuter (%g) - the inner cone is the "
                         "full-level one inside the outer. %s" % (inner, outer, _NOTHING))
    vmin = want.get("volume_min", spk.volume_min)
    vmax = want.get("volume_max", spk.volume_max)
    if vmin > vmax:
        raise MifOpError("volumeMin (%g) would be above volumeMax (%g). %s" % (vmin, vmax, _NOTHING))
    strip = frame = None
    if params.get("frame") is not None:
        frame = take_int(params, "frame")
        if not -1048574 <= frame <= 1048574:
            raise MifOpError("frame %d is outside Blender's frame range. %s" % (frame, _NOTHING))
        ad = obj.animation_data
        strips = [s for t in (ad.nla_tracks if ad else ()) for s in t.strips if s.type == "SOUND"]
        if len(strips) != 1:
            raise MifOpError("frame moves the speaker's NLA sound strip, and '%s' has %s. %s"
                             % (obj.name, "none - add_sound mode speaker makes one" if not strips else
                                "%d (%s) - which one starts the sound is ambiguous" % (
                                    len(strips), ", ".join(s.name for s in strips)), _NOTHING))
        strip = strips[0]
    if targets or strip is not None:
        require_editable(obj)
        require_editable(spk)

    def values():
        return {k: _rna_value(spk, a) for k, a in _SPEAKER_ATTRS + (("muted", "muted"),)}
    before = values()
    strip_before = None
    if strip is not None:
        strip_before = (float(strip.frame_start), float(strip.frame_end))
        length = strip_before[1] - strip_before[0]
        if "frame_start_ui" in strip.bl_rna.properties:
            strip.frame_start_ui = float(frame)
        else:                                       # end first when moving later, so the start is never clamped
            if frame > strip_before[0]:
                strip.frame_end = float(frame) + length
                strip.frame_start = float(frame)
            else:
                strip.frame_start = float(frame)
                strip.frame_end = float(frame) + length
        if abs(strip.frame_start - frame) > 1e-4 or abs((strip.frame_end - strip.frame_start) - length) > 1e-4:
            got = (float(strip.frame_start), float(strip.frame_end))
            if "frame_start_ui" in strip.bl_rna.properties:
                strip.frame_start_ui = strip_before[0]
            # and the two ends written back in the order that cannot clamp either, whatever the move left
            if strip_before[0] < strip.frame_start:
                strip.frame_start, strip.frame_end = strip_before
            else:
                strip.frame_end = strip_before[1]
                strip.frame_start = strip_before[0]
            raise MifOpError("Blender would not put '%s' at frame %d with its length %g - it read back %g-%g (another "
                             "strip on its track?). It was put back at %g-%g. %s"
                             % (strip.name, frame, length, got[0], got[1], strip_before[0], strip_before[1], _NOTHING))
    _rna_write(targets, _NOTHING)
    after = values()
    out = _speaker_readback(obj)
    if strip is not None:
        out["soundStart"] = {"strip": strip.name, "before": [round(v, 4) for v in strip_before],
                             "after": [round(float(strip.frame_start), 4), round(float(strip.frame_end), 4)]}
    out.update(after)
    plays, cause, reason = _speaker_plays(obj)
    out.update({"before": before, "changed": sorted(k for k in after if _differs(before[k], after[k])),
                "plays": plays, "silentCause": cause, "silentReason": reason,
                "wrote": bool(targets) or (strip is not None and strip_before[0] != float(strip.frame_start))})
    return out


# ---------------------------------------------------------------------------------------------------- memory_report

MEMORY_REPORT_PARAMS = ("top",)
# bytes per element of each attribute data type (Blender's own storage: float32, int32, int8, bool as one byte)
_ATTR_BYTES = {"FLOAT": 4, "INT": 4, "FLOAT_VECTOR": 12, "FLOAT_COLOR": 16, "BYTE_COLOR": 4, "BOOLEAN": 1,
               "FLOAT2": 8, "INT8": 1, "INT32_2D": 8, "INT16_2D": 4, "QUATERNION": 16, "FLOAT4X4": 64}
_MEM_RE = re.compile(r"Memory:\s*([0-9.]+)\s*([KMGT]?i?B)")
_MEM_UNIT = {"B": 1, "KiB": 1024, "KB": 1024, "MiB": 2 ** 20, "MB": 2 ** 20, "GiB": 2 ** 30, "GB": 2 ** 30,
             "TiB": 2 ** 40, "TB": 2 ** 40}
_MIB = float(2 ** 20)


def blender_allocated_bytes():
    """Blender's own allocator total, as its status bar shows it (scene.statistics' 'Memory:'), in bytes, or None."""
    try:
        text = bpy.context.scene.statistics(bpy.context.view_layer)
    except (AttributeError, RuntimeError, TypeError):
        return None
    m = _MEM_RE.search(text or "")
    if m is None:
        return None
    return int(round(float(m.group(1)) * _MEM_UNIT.get(m.group(2), 1)))


def _image_row(img):
    w, h = int(img.size[0]), int(img.size[1])
    loaded = bool(getattr(img, "has_data", False))
    ch = int(img.channels)
    # an ImBuf keeps a byte image as 4 bytes a pixel (RGBA) and a float image as 4 bytes a channel
    per_px = ch * 4 if img.is_float else 4
    packed = int(img.packed_file.size) if img.packed_file is not None else 0
    return {"name": img.name, "size": [w, h], "channels": ch, "isFloat": bool(img.is_float), "loaded": loaded,
            "bufferBytes": w * h * per_px if loaded else 0, "packedBytes": packed, "users": int(img.users)}


def _mesh_row(me):
    sizes = {"POINT": len(me.vertices), "EDGE": len(me.edges), "FACE": len(me.polygons), "CORNER": len(me.loops)}
    attrs, total, unknown = [], 0, []
    for a in me.attributes:
        per = _ATTR_BYTES.get(a.data_type)
        n = sizes.get(a.domain, 0)
        if per is None:
            unknown.append(a.name)
            continue
        attrs.append({"name": a.name, "domain": a.domain, "dataType": a.data_type, "bytes": per * n})
        total += per * n
    keys = 0
    if me.shape_keys is not None:
        keys = len(me.shape_keys.key_blocks) * len(me.vertices) * 12
    row = {"name": me.name, "users": int(me.users), "vertices": sizes["POINT"], "edges": sizes["EDGE"],
           "faces": sizes["FACE"], "corners": sizes["CORNER"], "attributeBytes": total, "shapeKeyBytes": keys,
           "bytes": total + keys, "attributes": sorted(attrs, key=lambda r: (-r["bytes"], r["name"]))[:12]}
    if unknown:
        row["attributesNotCounted"] = unknown
    return row


def op_memory_report(params):
    """What this Blender holds in memory: Blender's own allocator total, the process's, the undo stack's, and the
    image buffers and mesh attribute storage that make up most of a heavy file - the heaviest named. Read-only.

    params:
      top (int)   the heaviest images and meshes listed, default 10 (0-200)
    Sources: blenderBytes is scene.statistics' Memory figure (Blender's guarded allocator, what the status bar shows);
    processBytes the operating system's figure for this process (private commit on Windows, resident size elsewhere);
    undoBytes bpy.app.memory_usage_undo() where the build has it. An image's bufferBytes is its pixel buffer when
    loaded - 4 bytes a pixel for a byte image, 4 a channel for a float one - and packedBytes the file packed in the
    .blend; a mesh's attributeBytes counts every attribute Blender lists (domain size x the data type's size) and
    shapeKeyBytes 12 bytes a vertex a key. Nothing is loaded to be measured: an image not in memory counts 0.
    """
    from . import childproc                                         # noqa: PLC0415
    reject_unknown(params, MEMORY_REPORT_PARAMS, "memory_report")
    top = take_int(params, "top", default=10)
    if not 0 <= top <= 200:
        raise MifOpError("top is a whole number from 0 to 200, got %r. %s" % (top, _MEASURED_NOTHING))
    blender = blender_allocated_bytes()
    proc = childproc.memory_bytes(os.getpid())
    undo_fn = getattr(bpy.app, "memory_usage_undo", None)
    undo = int(undo_fn()) if callable(undo_fn) else None
    images = [_image_row(i) for i in bpy.data.images]
    meshes = [_mesh_row(m) for m in bpy.data.meshes]
    img_bytes = sum(r["bufferBytes"] for r in images)
    packed = sum(r["packedBytes"] for r in images)
    mesh_bytes = sum(r["bytes"] for r in meshes)
    counts = {}
    for p in bpy.types.BlendData.bl_rna.properties:
        if p.type == "COLLECTION":
            coll = getattr(bpy.data, p.identifier, None)
            try:
                n = len(coll)
            except TypeError:
                continue
            if n:
                counts[p.identifier] = n
    out = {"blenderBytes": blender, "blenderMiB": round(blender / _MIB, 2) if blender is not None else None,
           "processBytes": proc, "processMiB": round(proc / _MIB, 2) if proc is not None else None,
           "undoBytes": undo,
           "imageBufferBytes": img_bytes, "imagePackedBytes": packed, "meshBytes": mesh_bytes,
           "imagesLoaded": sum(1 for r in images if r["loaded"]), "imageCount": len(images),
           "meshCount": len(meshes),
           "heaviestImages": sorted(images, key=lambda r: (-(r["bufferBytes"] + r["packedBytes"]), r["name"]))[:top],
           "heaviestMeshes": sorted(meshes, key=lambda r: (-r["bytes"], r["name"]))[:top],
           "datablocks": dict(sorted(counts.items())),
           "sources": {"blenderBytes": "scene.statistics Memory (Blender's allocator total, as the status bar shows)",
                       "processBytes": ("the operating system: private commit on Windows, resident set elsewhere"),
                       "undoBytes": ("bpy.app.memory_usage_undo()" if callable(undo_fn) else
                                     "not on this build (%s)" % bpy.app.version_string),
                       "imageBufferBytes": "width x height x 4 (byte) or x channels x 4 (float), loaded images only",
                       "meshBytes": "each listed attribute's domain size x its data type's size, plus shape keys"}}
    if blender:
        out["accountedShare"] = round((img_bytes + mesh_bytes) / float(blender), 4)
        out["accountedNote"] = ("images and mesh attributes come to %.1f%% of Blender's own total; the rest is "
                                "evaluated copies (modifiers, the depsgraph), GPU staging, undo, caches and Blender "
                                "itself" % (100.0 * out["accountedShare"]))
    if undo is None:
        out["undoNote"] = "this build (%s) has no bpy.app.memory_usage_undo" % bpy.app.version_string
    return out


# ----------------------------------------------------------------------------------------------- performance_profile

PERFORMANCE_PROFILE_PARAMS = ("objects", "repeats", "frames", "allowSimulation", "top")
_PROFILE_FRAME_KEYS = ("start", "end", "step")
_GEOMETRY = ("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME", "GPENCIL",
             "GREASEPENCIL", "LATTICE", "ARMATURE")


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def op_performance_profile(params):
    """How long each object takes to evaluate again, and how long a frame change takes - the objects that make a scene
    slow, measured. Changes nothing: the frame is put back.

    params:
      objects [names]   the objects to time (default every object in the view layer, up to 500)
      repeats (int)     timings per object, the median reported, default 3 (1-50)
      frames {start, end, step}   also time a frame change to each frame in the range (at most 1000), the scene's
                        frame put back after; a frame change steps live simulations, so it is refused when one would
                        step unless allowSimulation is true
      top (int)         the slowest objects listed, default 20 (1-500)
    An object is timed by tagging it for a full update (its data too, so its modifier stack runs again) and timing
    the depsgraph's update: what an edit to it costs, everything that depends on it included. Wall-clock milliseconds
    in this Blender on this machine (time.perf_counter) - a ranking and an order of size, not a benchmark.
    """
    from .ops_common import simulation_guard                        # noqa: PLC0415
    reject_unknown(params, PERFORMANCE_PROFILE_PARAMS, "performance_profile", notes={
        "frame": "frames {start, end, step} times a range of frame changes",
    })
    names = params.get("objects")
    if names is not None:
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise MifOpError("objects is a non-empty list of object names, got %r. %s" % (names, _MEASURED_NOTHING))
        objs = [get_object(n) for n in names]
    else:
        objs = list(bpy.context.view_layer.objects)
    if len(objs) > 500:
        raise MifOpError("%d objects - name up to 500 in objects. %s" % (len(objs), _MEASURED_NOTHING))
    repeats = take_int(params, "repeats", default=3)
    if not 1 <= repeats <= 50:
        raise MifOpError("repeats is 1 to 50, got %r. %s" % (repeats, _MEASURED_NOTHING))
    top = take_int(params, "top", default=20)
    if not 1 <= top <= 500:
        raise MifOpError("top is 1 to 500, got %r. %s" % (top, _MEASURED_NOTHING))
    sc = bpy.context.scene
    frames = []
    fr = params.get("frames")
    if fr is not None:
        if not isinstance(fr, dict) or set(fr) - set(_PROFILE_FRAME_KEYS) or "start" not in fr or "end" not in fr:
            raise MifOpError("frames is {start, end, step}, got %r. %s" % (fr, _MEASURED_NOTHING))
        start, end = take_int(fr, "start"), take_int(fr, "end")
        step = take_int(fr, "step", default=1)
        if step < 1 or end < start:
            raise MifOpError("frames: end at or after start, step 1 or more (got %r). %s" % (fr, _MEASURED_NOTHING))
        frames = list(range(start, end + 1, step))
        if len(frames) > 1000:
            raise MifOpError("frames visits %d frames - at most 1000. %s" % (len(frames), _MEASURED_NOTHING))
    guard = simulation_guard(params, frames, "performance_profile",
                             tail="%s The frame did not move." % _MEASURED_NOTHING) if frames else {}
    if not frames and params.get("allowSimulation") is not None:
        take_bool(params, "allowSimulation")
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    rows = []
    t_all = time.perf_counter()
    for o in objs:
        refresh = {"OBJECT", "DATA"} if o.type in _GEOMETRY else {"OBJECT"}
        times = []
        for _ in range(repeats):
            o.update_tag(refresh=refresh)
            t0 = time.perf_counter()
            dg.update()
            if o.type == "MESH":
                # A SUBDIVISION RUNS WHEN ITS MESH IS READ: Blender keeps a subsurf at the end of the stack as a
                # wrapper and subdivides on the first read (5.2.1: SUBSURF 5 on a cube, 0.04 ms for the update and
                # 1.1 ms with the read). One read of the evaluated mesh puts that in the time.
                len(o.evaluated_get(dg).data.vertices)
            times.append((time.perf_counter() - t0) * 1000.0)
        rows.append({"object": o.name, "type": o.type, "modifiers": len(getattr(o, "modifiers", ()) or ()),
                     "medianMs": round(_median(times), 4), "maxMs": round(max(times), 4)})
    objects_ms = (time.perf_counter() - t_all) * 1000.0
    out = {"objectCount": len(rows), "repeats": repeats,
           "slowest": sorted(rows, key=lambda r: (-r["medianMs"], r["object"]))[:top],
           "objectsTotalMedianMs": round(sum(r["medianMs"] for r in rows), 4),
           "profileWallMs": round(objects_ms, 3),
           "source": ("time.perf_counter around depsgraph.update() after the object's update_tag (OBJECT and DATA), "
                      "and one read of an evaluated mesh"),
           "note": ("wall-clock milliseconds in this Blender on this machine; an object's time includes everything "
                    "that depends on it. A ranking and an order of size, not a benchmark.")}
    if frames:
        cur, sub = sc.frame_current, sc.frame_subframe
        per = []
        try:
            for f in frames:
                t0 = time.perf_counter()
                sc.frame_set(f)
                per.append((time.perf_counter() - t0) * 1000.0)
        finally:
            sc.frame_set(cur, subframe=sub)
        mean = sum(per) / len(per)
        out["frames"] = {"start": frames[0], "end": frames[-1], "count": len(per),
                         "medianMs": round(_median(per), 4), "meanMs": round(mean, 4), "maxMs": round(max(per), 4),
                         "slowestFrame": frames[per.index(max(per))],
                         "framesPerSecond": round(1000.0 / mean, 2) if mean > 0 else None,
                         "sceneFps": round(sc.render.fps / sc.render.fps_base, 4),
                         "frameRestored": sc.frame_current == cur}
        out.update(guard)
    return out


# -------------------------------------------------------------------------------------------------- set_preferences

SET_PREFERENCES_PARAMS = ("section", "addon", "set", "get")
_PREF_SECTIONS = ("view", "edit", "inputs", "system")
_PREF_REFUSED_SECTIONS = {
    "filepaths": "it holds the script folders and the auto-run of scripts in opened files - change them in Blender's "
                 "Preferences yourself",
    "extensions": "it holds the extension repositories and their online access - Blender's Preferences, by hand",
    "addons": "pass addon (a module name) for one add-on's own preferences",
    "keymap": "the keymap is not written by this bridge",
    "themes": "themes are not written by this bridge",
    "experimental": "experimental features are the person's to turn on",
    "apps": "application templates are not written by this bridge",
    "asset_libraries": "set_asset_library adds and edits asset libraries",
}
_PREF_DENY = {
    "edit": {"undo_steps": "undo_settings sets it", "undo_memory_limit": "undo_settings sets it",
             "use_global_undo": "turning Global Undo off ends every undo step, the bridge's included - only the "
                                "person changes it"},
    "system": {"use_online_access": "network access is the person's decision, in Blender's Preferences",
               "register_all_users": "it changes the operating system's file associations"},
}
_PREF_NOTES = {
    "save": "set_preferences never saves the preferences - the values are this session's, until Blender quits",
    "persistent": "set_preferences never saves the preferences - the values are this session's, until Blender quits",
    "path": "section (view, edit, inputs or system) or addon, with set {property: value}",
}


def _own_addon(module):
    pkg = (__package__ or "").split(".")[-1].lower()
    return module == __package__ or module.split(".")[-1].lower() == (pkg or "mifblender")


def op_set_preferences(params):
    """Read or set Blender's preferences for this session - a section's (view, edit, inputs, system) or one add-on's
    own - never saved.

    params:
      section (str)   view, edit, inputs or system; or
      addon (str)     an enabled add-on's module (list_addons names them): its own preferences
      set {property: value}   values to write, by RNA name, each checked against its own type and hard range first
      get [property, ...]     values to read; with neither set nor get, every property of the section is listed
    NOT SAVED: the preferences' dirty flag is put back, so this call never makes Blender write userpref.blend; the
    values hold until Blender quits (a preferences save afterwards would keep them). Not written here: filepaths and
    extensions (script folders, auto-run, repositories, online access), the undo preferences (undo_settings), Global
    Undo, and MifBlender's own preferences. An add-on's preferences run its own code when written, so writing them is
    gated by Allow run_python, like enable_addon. A password field is never read or written.
    """
    reject_unknown(params, SET_PREFERENCES_PARAMS, "set_preferences", notes=_PREF_NOTES)
    prefs = bpy.context.preferences
    section = take(params, "section", default=None, kind=str)
    addon = take(params, "addon", default=None, kind=str)
    if (section is None) == (addon is None):
        raise MifOpError("pass section (%s) OR addon (a module name). %s" % (", ".join(_PREF_SECTIONS), _NOTHING))
    sets = _dict_items(params, "set", _NOTHING)
    gets = params.get("get")
    if gets is not None and (not isinstance(gets, list) or not gets or not all(isinstance(g, str) for g in gets)):
        raise MifOpError("get is a non-empty list of property names, got %r. %s" % (gets, _NOTHING))
    if section is not None:
        sec = section.strip().lower()
        if sec in _PREF_REFUSED_SECTIONS:
            raise MifOpError("section %r is not read or written here: %s. %s"
                             % (section, _PREF_REFUSED_SECTIONS[sec], _NOTHING))
        if sec not in _PREF_SECTIONS:
            raise MifOpError("section is one of %s, got %r. %s" % (", ".join(_PREF_SECTIONS), section, _NOTHING))
        holder = getattr(prefs, sec)
        where, deny = "preferences.%s" % sec, _PREF_DENY.get(sec, {})
    else:
        if _own_addon(addon):
            raise MifOpError("MifBlender's own preferences are the bridge's switches (Allow run_python among them) - "
                             "they are set in Blender's Preferences by the person, never through the bridge. %s"
                             % _NOTHING)
        entry = prefs.addons.get(addon)
        if entry is None:
            import difflib                                         # noqa: PLC0415
            have = sorted(a.module for a in prefs.addons)
            near = difflib.get_close_matches(addon, have, n=5, cutoff=0.5)
            raise MifOpError("no enabled add-on %r.%s Enabled: %s. %s"
                             % (addon, (" Near: %s." % ", ".join(near)) if near else "",
                                ", ".join(have[:40]) or "(none)", _NOTHING))
        holder = entry.preferences
        if holder is None:
            raise MifOpError("add-on %r has no preferences of its own. %s" % (addon, _NOTHING))
        where, deny = "add-on %s" % addon, {}
        if sets:
            from .ops_scene import _require_run_python_gate          # noqa: PLC0415
            _require_run_python_gate("set_preferences on an add-on's preferences")
    plan = [(holder, k, _rna_check(holder, k, v, where, _NOTHING, deny)) for k, v in sets]
    for g in gets or []:
        if g == "rna_type" or holder.bl_rna.properties.get(g) is None:
            _rna_check(holder, g, None, where, _NOTHING)
    was_dirty = bool(getattr(prefs, "is_dirty", False))
    before = {k: _rna_value(holder, k) for _h, k, _v in plan}
    _rna_write(plan, _NOTHING)
    if plan and hasattr(prefs, "is_dirty"):
        # NOT SAVED: a write marks the preferences dirty, and a dirty set is written on quit when auto-save is on
        prefs.is_dirty = was_dirty
    out = {"target": where, "preferencesDirtyBefore": was_dirty,
           "preferencesDirty": bool(getattr(prefs, "is_dirty", False)),
           "autoSavePreferences": bool(getattr(prefs, "use_preferences_save", False))}
    if plan:
        after = {k: _rna_value(holder, k) for _h, k, _v in plan}
        out.update({"before": before, "after": after,
                    "changed": sorted(k for k in after if _differs(before[k], after[k])),
                    "sessionOnly": True,
                    "note": ("this session only: the preferences' dirty flag was put back and nothing was saved; the "
                             "values hold until Blender quits. A preferences save afterwards (by hand, or the "
                             "auto-save on quit when something else made them dirty) would keep them.")})
    if gets:
        out["values"] = {g: _rna_value(holder, g) for g in gets}
    if not plan and not gets:
        out["properties"] = _rna_rows(holder)
    return out


# ------------------------------------------------------------------------------------------------------- list_addons

LIST_ADDONS_PARAMS = ("enabled", "name", "source", "repos", "available", "limit", "offset")
_ADDON_SOURCES = ("bundled", "user", "extension", "other")


def _norm(p):
    return os.path.normcase(os.path.abspath(p)) if p else ""


def _addon_source(mod):
    name = mod.__name__
    if name.startswith("bl_ext."):
        return "extension"
    path = _norm(getattr(mod, "__file__", "") or "")
    user = _norm(bpy.utils.user_resource("SCRIPTS"))
    if user and path.startswith(user + os.sep):
        return "user"
    for root in (bpy.utils.resource_path("LOCAL"), bpy.utils.resource_path("SYSTEM")):
        r = _norm(root)
        if r and path.startswith(r + os.sep):
            return "bundled"
    return "other"


def _repo_listing(repo):
    """The cached listing of a remote repository (its last sync, read from disk; nothing is fetched), or None."""
    d = getattr(repo, "directory", "") or ""
    for rel in (os.path.join(".blender_ext", "index.json"), "index.json"):
        p = os.path.join(d, rel)
        if os.path.isfile(p):
            import json                                            # noqa: PLC0415
            try:
                with open(p, encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                return None
            rows = data.get("data") if isinstance(data, dict) else data
            return rows if isinstance(rows, list) else None
    return None


def op_list_addons(params):
    """The add-ons this Blender has - module, name, version, category, enabled, where it is installed and whether it has
    preferences - and on 4.2+ the extension repositories with their cached listings. Read-only; nothing is fetched.

    params:
      enabled (bool)    only the enabled (true) or disabled (false) ones
      name (str)        a case-insensitive part of the module or the name
      source (str)      bundled (shipped with Blender), user (the user's scripts/addons), extension (4.2+ package),
                        other (a script directory)
      repos (bool)      the extension repositories, default true (4.2+)
      available (bool)  also list what a remote repository's cached listing offers that is not installed, filtered
                        by name - the listing of its last sync, read from disk
      limit (default 200, 1-2000) / offset
    """
    reject_unknown(params, LIST_ADDONS_PARAMS, "list_addons", notes={
        "install": "enable_addon installs, enables and removes add-ons",
        "fetch": "nothing is fetched: a remote repository's listing is the one its last sync left on disk",
    })
    import addon_utils                                             # noqa: PLC0415 - Blender's own add-on API
    only = take_bool(params, "enabled", default=None) if params.get("enabled") is not None else None
    part = take(params, "name", default=None, kind=str)
    src = take(params, "source", default=None, kind=str)
    if src is not None and src.lower() not in _ADDON_SOURCES:
        raise MifOpError("source is one of %s, got %r. %s" % (", ".join(_ADDON_SOURCES), src, _MEASURED_NOTHING))
    want_repos = take_bool(params, "repos", default=True)
    available = take_bool(params, "available", default=False)
    limit = take_int(params, "limit", default=200)
    offset = take_int(params, "offset", default=0)
    if not 1 <= limit <= 2000 or offset < 0:
        raise MifOpError("limit is 1 to 2000 and offset 0 or more. %s" % _MEASURED_NOTHING)
    prefs = bpy.context.preferences
    rows = []
    for mod in addon_utils.modules(refresh=False):
        name = mod.__name__
        try:
            info = addon_utils.module_bl_info(mod)
        except Exception:  # noqa: BLE001 - a broken add-on's info must not end the listing
            info = {}
        loaded = bool(addon_utils.check(name)[1])
        entry = prefs.addons.get(name)
        row = {"module": name, "name": info.get("name") or name,
               "version": ".".join(str(v) for v in info.get("version", ()) or ()) or None,
               "category": info.get("category") or None, "enabled": loaded, "source": _addon_source(mod),
               "hasPreferences": bool(entry is not None and entry.preferences is not None),
               "isMifBlender": _own_addon(name)}
        if name.startswith("bl_ext."):
            parts = name.split(".")
            row["repo"], row["id"] = (parts[1], parts[-1]) if len(parts) >= 3 else (None, name)
        rows.append(row)
    total = len(rows)
    if only is not None:
        rows = [r for r in rows if r["enabled"] == only]
    if part:
        low = part.lower()
        rows = [r for r in rows if low in r["module"].lower() or low in str(r["name"]).lower()]
    if src:
        rows = [r for r in rows if r["source"] == src.lower()]
    rows.sort(key=lambda r: (not r["enabled"], r["module"].lower()))
    matched = len(rows)
    out = {"addons": rows[offset:offset + limit], "count": matched, "installed": total,
           "enabledCount": sum(1 for r in rows if r["enabled"])}
    if offset + limit < matched:
        out["more"] = matched - offset - limit
    from .ops_common import empty_listing        # noqa: PLC0415 - the list ops' empty-result rule
    out.update(empty_listing("add-ons", matched, total, filters={"enabled": only, "name": part, "source": src}))
    ext = getattr(prefs, "extensions", None)
    if want_repos:
        if ext is None:
            out["repos"] = None
            out["reposNote"] = "this Blender (%s) has no extension repositories (4.2 and later)" % bpy.app.version_string
        else:
            installed = {r.get("id") for r in out["addons"] if r.get("repo")}
            repos = []
            for repo in ext.repos:
                listing = _repo_listing(repo) if getattr(repo, "use_remote_url", False) else None
                row = {"name": repo.name, "module": repo.module, "remote": bool(getattr(repo, "use_remote_url", False)),
                       "enabled": bool(repo.enabled), "source": getattr(repo, "source", None),
                       "installedAddons": sum(1 for r in rows if r.get("repo") == repo.module),
                       "cachedListing": len(listing) if listing is not None else None}
                if available and listing is not None:
                    offers = []
                    for item in listing:
                        if not isinstance(item, dict) or item.get("id") in installed:
                            continue
                        if part and part.lower() not in ("%s %s" % (item.get("id"), item.get("name"))).lower():
                            continue
                        offers.append({"id": item.get("id"), "name": item.get("name"), "version": item.get("version"),
                                       "type": item.get("type")})
                    row["available"] = offers[:limit]
                repos.append(row)
            out["repos"] = repos
            out["reposNote"] = ("a remote repository's cachedListing is the count of its last sync's listing on disk "
                                "(null when it was never synced here); nothing was fetched")
    return out


# ----------------------------------------------------------------------------------------------------- capture_views

CAPTURE_VIEWS_PARAMS = ("objects", "views", "folder", "prefix", "resolution", "margin", "colorType")
_CAPTURE_TYPES = ("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME", "GPENCIL",
                  "GREASEPENCIL")


def _png_size(path):
    try:
        with open(path, "rb") as fh:
            head = fh.read(24)
    except OSError:
        return None
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return list(struct.unpack(">II", head[16:24]))


def op_capture_views(params):
    """Render a subject from named axis views in one call - front, side, top and the rest - each through an
    orthographic camera framed on it, one PNG a view.

    params:
      folder (str, required)   where the PNGs go: <prefix>_<view>.png
      objects [names]          the subject (default every visible object with geometry)
      views [FRONT | BACK | LEFT | RIGHT | TOP | BOTTOM]   default FRONT, RIGHT, TOP - Blender's numpad views
      prefix (str)             default "view"
      resolution (int)         each square image's side in pixels, default 512 (16-4096)
      margin (float)           space around the subject on each side, as a share of its size, default 0.05 (0-1)
      colorType (str)          MATERIAL (default) | OBJECT | SINGLE | TEXTURE | VERTEX | RANDOM
    Each view is rendered by render_viewport (Viewport Render with a window, a matching Workbench render headless)
    through a temporary orthographic camera, removed after; the scene's camera, engine and output are put back. Other
    objects inside a view's frame render too. Reply per view: file, width and height read off the PNG, the camera's
    orthoScale and location, and the route.
    """
    reject_unknown(params, CAPTURE_VIEWS_PARAMS, "capture_views", notes={
        "camera": "each view gets its own temporary camera; render_viewport renders through a camera of yours",
        "filePath": "folder and prefix name the files, one a view",
    })
    from .ops_create import _VIEW_ROTATION                          # noqa: PLC0415
    from .ops_lookdev import op_render_viewport                     # noqa: PLC0415
    tail = "NOTHING was rendered."
    names = params.get("objects")
    if names is not None:
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise MifOpError("objects is a non-empty list of object names, got %r. %s" % (names, tail))
        objs = [get_object(n) for n in names]
    else:
        objs = [o for o in bpy.context.view_layer.objects if o.type in _CAPTURE_TYPES and o.visible_get()]
    if not objs:
        raise MifOpError("there is no visible object with geometry to capture - pass objects. %s" % tail)
    folder = take(params, "folder", required=True, kind=str)
    prefix = take(params, "prefix", default="view", kind=str)
    if not re.match(r"^[A-Za-z0-9_.-]{1,64}$", prefix):
        raise MifOpError("prefix is 1-64 letters, digits, '_', '-' or '.', got %r. %s" % (prefix, tail))
    views = params.get("views", ["FRONT", "RIGHT", "TOP"])
    if not isinstance(views, list) or not views or not all(isinstance(v, str) for v in views):
        raise MifOpError("views is a non-empty list of %s, got %r. %s" % (", ".join(_VIEW_ROTATION), views, tail))
    views = [v.upper() for v in views]
    bad = [v for v in views if v not in _VIEW_ROTATION]
    if bad or len(set(views)) != len(views):
        raise MifOpError("views are each one of %s, once each; got %r. %s" % (", ".join(_VIEW_ROTATION), views, tail))
    res = take_int(params, "resolution", default=512)
    if not 16 <= res <= 4096:
        raise MifOpError("resolution is 16 to 4096 pixels, got %r. %s" % (res, tail))
    margin = take_float(params, "margin", default=0.05)
    if not 0.0 <= margin <= 1.0:
        raise MifOpError("margin is 0 to 1 (a share of the subject's size), got %r. %s" % (margin, tail))
    ctype = take(params, "colorType", default=None, kind=str)
    d = os.path.abspath(bpy.path.abspath(folder))
    paths = {}
    for v in views:
        raw = os.path.join(folder, "%s_%s.png" % (prefix, v.lower()))
        paths[v] = os.path.join(d, "%s_%s.png" % (prefix, v.lower()))
        check_output_path(raw, paths[v], "rendered")
    from mathutils import Euler                                     # noqa: PLC0415 - not in the offline stub
    os.makedirs(d, exist_ok=True)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    corners = []
    for o in objs:
        ev = o.evaluated_get(dg)
        corners += [o.matrix_world @ Vector(c) for c in ev.bound_box]
    lo = Vector([min(c[i] for c in corners) for i in range(3)])
    hi = Vector([max(c[i] for c in corners) for i in range(3)])
    centre = (lo + hi) * 0.5
    radius = max((hi - lo).length * 0.5, 1e-4)
    shots = []
    for v in views:
        rot = Euler([a * 3.141592653589793 / 180.0 for a in _VIEW_ROTATION[v]], "XYZ")
        m = rot.to_matrix()
        look = m @ Vector((0.0, 0.0, -1.0))
        inv = m.transposed()
        local = [inv @ (c - centre) for c in corners]
        w = max(p.x for p in local) - min(p.x for p in local)
        h = max(p.y for p in local) - min(p.y for p in local)
        scale = max(w, h, 1e-4) * (1.0 + 2.0 * margin)
        dist = radius * 2.0 + 1.0
        cam_data = bpy.data.cameras.new("MifCapture_%s" % v)
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = scale
        cam_data.clip_start = 0.001 * dist
        cam_data.clip_end = dist + radius * 2.0 + 1.0
        cam = bpy.data.objects.new("MifCapture_%s" % v, cam_data)
        bpy.context.scene.collection.objects.link(cam)
        try:
            cam.location = centre - look * dist
            cam.rotation_euler = rot
            rv = {"filePath": paths[v], "camera": cam.name, "resolutionX": res, "resolutionY": res, "percentage": 100}
            if ctype is not None:
                rv["colorType"] = ctype
            r = op_render_viewport(rv)
            shots.append({"view": v, "file": paths[v], "size": _png_size(paths[v]),
                          "bytes": os.path.getsize(paths[v]) if os.path.isfile(paths[v]) else None,
                          "orthoScale": round(scale, 6), "cameraLocation": rnd(list(cam.location)),
                          "route": r.get("route")})
        finally:
            remove_objects([cam])
            bpy.data.cameras.remove(cam_data)
    return {"views": shots, "objects": [o.name for o in objs][:200], "objectCount": len(objs), "folder": d,
            "subjectBounds": {"min": rnd(list(lo)), "max": rnd(list(hi)), "size": rnd(list(hi - lo))},
            "resolution": res, "margin": margin,
            "note": "each view through a temporary orthographic camera, removed after; other objects in the frame "
                    "render too"}


OPS = {
    "set_volume": op_set_volume,
    "set_metaball": op_set_metaball,
    "set_speaker": op_set_speaker,
    "memory_report": op_memory_report,
    "performance_profile": op_performance_profile,
    "set_preferences": op_set_preferences,
    "list_addons": op_list_addons,
    "capture_views": op_capture_views,
}
