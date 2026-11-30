"""Lattices, text formatting, curve splits, curve widgets, hair and boid particles, Grease Pencil from a mesh, and caches
(2026-11-29).

WHAT THIS IS FOR. Each op here edits a part of a datablock that no typed op reached, so it was raw Python:
  edit_lattice            a lattice after create_lattice: resolution, interpolation per axis, outside, vertex group,
                          the points back to rest (set_point_positions moves single points)
  set_text_format         a text object's typography: per-character bold / italic / underline / small caps / material
                          / kerning, text frames, spacing, shear, offset, overflow, the bold and italic faces
                          (set_text keeps the words, size, extrude, bevel, alignment and the regular face)
  separate_curve          chosen splines of a curve moved into a new curve object (separate_mesh is the mesh twin)
  edit_curve_mapping      the CurveMapping behind a modifier's falloff, a particle system's clump / roughness / twist,
                          the scene's view-transform curves or the motion-blur shutter (set_node_property {curve} is
                          the node twin, and this reuses its planner and writer)
  edit_curve_profile      the CurveProfile of a Bevel modifier's custom profile or a curve's bevel profile
  particle_hair_connect   hair connected to or disconnected from its emitter's surface
  copy_particle_systems   particle systems copied from one object to others, hair strands included
  set_boids               a BOIDS system's settings, states and rules
  gp_from_mesh_animation  an animated mesh's edges drawn into Grease Pencil keyframes, frame by frame
  set_cache_file          an Alembic or USD cache file opened or edited: file, sequence, frame override, scale, axes,
                          velocity - with the object paths inside it and the modifiers and constraints that read it
  export_mesh_cache       an animated mesh's evaluated frames written to a PC2 or MDD file, read back by Blender's own
                          Mesh Cache modifier
  bake_sim_to_shape_keys  a simulated or animated mesh baked into one shape key per frame, keyed to play it back

UNITS. Lengths are Blender units (metres in a metre scene) unless a parameter says pixels (a legacy Grease Pencil
line width) or seconds (an MDD file's sample times, frame / scene fps). Frames are scene frames.

THE DATA PATH. Every write lands on the datablock named, and every reply reads the values back off it after the write.
The three frame-stepping ops (gp_from_mesh_animation, export_mesh_cache, bake_sim_to_shape_keys) read the object's
EVALUATED mesh at each frame (modifiers, shape keys, simulations applied - ops_simbuild._object_coords), put the scene
back on the frame it was on, and refuse to step another object's live simulation unless allowSimulation is true
(ops_settle._other_sims, the bake_mesh_cache rule). Grease Pencil goes through ops_gpencil's accessors for the three API
generations (its header): GPENCIL on 3.6 and 4.2, GREASEPENCIL from 4.3.
"""
import math
import os
import struct
import time
from types import SimpleNamespace

import bpy
from mathutils import Vector

from .ops_common import (MifOpError, assign_id_name, check_output_path, file_before, finite_float, finite_floats,
                         finite_int, get_object, reject_unknown, replaced_fields, require_editable, rna_properties,
                         rnd, selection_restore, selection_snapshot, take, take_bool, take_float, take_int,
                         write_rna_property)
from .ops_common import remove_objects

_CHANGED = "NOTHING was changed."
_WRITTEN = "NOTHING was written."
_MAX_ROWS = 200                      # design choice: rows listed in a reply before it says how many more there were


def _sub_keys(raw, accepted, where, tail):
    """A nested dict's keys checked against its own list - the op's one reject_unknown reads its top-level keys."""
    if not isinstance(raw, dict):
        raise MifOpError("%s is an object {%s}, got %r. %s" % (where, ", ".join(accepted), raw, tail))
    bad = sorted(str(k) for k in raw if k not in accepted)
    if bad:
        raise MifOpError("%s: unknown key(s) %s. Accepted: %s. %s" % (where, ", ".join(bad), ", ".join(accepted), tail))


def _enum_value(rna_type, attr, raw, key, tail):
    """raw matched case-insensitively against this build's own enum items for rna_type.attr."""
    items = [e.identifier for e in rna_type.bl_rna.properties[attr].enum_items]
    if not isinstance(raw, str) or raw.upper() not in items:
        raise MifOpError("%s is one of this Blender's %s, got %r. %s" % (key, ", ".join(items), raw, tail))
    return raw.upper()


def _rna_float(rna_type, attr, raw, key, tail):
    """A caller's number, finite and inside the property's own hard range (Blender clamps outside it in silence)."""
    v = finite_float(raw, key)
    prop = rna_type.bl_rna.properties[attr]
    lo, hi = float(prop.hard_min), float(prop.hard_max)
    if not lo <= v <= hi:
        raise MifOpError("%s is %g to %g on this Blender (%s.%s's own range), got %r - Blender would clamp it. %s"
                         % (key, lo, hi, rna_type.__name__, attr, raw, tail))
    return v


def _bool_or_none(params, key):
    return take_bool(params, key) if params.get(key) is not None else None


def _evaluated_coords(obj):
    """The object's evaluated vertex positions (local), or None for an object that evaluates to no mesh."""
    if obj.type not in ("MESH", "CURVE", "FONT", "SURFACE"):
        return None
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    try:
        me = ev.to_mesh()
    except RuntimeError:
        return None
    try:
        if me is None:
            return None
        out = [0.0] * (3 * len(me.vertices))
        me.vertices.foreach_get("co", out)
        return out
    finally:
        ev.to_mesh_clear()


def _coords_differ(a, b, tol=1e-6):
    if a is None or b is None:
        return None
    if len(a) != len(b):
        return True
    return any(abs(x - y) > tol for x, y in zip(a, b))


# ---------------------------------------------------------------------------------------------------- edit_lattice

EDIT_LATTICE_PARAMS = ("object", "name", "resolution", "interpolation", "interpolationU", "interpolationV",
                       "interpolationW", "useOutside", "vertexGroup", "reset")
_LAT_AXES = (("interpolationU", "interpolation_type_u"), ("interpolationV", "interpolation_type_v"),
             ("interpolationW", "interpolation_type_w"))


def _lattice_row(obj):
    lt = obj.data
    moved, worst = 0, 0.0
    for p in lt.points:
        d = (Vector(p.co_deform) - Vector(p.co)).length
        if d > 1e-6:
            moved += 1
            worst = max(worst, d)
    return {"resolution": [int(lt.points_u), int(lt.points_v), int(lt.points_w)], "points": len(lt.points),
            "interpolation": [lt.interpolation_type_u, lt.interpolation_type_v, lt.interpolation_type_w],
            "useOutside": bool(lt.use_outside), "vertexGroup": lt.vertex_group or None,
            "deformedPoints": moved, "largestOffset": round(worst, 6)}


def op_edit_lattice(params):
    """Edit a lattice object's data after create_lattice: resolution, interpolation per axis, outside, vertex group, or
    every point put back at rest.

    params:
      object (str, required)   a LATTICE object in OBJECT mode
      resolution [u, v, w]     points along each axis, 1-64 (Blender's range); refused on a lattice with shape keys
      interpolation (str)      every axis at once, or interpolationU / interpolationV / interpolationW one each -
                               KEY_LINEAR | KEY_CARDINAL | KEY_CATMULL_ROM | KEY_BSPLINE (this build's list)
      useOutside (bool)        only the outside points deform (Blender's Outside)
      vertexGroup (str)        the lattice's own vertex group that weights its influence; "" clears it
      reset (bool)             every point's deformed position back to its rest position (Blender's Make Regular)
    Applied in that order: resolution, reset, interpolation, outside, vertex group. Moving single points is
    set_point_positions. Reply: before and after (resolution, points, interpolation, useOutside, vertexGroup,
    deformedPoints - points off their rest position by over 1e-6 - and largestOffset), and deforms, the objects whose
    shape the lattice decides.
    """
    reject_unknown(params, EDIT_LATTICE_PARAMS, "edit_lattice")
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "LATTICE":
        raise MifOpError("'%s' is a %s - edit_lattice edits a LATTICE object (create_lattice makes one). %s"
                         % (obj.name, obj.type, tail))
    require_editable(obj, "edit")
    if obj.mode != "OBJECT":
        raise MifOpError("'%s' is in %s mode; edit_lattice writes the lattice data in OBJECT mode. %s"
                         % (obj.name, obj.mode, tail))
    lt = obj.data
    res = None
    raw = params.get("resolution")
    if raw is not None:
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise MifOpError("resolution is [u, v, w], three whole numbers 1-64, got %r. %s" % (raw, tail))
        res = [finite_int(v, "resolution[%d]" % i) for i, v in enumerate(raw)]
        if any(not 1 <= v <= 64 for v in res):
            raise MifOpError("resolution %s: each axis is 1-64 points (Blender clamps outside it). %s" % (res, tail))
        if lt.shape_keys is not None and res != [lt.points_u, lt.points_v, lt.points_w]:
            raise MifOpError("'%s' has shape keys, and Blender cannot change the resolution of a lattice with shape "
                             "keys (each key holds one position per point). %s" % (obj.name, tail))
    interp = {}
    if params.get("interpolation") is not None:
        if any(params.get(k) is not None for k, _a in _LAT_AXES):
            raise MifOpError("give interpolation (every axis) or interpolationU / V / W, not both. %s" % tail)
        val = _enum_value(bpy.types.Lattice, "interpolation_type_u", take(params, "interpolation"), "interpolation",
                          tail)
        interp = {a: val for _k, a in _LAT_AXES}
    for key, attr in _LAT_AXES:
        if params.get(key) is not None:
            interp[attr] = _enum_value(bpy.types.Lattice, attr, take(params, key), key, tail)
    outside = _bool_or_none(params, "useOutside")
    vgroup = take(params, "vertexGroup", default=None, kind=str)
    if vgroup:
        if obj.vertex_groups.get(vgroup) is None:
            raise MifOpError("'%s' has no vertex group '%s' (it has: %s). %s"
                             % (obj.name, vgroup, ", ".join(g.name for g in obj.vertex_groups) or "none", tail))
    reset = take_bool(params, "reset", default=False)
    if res is None and not interp and outside is None and vgroup is None and not reset:
        raise MifOpError("nothing to change: pass resolution, interpolation (or interpolationU / V / W), useOutside, "
                         "vertexGroup or reset. %s" % tail)
    before = _lattice_row(obj)
    # ------------------------------------------------------------------ writes
    if res is not None:
        lt.points_u, lt.points_v, lt.points_w = res
    if reset:
        for p in lt.points:
            p.co_deform = p.co
    for attr, val in interp.items():
        setattr(lt, attr, val)
    if outside is not None:
        lt.use_outside = outside
    if vgroup is not None:
        lt.vertex_group = vgroup
    lt.update_tag()
    bpy.context.view_layer.update()
    from .ops_rig import _deformed_by
    return {"object": obj.name, "data": lt.name, "before": before, "after": _lattice_row(obj),
            "deforms": sorted(o.name for o in _deformed_by(obj)),
            "dataUsers": int(lt.users)}


# ------------------------------------------------------------------------------------------------- set_text_format

SET_TEXT_FORMAT_PARAMS = ("object", "name", "characters", "textBoxes", "spaceCharacter", "spaceWord", "spaceLine",
                          "shear", "offset", "overflow", "smallCapsScale", "underlinePosition", "underlineHeight",
                          "followCurve", "fontBold", "fontItalic", "fontBoldItalic")
_CHAR_KEYS = ("start", "length", "bold", "italic", "underline", "smallCaps", "materialIndex", "kerning")
_CHAR_FLAGS = (("bold", "use_bold"), ("italic", "use_italic"), ("underline", "use_underline"),
               ("smallCaps", "use_small_caps"))
_BOX_KEYS = ("x", "y", "width", "height")
_TEXT_FLOATS = (("spaceCharacter", "space_character"), ("spaceWord", "space_word"), ("spaceLine", "space_line"),
                ("shear", "shear"), ("smallCapsScale", "small_caps_scale"),
                ("underlinePosition", "underline_position"), ("underlineHeight", "underline_height"))
_TEXT_FONTS = (("fontBold", "font_bold"), ("fontItalic", "font_italic"), ("fontBoldItalic", "font_bold_italic"))
_MAX_BOXES = 256                     # design choice: a page of frames is tens, not thousands


def _char_runs(data):
    """body_format as runs of equal formatting: [{start, length, bold, italic, underline, smallCaps, materialIndex,
    kerning}]."""
    runs = []
    for i, f in enumerate(data.body_format):
        row = (bool(f.use_bold), bool(f.use_italic), bool(f.use_underline), bool(f.use_small_caps),
               int(f.material_index), round(float(f.kerning), 6))
        if runs and runs[-1][1] == row:
            runs[-1][0][1] += 1
        else:
            runs.append(([i, 1], row))
    return [{"start": s, "length": n, "bold": r[0], "italic": r[1], "underline": r[2], "smallCaps": r[3],
             "materialIndex": r[4], "kerning": r[5]} for (s, n), r in runs]


def _text_row(obj):
    data = obj.data
    row = {key: round(float(getattr(data, attr)), 6) for key, attr in _TEXT_FLOATS}
    row.update({
        "offset": [round(float(data.offset_x), 6), round(float(data.offset_y), 6)],
        "overflow": data.overflow,
        "followCurve": data.follow_curve.name if data.follow_curve else None,
        "font": data.font.name if data.font else None,
        "textBoxes": [{"x": round(float(b.x), 6), "y": round(float(b.y), 6), "width": round(float(b.width), 6),
                       "height": round(float(b.height), 6)} for b in data.text_boxes],
    })
    for key, attr in _TEXT_FONTS:
        f = getattr(data, attr)
        row[key] = f.name if f else None
    runs = _char_runs(data)
    row["characterRuns"] = runs[:_MAX_ROWS]
    row["characterRunCount"] = len(runs)
    return row


def _text_dimensions(obj):
    bpy.context.view_layer.update()
    return [round(float(v), 6) for v in obj.dimensions]


def _plan_characters(raw, data, obj, tail):
    if not isinstance(raw, list) or not raw:
        raise MifOpError("characters is a list of {start, length, bold, italic, underline, smallCaps, materialIndex, "
                         "kerning}, got %r. %s" % (raw, tail))
    n = len(data.body_format)
    slots = max(1, len(obj.material_slots))
    plan = []
    for k, row in enumerate(raw):
        where = "characters[%d]" % k
        _sub_keys(row, _CHAR_KEYS, where, tail)
        if row.get("start") is None:
            raise MifOpError("%s needs start, the first character's index (0-based). %s" % (where, tail))
        start = finite_int(row["start"], where + ".start")
        length = finite_int(row.get("length", 1), where + ".length")
        if length < 1 or start < 0 or start + length > n:
            raise MifOpError("%s covers characters %d to %d, and the body has %d (0 to %d). %s"
                             % (where, start, start + length - 1, n, n - 1, tail))
        sets = {}
        for key, attr in _CHAR_FLAGS:
            if row.get(key) is not None:
                sets[attr] = take_bool(row, key)
        if row.get("materialIndex") is not None:
            mi = finite_int(row["materialIndex"], where + ".materialIndex")
            if not 0 <= mi < slots:
                raise MifOpError("%s.materialIndex %d: '%s' has %d material slot(s), so 0 to %d. %s"
                                 % (where, mi, obj.name, len(obj.material_slots), slots - 1, tail))
            sets["material_index"] = mi
        if row.get("kerning") is not None:
            sets["kerning"] = finite_float(row["kerning"], where + ".kerning")
        if not sets:
            raise MifOpError("%s sets nothing - give bold, italic, underline, smallCaps, materialIndex or kerning. %s"
                             % (where, tail))
        plan.append((start, length, sets))
    return plan


def _plan_boxes(raw, tail):
    if not isinstance(raw, list) or not raw or len(raw) > _MAX_BOXES:
        raise MifOpError("textBoxes is a list of 1 to %d {x, y, width, height} - the whole list of frames the text "
                         "flows through, in order, got %r. %s" % (_MAX_BOXES, raw, tail))
    out = []
    for k, row in enumerate(raw):
        where = "textBoxes[%d]" % k
        _sub_keys(row, _BOX_KEYS, where, tail)
        box = {}
        for key in _BOX_KEYS:
            box[key] = finite_float(row.get(key, 0.0), "%s.%s" % (where, key))
        if box["width"] < 0 or box["height"] < 0:
            raise MifOpError("%s width and height are 0 or more (0 is no frame along that side). %s" % (where, tail))
        out.append(box)
    return out


def op_set_text_format(params):
    """Set a text object's typography: per-character bold, italic, underline, small caps, material and kerning, the text
    frames it flows through, spacing, shear, offset, overflow and the bold / italic faces.

    params:
      object (str, required)   a FONT object
      characters [{start, length (default 1), bold, italic, underline, smallCaps, materialIndex, kerning}]
                               ranges of the body (0-based), applied in order; materialIndex is a slot of the object
      textBoxes [{x, y, width, height}]   the WHOLE list of frames, replacing the ones there (a width of 0 is no
                               frame - one line); the text flows from the first into the next
      spaceCharacter / spaceWord / spaceLine (float)   spacing factors, 1 is the font's own
      shear (float)            -1 to 1, slants the letters; offset [x, y] moves the text from the origin
      overflow (str)           NONE | SCALE | TRUNCATE - what text past the last frame does
      smallCapsScale (float), underlinePosition (float), underlineHeight (float)
      followCurve (str)        a CURVE object the text is laid along; "" clears it
      fontBold / fontItalic / fontBoldItalic (str)   a font FILE for that style (.ttf, .otf, ...): a bold character is
                               drawn in fontBold, so without one it keeps the regular face
    The words, size, extrude, bevel, alignment and the regular face are set_text's. Every value is checked before the
    first write. Reply: before and after (the fields above, characterRuns - the body's formatting as runs of equal
    characters - and textBoxes), dimensions before and after, and styledWithoutFace: the styles some character uses
    whose face is missing or is the regular face itself (the default), so they draw like plain text.
    """
    reject_unknown(params, SET_TEXT_FORMAT_PARAMS, "set_text_format", notes={
        "body": "the words are set_text's (body); a new body clears every character's formatting, so set the body "
                "first and the format after it.",
        "size": "set_text sets size.",
        "font": "the regular face is set_text's font; this takes fontBold, fontItalic and fontBoldItalic.",
        "align": "set_text sets align and alignY.",
    })
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "FONT":
        raise MifOpError("'%s' is a %s, not a text object (create_text makes one). %s" % (obj.name, obj.type, tail))
    require_editable(obj, "format")
    if obj.mode != "OBJECT":
        raise MifOpError("'%s' is in %s mode; leave text edit mode first - the edit buffer would overwrite these. %s"
                         % (obj.name, obj.mode, tail))
    data = obj.data
    floats = {}
    for key, attr in _TEXT_FLOATS:
        if params.get(key) is not None:
            floats[attr] = _rna_float(bpy.types.TextCurve, attr, take_float(params, key), key, tail)
    offset = params.get("offset")
    if offset is not None:
        if not isinstance(offset, (list, tuple)) or len(offset) != 2:
            raise MifOpError("offset is [x, y], got %r. %s" % (offset, tail))
        offset = finite_floats(list(offset), "offset")
    overflow = None
    if params.get("overflow") is not None:
        overflow = _enum_value(bpy.types.TextCurve, "overflow", take(params, "overflow"), "overflow", tail)
    follow = take(params, "followCurve", default=None, kind=str)
    follow_obj = None
    if follow:
        follow_obj = get_object(follow)
        if follow_obj.type != "CURVE":
            raise MifOpError("followCurve '%s' is a %s - text is laid along a CURVE object. %s"
                             % (follow, follow_obj.type, tail))
    chars = _plan_characters(params["characters"], data, obj, tail) if params.get("characters") is not None else None
    boxes = _plan_boxes(params["textBoxes"], tail) if params.get("textBoxes") is not None else None
    font_paths = {attr: take(params, key, kind=str) for key, attr in _TEXT_FONTS if params.get(key) is not None}
    if not (floats or offset is not None or overflow or follow is not None or chars or boxes or font_paths):
        raise MifOpError("nothing to set: pass characters, textBoxes, a spacing, shear, offset, overflow, "
                         "smallCapsScale, underlinePosition, underlineHeight, followCurve or a font style. %s" % tail)
    # FONTS LAST AMONG THE CHECKS: _resolve_font loads the file into bpy.data (check_existing, so a repeat is one
    # datablock), and every refusal above must come before anything is loaded.
    from .ops_create import _resolve_font
    fonts = {attr: _resolve_font({"font": path}, "set_text_format") for attr, path in font_paths.items()}
    before = _text_row(obj)
    dims_before = _text_dimensions(obj)
    # ------------------------------------------------------------------ writes
    for attr, v in floats.items():
        setattr(data, attr, v)
    if offset is not None:
        data.offset_x, data.offset_y = offset
    if overflow:
        data.overflow = overflow
    if follow is not None:
        data.follow_curve = follow_obj
    for attr, f in fonts.items():
        setattr(data, attr, f)
    if boxes is not None:
        # NO new() ON TextCurve.text_boxes (read off 3.6.23, 4.4.0 and 5.2.1): frames are added and removed only by
        # font.textbox_add / font.textbox_remove, whose index is 0-based (measured: index 0 removed the first of three).
        with bpy.context.temp_override(object=obj, active_object=obj):
            while len(data.text_boxes) < len(boxes):
                bpy.ops.font.textbox_add()
            while len(data.text_boxes) > len(boxes):
                bpy.ops.font.textbox_remove(index=len(data.text_boxes) - 1)
        for b, want in zip(data.text_boxes, boxes):
            b.x, b.y, b.width, b.height = want["x"], want["y"], want["width"], want["height"]
    if chars:
        for start, length, sets in chars:
            for i in range(start, start + length):
                fmt = data.body_format[i]
                for attr, v in sets.items():
                    setattr(fmt, attr, v)
    data.update_tag()
    after = _text_row(obj)
    used = set()
    for f in data.body_format:
        if f.use_bold and f.use_italic:
            used.add("fontBoldItalic")
        elif f.use_bold:
            used.add("fontBold")
        elif f.use_italic:
            used.add("fontItalic")
    # THE BOLD AND ITALIC FACES DEFAULT TO THE REGULAR ONE (a new text reads "Bfont Regular" in all four, 3.6.23 and
    # 5.2.1), so a style whose face is missing or is the regular face draws exactly like plain text.
    faceless = sorted(k for k in used if after.get(k) is None or after.get(k) == after.get("font"))
    return {"object": obj.name, "data": data.name, "characters": len(data.body_format), "before": before,
            "after": after, "dimensionsBefore": dims_before, "dimensionsAfter": _text_dimensions(obj),
            "styledWithoutFace": faceless}


# -------------------------------------------------------------------------------------------------- separate_curve

SEPARATE_CURVE_PARAMS = ("object", "name", "splines", "newName")


def _spline_rows(obj):
    rows = []
    mw = obj.matrix_world
    for i, s in enumerate(obj.data.splines):
        pts = s.bezier_points if s.type == "BEZIER" else s.points
        first = (mw @ Vector(pts[0].co[:3])) if len(pts) else None
        rows.append({"index": i, "type": s.type, "points": len(pts), "cyclic": bool(s.use_cyclic_u),
                     "first": rnd(list(first), 6) if first is not None else None})
    return rows


def op_separate_curve(params):
    """Move chosen splines of a curve object into a new curve object - Blender's Separate, on splines by index.

    params:
      object (str, required)   a CURVE object in OBJECT mode, its data used by this object alone, with no shape keys
      splines [int], required  the spline indices moved out (list_objects / edit_curve_splines index them); at least
                               one must stay
      newName (str)            the new object's name (default Blender's "<object>.001"); its curve data takes it too
    The new object is a copy of the source - transform, materials, curve settings - holding the chosen splines; the
    source keeps the rest. Reply: source and new, each with its splines (index, type, points, cyclic, first point in
    world space).
    """
    reject_unknown(params, SEPARATE_CURVE_PARAMS, "separate_curve")
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    if obj.type != "CURVE":
        raise MifOpError("'%s' is a %s - separate_curve splits a CURVE object (separate_mesh splits a mesh). %s"
                         % (obj.name, obj.type, tail))
    require_editable(obj, "separate")
    if obj.mode != "OBJECT":
        raise MifOpError("'%s' is in %s mode; separate_curve enters and leaves edit mode itself, from OBJECT mode. %s"
                         % (obj.name, obj.mode, tail))
    if bpy.context.view_layer.objects.get(obj.name) is None:
        raise MifOpError("'%s' is not in the active view layer, so it cannot enter edit mode. %s" % (obj.name, tail))
    cu = obj.data
    if cu.shape_keys is not None:
        raise MifOpError("'%s' has shape keys, and Blender does not separate a curve with shape keys. %s"
                         % (obj.name, tail))
    if cu.users > 1:
        raise MifOpError("curve data '%s' is used by %d objects; separating it would change all of them. Make it "
                         "single-user first. %s" % (cu.name, cu.users, tail))
    raw = params.get("splines")
    n = len(cu.splines)
    if not isinstance(raw, list) or not raw:
        raise MifOpError("splines is a list of spline indices (0 to %d), required. %s" % (n - 1, tail))
    idx = sorted({finite_int(v, "splines") for v in raw})
    bad = [i for i in idx if not 0 <= i < n]
    if bad:
        raise MifOpError("spline(s) %s are not on '%s', which has %d (0 to %d). %s" % (bad, obj.name, n, n - 1, tail))
    if len(idx) == n:
        raise MifOpError("all %d splines were chosen, which would leave '%s' empty - choose the ones to move. %s"
                         % (n, obj.name, tail))
    new_name = take(params, "newName", default=None, kind=str)
    if new_name is not None and not new_name.strip():
        raise MifOpError("newName is blank. %s" % tail)
    pick = set(idx)
    before = _spline_rows(obj)
    snap = selection_snapshot()
    names_before = set(bpy.data.objects.keys())
    # ------------------------------------------------------------------ writes
    vl = bpy.context.view_layer
    try:
        for o in vl.objects:
            o.select_set(False)
        obj.select_set(True)
        vl.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            for k, s in enumerate(cu.splines):
                on = k in pick
                if s.type == "BEZIER":
                    for p in s.bezier_points:
                        p.select_control_point = on
                        p.select_left_handle = on
                        p.select_right_handle = on
                else:
                    for p in s.points:
                        p.select = on
            bpy.ops.curve.separate()
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        made = [bpy.data.objects[k] for k in bpy.data.objects.keys() if k not in names_before]
        selection_restore(snap)
    if len(made) != 1:
        raise MifOpError("Blender's separate made %d objects from '%s' instead of one (%s) - the source keeps %d "
                         "splines. Read both back with list_objects." % (len(made), obj.name,
                                                                         ", ".join(o.name for o in made) or "none",
                                                                         len(cu.splines)))
    new = made[0]
    if new_name is not None:
        assign_id_name(new, new_name, bpy.data.objects)
        assign_id_name(new.data, new_name, bpy.data.curves)
    return {"object": obj.name, "moved": idx, "splinesBefore": before, "source": _spline_rows(obj),
            "new": {"name": new.name, "data": new.data.name, "splines": _spline_rows(new)},
            "requestedName": new_name, "nameWasSuffixed": bool(new_name is not None and new.name != new_name)}


# ---------------------------------------------------------------------------------------------- edit_curve_mapping

EDIT_CURVE_MAPPING_PARAMS = ("object", "name", "modifier", "system", "scene", "property", "curve", "useClip", "clip",
                             "extend", "use")
_SCENE_CURVES = ("VIEW_TRANSFORM", "MOTION_BLUR_SHUTTER")
# WHAT MAKES BLENDER READ EACH CURVE, by the curve property's name: (the switch, the value that turns it on). A curve
# not listed is always read when its holder is (the motion blur shutter).
_CURVE_SWITCH = {
    "clump_curve": ("use_clump_curve", True), "roughness_curve": ("use_roughness_curve", True),
    "twist_curve": ("use_twist_curve", True), "falloff_curve": ("falloff_type", "CURVE"),
    "map_curve": ("falloff_type", "CURVE"), "custom_curve": ("use_custom_curve", True),
    "curve_mapping": ("use_curve_mapping", True),
}


def _mapping_props(holder):
    return [p.identifier for p in holder.bl_rna.properties
            if p.type == "POINTER" and getattr(p, "fixed_type", None) is not None
            and p.fixed_type.identifier == "CurveMapping"]


def _curve_holder(params, tail):
    """(holder, owner ID, label, the object or None) for edit_curve_mapping's address."""
    scene_curve = take(params, "scene", default=None, kind=str)
    name = take(params, "object", "name", default=None, kind=str)
    if scene_curve is not None:
        if name is not None or params.get("modifier") is not None or params.get("system") is not None:
            raise MifOpError("scene names a scene curve - give it alone, without object, modifier or system. %s" % tail)
        sc = bpy.context.scene
        word = scene_curve.upper()
        if word == "VIEW_TRANSFORM":
            return sc.view_settings, sc, "the scene's view transform", None
        if word == "MOTION_BLUR_SHUTTER":
            return sc.render, sc, "the scene's motion blur shutter", None
        raise MifOpError("scene is %s, got %r. %s" % (" or ".join(_SCENE_CURVES), scene_curve, tail))
    if name is None:
        raise MifOpError("give object (with modifier or system) or scene (%s). %s" % (" | ".join(_SCENE_CURVES), tail))
    obj = get_object(name)
    require_editable(obj, "edit a curve on")
    mod_name = take(params, "modifier", default=None, kind=str)
    sys_name = take(params, "system", default=None, kind=str)
    if mod_name is not None and sys_name is not None:
        raise MifOpError("give modifier or system, not both. %s" % tail)
    if mod_name is not None:
        mods = list(obj.modifiers) + list(getattr(obj, "grease_pencil_modifiers", ()))
        mod = next((m for m in mods if m.name == mod_name), None)
        if mod is None:
            raise MifOpError("'%s' has no modifier '%s' (it has: %s). %s"
                             % (obj.name, mod_name, ", ".join(m.name for m in mods) or "none", tail))
        return mod, obj, "modifier '%s' on '%s'" % (mod.name, obj.name), obj
    psys = _particle_system(obj, sys_name, tail)
    return psys.settings, psys.settings, "particle settings '%s' of '%s'" % (psys.settings.name, obj.name), obj


def _particle_system(obj, sys_name, tail, want_hair=False):
    systems = list(getattr(obj, "particle_systems", ()))
    if not systems:
        raise MifOpError("'%s' has no particle system (add_particles makes one). %s" % (obj.name, tail))
    if sys_name is None:
        pool = [p for p in systems if p.settings.type == "HAIR"] if want_hair else systems
        if len(pool) != 1:
            raise MifOpError("'%s' has %d %sparticle systems (%s) - name one with system. %s"
                             % (obj.name, len(pool), "hair " if want_hair else "",
                                ", ".join(p.name for p in systems), tail))
        return pool[0]
    psys = obj.particle_systems.get(sys_name)
    if psys is None:
        raise MifOpError("'%s' has no particle system '%s' (it has: %s). %s"
                         % (obj.name, sys_name, ", ".join(p.name for p in systems), tail))
    return psys


def _clip_list(mapping):
    return [round(float(v), 6) for v in (mapping.clip_min_x, mapping.clip_min_y, mapping.clip_max_x,
                                         mapping.clip_max_y)]


def _in_use(holder, prop):
    sw = _CURVE_SWITCH.get(prop)
    if sw is None or not hasattr(holder, sw[0]):
        return None
    return getattr(holder, sw[0]) == sw[1]


def _mapping_plan(params, mapping, holder, label, owner, use_clip, clip, tail):
    """(stand-in node, plan or None, idname) - every point of `curve` checked against the clip range this call leaves.

    THE PLANNER IS set_node_property's: a stand-in "node" exposes the mapping with the new clip range, so the points are
    checked against it, and the RGB view-transform curves are named R, G, B, C the way the RGB Curves node's are (both
    are four-curve mappings with the combined curve last)."""
    from .ops_nodes import _curvemap_plan
    view = SimpleNamespace(curves=mapping.curves,
                           use_clip=mapping.use_clip if use_clip is None else use_clip,
                           clip_min_x=clip[0] if clip else mapping.clip_min_x,
                           clip_min_y=clip[1] if clip else mapping.clip_min_y,
                           clip_max_x=clip[2] if clip else mapping.clip_max_x,
                           clip_max_y=clip[3] if clip else mapping.clip_max_y)
    idname = "CompositorNodeCurveRGB" if len(mapping.curves) == 4 else holder.bl_rna.identifier
    stand_in = SimpleNamespace(name=label, bl_idname=idname, mapping=view, id_data=owner)
    plan = _curvemap_plan(stand_in, params["curve"], tail) if params.get("curve") is not None else None
    return stand_in, plan, idname


def op_edit_curve_mapping(params):
    """Shape the curve behind a modifier's falloff, a particle system's clump, roughness or twist, the scene's
    view-transform curves or the motion-blur shutter: points, handles, clip range and extension, read back sampled.

    params:
      object (str) with modifier (str)   a modifier's curve: a Hook or Warp falloff, a Vertex Weight Edit or Proximity
                                         map, a Grease Pencil modifier's custom curve
      object (str) with system (str)     a particle system's settings (system may be left out when there is one)
      scene (str)                        VIEW_TRANSFORM (the RGB curves of the colour management view) or
                                         MOTION_BLUR_SHUTTER (Cycles' shutter curve), instead of object
      property (str)                     the curve's property, when the holder has more than one (clump_curve,
                                         roughness_curve, twist_curve on particles)
      curve ({component, points, handles} or a list)   set_node_property's curve: component R | G | B | C on the view
                                         transform (C is the combined curve), left out on a one-curve holder; points
                                         [[x, y], ...], two or more, inside the clip range; handles AUTO |
                                         AUTO_CLAMPED | VECTOR, one or one per point
      useClip (bool), clip [minX, minY, maxX, maxY]   the clip range, set before the points are checked against it
      extend (str)                       HORIZONTAL | EXTRAPOLATED - what the curve does past its end points
      use (bool)                         switch on (or off) the setting that makes Blender read this curve: a falloff
                                         type of CURVE, use_clump_curve and its siblings, use_curve_mapping
    With no change it only reads. Reply: holder, property, inUse before and after (null when the curve is always read),
    curve (the points per component, useClip, clip, extend) before and after, curveEvaluated - each written curve
    sampled at eleven x by Blender's own CurveMapping.evaluate - and for an object, evaluatedChanged (its evaluated
    mesh moved).
    """
    reject_unknown(params, EDIT_CURVE_MAPPING_PARAMS, "edit_curve_mapping")
    tail = _CHANGED
    # object / name read here too, not only in _curve_holder: parity_check follows an alias through the op itself
    take(params, "object", "name", default=None, kind=str)
    holder, owner, label, obj = _curve_holder(params, tail)
    props = _mapping_props(holder)
    if not props:
        raise MifOpError("%s has no curve mapping to edit (%s). %s" % (label, holder.bl_rna.identifier, tail))
    prop = take(params, "property", default=None, kind=str)
    if prop is None:
        if len(props) != 1:
            raise MifOpError("%s has %d curves (%s) - name one with property. %s" % (label, len(props),
                                                                                  ", ".join(props), tail))
        prop = props[0]
    elif prop not in props:
        raise MifOpError("%s has no curve '%s' (it has: %s). %s" % (label, prop, ", ".join(props), tail))
    mapping = getattr(holder, prop)
    use = _bool_or_none(params, "use")
    sw = _CURVE_SWITCH.get(prop)
    if use is not None and (sw is None or not hasattr(holder, sw[0])):
        raise MifOpError("%s reads %s whenever it is used - there is no switch for use. %s" % (label, prop, tail))
    if use is False and sw is not None and not isinstance(sw[1], bool):
        raise MifOpError("use false would pick another falloff type, and there are several - set falloff_type with "
                         "set_modifier instead. %s" % tail)
    if mapping is None and use is not True:
        raise MifOpError("%s has no %s yet - Blender makes it when %s is switched on. Pass use true with this call. %s"
                         % (label, prop, sw[0] if sw else "it", tail))
    use_clip = _bool_or_none(params, "useClip")
    clip = params.get("clip")
    if clip is not None:
        if not isinstance(clip, (list, tuple)) or len(clip) != 4:
            raise MifOpError("clip is [minX, minY, maxX, maxY], got %r. %s" % (clip, tail))
        clip = finite_floats(list(clip), "clip")
        if clip[0] >= clip[2] or clip[1] >= clip[3]:
            raise MifOpError("clip %s: each min is below its max. %s" % (clip, tail))
    extend = None
    if params.get("extend") is not None:
        extend = _enum_value(bpy.types.CurveMapping, "extend", take(params, "extend"), "extend", tail)
    # A CURVE BLENDER HAS NOT MADE YET (ParticleSettings.clump_curve reads None until use_clump_curve is on, measured on
    # 5.2.1): the switch goes on so the mapping exists to be checked, and goes back off if the check refuses.
    made_by_switch = mapping is None
    if made_by_switch:
        setattr(holder, sw[0], sw[1])
        mapping = getattr(holder, prop)
        if mapping is None:
            setattr(holder, sw[0], False)
            raise MifOpError("%s still has no %s after %s was switched on. %s" % (label, prop, sw[0], tail))
    try:
        stand_in, plan, idname = _mapping_plan(params, mapping, holder, label, owner, use_clip, clip, tail)
    except MifOpError:
        if made_by_switch:
            setattr(holder, sw[0], False)
        raise
    from .ops_nodes import _curvemap_write, curve_mapping_points
    reader = SimpleNamespace(mapping=mapping, bl_idname=idname)

    def snapshot():
        row = curve_mapping_points(reader) or {}
        row["extend"] = mapping.extend
        return row

    before = snapshot()
    in_use_before = False if made_by_switch else _in_use(holder, prop)
    coords_before = _evaluated_coords(obj) if obj is not None else None
    changing = plan is not None or use_clip is not None or clip is not None or extend is not None or use is not None
    # ------------------------------------------------------------------ writes
    if changing:
        if clip is not None:
            mapping.clip_min_x, mapping.clip_min_y, mapping.clip_max_x, mapping.clip_max_y = clip
        if use_clip is not None:
            mapping.use_clip = use_clip
        if extend is not None:
            mapping.extend = extend
        if plan is not None:
            _curvemap_write(SimpleNamespace(mapping=mapping, id_data=owner), [(i, pts) for i, _c, pts in plan])
        else:
            mapping.update()
        if use is not None:
            setattr(holder, sw[0], sw[1] if use else False)
        owner.update_tag()
        if obj is not None:
            obj.update_tag()
        bpy.context.view_layer.update()
    out = {"holder": label, "property": prop, "changed": changing, "inUseBefore": in_use_before,
           "inUse": _in_use(holder, prop), "before": before, "curve": snapshot()}
    if plan is not None:
        mapping.initialize()
        lo, hi = float(mapping.clip_min_x), float(mapping.clip_max_x)
        xs = [lo + (hi - lo) * i / 10.0 for i in range(11)]
        out["curveEvaluated"] = {comp: [[round(x, 6), round(float(mapping.evaluate(mapping.curves[idx], x)), 6)]
                                        for x in xs] for idx, comp, _pts in plan}
    if obj is not None:
        out["object"] = obj.name
        out["evaluatedChanged"] = _coords_differ(coords_before, _evaluated_coords(obj))
    if out["inUse"] is False:
        out["useNote"] = ("Blender does not read this curve until %s is %r - pass use true" % sw)
    return out


# ---------------------------------------------------------------------------------------------- edit_curve_profile

EDIT_CURVE_PROFILE_PARAMS = ("object", "name", "modifier", "points", "handles", "useClip",
                             "sampleStraightEdges", "sampleEvenLengths", "use")
_PROFILE_HANDLES = ("AUTO", "VECTOR", "FREE", "ALIGN")


def _profile_row(prof):
    prof.update()
    return {"preset": prof.preset, "useClip": bool(prof.use_clip),
            "sampleStraightEdges": bool(prof.use_sample_straight_edges),
            "sampleEvenLengths": bool(prof.use_sample_even_lengths),
            "points": [[round(float(p.location[0]), 6), round(float(p.location[1]), 6), p.handle_type_1]
                       for p in prof.points],
            "evaluated": [[round(t / 10.0, 2)] + [round(float(v), 6) for v in prof.evaluate(t / 10.0)]
                          for t in range(11)]}


def op_edit_curve_profile(params):
    """Shape the custom profile of a Bevel modifier or a curve's bevel: its points with handles, and sampling.

    params:
      object (str, required)   a mesh with modifier, or a CURVE / FONT / SURFACE object (its bevel profile)
      modifier (str)           a BEVEL modifier on object - its custom profile
      points [[x, y], ...]     the profile from its first point to its last, two or more, x and y 0-1 with useClip;
                               replaces every point
      handles (str | [str])    AUTO | VECTOR | FREE | ALIGN, one for every point or one per point (default AUTO)
      useClip (bool), sampleStraightEdges (bool), sampleEvenLengths (bool)   Blender's three profile switches
      use (bool)               true switches the holder to it: the modifier's profile_type CUSTOM, the curve's
                               bevel_mode PROFILE; false back to SUPERELLIPSE / ROUND
    NO PRESET: setting CurveProfile.preset from Python changes its label and not one point (measured on 3.6.23 and
    5.2.1, CROWN, SUPPORTS, STEPS and CORNICE, with and without initialize) - Blender applies a preset's points only from
    its panel - so a shape is given as points. Reply: holder, inUse before and after, the profile before and after (preset,
    switches, points with their handle type, and evaluated - Blender's CurveProfile.evaluate at eleven portions of its
    length), and evaluatedChanged (the object's evaluated mesh moved).
    """
    reject_unknown(params, EDIT_CURVE_PROFILE_PARAMS, "edit_curve_profile", notes={
        "preset": "setting a profile's preset from Python changes its label and not one point (Blender applies a "
                  "preset's points only from its panel), so give the shape as points.",
    })
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "edit a profile on")
    mod_name = take(params, "modifier", default=None, kind=str)
    if mod_name is not None:
        mod = obj.modifiers.get(mod_name)
        if mod is None or mod.type != "BEVEL":
            raise MifOpError("'%s' has no BEVEL modifier '%s' (its modifiers: %s). %s"
                             % (obj.name, mod_name, ", ".join("%s (%s)" % (m.name, m.type) for m in obj.modifiers)
                                or "none", tail))
        holder, prof, switch = mod, mod.custom_profile, ("profile_type", "CUSTOM", "SUPERELLIPSE")
        label = "modifier '%s' on '%s'" % (mod.name, obj.name)
    else:
        if obj.type not in ("CURVE", "FONT", "SURFACE"):
            raise MifOpError("'%s' is a %s - give modifier (a BEVEL modifier) for a mesh, or a curve, text or surface "
                             "for its bevel profile. %s" % (obj.name, obj.type, tail))
        holder, prof, switch = obj.data, obj.data.bevel_profile, ("bevel_mode", "PROFILE", "ROUND")
        label = "the bevel of '%s'" % obj.name
    pts = params.get("points")
    flags = {}
    for key, attr in (("useClip", "use_clip"), ("sampleStraightEdges", "use_sample_straight_edges"),
                      ("sampleEvenLengths", "use_sample_even_lengths")):
        if params.get(key) is not None:
            flags[attr] = take_bool(params, key)
    plan = None
    if pts is not None:
        if not isinstance(pts, list) or len(pts) < 2 or not all(isinstance(p, (list, tuple)) and len(p) == 2
                                                                for p in pts):
            raise MifOpError("points is a list of two or more [x, y], got %r. %s" % (pts, tail))
        xy = [finite_floats(list(p), "points[%d]" % k) for k, p in enumerate(pts)]
        clip = flags.get("use_clip", prof.use_clip if prof is not None else True)
        if clip:
            out_ = [p for p in xy if not (-1e-6 <= p[0] <= 1 + 1e-6 and -1e-6 <= p[1] <= 1 + 1e-6)]
            if out_:
                raise MifOpError("point(s) %s lie outside 0-1, and useClip is on - Blender would clamp them. %s"
                                 % (out_, tail))
        handles = params.get("handles", "AUTO")
        hl = handles if isinstance(handles, list) else [handles] * len(xy)
        if len(hl) != len(xy) or not all(isinstance(h, str) and h.upper() in _PROFILE_HANDLES for h in hl):
            raise MifOpError("handles is one of %s, or a list of them one per point, got %r. %s"
                             % (", ".join(_PROFILE_HANDLES), handles, tail))
        plan = [(x, y, h.upper()) for (x, y), h in zip(xy, hl)]
    elif params.get("handles") is not None:
        raise MifOpError("handles go with points. %s" % tail)
    use = _bool_or_none(params, "use")
    if plan is None and not flags and use is None:
        raise MifOpError("nothing to set: pass points, useClip, sampleStraightEdges, sampleEvenLengths or "
                         "use. %s" % tail)
    # A CURVE HAS NO PROFILE UNTIL ITS BEVEL MODE IS PROFILE (Curve.bevel_profile reads None before that, measured on
    # 5.2.1), so a first edit has to switch it on - the mode is set first, then the profile Blender made is edited.
    if prof is None and use is not True:
        raise MifOpError("'%s' has no bevel profile yet - Blender makes one when bevel_mode is PROFILE. Pass use true "
                         "with this call. %s" % (obj.name, tail))
    before = _profile_row(prof) if prof is not None else None
    in_use_before = getattr(holder, switch[0]) == switch[1]
    coords_before = _evaluated_coords(obj)
    # ------------------------------------------------------------------ writes
    if prof is None:
        setattr(holder, switch[0], switch[1])
        prof = obj.data.bevel_profile
    for attr, v in flags.items():
        setattr(prof, attr, v)
    if plan is not None:
        # THE TWO END POINTS CANNOT BE REMOVED (CurveProfilePoints.remove raises "Unable to remove path point" on them,
        # measured 3.6.23 and 5.2.1), so the middle points go, the new middle points are added, and then every point
        # is placed in order - add() inserts by position, and the placing pass makes the order the caller's.
        while len(prof.points) > 2:
            prof.points.remove(prof.points[1])
        for x, y, _h in plan[1:-1]:
            prof.points.add(x, y)
        for p, (x, y, h) in zip(prof.points, plan):
            p.location = (x, y)
            p.handle_type_1 = h
            p.handle_type_2 = h
    if use is not None:
        setattr(holder, switch[0], switch[1] if use else switch[2])
    prof.update()
    obj.update_tag()
    bpy.context.view_layer.update()
    return {"object": obj.name, "holder": label, "inUseBefore": in_use_before,
            "inUse": getattr(holder, switch[0]) == switch[1], "before": before, "profile": _profile_row(prof),
            "evaluatedChanged": _coords_differ(coords_before, _evaluated_coords(obj))}


# ------------------------------------------------------------------------------------------- particle_hair_connect

PARTICLE_HAIR_CONNECT_PARAMS = ("object", "name", "system", "all", "connect")


def _root_distance(obj, psys):
    """(roots measured, the largest distance from a hair root to the emitter's evaluated surface, object space).

    READ OFF THE EVALUATED OBJECT, THROUGH co_hair: the original system's hair keys read (0, 0, 0) for every strand
    (measured on 5.2.1 after a groom), and on the evaluated copy HairKey.co_object is wrong for disconnected hair - it
    moved every root sideways the moment the hair was disconnected, with nothing edited - while
    ParticleSystem.co_hair(step 0) kept the root where it was drawn, stayed put while the mesh moved, and met the
    surface again after a connect (all measured on 5.2.1). co_hair is world space."""
    from mathutils.bvhtree import BVHTree
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    psys = ev.particle_systems.get(psys.name)
    if psys is None or not len(psys.particles):
        return 0, None
    tree = BVHTree.FromObject(ev, deps)
    inv = ev.matrix_world.inverted_safe()
    worst, n = 0.0, 0
    for i, p in enumerate(psys.particles):
        if not len(p.hair_keys):
            continue
        co = inv @ Vector(psys.co_hair(ev, particle_no=i, step=0))
        hit = tree.find_nearest(co)
        if hit[0] is None:
            continue
        worst = max(worst, float(hit[3]))
        n += 1
    return n, round(worst, 6)


def op_particle_hair_connect(params):
    """Connect hair particles to their emitter's surface, or disconnect them - Blender's Connect / Disconnect Hair.

    params:
      object (str, required)   the emitter mesh, in OBJECT mode
      system (str)             a HAIR system on it (default its one hair system), or
      all (bool)               every HAIR system on the object
      connect (bool)           true (default) connects: each root moves to the surface and the strands follow the mesh
                               again; false disconnects: the strands keep their place while the mesh is edited
    Disconnect before editing an emitter's vertices and connect after, or the strands are carried off with the faces
    they grew from. Reply: per system connectedBefore and connected (Blender's is_global_hair, inverted), roots (hair
    strands measured) and rootDistanceBefore / rootDistance - the largest distance from a root to the emitter's
    evaluated surface, in the object's space (about 0 when connected; a fresh system has no strands to measure until
    it is groomed or evaluated in particle edit once).
    """
    reject_unknown(params, PARTICLE_HAIR_CONNECT_PARAMS, "particle_hair_connect")
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "connect hair on")
    every = take_bool(params, "all", default=False)
    sys_name = take(params, "system", default=None, kind=str)
    if every and sys_name is not None:
        raise MifOpError("give system or all, not both. %s" % tail)
    connect = take_bool(params, "connect", default=True)
    if every:
        targets = [p for p in obj.particle_systems if p.settings.type == "HAIR"]
        if not targets:
            raise MifOpError("'%s' has no HAIR particle system. %s" % (obj.name, tail))
    else:
        targets = [_particle_system(obj, sys_name, tail, want_hair=True)]
        if targets[0].settings.type != "HAIR":
            raise MifOpError("'%s' is an %s system - connect and disconnect move HAIR strands. %s"
                             % (targets[0].name, targets[0].settings.type, tail))
    rows = []
    for psys in targets:
        n, d = _root_distance(obj, psys)
        rows.append({"system": psys.name, "connectedBefore": not psys.is_global_hair, "rootsBefore": n,
                     "rootDistanceBefore": d})
    # ------------------------------------------------------------------ writes
    prev = obj.particle_systems.active_index
    systems = list(obj.particle_systems)
    try:
        with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj],
                                       selected_editable_objects=[obj]):
            for psys in targets:
                obj.particle_systems.active_index = systems.index(psys)
                if connect:
                    bpy.ops.particle.connect_hair(all=False)
                else:
                    bpy.ops.particle.disconnect_hair(all=False)
    finally:
        obj.particle_systems.active_index = prev
    bpy.context.view_layer.update()
    for row, psys in zip(rows, targets):
        n, d = _root_distance(obj, psys)
        row.update({"connected": not psys.is_global_hair, "roots": n, "rootDistance": d})
    return {"object": obj.name, "connect": connect, "systems": rows}


# ------------------------------------------------------------------------------------------- copy_particle_systems

COPY_PARTICLE_SYSTEMS_PARAMS = ("object", "name", "targets", "systems", "space", "replace", "independentSettings")


def _system_rows(obj):
    out = []
    for p in obj.particle_systems:
        st = p.settings
        out.append({"system": p.name, "settings": st.name, "type": st.type, "count": int(st.count), "seed": int(p.seed),
                    "strands": len(p.particles), "connected": not p.is_global_hair})
    return out


def op_copy_particle_systems(params):
    """Copy particle systems - settings, seeds and groomed hair - from one object to others, Blender's Copy Particle
    Systems.

    params:
      object (str, required)     the source mesh
      targets [str], required    meshes to copy onto (not the source), each in OBJECT mode
      systems [str]              the source's systems to copy (default all of them), in this order
      space (str)                OBJECT (default: each strand at the same place on the target's own space) | WORLD
                                 (the same place in the world)
      replace (bool)             default false: the targets' own systems are removed first when true
      independentSettings (bool) default false: each copy gets its own copy of the ParticleSettings; otherwise the copies
                                 share the source's, so an edit to one is an edit to all
    Reply: per target its systems before and after (system, settings, type, count, seed, strands, connected) and
    settingsSharedWithSource - the copies that use the source's own ParticleSettings datablock.
    """
    reject_unknown(params, COPY_PARTICLE_SYSTEMS_PARAMS, "copy_particle_systems")
    tail = _CHANGED
    src = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    if not src.particle_systems:
        raise MifOpError("'%s' has no particle system to copy. %s" % (src.name, tail))
    raw = params.get("targets")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not raw or not all(isinstance(n, str) for n in raw):
        raise MifOpError("targets is a list of mesh object names, required. %s" % tail)
    targets = []
    for n in dict.fromkeys(raw):
        t = get_object(n, want_mesh=True)
        if t == src:
            raise MifOpError("'%s' is the source - a target is another mesh. %s" % (n, tail))
        require_editable(t, "copy particles onto")
        targets.append(t)
    sys_raw = params.get("systems")
    if sys_raw is None:
        chosen = list(src.particle_systems)
    else:
        if not isinstance(sys_raw, list) or not sys_raw or not all(isinstance(n, str) for n in sys_raw):
            raise MifOpError("systems is a list of the source's particle system names. %s" % tail)
        chosen = []
        for n in dict.fromkeys(sys_raw):
            p = src.particle_systems.get(n)
            if p is None:
                raise MifOpError("'%s' has no particle system '%s' (it has: %s). %s"
                                 % (src.name, n, ", ".join(q.name for q in src.particle_systems), tail))
            chosen.append(p)
    space = str(take(params, "space", default="OBJECT", kind=str)).upper()
    if space not in ("OBJECT", "WORLD"):
        raise MifOpError("space is OBJECT or WORLD, got %r. %s" % (params.get("space"), tail))
    replace = take_bool(params, "replace", default=False)
    independent = take_bool(params, "independentSettings", default=False)
    vl_names = set(bpy.context.view_layer.objects.keys())
    hidden = [o.name for o in [src] + targets if o.name not in vl_names]
    if hidden:
        raise MifOpError("%s not in the active view layer, and the copy runs on selected objects. %s"
                         % (", ".join(hidden), tail))
    before = {t.name: _system_rows(t) for t in targets}
    src_settings = {p.settings.name for p in src.particle_systems}
    # ------------------------------------------------------------------ writes
    snap = selection_snapshot()
    prev = src.particle_systems.active_index
    order = list(src.particle_systems)
    counts = {t.name: (0 if replace else len(t.particle_systems)) for t in targets}
    try:
        sel = [src] + targets
        with bpy.context.temp_override(object=src, active_object=src, selected_objects=sel,
                                       selected_editable_objects=sel):
            for k, psys in enumerate(chosen):
                src.particle_systems.active_index = order.index(psys)
                bpy.ops.particle.copy_particle_systems(space=space, remove_target_particles=bool(replace and k == 0),
                                                       use_active=True)
    finally:
        src.particle_systems.active_index = prev
        selection_restore(snap)
    rows = []
    for t in targets:
        new = list(t.particle_systems)[counts[t.name]:]
        if independent:
            for p in new:
                p.settings = p.settings.copy()
        shared = [p.name for p in new if p.settings.name in src_settings]
        rows.append({"target": t.name, "before": before[t.name], "after": _system_rows(t),
                     "copied": [p.name for p in new], "settingsSharedWithSource": shared})
    return {"object": src.name, "systems": [p.name for p in chosen], "space": space, "replace": replace,
            "independentSettings": independent, "targets": rows}


# -------------------------------------------------------------------------------------------------------- set_boids

SET_BOIDS_PARAMS = ("object", "name", "system", "settings", "state", "addState", "rules", "rulesetType", "ruleFuzzy")
_RULE_KEYS = ("type", "inAir", "onLand", "settings")
_BOID_DENY = frozenset({"states", "active_boid_state", "active_boid_state_index", "rna_type"})
_RULE_DENY = frozenset({"name", "type", "rna_type"})


def _boid_ops(settings, state_index, fn):
    """Run fn() with settings as the context's particle_settings and state_index its active state - boid.rule_add,
    rule_del and state_add read both (measured on 3.6.23 and 5.2.1 under a temp_override with particle_settings)."""
    b = settings.boids
    b.active_boid_state_index = state_index
    with bpy.context.temp_override(particle_settings=settings):
        fn()


def _write_rules(settings, state_index, rules, tail, who):
    """Replace the state's rules with `rules` (planned rows) on settings; values through write_rna_property."""
    b = settings.boids
    st = b.states[state_index]

    def clear():
        while len(st.rules):
            st.active_boid_rule_index = len(st.rules) - 1
            bpy.ops.boid.rule_del()

    _boid_ops(settings, state_index, clear)
    for k, r in enumerate(rules):
        _boid_ops(settings, state_index, lambda: bpy.ops.boid.rule_add(type=r["type"]))
        rule = st.rules[len(st.rules) - 1]
        if r.get("inAir") is not None:
            rule.use_in_air = r["inAir"]
        if r.get("onLand") is not None:
            rule.use_on_land = r["onLand"]
        for key, v in (r.get("settings") or {}).items():
            write_rna_property(rule, key, v, tail, "%s rules[%d] (%s)" % (who, k, r["type"]), "boid rule", _RULE_DENY)


def _boid_rows(b):
    states = []
    for s in b.states:
        rules = []
        for r in s.rules:
            extra = {k: v for k, v in rna_properties(r).items() if k not in ("name", "type", "use_in_air",
                                                                             "use_on_land")}
            rules.append({"type": r.type, "name": r.name, "inAir": bool(r.use_in_air), "onLand": bool(r.use_on_land),
                          "settings": extra})
        states.append({"name": s.name, "rulesetType": s.ruleset_type, "ruleFuzzy": round(float(s.rule_fuzzy), 6),
                       "rules": rules})
    return {"settings": rna_properties(b), "states": states, "activeState": b.active_boid_state_index}


def op_set_boids(params):
    """Set a BOIDS particle system's flock: boid settings (flight, land, speeds, health), a state's rules (goal, avoid,
    separate, flock, follow leader, average speed, fight) and how they combine.

    params:
      object (str, required), system (str; default the object's one system)   a system with physicsType BOIDS
                               (set_particles physicsType BOIDS makes one)
      settings {identifier: value}   BoidSettings by RNA name: use_flight, use_land, use_climb, air_speed_max,
                               air_acc_max, land_speed_max, health, strength, aggression, accuracy, range, bank, pitch,
                               height ... each checked against its own type
      state (str)              the state edited (default the active one); addState (str) adds a state of that name and
                               edits it
      rules [{type, inAir, onLand, settings {identifier: value}}]   the state's WHOLE rule list in order, replacing
                               its rules: type GOAL | AVOID | AVOID_COLLISION | SEPARATE | FLOCK | FOLLOW_LEADER |
                               AVERAGE_SPEED | FIGHT; settings by the rule's RNA names (object, use_predict,
                               fear_factor, distance, queue_count, use_line, wander, level, speed, flee_distance,
                               use_avoid, use_avoid_collision, look_ahead)
      rulesetType (str)        FUZZY | RANDOM | AVERAGE; ruleFuzzy (float 0-1)
    ALL OR NOTHING: every value is written first to a scratch ParticleSettings, which is then removed, so a bad value is
    refused before the system is touched. Reply: settings, states (rules with their settings) before and after.
    """
    reject_unknown(params, SET_BOIDS_PARAMS, "set_boids")
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "set boids on")
    psys = _particle_system(obj, take(params, "system", default=None, kind=str), tail)
    st = psys.settings
    if st.physics_type != "BOIDS" or st.boids is None:
        raise MifOpError("'%s' has physics %s - boids need physicsType BOIDS (set_particles {physicsType: BOIDS}). %s"
                         % (psys.name, st.physics_type, tail))
    settings = params.get("settings")
    if settings is not None and (not isinstance(settings, dict) or not settings):
        raise MifOpError("settings is {identifier: value} of BoidSettings, got %r. %s" % (settings, tail))
    state_name = take(params, "state", default=None, kind=str)
    add_state = take(params, "addState", default=None, kind=str)
    if state_name is not None and add_state is not None:
        raise MifOpError("give state (an existing one) or addState (a new one), not both. %s" % tail)
    if add_state is not None and not add_state.strip():
        raise MifOpError("addState is blank. %s" % tail)
    b = st.boids
    if state_name is not None:
        names = [s.name for s in b.states]
        if state_name not in names:
            raise MifOpError("'%s' has no boid state '%s' (it has: %s). %s" % (psys.name, state_name, ", ".join(names),
                                                                             tail))
        state_index = names.index(state_name)
    else:
        state_index = b.active_boid_state_index
    rules = params.get("rules")
    plan = None
    if rules is not None:
        kinds = [e.identifier for e in bpy.types.BoidRule.bl_rna.properties["type"].enum_items]
        if not isinstance(rules, list):
            raise MifOpError("rules is a list of {type, inAir, onLand, settings}, got %r. %s" % (rules, tail))
        plan = []
        for k, r in enumerate(rules):
            where = "rules[%d]" % k
            _sub_keys(r, _RULE_KEYS, where, tail)
            kind = r.get("type")
            if not isinstance(kind, str) or kind.upper() not in kinds:
                raise MifOpError("%s.type is one of %s, got %r. %s" % (where, ", ".join(kinds), kind, tail))
            row = {"type": kind.upper(), "inAir": _bool_or_none(r, "inAir"), "onLand": _bool_or_none(r, "onLand"),
                   "settings": r.get("settings")}
            if row["settings"] is not None and not isinstance(row["settings"], dict):
                raise MifOpError("%s.settings is {identifier: value}, got %r. %s" % (where, row["settings"], tail))
            plan.append(row)
    rs_type = None
    if params.get("rulesetType") is not None:
        rs_type = _enum_value(bpy.types.BoidState, "ruleset_type", take(params, "rulesetType"), "rulesetType", tail)
    fuzzy = None
    if params.get("ruleFuzzy") is not None:
        fuzzy = _rna_float(bpy.types.BoidState, "rule_fuzzy", take_float(params, "ruleFuzzy"), "ruleFuzzy", tail)
    if settings is None and plan is None and rs_type is None and fuzzy is None and add_state is None:
        raise MifOpError("nothing to set: pass settings, rules, rulesetType, ruleFuzzy or addState. %s" % tail)
    who = "boids of '%s'" % psys.name
    # DRY RUN on a scratch ParticleSettings: write_rna_property validates as it writes, so the values go to a copy first
    # and a refusal there leaves the real system untouched.
    scratch = bpy.data.particles.new("MifBoidCheck")
    try:
        scratch.physics_type = "BOIDS"
        if settings is not None:
            for key, v in settings.items():
                write_rna_property(scratch.boids, key, v, tail, who, "BoidSettings", _BOID_DENY)
        if plan is not None:
            _write_rules(scratch, 0, plan, tail, who)
    finally:
        bpy.data.particles.remove(scratch)
    before = _boid_rows(b)
    # ------------------------------------------------------------------ writes
    real_tail = "Writes before it in this call were applied."
    if add_state is not None:
        _boid_ops(st, state_index, lambda: bpy.ops.boid.state_add())
        state_index = len(b.states) - 1
        b.states[state_index].name = add_state
    if settings is not None:
        for key, v in settings.items():
            write_rna_property(b, key, v, real_tail, who, "BoidSettings", _BOID_DENY)
    if plan is not None:
        _write_rules(st, state_index, plan, real_tail, who)
    state = b.states[state_index]
    if rs_type is not None:
        state.ruleset_type = rs_type
    if fuzzy is not None:
        state.rule_fuzzy = fuzzy
    b.active_boid_state_index = state_index
    return {"object": obj.name, "system": psys.name, "settingsName": st.name, "state": state.name,
            "stateAdded": add_state is not None, "before": before, "after": _boid_rows(b)}


# ------------------------------------------------------------------------------------------ gp_from_mesh_animation

GP_FROM_MESH_ANIMATION_PARAMS = ("object", "name", "target", "layer", "frameStart", "frameEnd", "step", "edges",
                                 "radius", "lineWidth", "material", "replace", "allowSimulation", "maxSeconds")
_EDGE_SETS = ("ALL", "BOUNDARY", "SEAMS", "SHARP")
_GP_MAX_POINTS = 100000              # design choice: points per frame, about a 50,000-edge mesh


def _edge_chains(me, which):
    """Polylines through the chosen edges of a mesh: [(vertex indices, cyclic)], each edge in exactly one chain."""
    if which == "ALL":
        edges = [tuple(e.vertices) for e in me.edges]
    elif which == "BOUNDARY":
        use = {}
        for poly in me.polygons:
            for ek in poly.edge_keys:
                use[ek] = use.get(ek, 0) + 1
        edges = [tuple(e.vertices) for e in me.edges if use.get(tuple(sorted(e.vertices)), 0) <= 1]
    elif which == "SEAMS":
        edges = [tuple(e.vertices) for e in me.edges if e.use_seam]
    else:
        edges = [tuple(e.vertices) for e in me.edges if e.use_edge_sharp]
    adj = {}
    for k, (a, b) in enumerate(edges):
        adj.setdefault(a, []).append((b, k))
        adj.setdefault(b, []).append((a, k))
    used = [False] * len(edges)
    chains = []

    def walk(start):
        path = [start]
        cur = start
        while True:
            nxt = next(((v, k) for v, k in adj[cur] if not used[k]), None)
            if nxt is None:
                return path
            used[nxt[1]] = True
            cur = nxt[0]
            path.append(cur)

    for v in sorted(adj, key=lambda v: (len(adj[v]) == 2, v)):
        while any(not used[k] for _w, k in adj[v]):
            path = walk(v)
            cyclic = len(path) > 3 and path[0] == path[-1]
            chains.append((path[:-1] if cyclic else path, cyclic))
    return chains


def op_gp_from_mesh_animation(params):
    """Draw an animated mesh's edges into Grease Pencil keyframes, one keyframe per frame - a mesh animation as 2D
    lines, on either Grease Pencil API generation.

    params:
      object (str, required)   the mesh (its evaluated shape each frame: modifiers, shape keys, armature)
      target (str, required)   a Grease Pencil object (create_grease_pencil makes one) - the strokes land in its space
      layer (str)              default "Mesh"; made when missing
      frameStart / frameEnd (int)  default the scene's range; step (int, default 1); at most 1000 keyframes
      edges (str)              ALL (default) | BOUNDARY (edges of one face or none - an outline) | SEAMS | SHARP
      radius (float)           a v3 point's radius in metres (4.3+, default 0.005); lineWidth (int) a legacy stroke's
                               width in pixels (3.6, 4.2, default 10)
      material (str)           a Grease Pencil material for the strokes (made black when missing; default the target's
                               first)
      replace (bool)           a keyframe already on the layer at one of the frames is cleared first; false (default)
                               refuses
      allowSimulation (bool)   step other objects' live simulations too (refused otherwise); maxSeconds (float, at most
                               600, default 120)
    Connected edges become one stroke, a closed loop a cyclic one. The scene goes back to its frame. Reply: the
    generation, layer, per frame strokes and points, and maxPointError - the largest distance between a written point
    read back and the evaluated vertex it came from, over the first and last frames.
    """
    reject_unknown(params, GP_FROM_MESH_ANIMATION_PARAMS, "gp_from_mesh_animation")
    tail = _CHANGED
    from .ops_gpencil import _find_layer, _gp_material, _gp_object, _is_v3, _slot_of
    src = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    gp = _gp_object(take(params, "target", required=True, kind=str), tail)
    require_editable(gp, "draw on")
    sc = bpy.context.scene
    fs = take_int(params, "frameStart", default=sc.frame_start)
    fe = take_int(params, "frameEnd", default=sc.frame_end)
    step = take_int(params, "step", default=1)
    if fe < fs or step < 1:
        raise MifOpError("frameEnd is not before frameStart, and step is 1 or more. %s" % tail)
    frames = list(range(fs, fe + 1, step))
    if len(frames) > 1000:
        raise MifOpError("%d keyframes is over 1000 - raise step or shorten the range. %s" % (len(frames), tail))
    which = str(take(params, "edges", default="ALL", kind=str)).upper()
    if which not in _EDGE_SETS:
        raise MifOpError("edges is %s, got %r. %s" % (" | ".join(_EDGE_SETS), params.get("edges"), tail))
    v3 = _is_v3(gp)
    radius = take_float(params, "radius", default=0.005)
    if not 0.0 < radius <= 10.0:
        raise MifOpError("radius is above 0 and at most 10 metres, got %r. %s" % (radius, tail))
    width = take_int(params, "lineWidth", default=10)
    if not 1 <= width <= 1000:
        raise MifOpError("lineWidth is 1-1000 pixels, got %r. %s" % (width, tail))
    max_s = take_float(params, "maxSeconds", default=120.0)
    if not 0.0 < max_s <= 600.0:
        raise MifOpError("maxSeconds is above 0 and at most 600, got %r. %s" % (max_s, tail))
    replace = take_bool(params, "replace", default=False)
    layer_name = take(params, "layer", default="Mesh", kind=str)
    if not layer_name.strip():
        raise MifOpError("layer is blank. %s" % tail)
    mat_name = take(params, "material", default=None, kind=str)
    layer = next((lay for lay in gp.data.layers if (lay.name if v3 else lay.info) == layer_name), None)
    if layer is not None and not replace:
        taken = sorted(int(f.frame_number) for f in layer.frames if int(f.frame_number) in set(frames))
        if taken:
            raise MifOpError("layer '%s' already has keyframes at %s - pass replace true to clear them, or another "
                             "layer. %s" % (layer_name, taken[:20], tail))
    from .ops_settle import _other_sims
    _other_sims(sc, frames, lambda r: r["object"] == src.name, take_bool(params, "allowSimulation", default=False),
                "gp_from_mesh_animation", tail)
    frame_before = int(sc.frame_current)
    inv = gp.matrix_world.inverted_safe()
    baked = []
    t0 = time.time()
    try:
        for f in frames:
            if time.time() - t0 > max_s:
                raise MifOpError("maxSeconds %g ran out at frame %d of %d-%d. Bake fewer frames, or raise maxSeconds. "
                                 "The scene is back on frame %d. %s" % (max_s, f, fs, fe, frame_before, tail))
            sc.frame_set(f)
            ev = src.evaluated_get(bpy.context.evaluated_depsgraph_get())
            me = ev.to_mesh()
            try:
                mw = src.matrix_world.copy()
                chains = _edge_chains(me, which)
                world = [(mw @ v.co) for v in me.vertices]
                strokes = [([inv @ world[i] for i in path], cyc, [world[i] for i in path]) for path, cyc in chains]
            finally:
                ev.to_mesh_clear()
            pts = sum(len(s[0]) for s in strokes)
            if pts > _GP_MAX_POINTS:
                raise MifOpError("frame %d has %d points over its chosen edges, over %d - choose fewer edges (BOUNDARY, "
                                 "SEAMS, SHARP). The scene is back on frame %d. %s"
                                 % (f, pts, _GP_MAX_POINTS, frame_before, tail))
            baked.append((f, strokes))
    finally:
        sc.frame_set(frame_before)
    # ------------------------------------------------------------------ writes
    layer, layer_made = _find_layer(gp, layer_name, tail, create=True)
    mat_index = 0
    if mat_name is not None:
        mat_index = _slot_of(gp, _gp_material(mat_name, True, tail, color=[0.0, 0.0, 0.0, 1.0]))
    rows, worst = [], 0.0
    for k, (f, strokes) in enumerate(baked):
        fr = next((x for x in layer.frames if int(x.frame_number) == f), None)
        if fr is not None:
            layer.frames.remove(fr)
        fr = layer.frames.new(f)
        check = k in (0, len(baked) - 1)
        if v3:
            d = fr.drawing
            if strokes:
                d.add_strokes([len(s[0]) for s in strokes])
            for st, (local, cyc, world) in zip(d.strokes, strokes):
                for i, p in enumerate(local):
                    pt = st.points[i]
                    pt.position = p
                    pt.radius = radius
                st.cyclic = cyc
                st.material_index = mat_index
                if check:
                    for i, w in enumerate(world):
                        worst = max(worst, (gp.matrix_world @ Vector(st.points[i].position) - w).length)
        else:
            for local, cyc, world in strokes:
                st = fr.strokes.new()
                st.points.add(len(local))
                for i, p in enumerate(local):
                    st.points[i].co = p
                    st.points[i].pressure = 1.0
                st.use_cyclic = cyc
                st.line_width = width
                st.material_index = mat_index
                if check:
                    for i, w in enumerate(world):
                        worst = max(worst, (gp.matrix_world @ Vector(st.points[i].co) - w).length)
        rows.append({"frame": f, "strokes": len(strokes), "points": sum(len(s[0]) for s in strokes)})
    return {"object": src.name, "target": gp.name, "generation": gp.type, "layer": layer_name, "layerMade": layer_made,
            "edges": which, "materialIndex": mat_index, "frames": rows[:_MAX_ROWS], "frameCount": len(rows),
            "strokesTotal": sum(r["strokes"] for r in rows), "maxPointError": round(worst, 7),
            "width": ({"radius": radius} if v3 else {"lineWidth": width}), "sceneFrame": int(sc.frame_current)}


# -------------------------------------------------------------------------------------------------- set_cache_file

SET_CACHE_FILE_PARAMS = ("cacheFile", "file", "name", "isSequence", "overrideFrame", "frame", "frameOffset", "scale",
                         "forwardAxis", "upAxis", "velocityName", "velocityUnit")
_CACHE_EXT = (".abc", ".usd", ".usda", ".usdc", ".usdz")
_CACHE_BOOLS = (("isSequence", "is_sequence"), ("overrideFrame", "override_frame"))
_CACHE_FLOATS = (("frame", "frame"), ("frameOffset", "frame_offset"), ("scale", "scale"))
_CACHE_ENUMS = (("forwardAxis", "forward_axis"), ("upAxis", "up_axis"), ("velocityUnit", "velocity_unit"))
# What wm.alembic_import gives the CacheFile it makes, and cachefile.open does not (see op_set_cache_file).
_IMPORTER_DEFAULTS = (("scale", 1.0), ("velocity_name", ".velocities"), ("velocity_unit", "SECOND"))


def _cache_users(cf):
    rows = []
    for o in bpy.data.objects:
        for m in o.modifiers:
            if m.type == "MESH_SEQUENCE_CACHE" and m.cache_file == cf:
                rows.append({"object": o.name, "modifier": m.name, "objectPath": m.object_path})
        for c in o.constraints:
            if c.type == "TRANSFORM_CACHE" and c.cache_file == cf:
                rows.append({"object": o.name, "constraint": c.name, "objectPath": c.object_path})
    return rows


def _cache_paths(cf):
    """The object paths inside the file. Blender fills CacheFile.object_paths only when something that reads the cache
    is evaluated (measured on 3.6.23 and 5.2.1: empty after cachefile.open and after cachefile.reload, filled once a
    Mesh Sequence Cache modifier using it was evaluated), so with no evaluated user a scratch mesh with that modifier
    is evaluated once and removed."""
    if not len(cf.object_paths):
        me = bpy.data.meshes.new("MifCacheProbe")
        ob = bpy.data.objects.new("MifCacheProbe", me)
        bpy.context.scene.collection.objects.link(ob)
        try:
            m = ob.modifiers.new("probe", "MESH_SEQUENCE_CACHE")
            m.cache_file = cf
            bpy.context.view_layer.update()
            bpy.context.evaluated_depsgraph_get()
        finally:
            remove_objects([ob])
            bpy.data.meshes.remove(me)
    return [p.path for p in cf.object_paths]


def _cache_row(cf):
    path = bpy.path.abspath(cf.filepath)
    row = {"name": cf.name, "filepath": cf.filepath, "fileExists": os.path.isfile(path)}
    for key, attr in _CACHE_BOOLS:
        row[key] = bool(getattr(cf, attr))
    for key, attr in _CACHE_FLOATS:
        row[key] = round(float(getattr(cf, attr)), 6)
    for key, attr in _CACHE_ENUMS:
        row[key] = getattr(cf, attr)
    row["velocityName"] = cf.velocity_name
    return row


def op_set_cache_file(params):
    """Open an Alembic or USD cache file, or edit one: its file, sequence and frame settings, scale, axes and velocity -
    with the object paths inside it and the modifiers and constraints that read it.

    params:
      cacheFile (str)          an existing CacheFile datablock to edit; with file, it is pointed at that file
      file (str)               an .abc / .usd / .usda / .usdc / .usdz to open as a new CacheFile (Blender's
                               cachefile.open); it must exist
      name (str)               the CacheFile's name (default the file's name)
      isSequence (bool)        the file is one of a numbered sequence
      overrideFrame (bool) with frame (float)   read this frame of the cache instead of the scene's
      frameOffset (float)      subtracted from the scene frame before the cache is read
      scale (float)            above 0 - scales a Transform Cache constraint's transform
      forwardAxis / upAxis (str)   POS_X ... NEG_Z, the file's axes
      velocityName (str), velocityUnit (str) SECOND | FRAME   the attribute that gives motion blur its velocity
    Attach it with add_modifier MESH_SEQUENCE_CACHE {cache_file, object_path} or a TRANSFORM_CACHE constraint. Reply:
    the cache file's settings before (when it existed) and after, objectPaths (the paths inside the file, as Blender
    reads them), users (each modifier and constraint that reads it, with its path), and for a new one opened true,
    requestedName and importerDefaultsApplied: Blender's cachefile.open leaves scale 0, velocityName "" and velocityUnit
    FRAME where its Alembic importer sets 1, ".velocities" and SECOND, so a new cache takes the importer's values for
    any of the three not given.
    """
    reject_unknown(params, SET_CACHE_FILE_PARAMS, "set_cache_file")
    tail = _CHANGED
    cf_name = take(params, "cacheFile", default=None, kind=str)
    raw = take(params, "file", default=None, kind=str)
    if cf_name is None and raw is None:
        raise MifOpError("give cacheFile (one to edit) or file (one to open). %s" % tail)
    cf = None
    if cf_name is not None:
        cf = bpy.data.cache_files.get(cf_name)
        if cf is None:
            raise MifOpError("no CacheFile named '%s' (there are: %s). %s"
                             % (cf_name, ", ".join(c.name for c in bpy.data.cache_files) or "none", tail))
        require_editable(cf, "edit")
    path = None
    if raw is not None:
        path = os.path.abspath(bpy.path.abspath(raw))
        if os.path.splitext(path)[1].lower() not in _CACHE_EXT:
            raise MifOpError("file is an Alembic or USD cache (%s), got '%s'. %s" % (", ".join(_CACHE_EXT), raw, tail))
        if not os.path.isfile(path):
            raise MifOpError("no file at '%s'. %s" % (path, tail))
    name = take(params, "name", default=None, kind=str)
    if name is not None and not name.strip():
        raise MifOpError("name is blank. %s" % tail)
    sets = {}
    for key, attr in _CACHE_BOOLS:
        if params.get(key) is not None:
            sets[attr] = take_bool(params, key)
    for key, attr in _CACHE_FLOATS:
        if params.get(key) is not None:
            sets[attr] = _rna_float(bpy.types.CacheFile, attr, take_float(params, key), key, tail)
    if "scale" in sets and sets["scale"] <= 0.0:
        raise MifOpError("scale is above 0 - a Transform Cache at scale 0 collapses its object, got %r. %s"
                         % (sets["scale"], tail))
    for key, attr in _CACHE_ENUMS:
        if params.get(key) is not None:
            sets[attr] = _enum_value(bpy.types.CacheFile, attr, take(params, key), key, tail)
    if params.get("velocityName") is not None:
        sets["velocity_name"] = take(params, "velocityName", kind=str)
    if cf is not None and path is None and not sets and name is None:
        raise MifOpError("nothing to set on '%s': pass file, name or a setting. %s" % (cf.name, tail))
    before = _cache_row(cf) if cf is not None else None
    # ------------------------------------------------------------------ writes
    opened = cf is None
    filled = []
    if cf is None:
        names = set(bpy.data.cache_files.keys())
        bpy.ops.cachefile.open(filepath=path)
        made = [c for c in bpy.data.cache_files if c.name not in names]
        if len(made) != 1:
            raise MifOpError("Blender's cachefile.open on '%s' made %d CacheFile datablocks, not one. NOTHING else was "
                             "changed." % (path, len(made)))
        cf = made[0]
        # A CACHE OPENED BY cachefile.open IS ZEROED where the Alembic importer's is not (measured 3.6.23 and 5.2.1 on one
        # file): scale 0.0 against 1.0, velocity_name "" against ".velocities", velocity_unit FRAME against SECOND. A
        # Transform Cache constraint at scale 0 collapses its object, so a new one takes the importer's values for
        # whatever the caller did not set, and the reply names them.
        for attr, val in _IMPORTER_DEFAULTS:
            if attr not in sets and getattr(cf, attr) != val:
                setattr(cf, attr, val)
                filled.append(attr)
    elif path is not None:
        cf.filepath = path
    for attr, v in sets.items():
        setattr(cf, attr, v)
    if name is not None:
        assign_id_name(cf, name, bpy.data.cache_files)
    cf.update_tag()
    bpy.context.view_layer.update()
    out = {"cacheFile": cf.name, "opened": opened, "before": before, "after": _cache_row(cf),
           "objectPaths": _cache_paths(cf)[:_MAX_ROWS], "objectPathCount": len(cf.object_paths),
           "users": _cache_users(cf)}
    if opened:
        out["importerDefaultsApplied"] = filled
    if opened or name is not None:
        out["requestedName"] = name
        out["nameWasSuffixed"] = bool(name is not None and cf.name != name)
    return out


# ----------------------------------------------------------------------------------------------- export_mesh_cache

EXPORT_MESH_CACHE_PARAMS = ("object", "name", "file", "frameStart", "frameEnd", "step", "space", "overwrite",
                            "allowSimulation", "maxSeconds")
_MDD_MAX_FRAMES = 10000              # design choice: about seven minutes at 24 fps


def _step_frames(obj, frames, max_s, tail, space):
    """[flat coords per frame] of obj's evaluated mesh, the scene put back on its frame whatever happens."""
    from .ops_simbuild import _object_coords
    sc = bpy.context.scene
    frame_before = int(sc.frame_current)
    n_base = None
    out = []
    t0 = time.time()
    try:
        for f in frames:
            if time.time() - t0 > max_s:
                raise MifOpError("maxSeconds %g ran out at frame %d. Use fewer frames, or raise maxSeconds (at most "
                                 "600). The scene is back on frame %d. %s" % (max_s, f, frame_before, tail))
            sc.frame_set(f)
            cos = _object_coords(obj, bpy.context.evaluated_depsgraph_get())
            if n_base is None:
                n_base = len(cos)
            if len(cos) != n_base or not cos:
                raise MifOpError("'%s' has %d evaluated vertices at frame %d and %d at frame %d - a cache holds one "
                                 "position per vertex, so the vertex count must not change (apply or switch off the "
                                 "modifier that changes it). The scene is back on frame %d. %s"
                                 % (obj.name, len(cos) // 3, f, n_base // 3, frames[0], frame_before, tail))
            if not all(math.isfinite(c) for c in cos):
                raise MifOpError("'%s' has a vertex that is not finite at frame %d. The scene is back on frame %d. %s"
                                 % (obj.name, f, frame_before, tail))
            if space == "WORLD":
                mw = obj.matrix_world
                w = []
                for i in range(0, len(cos), 3):
                    w.extend(mw @ Vector(cos[i:i + 3]))
                cos = w
            out.append(cos)
    finally:
        sc.frame_set(frame_before)
    return out


def _write_mdd(path, frames, fps, step):
    """An MDD file: big-endian frame count and point count, one time (seconds) per frame, then each frame's points -
    the layout Blender's Mesh Cache modifier reads (measured on 3.6.23 and 5.2.1: three frames read back exactly)."""
    n = len(frames[0]) // 3
    with open(path, "wb") as fh:
        fh.write(struct.pack(">2i", len(frames), n))
        fh.write(struct.pack(">%df" % len(frames), *[k * step / float(fps) for k in range(len(frames))]))
        for cos in frames:
            fh.write(struct.pack(">%df" % (3 * n), *cos))


def _cache_playback(obj, path, fmt, frames, space):
    """The largest difference between the file as Blender's Mesh Cache modifier plays it and what was written, at the
    first, middle and last sample - read on a scratch object sharing the mesh, its sample chosen by eval_frame, so the
    scene frame does not move."""
    ob = bpy.data.objects.new("MifCacheRead", obj.data)
    bpy.context.scene.collection.objects.link(ob)
    worst, checked = 0.0, []
    try:
        m = ob.modifiers.new("read", "MESH_CACHE")
        m.cache_format = fmt
        m.filepath = path
        m.play_mode = "CUSTOM"
        m.time_mode = "FRAME"
        from .ops_simbuild import _object_coords
        for k in sorted({0, len(frames) // 2, len(frames) - 1}):
            m.eval_frame = float(k)
            bpy.context.view_layer.update()
            got = _object_coords(ob, bpy.context.evaluated_depsgraph_get())
            want = frames[k]
            worst = max(worst, max(abs(a - b) for a, b in zip(got, want)) if len(got) == len(want) else float("inf"))
            checked.append(k)
    finally:
        remove_objects([ob])
    return worst, checked


def op_export_mesh_cache(params):
    """Write a mesh's evaluated animation - armature, shape keys, modifiers, a simulation - to a PC2 or MDD point cache,
    one position per vertex per frame, read back through Blender's own Mesh Cache modifier.

    params:
      object (str, required)   a mesh whose evaluated vertex count does not change over the range
      file (str, required)     a .pc2 or .mdd path (inside the write roots); the extension picks the format
      frameStart / frameEnd (int)  default the scene's range; step (int, default 1) - at most 10000 samples
      space (str)              LOCAL (default: the object's own space, what a Mesh Cache modifier on this mesh plays)
                               | WORLD (the object's transform baked in)
      overwrite (bool)         default true: an existing file is replaced (overwrote says so); false refuses it
      allowSimulation (bool)   step other objects' live simulations too (refused otherwise; the object's own are what
                               it records); maxSeconds (float, at most 600, default 120)
    PC2 is little-endian with a start frame and a sample rate (the step); MDD is big-endian with one time per sample in
    seconds (scene fps). The scene, the object and its modifiers are left as they were; bake_mesh_cache is the op that
    swaps a cloth or soft body for its cache. Reply: file, format, bytes (and expectedBytes), vertices, samples, frames,
    maxPlaybackError and playbackMatches (the file played by a Mesh Cache modifier at its first, middle and last
    sample against what was written).
    """
    reject_unknown(params, EXPORT_MESH_CACHE_PARAMS, "export_mesh_cache")
    tail = _WRITTEN
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    raw = take(params, "file", required=True, kind=str)
    path = os.path.abspath(bpy.path.abspath(raw))
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".pc2", ".mdd"):
        raise MifOpError("file is a .pc2 or .mdd path (the formats a Mesh Cache modifier reads), got '%s'. %s"
                         % (raw, tail))
    check_output_path(raw, path, "written")
    overwrite = take_bool(params, "overwrite", default=True)
    if os.path.exists(path) and not overwrite:
        raise MifOpError("%s already exists and overwrite is false. %s" % (path, tail))
    sc = bpy.context.scene
    fs = take_int(params, "frameStart", default=sc.frame_start)
    fe = take_int(params, "frameEnd", default=sc.frame_end)
    step = take_int(params, "step", default=1)
    if fe < fs or step < 1:
        raise MifOpError("frameEnd is not before frameStart, and step is 1 or more. %s" % tail)
    frames = list(range(fs, fe + 1, step))
    if len(frames) > _MDD_MAX_FRAMES:
        raise MifOpError("%d samples is over %d. %s" % (len(frames), _MDD_MAX_FRAMES, tail))
    space = str(take(params, "space", default="LOCAL", kind=str)).upper()
    if space not in ("LOCAL", "WORLD"):
        raise MifOpError("space is LOCAL or WORLD, got %r. %s" % (params.get("space"), tail))
    max_s = take_float(params, "maxSeconds", default=120.0)
    if not 0.0 < max_s <= 600.0:
        raise MifOpError("maxSeconds is above 0 and at most 600, got %r. %s" % (max_s, tail))
    from .ops_settle import _other_sims
    _other_sims(sc, frames, lambda r: r["object"] == obj.name, take_bool(params, "allowSimulation", default=False),
                "export_mesh_cache", tail)
    data = _step_frames(obj, frames, max_s, tail, space)
    n = len(data[0]) // 3
    before = file_before(path)
    fmt = "PC2" if ext == ".pc2" else "MDD"
    if fmt == "PC2":
        from .ops_simbuild import _write_pc2
        _write_pc2(path, data, fs, rate=float(step))
        expected = 32 + 12 * n * len(data)
    else:
        fps = sc.render.fps / float(sc.render.fps_base or 1.0)
        _write_mdd(path, data, fps, step)
        expected = 8 + 4 * len(data) + 12 * n * len(data)
    worst, checked = _cache_playback(obj, path, fmt, data, space)
    out = {"object": obj.name, "file": path, "format": fmt, "bytes": os.path.getsize(path), "expectedBytes": expected,
           "vertices": n, "samples": len(data), "frameStart": fs, "frameEnd": frames[-1], "step": step, "space": space,
           "playbackSamplesChecked": checked,
           "maxPlaybackError": round(worst, 7) if math.isfinite(worst) else None,
           "playbackMatches": math.isfinite(worst) and worst < 1e-5, "sceneFrame": int(sc.frame_current)}
    out.update(replaced_fields(before))
    return out


# ------------------------------------------------------------------------------------------ bake_sim_to_shape_keys

BAKE_SIM_TO_SHAPE_KEYS_PARAMS = ("object", "name", "frameStart", "frameEnd", "step", "prefix", "switchOff",
                                 "allowSimulation", "maxSeconds")
_SHAPE_BAKE_MAX = 500                # design choice: a key per frame is a full copy of the mesh, so a few hundred
_SHAPE_BAKE_FLOATS = 20_000_000      # design choice: vertices x 3 x keys, about 80 MB of key data


def op_bake_sim_to_shape_keys(params):
    """Bake a mesh's simulated or animated frames into one shape key per frame, keyed so each plays at its frame and
    blends linearly into the next - a cloth or soft-body result, or any deformation, as shape keys.

    params:
      object (str, required)   a mesh with no shape keys, whose evaluated vertex count does not change over the range
      frameStart / frameEnd (int)  default the scene's range; step (int, default 1) - at most 500 keys, and at most
                               20,000,000 coordinates (vertices x 3 x keys)
      prefix (str)             key names "<prefix> <frame>" (default "Frame")
      switchOff (bool)         default true: every modifier on the object is switched off (viewport and render)
                               afterwards, since the keys now hold what they did; false leaves them, and then the keys
                               and the modifiers both apply
      allowSimulation (bool)   step other objects' live simulations too (refused otherwise); maxSeconds (float, at most
                               600, default 120)
    The basis is the mesh as authored. Each key's value is 1 at its frame and 0 at the frames either side, linear, so
    the frames between two samples blend the two. The scene goes back to its frame. Reply: keys (name, frame), basis,
    vertices, modifiersSwitchedOff, and maxPlaybackError and playbackMatches - the keyed shapes evaluated at the first,
    middle and last baked frame against what was baked.
    """
    reject_unknown(params, BAKE_SIM_TO_SHAPE_KEYS_PARAMS, "bake_sim_to_shape_keys")
    tail = _CHANGED
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "bake shape keys on")
    if obj.data.shape_keys is not None:
        raise MifOpError("'%s' already has shape keys (%s), and the bake would sum on top of them - apply or remove "
                         "them first (apply_shape_keys). %s"
                         % (obj.name, ", ".join(k.name for k in obj.data.shape_keys.key_blocks), tail))
    if obj.data.users > 1:
        raise MifOpError("mesh '%s' is used by %d objects, and shape keys on it would reach all of them. %s"
                         % (obj.data.name, obj.data.users, tail))
    sc = bpy.context.scene
    fs = take_int(params, "frameStart", default=sc.frame_start)
    fe = take_int(params, "frameEnd", default=sc.frame_end)
    step = take_int(params, "step", default=1)
    if fe < fs or step < 1:
        raise MifOpError("frameEnd is not before frameStart, and step is 1 or more. %s" % tail)
    frames = list(range(fs, fe + 1, step))
    if len(frames) > _SHAPE_BAKE_MAX:
        raise MifOpError("%d keys is over %d - raise step or shorten the range. %s" % (len(frames), _SHAPE_BAKE_MAX,
                                                                                      tail))
    if 3 * len(obj.data.vertices) * len(frames) > _SHAPE_BAKE_FLOATS:
        raise MifOpError("%d vertices x %d keys is over %d coordinates - raise step. %s"
                         % (len(obj.data.vertices), len(frames), _SHAPE_BAKE_FLOATS, tail))
    prefix = take(params, "prefix", default="Frame", kind=str)
    if not prefix.strip():
        raise MifOpError("prefix is blank. %s" % tail)
    switch_off = take_bool(params, "switchOff", default=True)
    max_s = take_float(params, "maxSeconds", default=120.0)
    if not 0.0 < max_s <= 600.0:
        raise MifOpError("maxSeconds is above 0 and at most 600, got %r. %s" % (max_s, tail))
    from .ops_settle import _other_sims
    _other_sims(sc, frames, lambda r: r["object"] == obj.name, take_bool(params, "allowSimulation", default=False),
                "bake_sim_to_shape_keys", tail)
    data = _step_frames(obj, frames, max_s, tail, "LOCAL")
    if len(data[0]) != 3 * len(obj.data.vertices):
        raise MifOpError("'%s' evaluates to %d vertices and its mesh has %d - a modifier changes the vertex count, and "
                         "a shape key holds one position per mesh vertex. %s"
                         % (obj.name, len(data[0]) // 3, len(obj.data.vertices), tail))
    # ------------------------------------------------------------------ writes
    basis = obj.shape_key_add(name="Basis", from_mix=False)
    keys = []
    for f, cos in zip(frames, data):
        kb = obj.shape_key_add(name="%s %d" % (prefix, f), from_mix=False)
        kb.data.foreach_set("co", cos)
        kb.value = 0.0
        keys.append((kb, f))
    for k, (kb, f) in enumerate(keys):
        for g in (frames[k - 1] if k else None, f, frames[k + 1] if k + 1 < len(frames) else None):
            if g is None:
                continue
            kb.value = 1.0 if g == f else 0.0
            kb.keyframe_insert("value", frame=g)
        kb.value = 0.0
    from .ops_anim import _fcurves
    for fc in _fcurves(obj.data.shape_keys):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.update()
    switched = []
    if switch_off:
        for m in obj.modifiers:
            if m.show_viewport or m.show_render:
                m.show_viewport = False
                m.show_render = False
                switched.append(m.name)
    # PLAYED BACK: the keyed shapes at the first, middle and last baked frame, against what was baked (with switchOff
    # false the modifiers apply on top, so the check is only made with them off)
    worst, checked = None, []
    if switch_off or not len(obj.modifiers):
        played = _step_frames(obj, [frames[k] for k in sorted({0, len(frames) // 2, len(frames) - 1})], max_s, tail,
                              "LOCAL")
        worst = 0.0
        for k, got in zip(sorted({0, len(frames) // 2, len(frames) - 1}), played):
            worst = max(worst, max(abs(a - b) for a, b in zip(got, data[k])))
            checked.append(frames[k])
    return {"object": obj.name, "basis": basis.name, "keys": [{"name": kb.name, "frame": f} for kb, f in keys][:_MAX_ROWS],
            "keyCount": len(keys), "vertices": len(obj.data.vertices), "modifiersSwitchedOff": switched,
            "playbackFramesChecked": checked,
            "maxPlaybackError": round(worst, 7) if worst is not None else None,
            "playbackMatches": (worst < 1e-4) if worst is not None else None, "sceneFrame": int(sc.frame_current)}


OPS = {
    "edit_lattice": op_edit_lattice,
    "set_text_format": op_set_text_format,
    "separate_curve": op_separate_curve,
    "edit_curve_mapping": op_edit_curve_mapping,
    "edit_curve_profile": op_edit_curve_profile,
    "particle_hair_connect": op_particle_hair_connect,
    "copy_particle_systems": op_copy_particle_systems,
    "set_boids": op_set_boids,
    "gp_from_mesh_animation": op_gp_from_mesh_animation,
    "set_cache_file": op_set_cache_file,
    "export_mesh_cache": op_export_mesh_cache,
    "bake_sim_to_shape_keys": op_bake_sim_to_shape_keys,
}
