"""Drivers diagnosed and edited in place, a shape key's offsets read, and animation keyed, trimmed and audited in bulk
(2026-11-29).

WHAT THIS IS FOR. A driver that does not evaluate looks exactly like one that does - it sits at zero with a plausible
expression - and the reason is one of a handful (a deleted target, a renamed bone or variable, a path that no longer
resolves, a Python expression the file may not run). A shape key that moves nothing is still carried by an export.
A clip keyed one property and one frame per call takes thousands of calls; a clip trimmed by deleting keys changes its
shape at the cut; a channel left on a renamed bone animates nothing. Each op here reads or writes one of those and
reports what it found or did, read back.

DATA PATH. Drivers live on the animation_data of the ID that owns the driven property (an object, its data, its
shape-key Key, a material's or world's node tree, a node group, a scene); variables point at other IDs. Shape key
offsets are key_block.data[i].co minus its relative key's - rest space, Blender units. Action curves are read on every
build through ops_anim's walkers: Action.fcurves up to 4.4, the layers / strips / channelbags of a slotted action from
4.4 (5.0 removed Action.fcurves); a channelbag's slot decides which users a curve animates.
"""
import ast
import builtins
import io
import keyword
import math
import sys
import tokenize

import bpy

from .ops_common import (fast_key, MifOpError, finite_float, get_object, reject_unknown, require_editable, take, take_bool,
                         take_float, take_int)

_LIST_DEFAULT = 20      # design choice: rows listed per finding; counts are always the whole number
_LIST_CAP = 1000
_KEY_CAP = 100_000      # design choice: one call's keys - beyond it the Python loop runs past a minute


def _limit(params, tail):
    n = take_int(params, "listLimit", default=_LIST_DEFAULT)
    if n < 0 or n > _LIST_CAP:
        raise MifOpError("listLimit must be 0 to %d, got %d. %s" % (_LIST_CAP, n, tail))
    return n


def _finding(issue, count, first, fix, **extra):
    row = {"issue": issue, "count": count, "first": first, "fix": fix}
    row.update(extra)
    return row


def _r(v, places=6):
    return round(float(v), places)


# --------------------------------------------------------------------------------------------- shape key deltas

SHAPE_KEY_DELTA_REPORT_PARAMS = ("object", "name", "tolerance", "mirrorAxis", "mirrorTolerance", "listLimit")


def _coords(kb, n):
    flat = [0.0] * (3 * n)
    kb.data.foreach_get("co", flat)
    return [(flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]) for i in range(n)]


def op_shape_key_delta_report(params):
    """Read every shape key's offsets from the key it is relative to: vertices moved, the largest offset and where,
    the moved region's box and side, its mirror symmetry, and the keys that move nothing or the same as another.
    Read-only. tolerance (default 0.00001 units, a design choice under a float32's step at 100 units) is the smallest
    offset counted; mirrorAxis (X) and mirrorTolerance (0.0001, bl_mirror_shape_key's) pair the vertices."""
    tail = "NOTHING was measured."
    reject_unknown(params, SHAPE_KEY_DELTA_REPORT_PARAMS, "shape_key_delta_report")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    tol = take_float(params, "tolerance", default=1e-5)
    if tol <= 0.0:
        raise MifOpError("tolerance must be above 0 (units), got %g. %s" % (tol, tail))
    axis = str(take(params, "mirrorAxis", default="X", kind=str)).upper()
    if axis not in ("X", "Y", "Z"):
        raise MifOpError("mirrorAxis must be X, Y or Z, got %r. %s" % (axis, tail))
    mtol = take_float(params, "mirrorTolerance", default=1e-4)
    if mtol <= 0.0:
        raise MifOpError("mirrorTolerance must be above 0 (units), got %g. %s" % (mtol, tail))
    limit = _limit(params, tail)
    key = obj.data.shape_keys
    if key is None or len(key.key_blocks) < 2:
        raise MifOpError("'%s' has %s - there is no offset to read. %s"
                         % (obj.name, "no shape keys" if key is None else "only its basis", tail))
    n = len(obj.data.vertices)
    ai = "XYZ".index(axis)
    basis = _coords(key.reference_key, n)
    from mathutils import kdtree   # noqa: PLC0415
    tree = kdtree.KDTree(n)
    for i, co in enumerate(basis):
        tree.insert(co, i)
    tree.balance()
    partner = []
    for co in basis:
        m = list(co)
        m[ai] = -m[ai]
        _p, j, d = tree.find(m)
        partner.append(j if d is not None and d <= mtol else None)
    cache, rows, sigs = {}, [], {}
    groups = {g.name for g in obj.vertex_groups}
    for kb in key.key_blocks:
        cache[kb.name] = _coords(kb, n)
    for kb in key.key_blocks:
        if kb == key.reference_key:
            rows.append({"name": kb.name, "isBasis": True})
            continue
        rel = kb.relative_key if kb.relative_key is not None else key.reference_key
        a, b = cache[kb.name], cache[rel.name]
        delta = [(a[i][0] - b[i][0], a[i][1] - b[i][1], a[i][2] - b[i][2]) for i in range(n)]
        mags = [math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) for d in delta]
        moved = [i for i in range(n) if mags[i] > tol]
        row = {"name": kb.name, "relativeTo": rel.name, "value": _r(kb.value), "mute": bool(kb.mute),
               "vertexGroup": kb.vertex_group or None, "verticesMoved": len(moved)}
        if moved:
            worst = max(moved, key=lambda i: mags[i])
            pts = [basis[i] for i in moved]
            lo = [min(p[k] for p in pts) for k in range(3)]
            hi = [max(p[k] for p in pts) for k in range(3)]
            centre = sum(p[ai] for p in pts) / len(pts)
            span = max(hi[ai] - lo[ai], 1e-9)
            side = ("center" if abs(centre) <= 0.1 * span else ("+" if centre > 0 else "-") + axis)
            sym = 0
            for i in moved:
                j = partner[i]
                if j is None:
                    continue
                want = list(delta[i])
                want[ai] = -want[ai]
                if all(abs(delta[j][k] - want[k]) <= max(tol, 1e-6) for k in range(3)):
                    sym += 1
            row.update(maxOffset=_r(mags[worst]), maxVertex=worst,
                       meanOffset=_r(sum(mags[i] for i in moved) / len(moved)),
                       movedBoxMin=[_r(v) for v in lo], movedBoxMax=[_r(v) for v in hi], side=side,
                       mirrorSymmetricShare=_r(sym / len(moved), 4))
            sig = tuple(sorted((i, round(delta[i][0], 5), round(delta[i][1], 5), round(delta[i][2], 5))
                               for i in moved))
            sigs.setdefault(hash(sig), []).append(kb.name)
        rows.append(row)
    findings = []
    empty = [r["name"] for r in rows if not r.get("isBasis") and r["verticesMoved"] == 0]
    if empty:
        findings.append(_finding("keysMoveNothing", len(empty), empty[:limit],
                                 "bl_set_shape_key remove, or sculpt the key"))
    same = [names for names in sigs.values() if len(names) > 1]
    if same:
        findings.append(_finding("identicalKeys", len(same), same[:limit], "bl_set_shape_key remove the copy"))
    bad_vg = [r["name"] for r in rows if r.get("vertexGroup") and r["vertexGroup"] not in groups]
    if bad_vg:
        findings.append(_finding("vertexGroupMissing", len(bad_vg), bad_vg[:limit],
                                 "bl_set_shape_key vertex_group - a key masked by a group the mesh lacks moves nothing"))
    return {"object": obj.name, "basis": key.reference_key.name, "keyCount": len(key.key_blocks) - 1,
            "vertexCount": n, "useRelative": bool(key.use_relative), "keys": rows[:_LIST_CAP],
            "mirrorAxis": axis, "verticesWithMirrorPartner": sum(1 for p in partner if p is not None),
            "clean": not findings, "issues": findings, "tolerance": tol}


# ------------------------------------------------------------------------------------------------ driver holders

_ID_COLLECTIONS = ("objects", "meshes", "curves", "armatures", "lights", "cameras", "materials", "node_groups", "worlds",
                   "shape_keys", "scenes", "textures", "lattices", "particles", "speakers", "metaballs")
_EXTRA_NAMES = {"frame", "self", "True", "False", "None", "depsgraph"}


def _holders(obj=None):
    """[(kind, id)] of every ID that can carry drivers - the whole file, or obj with its data, Key and its materials'
    node trees. A material's or world's node tree is its own ID with its own animation data."""
    out, seen = [], set()

    def add(kind, idb):
        if idb is not None and idb.as_pointer() not in seen:
            seen.add(idb.as_pointer())
            out.append((kind, idb))
            tree = getattr(idb, "node_tree", None)
            if tree is not None and tree.as_pointer() not in seen:
                seen.add(tree.as_pointer())
                out.append(("%s node tree" % kind, tree))

    if obj is not None:
        add("object", obj)
        if obj.data is not None:
            add(type(obj.data).__name__.lower(), obj.data)
            add("shape keys", getattr(obj.data, "shape_keys", None))
        for slot in getattr(obj, "material_slots", ()):
            add("material", slot.material)
        return out
    for coll in _ID_COLLECTIONS:
        for idb in getattr(bpy.data, coll, ()):
            add(coll[:-1] if coll.endswith("s") else coll, idb)
    return out


def _expr_names(expr):
    """(names the expression reads, syntax error or None) - attribute tails are not names."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return set(), str(exc.msg)
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}, None


def _namespace():
    # (2026-12-02) Python's builtins resolve in a driver too (sum, min, max, len ... measured): without them a working
    # sum(...) or max(...) read as expressionUnknownName.
    return set(bpy.app.driver_namespace.keys()) | _EXTRA_NAMES | set(dir(builtins))


def _valid_var_name(name):
    """Blender's driver variable rule: a Python identifier, not a keyword, not starting with '_' or a digit."""
    return isinstance(name, str) and name.isidentifier() and not keyword.iskeyword(name) and not name.startswith("_")


def _var_targets(var):
    return list(var.targets)[:2 if var.type in ("LOC_DIFF", "ROTATION_DIFF") else 1]


def _python_allowed():
    from .ops_scene import _prefs   # noqa: PLC0415
    return bool(getattr(_prefs(), "allow_run_python", False))


# WHAT BLENDER RUNS WITH AUTO RUN PYTHON SCRIPTS OFF (MEASURED 2026-12-02 on 3.6.23, 4.2, 5.0.1 and 5.3.0, factory
# startup, the startup session and a saved-and-reopened file alike): the block is not "every expression that is not
# simple". Blender compiles the expression and runs it anyway when its bytecode passes a secure test - names that are
# driver variables, keys of bpy.app.driver_namespace (math, clamp, lerp, a function a user registered) or one of the
# builtins below, combined by arithmetic, comparisons, and/or, if-else, calls, tuples, lists, sets, dicts and
# indexing. An attribute (bpy.data..., x.real, 'a'.upper()), a lambda, a comprehension or generator, an f-string, a
# walrus, a name nothing defines, and self when Use Self is off are refused; a slice is refused from Python 3.12 (5.2 and 5.3
# refused it, 5.0.1 ran it) and a starred argument under Python 3.11 (4.2 and 5.0 refused it; 3.6, 5.2, 5.3 ran it). A file loaded or not changes nothing: the
# 2026-11-29 probe that ran a namespace function with the option off ran it because the call passes that test.
_SECURE_BUILTINS = frozenset(("all", "any", "bool", "float", "int", "len", "max", "min", "pow", "round", "sum",
                              "True", "False", "None", "frame", "depsgraph"))
_SECURE_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.keyword,
                 ast.Constant, ast.Name, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Subscript, ast.Load,
                 ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.Starred, ast.Slice)
if hasattr(ast, "Index"):   # Python 3.8 wraps a subscript's index
    _SECURE_NODES = _SECURE_NODES + (ast.Index,)


def _autoexec_in_force():
    """(Auto Run Python Scripts in force, where it was read). 5.3 exposes the flag Blender itself tests
    (bpy.app.autoexec, which also honours -y / --disable-autoexec); before it the preference is the nearest read - the
    preference's own update sets the flag, a command-line override does not show in it."""
    if hasattr(bpy.app, "autoexec"):
        return bool(bpy.app.autoexec), "bpy.app.autoexec"
    return bool(getattr(bpy.context.preferences.filepaths, "use_scripts_auto_execute", False)), "preferences"


def _blocked_without_autoexec(expr, var_names, use_self=False):
    """None when Blender would run `expr` with Auto Run Python Scripts off, else the first thing its secure test
    refuses, in words (measured rules above)."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None     # expressionSyntax says it
    allowed = set(var_names) | set(bpy.app.driver_namespace.keys()) | _SECURE_BUILTINS
    if use_self:
        allowed.add("self")
    for node in ast.walk(tree):
        if not isinstance(node, _SECURE_NODES):
            return "%s (%s)" % (type(node).__name__, "an attribute" if isinstance(node, ast.Attribute) else
                                "not among the operations Blender's secure test lets through")
        if isinstance(node, ast.Name) and node.id not in allowed:
            return "the name '%s' (not a variable, a driver-namespace key or an allowed builtin)" % node.id
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            return "a call of something that is not a plain name"
        if isinstance(node, ast.Slice) and sys.version_info >= (3, 12):
            return "a slice (refused from Python 3.12)"
        if isinstance(node, ast.Starred) and sys.version_info[:2] == (3, 11):
            return "a starred argument (refused under Python 3.11: 4.2 to 5.0)"
    return None


def _diagnose(owner, fc, ns, autoexec):
    drv = fc.driver
    problems = []
    try:
        owner.path_resolve(fc.data_path)
    except (ValueError, AttributeError, TypeError):
        problems.append(("drivenPathMissing", fc.data_path))
    names = []
    for var in drv.variables:
        names.append(var.name)
        if not getattr(var, "is_name_valid", True):
            problems.append(("variableNameInvalid", var.name))
        if var.type == "CONTEXT_PROP":
            continue
        for t in _var_targets(var):
            if t.id is None:
                problems.append(("variableNoTarget", var.name))
                continue
            if var.type == "SINGLE_PROP":
                if not t.data_path:
                    problems.append(("variableNoPath", var.name))
                    continue
                try:
                    t.id.path_resolve(t.data_path)
                except (ValueError, AttributeError, TypeError):
                    problems.append(("variableTargetPathMissing", "%s: %s on %s" % (var.name, t.data_path, t.id.name)))
                if t.id == owner and t.data_path == fc.data_path:
                    problems.append(("readsItself", var.name))
            elif t.bone_target:
                bones = getattr(getattr(t.id, "data", None), "bones", None)
                if bones is None or bones.get(t.bone_target) is None:
                    problems.append(("variableBoneMissing", "%s: %s on %s" % (var.name, t.bone_target, t.id.name)))
    if drv.type == "SCRIPTED":
        expr = drv.expression.strip()
        if not expr:
            problems.append(("expressionEmpty", ""))
        else:
            used, err = _expr_names(expr)
            if err:
                problems.append(("expressionSyntax", err))
            else:
                unknown = sorted(used - set(names) - ns)
                if unknown:
                    problems.append(("expressionUnknownName", ", ".join(unknown)))
            if not getattr(drv, "is_simple_expression", True) and not autoexec:
                why = _blocked_without_autoexec(expr, names, bool(getattr(drv, "use_self", False)))
                if why:
                    problems.append(("pythonExpressionBlocked", "%s - Blender refuses %s" % (expr, why)))
    if not drv.is_valid and not problems:
        problems.append(("markedInvalid", "an earlier evaluation failed and Blender skips it until it is edited"))
    return problems


_DRIVER_FIX = {
    "drivenPathMissing": "bl_remove_driver - the property it drives is gone",
    "variableNameInvalid": "bl_driver_edit rename_variables",
    "variableNoTarget": "bl_driver_edit set_variables object",
    "variableNoPath": "bl_driver_edit set_variables data_path",
    "variableTargetPathMissing": "bl_driver_edit set_variables data_path",
    "variableBoneMissing": "bl_driver_edit set_variables bone",
    "readsItself": "bl_driver_edit set_variables - a driver reading its own property is a dependency cycle",
    "expressionEmpty": "bl_driver_edit expression",
    "expressionSyntax": "bl_driver_edit expression",
    "expressionUnknownName": "bl_driver_edit expression or add_variables",
    "pythonExpressionBlocked": "turn on Auto Run Python Scripts, or bl_driver_edit a simple expression",
    "markedInvalid": "bl_driver_edit recheck",
}

DRIVER_DIAGNOSE_PARAMS = ("object", "name", "onlyProblems", "listLimit")


def op_driver_diagnose(params):
    """Find every driver in the file (or on one object, its data, its shape keys and its materials) that does not
    evaluate, and say why: the driven path gone, a variable with no target, a target path or bone gone, an invalid
    variable name, a driver reading itself, an expression that does not parse or names something no variable is, a
    Python expression the file may not run. Read-only.

    2026-12-02: pythonExpressionBlocked follows Blender's own rule, measured on 3.6-5.3: with Auto Run Python Scripts
    off a non-simple expression still runs when it uses only variables, driver-namespace names and a few builtins
    (sum, min, max, len, round ...) without attributes, lambdas or comprehensions - loaded file or not. It was raised
    for every non-simple expression, so a working namespace call read as blocked. The option in force is read from
    bpy.app.autoexec on 5.3 (autoRunReadFrom says where)."""
    tail = "NOTHING was measured."
    reject_unknown(params, DRIVER_DIAGNOSE_PARAMS, "driver_diagnose")
    name = take(params, "object", "name", default=None, kind=str)
    obj = get_object(name) if name is not None else None
    only = take_bool(params, "onlyProblems", default=False)
    limit = _limit(params, tail)
    ns = _namespace()
    autoexec, autoexec_from = _autoexec_in_force()
    holders = _holders(obj)
    rows, counts, total, bad = [], {}, 0, 0
    dg = bpy.context.evaluated_depsgraph_get()
    for kind, idb in holders:
        ad = getattr(idb, "animation_data", None)
        for fc in (ad.drivers if ad is not None else ()):
            total += 1
            probs = _diagnose(idb, fc, ns, autoexec)
            if probs:
                bad += 1
            for p, _d in probs:
                counts[p] = counts.get(p, 0) + 1
            if only and not probs:
                continue
            try:
                now = idb.evaluated_get(dg).path_resolve(fc.data_path)
                now = [_r(x) for x in now] if hasattr(now, "__len__") else _r(now)
                if isinstance(now, list) and 0 <= fc.array_index < len(now):
                    now = now[fc.array_index]
            except (ValueError, AttributeError, TypeError):
                now = None
            if len(rows) < limit:
                rows.append({"owner": idb.name, "ownerKind": kind, "dataPath": fc.data_path, "index": fc.array_index,
                             "type": fc.driver.type, "expression": fc.driver.expression,
                             "variables": [v.name for v in fc.driver.variables], "isValid": bool(fc.driver.is_valid),
                             "valueNow": now,
                             "problems": [{"problem": p, "detail": d, "fix": _DRIVER_FIX[p]} for p, d in probs]})
    if obj is not None and total == 0:
        raise MifOpError("'%s', its data, its shape keys and its materials carry no driver - nothing to diagnose. %s"
                         % (obj.name, tail))
    return {"scope": obj.name if obj is not None else "file", "idsScanned": len(holders), "driversChecked": total,
            "driversWithProblems": bad, "byProblem": counts, "drivers": rows,
            "autoRunPythonScripts": autoexec, "autoRunReadFrom": autoexec_from, "clean": bad == 0}


# --------------------------------------------------------------------------------------------------- driver edit

DRIVER_EDIT_PARAMS = ("object", "name", "dataPath", "path", "index", "expression", "driverType", "addVariables",
                      "removeVariables", "renameVariables", "setVariables", "recheck", "curve", "mapRange")
_SET_VAR_KEYS = {"name", "object", "dataPath", "bone", "transformType", "rotationMode", "space"}


def _snap_vars(drv):
    out = []
    for v in drv.variables:
        out.append({"name": v.name, "type": v.type,
                    "targets": [{"id": t.id, "data_path": t.data_path, "bone_target": t.bone_target,
                                 "transform_type": t.transform_type, "transform_space": t.transform_space,
                                 "rotation_mode": t.rotation_mode} for t in v.targets]})
    return out


def _restore_vars(drv, snap):
    for v in list(drv.variables):
        drv.variables.remove(v)
    for s in snap:
        v = drv.variables.new()
        v.name, v.type = s["name"], s["type"]
        for t, st in zip(v.targets, s["targets"]):
            for k, val in st.items():
                try:
                    setattr(t, k, val)
                except (TypeError, AttributeError, ValueError):
                    pass


def _var_row(v):
    rows = []
    for t in _var_targets(v):
        rows.append({"target": t.id.name if t.id is not None else None,
                     "dataPath": t.data_path if v.type == "SINGLE_PROP" else None,
                     "bone": (t.bone_target or None) if v.type != "SINGLE_PROP" else None,
                     "transformType": t.transform_type if v.type == "TRANSFORMS" else None})
    return {"name": v.name, "type": v.type, "nameValid": bool(getattr(v, "is_name_valid", True)), "targets": rows}


def _rename_in(expr, mapping):
    """The expression with each whole NAME token renamed - attributes after a dot are left alone."""
    out, prev = [], None
    for tok in tokenize.generate_tokens(io.StringIO(expr).readline):
        if tok.type == tokenize.NAME and tok.string in mapping and not (prev is not None and prev.string == "."):
            tok = tok._replace(string=mapping[tok.string])
        out.append(tok)
        if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER):
            prev = tok
    return tokenize.untokenize(out).strip()


def _value_of(idb, path, index, dg=None):
    try:
        holder = idb.evaluated_get(dg) if dg is not None else idb
        v = holder.path_resolve(path)
    except (ValueError, AttributeError, TypeError):
        return None
    if hasattr(v, "__len__"):
        v = list(v)
        return _r(v[index]) if index is not None and 0 <= index < len(v) else [_r(x) for x in v]
    return _r(v)


def op_driver_edit(params):
    """Edit an existing driver in place - its expression and type, variables added, removed, renamed (the expression
    follows a rename) or re-pointed at another object, path or bone - every name checked before the first write, then
    the driver re-checked and its driven value read back through the depsgraph. recheck alone clears Blender's stale
    invalid flag and re-evaluates."""
    tail = "NOTHING was changed."
    reject_unknown(params, DRIVER_EDIT_PARAMS, "driver_edit")
    from .ops_anim import _driver_owner, _driver_target, _driver_var_spec   # noqa: PLC0415 - add_driver's own rules
    obj = get_object(take(params, "object", "name", required=True, kind=str))
    require_editable(obj, "edit a driver of")
    path = take(params, "dataPath", "path", default=None, kind=str)
    if not path:
        raise MifOpError("dataPath is required - the driven property. %s" % tail)
    index = take_int(params, "index", default=None)
    owner, dpath, where = _driver_owner(obj, path, tail)
    fc = _driver_target(owner, dpath, index)
    if fc is None:
        raise MifOpError("no driver on '%s' for '%s'%s - bl_driver_diagnose lists them, bl_add_driver makes one. %s"
                         % (obj.name, path, "" if index is None else "[%d]" % index, tail))
    drv = fc.driver
    expression = take(params, "expression", default=None, kind=str)
    dtype = take(params, "driverType", default=None, kind=str)
    if dtype is not None:
        dtype = dtype.upper()
        if dtype not in ("SCRIPTED", "SUM", "AVERAGE", "MIN", "MAX"):
            raise MifOpError("driverType must be SCRIPTED, SUM, AVERAGE, MIN or MAX, got %r. %s" % (dtype, tail))
    final_type = dtype or drv.type
    if expression is not None and final_type != "SCRIPTED":
        raise MifOpError("an expression is read only by a SCRIPTED driver; this one is %s. %s" % (final_type, tail))
    recheck = take_bool(params, "recheck", default=False)
    # THE RESPONSE CURVE (EXTENDED 2026-11-29): add_driver's curve / mapRange, now on a driver that exists - its rules
    from .ops_anim import _driver_curve_spec, _three   # noqa: PLC0415
    try:
        curve_pts, curve_ex = _driver_curve_spec(params)
    except MifOpError as exc:
        raise MifOpError(str(exc).replace("NOTHING was added.", tail))
    names = [v.name for v in drv.variables]

    removes = params.get("removeVariables") or []
    if not isinstance(removes, list) or any(not isinstance(n, str) for n in removes):
        raise MifOpError("removeVariables is a list of variable names. %s" % tail)
    gone = [n for n in removes if n not in names]
    if gone:
        raise MifOpError("the driver has no variable(s) %s (it has %s). %s" % (gone, names, tail))
    names = [n for n in names if n not in removes]

    renames = params.get("renameVariables") or {}
    if not isinstance(renames, dict):
        raise MifOpError("renameVariables is {old: new}. %s" % tail)
    for old, new in renames.items():
        if old not in names:
            raise MifOpError("renameVariables: no variable '%s' (it has %s). %s" % (old, names, tail))
        if not _valid_var_name(new):
            raise MifOpError("renameVariables: %r is not a name Blender evaluates - a Python identifier, not a keyword, "
                             "not starting with '_' or a digit. %s" % (new, tail))
    names = [renames.get(n, n) for n in names]

    sets = params.get("setVariables") or []
    if not isinstance(sets, list):
        raise MifOpError("setVariables is a list of {name, object, dataPath, bone, transformType, rotationMode, space}. "
                         "%s" % tail)
    by_name = {renames.get(v.name, v.name): v for v in drv.variables if v.name not in removes}
    for i, s in enumerate(sets):
        if not isinstance(s, dict) or set(s) - _SET_VAR_KEYS or not s.get("name"):
            raise MifOpError("setVariables[%d] is {name, %s}; got %r. %s"
                             % (i, ", ".join(sorted(_SET_VAR_KEYS - {"name"})), s, tail))
        v = by_name.get(s["name"])
        if v is None:
            raise MifOpError("setVariables[%d]: no variable '%s' (after renames it has %s). %s"
                             % (i, s["name"], names, tail))
        tob = None
        if s.get("object") is not None:
            tob = bpy.data.objects.get(str(s["object"]))
            if tob is None:
                raise MifOpError("setVariables[%d].object: no object '%s' - a variable reading nothing evaluates to "
                                 "zero. %s" % (i, s["object"], tail))
        tid = tob or (v.targets[0].id if v.targets else None)
        if s.get("dataPath") is not None:
            if v.type != "SINGLE_PROP":
                raise MifOpError("setVariables[%d].dataPath is for a SINGLE_PROP variable; '%s' is %s. %s"
                                 % (i, v.name, v.type, tail))
            try:
                tid.path_resolve(str(s["dataPath"]))
            except (ValueError, AttributeError, TypeError):
                raise MifOpError("setVariables[%d].dataPath '%s' does not resolve on %s. %s"
                                 % (i, s["dataPath"], getattr(tid, "name", "no target"), tail))
        for k in ("bone", "transformType", "rotationMode", "space"):
            if s.get(k) is not None and v.type == "SINGLE_PROP":
                raise MifOpError("setVariables[%d].%s is for a TRANSFORMS, LOC_DIFF or ROTATION_DIFF variable. %s"
                                 % (i, k, tail))
        if s.get("bone") is not None:
            bones = getattr(getattr(tid, "data", None), "bones", None)
            if bones is None or bones.get(str(s["bone"])) is None:
                raise MifOpError("setVariables[%d].bone '%s' is not a bone of %s. %s"
                                 % (i, s["bone"], getattr(tid, "name", "no target"), tail))
        if s.get("transformType") is not None:
            from .ops_anim import _TRANSFORM_TYPES   # noqa: PLC0415
            if str(s["transformType"]).upper() not in _TRANSFORM_TYPES:
                raise MifOpError("setVariables[%d].transformType must be one of %s. %s"
                                 % (i, ", ".join(_TRANSFORM_TYPES), tail))
        if s.get("space") is not None and str(s["space"]).upper() not in ("WORLD_SPACE", "TRANSFORM_SPACE",
                                                                          "LOCAL_SPACE"):
            raise MifOpError("setVariables[%d].space must be WORLD_SPACE, TRANSFORM_SPACE or LOCAL_SPACE. %s" % (i, tail))
        if s.get("rotationMode") is not None:
            modes = [e.identifier for e in bpy.types.DriverTarget.bl_rna.properties["rotation_mode"].enum_items]
            if str(s["rotationMode"]).upper() not in modes:
                raise MifOpError("setVariables[%d].rotationMode must be one of %s. %s" % (i, ", ".join(modes), tail))

    adds = params.get("addVariables") or []
    if not isinstance(adds, list):
        raise MifOpError("addVariables is a list of {name, object, dataPath, type, ...} as bl_add_driver takes. %s" % tail)
    add_plan = []
    for i, a in enumerate(adds):
        if not isinstance(a, dict):
            raise MifOpError("addVariables[%d] must be an object, got %r. %s" % (i, a, tail))
        try:
            spec = _driver_var_spec(a, i)
        except MifOpError as exc:
            raise MifOpError(str(exc).replace("NOTHING was added.", tail))
        vname = str(a.get("name") or "var")
        if not _valid_var_name(vname):
            raise MifOpError("addVariables[%d].name %r is not a name Blender evaluates. %s" % (i, vname, tail))
        vob = None
        if spec["type"] == "SINGLE_PROP":
            if a.get("object") is None:
                raise MifOpError("addVariables[%d] needs object - a variable reading nothing evaluates to zero. %s"
                                 % (i, tail))
            vob = bpy.data.objects.get(str(a["object"]))
            if vob is None:
                raise MifOpError("addVariables[%d].object: no object '%s'. %s" % (i, a["object"], tail))
            try:
                vob.path_resolve(str(a.get("dataPath") or "location"))
            except (ValueError, AttributeError, TypeError):
                raise MifOpError("addVariables[%d].dataPath '%s' does not resolve on '%s'. %s"
                                 % (i, a.get("dataPath") or "location", vob.name, tail))
        add_plan.append((vname, vob, str(a.get("dataPath") or "location"), spec))
        names.append(vname)
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise MifOpError("after the edit two variables would share the name(s) %s. %s" % (dup, tail))

    expr_before = drv.expression
    new_expr = expression
    if new_expr is None and renames and final_type == "SCRIPTED" and expr_before.strip():
        try:
            new_expr = _rename_in(expr_before, renames)
        except (tokenize.TokenError, IndentationError):
            new_expr = None
    final_expr = new_expr if new_expr is not None else expr_before
    if final_type == "SCRIPTED":
        if not final_expr.strip():
            raise MifOpError("a SCRIPTED driver needs an expression. %s" % tail)
        used, err = _expr_names(final_expr)
        if err:
            raise MifOpError("expression %r does not parse (%s). %s" % (final_expr, err, tail))
        unknown = sorted(used - set(names) - _namespace())
        if unknown:
            raise MifOpError("expression %r reads %s, which is no variable of the driver (%s) and nothing Blender's "
                             "driver namespace holds - it would evaluate to an error. %s"
                             % (final_expr, ", ".join(unknown), ", ".join(names) or "none", tail))
    if not (expression is not None or dtype or removes or renames or sets or adds or recheck or curve_pts):
        raise MifOpError("nothing to edit: pass expression, driverType, addVariables, removeVariables, renameVariables, "
                         "setVariables, curve, mapRange or recheck. %s" % tail)

    before = {"expression": expr_before, "driverType": drv.type, "variables": [_var_row(v) for v in drv.variables],
              "isValid": bool(drv.is_valid)}
    value_before = _value_of(owner, dpath, index)
    snap, type_before = _snap_vars(drv), drv.type
    for v in list(drv.variables):
        if v.name in removes:
            drv.variables.remove(v)
    for v in drv.variables:
        if v.name in renames:
            v.name = renames[v.name]
    for s in sets:
        v = drv.variables[s["name"]]
        ts = _var_targets(v)
        if s.get("object") is not None:
            ts[0].id = bpy.data.objects[str(s["object"])]
        if s.get("dataPath") is not None:
            ts[0].data_path = str(s["dataPath"])
        if s.get("bone") is not None:
            ts[0].bone_target = str(s["bone"])
        if s.get("transformType") is not None:
            ts[0].transform_type = str(s["transformType"]).upper()
        if s.get("rotationMode") is not None:
            ts[0].rotation_mode = str(s["rotationMode"]).upper()
        if s.get("space") is not None:
            ts[0].transform_space = str(s["space"]).upper()
    for vname, vob, vpath, spec in add_plan:
        var = drv.variables.new()
        var.name = vname
        var.type = spec["type"]
        if spec["type"] == "SINGLE_PROP":
            var.targets[0].id = vob
            var.targets[0].data_path = vpath
        else:
            for t, (tob, bone, space) in zip(var.targets, spec["targets"]):
                t.id = tob
                if bone:
                    t.bone_target = bone
                t.transform_space = space
            if spec["type"] == "TRANSFORMS":
                var.targets[0].transform_type = spec["transformType"]
                var.targets[0].rotation_mode = spec["rotationMode"]
    if dtype:
        drv.type = dtype
    if final_type == "SCRIPTED" and final_expr != drv.expression:
        drv.expression = final_expr
    # THE PYTHON GATE add_driver keeps: an expression Blender cannot evaluate itself runs as Python. Refused with the
    # driver put back exactly as it was.
    # AND A PYTHON EXPRESSION THE FILE WILL NOT RUN is refused too: with Auto Run Python Scripts off Blender skips it, so
    # the edit would leave a driver that never evaluates.
    # (2026-12-02) "would never evaluate" is Blender's secure test, not "not simple": a namespace function or sum() of
    # the variables runs with the option off, so only what that test refuses is refused here.
    if drv.type == "SCRIPTED" and getattr(drv, "is_simple_expression", True) is False:
        autoexec = _autoexec_in_force()[0]
        why = None
        if not _python_allowed():
            from .ops_scene import RUN_PYTHON_HELP   # noqa: PLC0415
            why = "it would run as Python, and Allow run_python is off. %s" % RUN_PYTHON_HELP
        elif not autoexec:
            blocked = _blocked_without_autoexec(drv.expression, [v.name for v in drv.variables],
                                                bool(getattr(drv, "use_self", False)))
            if blocked:
                why = ("it would run as Python, Auto Run Python Scripts is off, and Blender's secure test refuses %s, "
                       "so Blender would never evaluate it." % blocked)
        if why:
            drv.expression = expr_before
            drv.type = type_before
            _restore_vars(drv, snap)
            raise MifOpError("expression %r is not one Blender evaluates by itself: %s Use arithmetic on the variables "
                             "(var * 2 + 1, min(a, b), sin(var)) or a SUM/AVERAGE/MIN/MAX driver. The driver was put "
                             "back as it was; NOTHING was changed." % (final_expr, why))
    curve_before = None
    if curve_pts is not None:
        curve_before = {"points": [[_r(k.co[0]), _r(k.co[1])] for k in fc.keyframe_points],
                        "modifiers": [m.type for m in fc.modifiers]}
        # add_driver's order: the Generator a driver curve carries overrides keys beside it, so it goes first, and the
        # keys already there go too (5.2.1 starts a driver curve with a point at (1, 1), which bends a map)
        for m in list(fc.modifiers):
            fc.modifiers.remove(m)
        while len(fc.keyframe_points):
            fc.keyframe_points.remove(fc.keyframe_points[0])
        for x, y, handle in curve_pts:
            kp = fc.keyframe_points.insert(x, y)
            kp.handle_left_type = kp.handle_right_type = handle
        fc.extrapolation = curve_ex
        fc.update()
    drv.is_valid = True     # clear the stale flag: Blender skips a driver once flagged until something re-arms it
    for v in drv.variables:
        for t in _var_targets(v):
            if t.id is not None:
                t.id.update_tag()
    owner.update_tag()
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    after_val = _value_of(owner, dpath, index, dg)
    valid = bool(drv.is_valid)
    return {"object": obj.name, "dataPath": dpath, "drivenOn": where, "index": index, "before": before,
            "after": {"expression": drv.expression, "driverType": drv.type,
                      "variables": [_var_row(v) for v in drv.variables]},
            "expressionRewritten": new_expr is not None and expression is None,
            # THE RESPONSE CURVE AT THREE INPUTS, read off the curve itself, when one was written
            "curve": ({"before": curve_before,
                       "points": [[_r(k.co[0]), _r(k.co[1])] for k in fc.keyframe_points],
                       "extrapolation": fc.extrapolation,
                       "evaluatedAt": {str(x): _r(fc.evaluate(x)) for x in _three(curve_pts)}}
                      if curve_pts is not None else None),
            "isValid": valid, "valueBefore": value_before, "valueAfterEvaluated": after_val,
            "evaluates": valid and after_val is not None}


# ------------------------------------------------------------------------------------------------ bulk key insert

ANIM_INSERT_KEYS_BULK_PARAMS = ("keys", "interpolation")
_ROW_KEYS = {"object", "dataPath", "index", "target", "frame", "frames", "value", "values", "interpolation"}


def op_anim_insert_keys_bulk(params):
    """Key many properties of many objects at many frames in one call: keys [{object, dataPath, index, target, frame |
    frames, value | values, interpolation}]. Every row is resolved and every value checked against its property before
    the first key is written; each curve is then read back at every frame it was keyed."""
    tail = "NOTHING was keyed."
    reject_unknown(params, ANIM_INSERT_KEYS_BULK_PARAMS, "anim_insert_keys_bulk")
    from .ops_anim import _bone_of_path, _ensure_curve, _fcurves, _leaf_prop, _resolve_target   # noqa: PLC0415
    from .ops_pose import _interp_ids   # noqa: PLC0415
    rows = params.get("keys")
    if not isinstance(rows, list) or not rows:
        raise MifOpError("keys is a non-empty list of {object, dataPath, frame | frames, value | values}. %s" % tail)
    interps = _interp_ids()
    g_interp = take(params, "interpolation", default=None, kind=str)
    if g_interp is not None and g_interp.upper() not in interps:
        raise MifOpError("interpolation must be one of %s, got %r. %s" % (", ".join(interps), g_interp, tail))
    plan, total = [], 0
    for i, r in enumerate(rows):
        where = "keys[%d]" % i
        if not isinstance(r, dict):
            raise MifOpError("%s must be an object, got %r. %s" % (where, r, tail))
        extra = set(r) - _ROW_KEYS
        if extra:
            raise MifOpError("%s has unknown key(s) %s (it takes %s). %s"
                             % (where, ", ".join(sorted(extra)), ", ".join(sorted(_ROW_KEYS)), tail))
        if not isinstance(r.get("object"), str) or not isinstance(r.get("dataPath"), str) or not r["dataPath"]:
            raise MifOpError("%s needs object and dataPath (strings). %s" % (where, tail))
        obj = bpy.data.objects.get(r["object"])
        if obj is None:
            raise MifOpError("%s: no object '%s'. %s" % (where, r["object"], tail))
        require_editable(obj, "key")
        try:
            holder, _why = _resolve_target(obj, r["dataPath"], r.get("target"))
            holder.path_resolve(r["dataPath"])
        except MifOpError as exc:
            raise MifOpError("%s: %s" % (where, exc))
        except (ValueError, AttributeError, TypeError):
            raise MifOpError("%s: '%s' does not resolve on '%s'. %s" % (where, r["dataPath"], holder.name, tail))
        _owner, prop = _leaf_prop(holder, r["dataPath"])
        if prop is not None and not prop.is_animatable:
            raise MifOpError("%s: '%s' is not animatable. %s" % (where, r["dataPath"], tail))
        if prop is not None and prop.type in ("ENUM", "STRING", "POINTER", "COLLECTION"):
            raise MifOpError("%s: '%s' is a %s property; key it with bl_set_keyframe. %s"
                             % (where, r["dataPath"], prop.type, tail))
        length = int(getattr(prop, "array_length", 0) or 0) if prop is not None else 0
        index = r.get("index")
        if index is not None:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < max(length, 1) or not length:
                raise MifOpError("%s: index %r is not an element of '%s' (%s). %s"
                                 % (where, index, r["dataPath"], "%d elements" % length if length else "not an array",
                                    tail))
        has_one, has_many = r.get("frame") is not None, r.get("frames") is not None
        if has_one == has_many or (r.get("value") is not None) != has_one or (r.get("values") is not None) != has_many:
            raise MifOpError("%s takes frame with value, or frames with values (equal lengths). %s" % (where, tail))
        frames = [r["frame"]] if has_one else r["frames"]
        values = [r["value"]] if has_one else r["values"]
        if not isinstance(frames, list) or not isinstance(values, list) or len(frames) != len(values) or not frames:
            raise MifOpError("%s: frames and values must be lists of the same, non-zero length. %s" % (where, tail))
        per = length if (length and index is None) else 1
        conv = []
        for j, (f, v) in enumerate(zip(frames, values)):
            f = finite_float(f, "%s.frames[%d]" % (where, j))
            if per > 1:
                if isinstance(v, str) or not isinstance(v, (list, tuple)) or len(v) != per:
                    raise MifOpError("%s: '%s' has %d elements; each value is a list of %d numbers (or pass index), got "
                                     "%r. %s" % (where, r["dataPath"], per, per, v, tail))
                vv = [finite_float(x, "%s.values[%d]" % (where, j)) for x in v]
            else:
                if isinstance(v, (list, tuple, str)) or v is None:
                    raise MifOpError("%s: each value is one number here, got %r. %s" % (where, v, tail))
                vv = [finite_float(v, "%s.values[%d]" % (where, j))]
            if prop is not None and prop.type == "INT" and any(not x.is_integer() for x in vv):
                raise MifOpError("%s: '%s' is an INT property; %r is not whole. %s" % (where, r["dataPath"], v, tail))
            conv.append((f, vv))
        ri = r.get("interpolation")
        if ri is not None and (not isinstance(ri, str) or ri.upper() not in interps):
            raise MifOpError("%s.interpolation must be one of %s. %s" % (where, ", ".join(interps), tail))
        idxs = [index] if index is not None else (list(range(length)) if length else [0])
        total += len(conv) * len(idxs)
        plan.append((obj, holder, r["dataPath"], idxs, conv, (ri or g_interp or "").upper() or None))
    if total > _KEY_CAP:
        raise MifOpError("%d keys in one call is over the %d a call takes - split it. %s" % (total, _KEY_CAP, tail))

    curves, created, written, worst = [], 0, 0, 0.0
    for obj, holder, path, idxs, conv, interp in plan:
        group = _bone_of_path(path) or ""
        for k, idx in enumerate(idxs):
            fc, made = _ensure_curve(holder, path, idx, group)
            created += bool(made)
            for f, vv in conv:
                kp = fast_key(fc.keyframe_points, f, vv[k] if len(vv) > 1 else vv[0])
                if interp:
                    kp.interpolation = interp
                written += 1
            fc.update()
            err = max(abs(fc.evaluate(f) - (vv[k] if len(vv) > 1 else vv[0])) for f, vv in conv)
            worst = max(worst, err)
            playing = any(c == fc for c in _fcurves(holder))
            curves.append({"object": obj.name, "holder": holder.name, "dataPath": path, "index": idx,
                           "keys": len(fc.keyframe_points), "created": bool(made), "playing": playing,
                           "frameRange": [_r(fc.range()[0], 4), _r(fc.range()[1], 4)], "maxReadbackError": _r(err)})
    bpy.context.view_layer.update()
    return {"keysWritten": written, "curvesTouched": len(curves), "curvesCreated": created,
            "maxReadbackError": _r(worst), "allPlaying": all(c["playing"] for c in curves), "curves": curves[:500]}


# ---------------------------------------------------------------------------------------------- action helpers

def _bags(act):
    """[(owner, fcurve, slot or None)] - every curve of an action with the collection that removes it (a channelbag on
    a slotted action, the action itself before) and the slot it belongs to."""
    out = []
    layers = list(getattr(act, "layers", ()))
    if layers:
        for layer in layers:
            for strip in getattr(layer, "strips", ()):
                for cb in getattr(strip, "channelbags", ()):
                    for fc in cb.fcurves:
                        out.append((cb, fc, getattr(cb, "slot", None)))
        return out
    if hasattr(act, "fcurves"):
        out = [(act, fc, None) for fc in act.fcurves]
    return out


def _action_from(params, tail):
    aname = take(params, "action", default=None, kind=str)
    oname = take(params, "object", "name", default=None, kind=str)
    if (aname is None) == (oname is None):
        raise MifOpError("pass action (a name) or object (its active action). %s" % tail)
    if aname is not None:
        act = bpy.data.actions.get(aname)
        if act is None:
            raise MifOpError("no action '%s' - bl_list_actions lists them. %s" % (aname, tail))
        return act
    obj = get_object(oname)
    ad = obj.animation_data
    if ad is None or ad.action is None:
        raise MifOpError("'%s' plays no action. %s" % (obj.name, tail))
    return ad.action


def _split_bezier(k0, k1, b):
    """The Bezier segment k0 -> k1 split at frame b (de Casteljau): (point, left handle, right handle, k0's new right
    handle, k1's new left handle)."""
    p0, p1 = tuple(k0.co), tuple(k0.handle_right)
    p2, p3 = tuple(k1.handle_left), tuple(k1.co)

    def lerp(a, c, u):
        return (a[0] + (c[0] - a[0]) * u, a[1] + (c[1] - a[1]) * u)

    lo, hi = 0.0, 1.0
    for _ in range(60):
        u = (lo + hi) / 2.0
        x = ((1 - u) ** 3) * p0[0] + 3 * ((1 - u) ** 2) * u * p1[0] + 3 * (1 - u) * u * u * p2[0] + u ** 3 * p3[0]
        if x < b:
            lo = u
        else:
            hi = u
    u = (lo + hi) / 2.0
    a01, a12, a23 = lerp(p0, p1, u), lerp(p1, p2, u), lerp(p2, p3, u)
    a012, a123 = lerp(a01, a12, u), lerp(a12, a23, u)
    return lerp(a012, a123, u), a012, a123, a01, a23


def _sample(fc, frames):
    return [fc.evaluate(f) for f in frames]


# ---------------------------------------------------------------------------------------------------- action trim

ANIM_ACTION_TRIM_PARAMS = ("action", "object", "name", "frameStart", "frameEnd", "keepBoundary", "shiftTo", "setRange")


def op_anim_action_trim(params):
    """Trim an action to a frame range: keys outside removed, a key put at each end where the curve passes (a Bezier
    split exactly, so the motion inside is kept), optionally shifted to start at a frame, and the action's manual
    range set. Every curve of every slot is trimmed; the motion inside is re-sampled to measure the change."""
    tail = "NOTHING was changed."
    reject_unknown(params, ANIM_ACTION_TRIM_PARAMS, "anim_action_trim")
    act = _action_from(params, tail)
    if getattr(act, "library", None) is not None:
        raise MifOpError("action '%s' is linked from another file. %s" % (act.name, tail))
    lo = take_float(params, "frameStart", required=True)
    hi = take_float(params, "frameEnd", required=True)
    if hi <= lo:
        raise MifOpError("frameEnd (%g) must be after frameStart (%g). %s" % (hi, lo, tail))
    keep = take_bool(params, "keepBoundary", default=True)
    shift_to = take_float(params, "shiftTo", default=None)
    set_range = take_bool(params, "setRange", default=True)
    eps = 1e-4
    bags = _bags(act)
    if not bags:
        raise MifOpError("action '%s' has no curves. %s" % (act.name, tail))
    outside = sum(1 for _o, fc, _s in bags for kp in fc.keyframe_points if kp.co[0] < lo - eps or kp.co[0] > hi + eps)
    if outside == 0 and shift_to is None:
        raise MifOpError("every key of '%s' is already inside %g-%g and no shiftTo was given - set its range with "
                         "bl_set_action frame_range. %s" % (act.name, lo, hi, tail))
    frames = sorted({lo, hi} | set(float(f) for f in range(int(math.ceil(lo)), int(math.floor(hi)) + 1)))
    before = {fc.as_pointer(): _sample(fc, frames) for _o, fc, _s in bags}
    keys_before = sum(len(fc.keyframe_points) for _o, fc, _s in bags)
    added, removed_curves, approx = 0, [], []
    for owner, fc, _slot in bags:
        kps = sorted(fc.keyframe_points, key=lambda k: k.co[0])
        if not kps:
            continue
        inside = [k for k in kps if lo - eps <= k.co[0] <= hi + eps]
        if keep:
            for k in (inside[0], inside[-1]) if inside else ():
                k.handle_left_type, k.handle_right_type = "FREE", "FREE"
            new_keys = 0
            for b in (lo, hi):
                # ONE BOUNDARY AT A TIME, re-reading the keys: when both ends cut one segment the second split is of
                # the half the first one left
                kps = sorted(fc.keyframe_points, key=lambda k: k.co[0])
                if any(abs(k.co[0] - b) <= eps for k in kps):
                    continue
                k0 = next((k for k in reversed(kps) if k.co[0] < b), None)
                k1 = next((k for k in kps if k.co[0] > b), None)
                if k0 is None or k1 is None:
                    continue
                interp = k0.interpolation
                if interp == "BEZIER":
                    x0, x1 = k0.co[0], k1.co[0]
                    pt, hl, hr, k0r, k1l = _split_bezier(k0, k1, b)
                    # HANDLES WRITTEN AFTER THE INSERT: Blender's own insert subdivides the segment and re-writes the
                    # neighbours' handles (measured on 3.6.23-5.2.1: a FREE left handle 7.667 -> 9.0), so one written
                    # before it is lost; the exact split is put on the three keys once they are all there
                    fast_key(fc.keyframe_points, b, pt[1])
                    for k in fc.keyframe_points:
                        x = k.co[0]
                        if abs(x - x0) <= eps or abs(x - x1) <= eps or abs(x - b) <= eps:
                            k.handle_left_type, k.handle_right_type = "FREE", "FREE"
                        if abs(x - x0) <= eps:
                            k.handle_right = k0r
                        elif abs(x - x1) <= eps:
                            k.handle_left = k1l
                        elif abs(x - b) <= eps:
                            k.interpolation = "BEZIER"
                            k.handle_left, k.handle_right = hl, hr
                else:
                    if interp not in ("LINEAR", "CONSTANT"):
                        approx.append(fc.data_path)
                    val = fc.evaluate(b)
                    kp = fast_key(fc.keyframe_points, b, val)
                    kp.interpolation = interp
                new_keys += 1
                added += 1
            if not inside and not new_keys:
                # every key on one side of the range: the curve holds one value across it - keep that value
                kp = fast_key(fc.keyframe_points, lo, fc.evaluate(lo))
                added += 1
        for kp in sorted(fc.keyframe_points, key=lambda k: -k.co[0]):
            if kp.co[0] < lo - eps or kp.co[0] > hi + eps:
                fc.keyframe_points.remove(kp, fast=True)
        fc.update()
        if not len(fc.keyframe_points):
            removed_curves.append(fc.data_path + "[%d]" % fc.array_index)
            owner.fcurves.remove(fc)
    offset = 0.0 if shift_to is None else shift_to - lo
    worst, worst_at = 0.0, None
    live = _bags(act)
    for _o, fc, _s in live:
        if offset:
            for kp in fc.keyframe_points:
                kp.co[0] += offset
                kp.handle_left[0] += offset
                kp.handle_right[0] += offset
            fc.update()
        old = before.get(fc.as_pointer())
        if old is None:
            continue
        new = _sample(fc, [f + offset for f in frames])
        d = max(abs(a - b) for a, b in zip(old, new))
        if d > worst:
            worst, worst_at = d, "%s[%d]" % (fc.data_path, fc.array_index)
    if set_range:
        act.use_frame_range = True
        act.frame_start, act.frame_end = lo + offset, hi + offset
    strips = []
    for o in bpy.data.objects:
        ad = o.animation_data
        for tr in (ad.nla_tracks if ad else ()):
            for s in tr.strips:
                if s.action == act:
                    strips.append({"object": o.name, "track": tr.name, "strip": s.name,
                                   "actionRange": [_r(s.action_frame_start, 4), _r(s.action_frame_end, 4)]})
    keys_after = sum(len(fc.keyframe_points) for _o, fc, _s in live)
    return {"action": act.name, "range": [lo, hi], "keysBefore": keys_before, "keysAfter": keys_after,
            "keysRemoved": keys_before + added - keys_after, "boundaryKeysAdded": added, "curvesRemoved": removed_curves,
            "shiftedBy": offset, "frameRange": [_r(act.frame_range[0], 4), _r(act.frame_range[1], 4)],
            "manualRange": bool(act.use_frame_range),
            # THE MOTION INSIDE, re-sampled at every whole frame and both ends against the curve before the trim
            "maxDeviation": _r(worst), "maxDeviationOn": worst_at,
            "approximatedOn": sorted(set(approx))[:50] or None,
            # A STRIP KEEPS ITS OWN ACTION RANGE: it plays the frames it held before the trim
            "nlaStripsUsing": strips}


# ----------------------------------------------------------------------------------------------------- anim audit

ANIM_AUDIT_PARAMS = ("action", "object", "name", "listLimit")
_ROT_PATHS = {"rotation_euler": ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"), "rotation_quaternion": ("QUATERNION",),
              "rotation_axis_angle": ("AXIS_ANGLE",)}


def _users():
    """{action pointer: [(id, slot or None, how)]} over every ID's active action and NLA strips."""
    out = {}
    for _kind, idb in _holders():
        ad = getattr(idb, "animation_data", None)
        if ad is None:
            continue
        if ad.action is not None:
            out.setdefault(ad.action.as_pointer(), []).append((idb, getattr(ad, "action_slot", None), "active"))
        for tr in ad.nla_tracks:
            for s in tr.strips:
                if s.action is not None:
                    out.setdefault(s.action.as_pointer(), []).append((idb, getattr(s, "action_slot", None),
                                                                      "NLA '%s'" % tr.name))
    return out


def _channel_problem(idb, fc):
    """None when the curve's path resolves on idb, else why not - a bone it names gone, a channel its rotation mode
    ignores, or the path itself."""
    path = fc.data_path
    try:
        val = idb.path_resolve(path)
    except (ValueError, AttributeError, TypeError):
        if path.startswith('pose.bones["') and getattr(idb, "pose", None) is not None:
            bone = path[len('pose.bones["'):].split('"]')[0]
            if idb.pose.bones.get(bone) is None:
                return "bone '%s' is not on '%s'" % (bone, idb.name)
        return "'%s' does not resolve on '%s'" % (path, idb.name)
    if hasattr(val, "__len__") and not isinstance(val, str) and fc.array_index >= len(val):
        return "index %d past the %d elements of '%s'" % (fc.array_index, len(val), path)
    leaf = path.rsplit(".", 1)[-1]
    if leaf in _ROT_PATHS:
        head = path.rsplit(".", 1)[0] if "." in path else ""
        try:
            holder = idb.path_resolve(head) if head else idb
        except (ValueError, AttributeError, TypeError):
            return None
        mode = getattr(holder, "rotation_mode", None)
        if mode is not None and mode not in _ROT_PATHS[leaf]:
            return "ignored: %s rotates by %s, not %s" % (getattr(holder, "name", idb.name), mode, leaf)
    return None


def op_anim_audit(params):
    """Audit actions - one, an object's (active and NLA), or every action in the file - for curves that animate nothing
    (a renamed bone, a path gone, a rotation channel the bone's mode ignores), keys between frames or doubled on one
    frame, euler flips past 180 degrees, values that are not finite, and actions the next save deletes. Read-only."""
    tail = "NOTHING was measured."
    reject_unknown(params, ANIM_AUDIT_PARAMS, "anim_audit")
    limit = _limit(params, tail)
    # the object first: a name that is not there is refused before the file's actions and users are read
    named = take(params, "object", "name", default=None, kind=str)
    obj = get_object(named) if named is not None and params.get("action") is None else None
    users = _users()
    if params.get("action") is not None:
        acts = [_action_from({"action": params["action"]}, tail)]
        if take(params, "object", "name", default=None) is not None:
            raise MifOpError("pass action or object, not both. %s" % tail)
    elif obj is not None:
        mine = {i.as_pointer() for _k, i in _holders(obj)}
        acts = [a for a in bpy.data.actions if any(u[0].as_pointer() in mine for u in users.get(a.as_pointer(), []))]
        if not acts:
            raise MifOpError("'%s', its data and its shape keys play no action. %s" % (obj.name, tail))
    else:
        acts = list(bpy.data.actions)
        if not acts:
            raise MifOpError("this file has no action to audit. %s" % tail)
    reports, totals = [], {}
    for act in acts:
        mine = users.get(act.as_pointer(), [])
        broken, ignored, subf, dup, flips, nonfin, empty = [], [], [], [], [], [], []
        unchecked = 0
        curves = _bags(act)
        for _o, fc, slot in curves:
            label = "%s[%d]" % (fc.data_path, fc.array_index)
            kps = sorted(fc.keyframe_points, key=lambda k: k.co[0])
            if not kps:
                empty.append(label)
            for k in kps:
                if abs(k.co[0] - round(k.co[0])) > 1e-3:
                    subf.append({"curve": label, "frame": _r(k.co[0], 4)})
                if not (math.isfinite(k.co[1]) and math.isfinite(k.co[0])):
                    nonfin.append({"curve": label, "frame": k.co[0]})
            for a, b in zip(kps, kps[1:]):
                if abs(b.co[0] - a.co[0]) < 1e-4:
                    dup.append({"curve": label, "frame": _r(a.co[0], 4)})
                if fc.data_path.endswith("rotation_euler") and abs(b.co[1] - a.co[1]) > math.pi:
                    flips.append({"curve": label, "from": _r(a.co[0], 4), "to": _r(b.co[0], 4),
                                  "stepDeg": _r(math.degrees(abs(b.co[1] - a.co[1])), 3)})
            who = [u for u in mine if slot is None or u[1] is None or u[1] == slot]
            if not who:
                unchecked += 1
                continue
            probs = [_channel_problem(u[0], fc) for u in who]
            if all(p is not None for p in probs):
                row = {"curve": label, "why": probs[0]}
                (ignored if probs[0].startswith("ignored") else broken).append(row)
        findings = []
        for issue, rows, fix in (
                ("channelsAnimateNothing", broken, "rename the bone or path back, or bl_copy_keyframes to_data_path"),
                ("channelsIgnoredByRotationMode", ignored, "bl_set_bone_pose rotation_mode, or key the mode's own channel"),
                ("keysBetweenFrames", subf, "bl_bake_to_keyframes step 1 re-keys on whole frames"),
                ("keysOnTheSameFrame", dup, "bl_clean_keyframes"),
                ("eulerFlips", flips, "bl_clean_keyframes euler_filter"),
                ("nonFiniteKeys", nonfin, "bl_delete_keyframe"),
                ("curvesWithoutKeys", empty, "bl_clean_keyframes channels")):
            if rows:
                findings.append(_finding(issue, len(rows), rows[:limit], fix))
                totals[issue] = totals.get(issue, 0) + len(rows)
        if act.users == 0 and not act.use_fake_user:
            findings.append(_finding("deletedOnNextSave", 1, [act.name], "bl_set_action fake_user"))
            totals["deletedOnNextSave"] = totals.get("deletedOnNextSave", 0) + 1
        slots = None
        if hasattr(act, "slots"):
            used = {u[1].as_pointer() for u in mine if u[1] is not None}
            slots = [{"slot": s.identifier, "users": sum(1 for u in mine if u[1] is not None and u[1] == s),
                      "unused": s.as_pointer() not in used} for s in act.slots]
        reports.append({"action": act.name, "curves": len(curves), "users": [("%s (%s)" % (u[0].name, u[2])) for u in mine],
                        "slots": slots, "curvesNotChecked": unchecked, "clean": not findings, "issues": findings})
    return {"actionsAudited": len(reports), "actionsWithIssues": sum(1 for r in reports if not r["clean"]),
            "byIssue": totals, "slotted": bpy.app.version >= (4, 4, 0), "actions": reports[:max(limit, 1) * 5],
            "clean": all(r["clean"] for r in reports)}


OPS = {
    "shape_key_delta_report": op_shape_key_delta_report,
    "driver_diagnose": op_driver_diagnose,
    "driver_edit": op_driver_edit,
    "anim_insert_keys_bulk": op_anim_insert_keys_bulk,
    "anim_action_trim": op_anim_action_trim,
    "anim_audit": op_anim_audit,
}
