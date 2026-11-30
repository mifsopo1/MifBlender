# Copyright 2026 Mifsopo. All Rights Reserved.
"""Roblox Studio: will the UI hold its text once translated? Pseudo-localization measured, read only.

    rbx_loc_pseudo  every TextLabel, TextButton and TextBox under a root: its Text turned into pseudo-localized text
                    (accented letters, longer by an expansion share, bracketed so a cut end shows), measured with the
                    element's own font, size and width through rbx_text_measure (TextService), and compared with the
                    element's AbsoluteSize: what would overflow, and by how many pixels

German and Finnish run about 30-40% longer than English and Russian adds tall accents: a label that just fits in
English is the one a translation cuts. Nothing is written - the pseudo text is measured, never set. NEVER RAISE.
"""
import functools
import re
from typing import Any

from mif_roblox import values as V

__all__ = []

TEXT_CLASSES = ("TextLabel", "TextButton", "TextBox")
ACCENT = dict(zip("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
                  "àƀçđéƒĝĥíĵķĺɱñöþǫŕšţûṽŵẋýžÀƁÇĐÉƑĜĤÍĴĶĹṀÑÖÞǪŔŠŢÛṼŴẊÝŽ"))
KEEP = re.compile(r"(<[^>]*>|\{[^}]*\}|%[sd]|\\n)")     # rich-text tags, {placeholders}, %s, \n kept as they are
MAX_ELEMENTS = 300


def _T():
    from mif_roblox import tools as T
    return T


def _tool(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            out = fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - never raise
            out = {"ok": False, "error": "%s failed inside the bridge: %s: %s" % (fn.__name__, type(exc).__name__, exc)}
        _T()._post_verdict(fn.__name__, out)
        return out
    __all__.append(fn.__name__)
    return wrapper


def _no(error, **kw):
    return dict({"ok": False, "ran": False, "error": error}, **kw)


def pseudo(text, expansion=0.4):
    """The pseudo-localized form of text: letters accented, padded by expansion of the letters' count with '~', wrapped
    in [! !]; tags and placeholders untouched."""
    parts = KEEP.split(text or "")
    out, letters = [], 0
    for p in parts:
        if KEEP.fullmatch(p or "x") and p:
            out.append(p)
            continue
        out.append("".join(ACCENT.get(c, c) for c in p))
        letters += sum(1 for c in p if c.isalnum())
    pad = "~" * int(round(letters * expansion))
    return "[!" + "".join(out) + pad + "!]"


def _vec(v):
    if isinstance(v, dict) and isinstance(v.get("v"), list):
        return [float(x) for x in v["v"]]
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    if isinstance(v, dict) and "X" in v:
        return [float(v["X"]), float(v["Y"])]
    return None


def judge(el, measured):
    """'overflow'/'fits'/'scaled'/'unmeasured' and the pixels over, for one element and its measured [w, h]."""
    size = el.get("absoluteSize")
    if el.get("textScaled"):
        return "scaled", None
    if not measured or not size or size[0] <= 0 or size[1] <= 0:
        return "unmeasured", None
    w, h = measured
    if el.get("textWrapped"):
        over = h - size[1]
    else:
        over = max(w - size[0], h - size[1])
    return ("overflow" if over > 0.5 else "fits"), round(over, 1)


@_tool
def rbx_loc_pseudo(root: Any = "StarterGui", expansion: float = 0.4, limit: int = 300) -> dict:
    "Roblox Studio: will this game's UI hold its text once translated? For every TextLabel, TextButton and TextBox under root (default StarterGui; at most limit, 1-300) with non-empty Text, the text is pseudo-localized - letters accented (Roblox's fonts must carry them), longer by expansion (0-1, default 0.4: German and Finnish run 30-40% longer than English) with ~ padding, and bracketed [! !] so a cut end shows; rich-text tags, {placeholders}, %s and \\n are kept as they are - and measured through rbx_text_measure with the element's own Font (or FontFace when Font is Unknown), TextSize, and its AbsoluteSize.X as the wrap width when TextWrapped is true. Each element's result: overflow (the pseudo text is wider, or with wrapping taller, than the element's AbsoluteSize; over says by how many pixels), fits, scaled (TextScaled true: it shrinks to fit, so it never overflows but may become too small to read - listed for a look) or unmeasured (no size yet, or the measure failed, with why). overflow lists the ones that would be cut, worst first, each with path, text, pseudo, measured, absoluteSize and over. A UI read in edit mode has the sizes Studio lays it out at in the current viewport; rbx_device_sim sizes it to a phone first. Nothing is written: the pseudo text is measured, never set. ok false when any element overflows; a root with no text element fails."
    T = _T()
    if not isinstance(expansion, (int, float)) or isinstance(expansion, bool) or not 0 <= expansion <= 1:
        return _no("expansion is 0-1 (the share of extra length, 0.4 by default)")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_ELEMENTS:
        return _no("limit is 1-%d" % MAX_ELEMENTS)
    parts = V.split_path(root) if isinstance(root, str) else None
    if not parts:
        return _no("root is a path, such as StarterGui or StarterGui.ShopGui")
    els = []
    for cls in TEXT_CLASSES:
        page = 0
        while len(els) < limit:
            q = T._rbx("query", root=parts, className=cls, page=page, pageSize=500)
            if not q.get("ok"):
                return q
            els += [m["path"] for m in q.get("matches") or [] if isinstance(m.get("path"), list)
                    and m.get("className") == cls]
            if not q.get("more"):
                break
            page += 1
    els = els[:limit]
    if not els:
        return {"ok": False, "ran": True, "error": "no TextLabel, TextButton or TextBox under %s: nothing measured, "
                                                     "which is not a pass" % V.join_path(parts)}
    from mif_roblox import domain_geo as DG
    props = ["Text", "TextSize", "Font", "FontFace", "TextWrapped", "TextScaled", "AbsoluteSize"]
    rows, _r = DG._many([{"target": list(p)} for p in els], props=props)
    if rows is None:
        return {"ok": False, "ran": True, "error": "the text elements' properties could not be read (read_many)"}
    results, measured_n = [], 0
    for p, r in zip(els, rows):
        vals = r.get("values") or {} if isinstance(r, dict) else {}

        def val(k):
            v = vals.get(k)
            try:
                return V.decode(v) if isinstance(v, dict) and "$t" in v else v
            except Exception:  # noqa: BLE001 - an undecodable value reads as missing
                return None
        text = val("Text")
        if not isinstance(text, str) or not text.strip():
            continue
        el = {"path": V.join_path(p), "text": text[:200], "pseudo": pseudo(text, expansion)[:300],
              "textSize": val("TextSize"), "textWrapped": bool(val("TextWrapped")), "textScaled": bool(val("TextScaled")),
              "absoluteSize": _vec(vals.get("AbsoluteSize"))}
        font = val("Font")
        fname = str(font).rsplit(".", 1)[-1] if font is not None else None
        width = el["absoluteSize"][0] if el["textWrapped"] and el["absoluteSize"] else None
        measured, why = None, None
        if not el["textScaled"] and el["absoluteSize"] and el["textSize"]:
            kw = {"text": pseudo(text, expansion), "size": float(el["textSize"])}
            if width:
                kw["width"] = width
            ff = val("FontFace")
            if fname and fname != "Unknown":
                kw["legacy_font"] = fname
            elif isinstance(ff, dict) and ff.get("family"):
                kw["font"] = {k: ff[k] for k in ("family", "weight", "style") if ff.get(k) is not None}
            else:
                why = "the element's font could not be read"
            if why is None:
                m = T.rbx_text_measure(**kw)
                b = m.get("bounds") or m.get("size") or m.get("textBounds")
                measured = _vec(b) if b is not None else None
                if measured is None:
                    why = m.get("error") or "rbx_text_measure answered no size"
                else:
                    measured_n += 1
        state, over = judge(el, measured)
        el.update(state=state, measured=measured, over=over)
        if why and state == "unmeasured":
            el["why"] = why
        results.append(el)
    if not results:
        return {"ok": False, "ran": True, "elements": len(els),
                "error": "the %d text elements under %s hold no text: nothing measured" % (len(els), V.join_path(parts))}
    over = sorted([r for r in results if r["state"] == "overflow"], key=lambda r: -(r["over"] or 0))
    out = {"ok": not over, "ran": True, "root": V.join_path(parts), "expansion": expansion, "elements": len(results),
           "measured": measured_n, "overflow": over, "fits": sum(1 for r in results if r["state"] == "fits"),
           "scaled": [r["path"] for r in results if r["state"] == "scaled"],
           "unmeasured": [{"path": r["path"], "why": r.get("why")} for r in results if r["state"] == "unmeasured"],
           "sample": results[0]["pseudo"]}
    if over:
        out["error"] = "%d of %d text elements would overflow at +%d%%: %s" % (
            len(over), len(results), round(expansion * 100), ", ".join(r["path"] for r in over[:6]))
    return out
