"""The Blender book's lookup: the sections of the shipped book that best match a query, as short excerpts.

WHY (2026-12-07). From 1.5.3 the add-on carries the Blender book as Markdown in MifBlender/book/, copied there by the
public build. An agent should read the chapter for a kind of work before its first step of that
kind - it is local and costs nothing - and should not have to ask the user first. ops_describe.op_book (the add-on op
`book`) and server.py bl_book (which falls back to the MCP package's copy when no Blender answers) both search with
this module.

WHERE THE DATA LIVES. The book/ folder is the one source: build_info.json lists the chapters in reading order and
manuscript/*.md holds them. Nothing is generated or shipped beside it: the index is built in memory on the first query
and rebuilt when a file's size or time changes.

HOW IT SCORES. No embeddings and no network. Each chapter is cut into sections at its Markdown headings (outside code
fences); a section is scored with BM25 over its words, its own heading's words counted three times. Words are lower-
cased and lightly stemmed (models/modelling/modeling -> model); a tool name like bl_add_modifier is indexed whole and
by its parts. The front matter that would match everything - the title page, the disclaimer and the contents page - is
left out.

WHAT IT REFUSES, LOUDLY. A missing or empty book, a query with no searchable word, a chapter that is not in the book,
and a query that matches nothing each raise BookError with the reason; a no-match names the nearest headings. An empty
result set is never returned as a success.

This module is plain Python with no bpy and no package-relative import, because the MCP server loads it by path.
"""
import difflib
import json
import math
import os
import re

OFF_ENV = "MIF_BOOK"                       # MIF_BOOK=off (or 0, false, no) turns the lookup off
OFF_VALUES = ("off", "0", "false", "no")
DEFAULT_MAX_CHARS = 6000                   # about 1,500 tokens of excerpt
MIN_MAX_CHARS = 500
MAX_MAX_CHARS = 40000
DEFAULT_LIMIT = 3
MAX_LIMIT = 8
HEADING_WEIGHT = 3
CHAPTER_PRIOR = 1.0                        # score x (1 + this x the share of query words in the chapter title)
# Front matter whose words are every chapter's words: searched, it would outrank the chapter it lists.
SKIP_FILES = ("00a_title_page.md", "00b_disclaimer.md", "00d_contents.md")
_K1, _B = 1.2, 0.75

_STOP = frozenset((
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at", "from", "as", "is", "are", "be",
    "it", "its", "this", "that", "these", "those", "do", "does", "how", "what", "when", "which", "who", "why", "i", "me",
    "my", "you", "your", "we", "can", "should", "will", "about", "into", "not", "no", "if", "then", "so", "but", "up",
    "want", "need", "make", "use", "using", "get"))
_WORD = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


class BookError(Exception):
    """A refusal with its reason; extra holds what helps the caller (nearest headings, the chapter list)."""

    def __init__(self, message, **extra):
        super().__init__(message)
        self.extra = extra


def off_by_env():
    """True when MIF_BOOK in this process's environment turns the lookup off."""
    return (os.environ.get(OFF_ENV) or "").strip().lower() in OFF_VALUES


def off_answer(by):
    """The answer while the lookup is off: an error, never an empty success, naming the switch that turned it off."""
    return {"ok": False, "off": True, "offBy": by,
            "error": ("the book lookup is off by setting (%s). Nothing was searched. Turn it on with the MifBlender "
                      "add-on preference 'Use the book' and by unsetting MIF_BOOK, or carry on without the book." % by)}


def _stem(w):
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes")):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiousz":
        w = w[:-1]                                   # modell -> model, rigg -> rig
    return w


def words(text):
    """The searchable words of text: lower-cased, stop words dropped, stemmed; a_b_c also gives a, b and c."""
    out = []
    for tok in _WORD.findall((text or "").lower()):
        parts = [tok] + (tok.split("_") if "_" in tok else [])
        for p in parts:
            if p and p not in _STOP and not p.isdigit():
                out.append(_stem(p))
    return out


def _chapter_key(fname):
    """(number or None, kind): 5 for 05_modeling.md, 'A' style appendices keep their number (90...)."""
    m = re.match(r"(\d+)", fname)
    return int(m.group(1)) if m else None


def _files(book_dir):
    info_path = os.path.join(book_dir, "build_info.json")
    listed = None
    try:
        with open(info_path, encoding="utf-8") as fh:
            info = json.load(fh)
        if isinstance(info, dict):
            listed = [f for f in (info.get("files") or []) if isinstance(f, str) and f.endswith(".md")]
    except (OSError, ValueError):
        info = {}
    man = os.path.join(book_dir, "manuscript")
    if not listed and os.path.isdir(man):
        listed = sorted(f for f in os.listdir(man) if f.endswith(".md"))
    files = [f for f in (listed or []) if f not in SKIP_FILES and os.path.isfile(os.path.join(man, f))]
    return files, (info if isinstance(info, dict) else {})


def _split(fname, text):
    """The sections of one chapter: [{title, heading, chapterTitle, line, body}]. A heading inside a code fence is
    text, not a heading."""
    lines = text.splitlines()
    chapter_title, sections, cur, fenced, trail = None, [], None, False, {}
    for n, line in enumerate(lines, 1):
        if _FENCE.match(line):
            fenced = not fenced
        m = None if fenced else _HEADING.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            if level == 1 and chapter_title is None:
                chapter_title = title
            trail = {k: v for k, v in trail.items() if k < level}
            trail[level] = title
            cur = {"title": title, "level": level, "line": n, "trail": [trail[k] for k in sorted(trail)], "body": []}
            sections.append(cur)
        elif cur is not None:
            cur["body"].append(line)
        elif line.strip():
            cur = {"title": None, "level": 0, "line": n, "trail": [], "body": [line]}
            sections.append(cur)
    chapter_title = chapter_title or os.path.splitext(fname)[0]
    out = []
    for s in sections:
        body = "\n".join(s["body"]).strip()
        if not body and s["level"] == 1:
            continue                                     # a chapter title with its first section straight after it
        trail = [t for t in s["trail"] if t != chapter_title] or ([s["title"]] if s["title"] else [])
        out.append({"chapterTitle": chapter_title, "section": " > ".join(trail) or chapter_title,
                    "title": s["title"] or chapter_title, "line": s["line"], "body": body})
    return chapter_title, out


_CACHE = {}


def _stamp(book_dir, files):
    man = os.path.join(book_dir, "manuscript")
    st = []
    for f in files:
        try:
            s = os.stat(os.path.join(man, f))
            st.append((f, s.st_size, int(s.st_mtime)))
        except OSError:
            st.append((f, None, None))
    return tuple(st)


def load(book_dir):
    """The index of the book at book_dir: {dir, info, chapters, sections, df, avgdl}. Raises BookError when the folder
    is missing or holds no chapter to search."""
    if not book_dir or not os.path.isdir(book_dir):
        raise BookError("the book folder %s is missing - this install does not carry the book (MifBlender 1.5.3 and "
                        "later ship it as MifBlender/book/; reinstall the add-on from the release zip)" % (book_dir,))
    files, info = _files(book_dir)
    if not files:
        raise BookError("the book folder %s holds no chapter (no manuscript/*.md) - an empty book is not searched"
                        % book_dir)
    key = os.path.realpath(book_dir)
    stamp = _stamp(book_dir, files)
    hit = _CACHE.get(key)
    if hit and hit["stamp"] == stamp:
        return hit
    chapters, sections = [], []
    for f in files:
        with open(os.path.join(book_dir, "manuscript", f), encoding="utf-8", errors="replace") as fh:
            title, secs = _split(f, fh.read())
        chapters.append({"number": _chapter_key(f), "title": title, "path": "manuscript/" + f})
        for s in secs:
            tf = {}
            for w in words(s["body"]) + words(s["chapterTitle"]) + words(s["title"]) * HEADING_WEIGHT:
                tf[w] = tf.get(w, 0) + 1
            s.update(path="manuscript/" + f, number=_chapter_key(f), tf=tf, dl=sum(tf.values()),
                     chapterWords=frozenset(words(s["chapterTitle"])))
            sections.append(s)
    if not sections:
        raise BookError("the book at %s has chapters but no text to search" % book_dir)
    df = {}
    for s in sections:
        for w in s["tf"]:
            df[w] = df.get(w, 0) + 1
    idx = {"dir": book_dir, "stamp": stamp, "info": info, "chapters": chapters, "sections": sections, "df": df,
           "avgdl": sum(s["dl"] for s in sections) / float(len(sections))}
    _CACHE[key] = idx
    return idx


def _pick_chapter(idx, chapter):
    """The chapter entries a chapter argument names: a number (5, '05', 'chapter 5') or words of its title."""
    if chapter is None or (isinstance(chapter, str) and not chapter.strip()):
        return None
    chs = idx["chapters"]
    if isinstance(chapter, bool):
        raise BookError("chapter is a number or words of a chapter's title, not a boolean", chapters=_chapter_rows(chs))
    m = re.fullmatch(r"\s*(?:chapter\s*)?(\d+)\s*", str(chapter), re.I)
    if isinstance(chapter, (int, float)) or m:
        n = int(chapter) if isinstance(chapter, (int, float)) else int(m.group(1))
        got = [c for c in chs if c["number"] == n]
    else:
        want = set(words(str(chapter)))
        got = [c for c in chs if want and want <= set(words(c["title"] + " " + c["path"]))]
    if not got:
        raise BookError("the book has no chapter %r" % (chapter,), chapters=_chapter_rows(chs))
    return {c["path"] for c in got}


def _chapter_rows(chs):
    return ["%s (%s)" % (c["title"], c["path"]) for c in chs]


def _paragraphs(body):
    """Blank-line paragraphs; a fenced code block stays one paragraph."""
    paras, cur, fenced = [], [], False
    for line in body.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        if not line.strip() and not fenced:
            if cur:
                paras.append("\n".join(cur))
                cur = []
        else:
            cur.append(line)
    if cur:
        paras.append("\n".join(cur))
    return paras


def _cut(text, budget):
    if len(text) <= budget:
        return text
    cut = text[:max(0, budget - 6)]
    sp = cut.rfind(" ")
    return (cut[:sp] if sp > budget // 2 else cut).rstrip() + " [...]"


def _excerpt(body, qwords, budget):
    """The section's opening paragraph and those with the most query words, in book order, within budget characters.
    Returns (text, truncated)."""
    paras = _paragraphs(body)
    if not paras:
        return "", False
    whole = "\n\n".join(paras)
    if len(whole) <= budget:
        return whole, False
    q = set(qwords)
    ranked = sorted(range(len(paras)), key=lambda i: (-(i == 0) * 1000 - len(q & set(words(paras[i]))), i))
    chosen, used = [], 0
    for i in ranked:
        need = len(paras[i]) + 2
        if used + need <= budget:
            chosen.append(i)
            used += need
    if not chosen:
        return _cut(paras[ranked[0]], budget), True
    chosen.sort()
    parts, prev = [], -1
    for i in chosen:
        if i != prev + 1:
            parts.append("[...]")
        parts.append(paras[i])
        prev = i
    if prev != len(paras) - 1:
        parts.append("[...]")
    return _cut("\n\n".join(parts), budget), True


def _nearest(idx, query, paths=None):
    heads = ["%s > %s" % (s["chapterTitle"], s["section"]) for s in idx["sections"]
             if paths is None or s["path"] in paths]
    near = difflib.get_close_matches(query, heads, n=5, cutoff=0.0)
    return near


def search(book_dir, query, chapter=None, max_chars=None, limit=None):
    """The best-matching sections of the book at book_dir for query, as {ok, results, more, ...}. Raises BookError on
    every case that would otherwise be an empty success (see the module docstring)."""
    if not isinstance(query, str) or not query.strip():
        raise BookError("query is required: a topic or a few words, e.g. 'booleans and bevels' or 'bake a normal map'")
    if max_chars is None:
        max_chars = DEFAULT_MAX_CHARS
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or not MIN_MAX_CHARS <= max_chars <= MAX_MAX_CHARS:
        raise BookError("maxChars must be a whole number from %d to %d (default %d, about 1,500 tokens), got %r"
                        % (MIN_MAX_CHARS, MAX_MAX_CHARS, DEFAULT_MAX_CHARS, max_chars))
    if limit is None:
        limit = DEFAULT_LIMIT
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise BookError("limit must be a whole number from 1 to %d (default %d), got %r" % (MAX_LIMIT, DEFAULT_LIMIT, limit))
    idx = load(book_dir)
    paths = _pick_chapter(idx, chapter)
    qwords = list(dict.fromkeys(words(query)))
    if not qwords:
        raise BookError("query %r has no word to search for (only short or common words) - name the thing: a tool, a "
                        "modifier, a node, a step" % query)
    n = float(len(idx["sections"]))
    scored = []
    for s in idx["sections"]:
        if paths is not None and s["path"] not in paths:
            continue
        score, hits = 0.0, 0
        for w in qwords:
            f = s["tf"].get(w)
            if not f:
                continue
            hits += 1
            dfw = idx["df"].get(w, 0)
            idf = math.log(1.0 + (n - dfw + 0.5) / (dfw + 0.5))
            score += idf * f * (_K1 + 1) / (f + _K1 * (1 - _B + _B * s["dl"] / idx["avgdl"]))
        if hits:
            # a section holding every query word outranks one that repeats a single word
            if len(qwords) > 1:
                score *= 1.0 + 0.5 * (hits - 1) / (len(qwords) - 1)
            # THE CHAPTER IS A PRIOR: a query that names a chapter's subject ('modeling', 'animation') belongs in that
            # chapter, even where another chapter has one section that says the word more often (measured on the
            # 1.5.3 book: 'Modeling' ranked a set-up section first, 'Animation' a rendering one, before this)
            in_title = sum(1 for w in qwords if w in s["chapterWords"])
            score *= 1.0 + CHAPTER_PRIOR * in_title / len(qwords)
            scored.append((score, s))
    if not scored:
        raise BookError("no section of the book matches %r%s - try other words for the same thing"
                        % (query, " in chapter %r" % (chapter,) if paths is not None else ""),
                        nearest=_nearest(idx, query, paths), chapters=_chapter_rows(idx["chapters"]))
    scored.sort(key=lambda t: (-t[0], t[1]["path"], t[1]["line"]))
    top, rest = scored[:limit], scored[limit:]
    results, left = [], max_chars
    for i, (score, s) in enumerate(top):
        share = left // (len(top) - i)
        # the best section may use more than an equal share; what a short section leaves rolls on to the next
        budget = max(share, min(left, (max_chars * 6) // 10)) if i == 0 else share
        text, truncated = _excerpt(s["body"], qwords, budget)
        left -= len(text)
        results.append({"chapter": s["chapterTitle"], "section": s["section"], "path": s["path"], "line": s["line"],
                        "score": round(score, 3), "excerpt": text, "truncated": truncated,
                        "sectionChars": len(s["body"])})
    out = {"ok": True, "query": query, "results": results,
           "chars": sum(len(r["excerpt"]) for r in results), "maxChars": max_chars,
           "matchedSections": len(scored),
           "book": {"addonVersion": idx["info"].get("addon_version"), "chapters": len(idx["chapters"]),
                    "sections": len(idx["sections"])}}
    if paths is not None:
        out["chapterFilter"] = sorted(paths)
    if rest:
        out["more"] = [{"chapter": s["chapterTitle"], "section": s["section"], "path": s["path"], "line": s["line"]}
                       for _sc, s in rest[:5]]
    if any(r["truncated"] for r in results):
        out["note"] = ("excerpts are cut to maxChars %d; read the whole section at book/<path> from its line, or call "
                       "again with a higher maxChars (up to %d) or a chapter" % (max_chars, MAX_MAX_CHARS))
    return out
