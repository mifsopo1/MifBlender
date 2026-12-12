#!/usr/bin/env python3
"""Refuse to publish unless the pushed tag is a release of the default branch at the version the package says.

    python3 .github/release_check.py --tag v1.4.1 --branch origin/main [--repo .]

The publish workflow runs this in a job of its own, before the job that holds the publishing identity. It fails when:
  * the tag is not v<version>, where <version> is pyproject.toml's [project] version;
  * server.json names another version anywhere;
  * the tagged commit is not on the default branch (a tag pushed on a side branch, or on a commit that edits the
    workflow without being merged, publishes nothing).
Standard library only.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys


def pyproject_version(text):
    """The version in pyproject.toml's [project] table, or None."""
    section = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            section = s.strip("[] ")
            continue
        if section == "project":
            m = re.match(r'version\s*=\s*"([^"]+)"', s)
            if m:
                return m.group(1)
    return None


def server_versions(text):
    """Every "version" value in server.json, at any depth."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "version" and isinstance(v, str):
                    found.append(v)
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(json.loads(text))
    return found


ADDON_INIT = "src/mifblender_mcp/blender-addon/MifBlender/__init__.py"
PACKAGE_INIT = "src/mifblender_mcp/__init__.py"
PIN_FILES = ("README.md", "plugins/mifblender/README.md", "plugins/mifblender/skills/use-mifblender/SKILL.md",
             "src/mifblender_mcp/skills/use-mifblender/SKILL.md")
PLACEHOLDER_NOTES = "MifBlender %s.\n"   # build_blender_public.PLACEHOLDER_NOTES


def _read(repo, rel):
    try:
        with open(os.path.join(repo, rel), encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return None


def bl_info_version(text):
    """bl_info's "version" tuple as "x.y.z", or None."""
    m = re.search(r'"version"\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)', text or "")
    return ".".join(m.groups()) if m else None


def relative_links(markdown):
    """Every link or image target in markdown or HTML that is not an absolute URL or an in-page anchor."""
    found = re.findall(r'\]\(\s*<?([^)\s>]+)', markdown) + re.findall(r'(?:src|href)\s*=\s*"([^"]+)"', markdown)
    return sorted(set(u for u in found if not re.match(r"(?i)(https?:|mailto:|#)", u)))


def content_problems(version, repo="."):
    """What in the tree at `repo` says it is not the gated build of `version`, as a list (empty when it is)."""
    out = []
    raw = _read(repo, "MANIFEST.json")
    if raw is None:
        return ["MANIFEST.json is missing, so nothing says this tree is the one the build gated"]
    try:
        manifest = json.loads(raw)
    except ValueError as exc:
        return ["MANIFEST.json is not JSON: %s" % exc]
    if manifest.get("version") != version:
        out.append("MANIFEST.json is for version %r, not %s" % (manifest.get("version"), version))
    if manifest.get("sourceDirty") is not False:
        out.append("MANIFEST.json says the source was dirty (or does not say): sourceDirty=%r" % manifest.get("sourceDirty"))
    gates = manifest.get("gates")
    if not isinstance(gates, dict) or not gates:
        out.append("MANIFEST.json records no gates, so no gate is known to have passed")
    else:
        bad = sorted("%s=%s" % (k, v) for k, v in gates.items() if v != "passed")
        if bad:
            out.append("MANIFEST.json records gate(s) that did not pass: %s" % ", ".join(bad))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        out.append("MANIFEST.json lists no files")
    else:
        differ = []
        for rel, want in sorted(files.items()):
            try:
                with open(os.path.join(repo, rel), "rb") as fh:
                    got = hashlib.sha256(fh.read()).hexdigest()
            except OSError:
                got = None
            if got != want:
                differ.append(rel + (" (missing)" if got is None else ""))
        if differ:
            out.append("%d file(s) differ from MANIFEST.json: %s" % (len(differ), ", ".join(differ[:8])))
    addon = bl_info_version(_read(repo, ADDON_INIT))
    if addon != version:
        out.append("the add-on's bl_info version is %s, not %s" % (addon, version))
    m = re.search(r'__version__\s*=\s*"([^"]+)"', _read(repo, PACKAGE_INIT) or "")
    if not m or m.group(1) != version:
        out.append("%s's __version__ is %s, not %s" % (PACKAGE_INIT, m.group(1) if m else None, version))
    notes = _read(repo, "RELEASE_NOTES.md")
    if not (notes or "").strip() or notes == PLACEHOLDER_NOTES % version:
        out.append("RELEASE_NOTES.md is missing, empty or the build's placeholder")
    for rel in PIN_FILES:
        text = _read(repo, rel)
        if text is None:
            out.append("%s is missing" % rel)
            continue
        other = sorted(set(v for v in re.findall(r"mifblender-mcp==([0-9][0-9A-Za-z.]*)", text) if v.rstrip(".") != version))
        if other:
            out.append("%s's setup command names mifblender-mcp==%s, not %s" % (rel, ", ".join(other), version))
    rel_links = relative_links(_read(repo, "README.md") or "")
    if rel_links:
        out.append("README.md links relative path(s) PyPI cannot resolve: %s" % ", ".join(rel_links[:8]))
    return out


def problems(tag, branch, repo="."):
    out = []
    try:
        with open(os.path.join(repo, "pyproject.toml"), encoding="utf-8") as fh:
            version = pyproject_version(fh.read())
    except OSError as exc:
        return ["pyproject.toml could not be read: %s" % exc]
    if not version:
        return ["pyproject.toml has no [project] version"]
    if tag != "v" + version:
        out.append("the tag is %r and pyproject.toml's version is %s, so the tag must be v%s" % (tag, version, version))
    server = os.path.join(repo, "server.json")
    if os.path.isfile(server):
        try:
            with open(server, encoding="utf-8") as fh:
                other = sorted(set(v for v in server_versions(fh.read()) if v != version))
        except ValueError as exc:
            other = ["(unreadable: %s)" % exc]
        if other:
            out.append("server.json names version(s) %s beside pyproject's %s" % (", ".join(other), version))
    r = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "--quiet", tag + "^{commit}"],
                       capture_output=True, text=True)
    commit = r.stdout.strip()
    if r.returncode != 0 or not commit:
        out.append("the tag %r does not name a commit in this clone" % tag)
        return out
    r = subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", commit, branch], capture_output=True, text=True)
    if r.returncode == 1:
        out.append("the tagged commit %s is not on %s" % (commit[:12], branch))
    elif r.returncode != 0:
        out.append("git could not compare the tagged commit with %s: %s" % (branch, (r.stderr or "").strip()[:200]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--branch", required=True, help="the default branch as this clone names it, e.g. origin/main")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()
    found = problems(a.tag, a.branch, a.repo)
    for p in found:
        print("REFUSING TO PUBLISH - %s" % p)
    if not found:
        print("%s is a release of %s at the version the package says" % (a.tag, a.branch))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
