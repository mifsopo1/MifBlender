"""The triangle, texture and LOD budget per target engine: the one table recipe_game_ready's target pass reads. Each row says which numbers are an engine's LIMIT and which are a DEFAULT
the caller can change.

WHO OWNS EACH NUMBER.
  - UEFN: the constants ops_handoff.py cites from Epic's pages (UEFN_LOD0_VERTEX_WARN, UEFN_TEXTURE_MAX, UEFN_MAX_UCX,
    UEFN_LOD_RATIOS) - read from there, never copied.
  - Roblox: the 20,000-triangle mesh limit is owned by the MCP server's mif_roblox/preflight.py (RULES["triangles"],
    cited to Roblox's mesh specifications page). The add-on cannot import the server, so it is mirrored here as
    ROBLOX_TRIANGLE_LIMIT and a dev test fails the moment the two differ.
  - Unreal, Unity, mobile: no engine limit is cited, so every number in their rows is a default. Unreal's LOD ratios
    are build_lod_chain's own default (ops_kit._DEFAULT_RATIOS).
A Unity row for the 16-bit index format's vertex limit is added only once Unity's own page is cited.
"""
from . import ops_handoff as _H

ROBLOX_TRIANGLE_LIMIT = 20000      # mirror of mif_roblox/preflight.py RULES["triangles"]["limit"]; a test holds them equal

TARGETS = ("unreal", "unity", "roblox", "uefn", "mobile")


def table():
    """{target: row}. Built on each call from the owners above, so a changed owner is read, not a stale copy."""
    from .ops_kit import _DEFAULT_RATIOS        # noqa: PLC0415 - build_lod_chain's own default, read where it lives
    lods = [round(r, 4) for r in _H.UEFN_LOD_RATIOS]
    return {
        "roblox": {"triangles": 10000, "trianglesIs": "default",
                   "limit": {"triangles": ROBLOX_TRIANGLE_LIMIT, "source": "Roblox mesh specifications, Geometry: "
                             "Budgets (mif_roblox/preflight.py)"},
                   "textureMax": 1024, "textureIs": "default", "lodRatios": [],
                   "lodsNote": "Roblox makes its own LODs; none are exported",
                   "check": "bl_roblox_preflight"},
        "uefn": {"triangles": 20000, "trianglesIs": "default",
                 "limit": {"lod0VerticesWarn": _H.UEFN_LOD0_VERTEX_WARN,
                           "singleLodVertices": _H.UEFN_SINGLE_LOD_VERTICES, "maxUcx": _H.UEFN_MAX_UCX,
                           "source": "Epic's UEFN pages (ops_handoff.py)"},
                 "textureMax": _H.UEFN_TEXTURE_MAX, "textureIs": "limit", "lodRatios": lods,
                 "check": "bl_uefn_check"},
        "unreal": {"triangles": 20000, "trianglesIs": "default", "limit": None, "textureMax": 2048,
                   "textureIs": "default", "lodRatios": list(_DEFAULT_RATIOS), "check": "mesh_quality gameReady"},
        "unity": {"triangles": 20000, "trianglesIs": "default", "limit": None, "textureMax": 2048,
                  "textureIs": "default", "lodRatios": lods, "check": "mesh_quality gameReady"},
        "mobile": {"triangles": 5000, "trianglesIs": "default", "limit": None, "textureMax": 1024,
                   "textureIs": "default", "lodRatios": lods, "check": "mesh_quality gameReady"},
    }


def hard_triangle_limit(target):
    lim = table()[target].get("limit") or {}
    return lim.get("triangles")
