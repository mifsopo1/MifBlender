# MifBlender for Claude Code

Your AI assistant, working inside a running Blender. MifBlender gives Claude typed tools for modeling, materials and
UVs, rigging and animation, simulation, lighting and rendering. Every typed tool checks its parameters before it runs,
answers with what it reads back from the scene, and makes each change one Blender undo step. Blender 3.6 to 5.3, on
Windows and macOS. Free to use.

## What this plugin adds

- The `mifblender` MCP server: `mifblender-mcp` 1.5.3 from the Python Package Index, started with
  `uv run --locked` from this folder's `pyproject.toml` and `uv.lock`. It needs [uv](https://docs.astral.sh/uv/).
- The `use-mifblender` skill: how to check the connection and work with the tools.
- Seven skills, one per kind of work, each with that area's tools, the checks that prove a step worked, the traps
  the server knows for it, and the book chapter to read before the first step: `blender-modeling`,
  `blender-materials-and-baking`, `blender-rigging`, `blender-animation`, `blender-lighting-and-rendering`,
  `blender-physics` and `blender-export-and-hand-off`. They are generated from the server, so their tool names are
  the server's own. Claude opens one when the work calls for it; until then only its name and a line describe it.
- The Blender book, *AI Agents in Blender With MifBridge: A Field Manual*, as Markdown in `book/` (CC BY-NC-ND 4.0),
  so the skills can send Claude to the right chapter.

## Set up

1. Install the plugin:

   ```
   /plugin marketplace add mifsopo1/MifBlender
   /plugin install mifblender@mifblender
   ```

2. With Blender closed, install the Blender add-on of the same version: `uvx mifblender-mcp==1.5.3 setup --no-clients`
3. Quit Claude Code fully and start it again, open Blender, and ask Claude to call `bl_status`.

The full guide is the [repository README](https://github.com/mifsopo1/MifBlender#readme).

## What it runs and sends

The server runs on your computer. It talks to the MifBlender add-on in your Blender on `127.0.0.1` (port 8792 by
default), using a private token kept in `~/.mifbridge/blender_token`. The add-on listens on `127.0.0.1` only.

- **Download, hash-pinned:** the first time the server starts, uv downloads `mifblender-mcp` 1.5.3 and its
  dependencies from the Python Package Index (`pypi.org`, `files.pythonhosted.org`) into the plugin's data folder.
  `uv.lock` records the exact version and SHA-256 hash of every file, and `--locked` makes uv refuse any file whose
  hash differs. If uv finds no Python 3.10 or newer, it downloads one.
- **Python in Blender:** the `run_python` tool runs Python inside Blender. It can be switched off in the add-on's
  preferences (untick **Allow run_python**).
- **Generative tools:** the `bl_gen_*` tools send a prompt only to a ComfyUI that you run yourself, and do nothing without
  one. `MIF_GENERATIVE=off` switches them off.
- **Cloud 3D generation (optional pack):** sends a prompt to a provider only after you name one in
  `MIF_GEN3D_PROVIDERS` and supply your own key in a file.
- **Roblox tools (optional pack):** when you use them, they can upload an asset to `apis.roblox.com` with your own key,
  read from a file, and read a creator's public inventory from `inventory.roblox.com`.

Nothing else is sent from your computer.

## License

Free to use, including commercial work. The Blender add-on is MIT licensed; the server is under its own license, which is
not an open source license. See [LICENSE](LICENSE) and the repository's
[LICENSE.txt](https://github.com/mifsopo1/MifBlender/blob/main/LICENSE.txt).
