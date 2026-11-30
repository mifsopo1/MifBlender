# MifBlender for Claude Code

Your AI assistant, working inside a running Blender. MifBlender gives Claude 724 typed tools for modeling, materials and
UVs, rigging and animation, simulation, lighting and rendering. Every typed tool checks its parameters before it runs,
answers with what it reads back from the scene, and makes each change one Blender undo step. Blender 3.6 to 5.3, on
Windows and macOS. Free to use.

## What this plugin adds

- The `mifblender` MCP server, started as `uvx mifblender-mcp==1.5.1` (the package on the Python Package Index). It needs
  [uv](https://docs.astral.sh/uv/).
- The `use-mifblender` skill: how to check the connection and work with the tools.

## Set up

1. Install the plugin:

   ```
   /plugin marketplace add mifsopo1/MifBlender
   /plugin install mifblender@mifblender
   ```

2. With Blender closed, install the Blender add-on: `uvx mifblender-mcp setup --no-clients`
3. Quit Claude Code fully and start it again, open Blender, and ask Claude to call `bl_status`.

The full guide is the [repository README](https://github.com/mifsopo1/MifBlender#readme).

## What it runs and sends

The server runs on your computer and talks only to the MifBlender add-on in your Blender, on `127.0.0.1` (port 8792 by
default), using a private token kept in `~/.mifbridge/blender_token`. Neither the server nor the add-on makes any network
call of its own. `uvx` downloads the package from the Python Package Index the first time it starts. The `run_python` tool
runs Python inside Blender, and can be switched off in the add-on's preferences. The `bl_gen_*` tools send a prompt only to
a ComfyUI you run yourself, and do nothing without one.

Two optional tool packs, held back by default, can reach outside services, and only with your own key, read from a file:
cloud 3D generation sends a prompt to the provider you name in `MIF_GEN3D_PROVIDERS` (it sends nothing until you name
one), and the Roblox tools can call Roblox's web APIs (`apis.roblox.com`, `inventory.roblox.com`), for example to upload an
asset when you ask for one.
Nothing else leaves your computer.

## License

Free to use, including commercial work. The Blender add-on is MIT licensed; the server is under its own license, which is
not an open source license. See [LICENSE](LICENSE) and the repository's
[LICENSE.txt](https://github.com/mifsopo1/MifBlender/blob/main/LICENSE.txt).
