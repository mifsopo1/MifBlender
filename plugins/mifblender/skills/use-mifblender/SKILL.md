---
name: use-mifblender
description: How to drive Blender through MifBlender's bl_ tools. Use when the user asks to model, shade, rig, animate, light, simulate or render something in Blender, or asks why the Blender tools are not answering.
---

# Using MifBlender

MifBlender's MCP server talks to the MifBlender add-on inside a running Blender, on 127.0.0.1 only.

## First run

1. The add-on must be installed in Blender. If `bl_status` fails, tell the user to close Blender and run
   `uvx mifblender-mcp==1.5.5 setup --no-clients` (it installs the add-on of this release and keeps the token the server reads).
   The plugin already connects Claude Code, so the client step is not needed.
2. After setup, the user must restart the AI app fully: quit it, not just close the window.
   MCP servers load only when the app starts.
3. In Blender, press N in the 3D viewport and open the MifBridge tab. It should say Listening.
4. Call `bl_status` first. It reports the Blender version and the add-on's state.

## Check which tools are answering

Every MifBlender tool name starts with `bl_`, except `find_tools`, `mif_call` and `run_python`.
If the only Blender tool on offer is a generic one, such as `execute_blender_code`, that is a different
Blender connector, not MifBlender. Say so instead of using it as if it were MifBlender.
If `mifblender` appears twice (once from this plugin, once from an earlier `claude mcp add`), the user can
remove the older entry with `claude mcp remove --scope user mifblender`.

## How to work

- Prefer the typed `bl_` tools over `run_python`. They check their parameters, refuse a bad key with the
  reason, and make each change one undo step. In the default lean mode, find them with `find_tools` and call
  them with `mif_call`. Use `run_python` only for what no typed tool covers.
- Read the result back before claiming success. Each tool answers with what it reads from the scene; compare
  that with what was asked. If it does not match, fix it or say so.
- When reviewing a render, look at close-ups as well as the full frame. Seams, gaps, intersections and
  stretched textures often show only up close.
- A call can be taken back with Ctrl+Z in Blender or the `undo` tool. Files written to disk are not undone.
- Batch the steps you already know. Several calls that do not wait on each other's answers (a run of modifiers,
  materials or transforms) go in one `bl_batch`: one round trip instead of one per step, and one undo step for all of
  them. It stops at the first failure and names what applied, failed and was skipped; read its `results` as you would
  each call's reply. A step whose input is an earlier step's answer stays a call of its own.

## Settings

The server reads these from the environment Claude Code starts in: `MIF_BLENDER_PORT` (default 8792),
`MIF_TOOL_PACKS` (`lean`, `blender` for all tools, or a list of packs), `MIF_BLENDER_TIMEOUT` (seconds, default 180).
`run_python` can be switched off in the add-on's preferences (untick Allow run_python).

## One skill per kind of work

For a kind of work, open its skill before the first step: `blender-modeling`, `blender-materials-and-baking`,
`blender-rigging`, `blender-animation`, `blender-lighting-and-rendering`, `blender-physics` or
`blender-export-and-hand-off`. Each one lists that area's tools and the book chapter to read first, by section; the
traps the server knows for its packs are in a `TRAPS.md` beside it. A client without skills reads the same skill text
with `mif_help('blender-modeling')`, and the traps with `mif_help('<pack>')`.

## The book

The free book, *Building Games With AI Agents: The MifBridge Field Manual*, covers MifBlender. It is at
https://github.com/mifsopo1/MifBridge-Field-Manual/releases/latest and https://mifshowcase.store/docs#books.
A copy of its text ships inside the add-on (`book/README.md` in the installed MifBlender add-on folder) and in
this plugin (`book/manuscript/`, two folders up from this skill's own folder).
`bl_book` searches that copy: call it (through `mif_call`) before the first step of a kind of work new to the
session, without asking the user - it is local and free. *Use the book* in the add-on preferences, or `MIF_BOOK=off`,
turns it off.
