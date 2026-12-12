MifBlender 1.5.5.

741 tools, tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **`find_tools` with no keyword lists what there is.** An empty keyword, `"*"` or `"packs"` answers one line per tool
  pack (its id, how many tools it has, its title) and the total, in about 2,000 characters. A bare `"blender"` answers
  the Blender packs, and `"pack:<id>"` lists one pack's tool names. Before, an empty keyword was refused, so there was
  no way to see what the server has without guessing a word.
- **Faster calls to a Blender with a window.** The add-on looks for work every 5 ms instead of every 50 ms, so a call
  starts about 25 ms sooner on average; an idle Blender still uses under 0.1 % of one core.
- **Faster on big meshes.** `bl_create_collision_hull` and `bl_collision_hull_check` use numpy for the hull test (an
  8,000-vertex sphere's hull went from 119 s to 4.3 s), and the UV checks in `bl_mesh_quality` and `bl_uv_info` are about
  five times faster on a 130,000-vertex mesh. A large `bl_create_mesh` call is serialised once instead of twice.
- **The skills say to batch.** The per-area skills and `use-mifblender` tell the assistant to send steps that do not
  wait on each other as one `bl_batch`: one round trip and one undo step.

Fixed:

- **A `run_python` that fails inside `bl_batch` is reported as failed.** It was marked applied and the batch ran on, so
  a client reading the rows saw success. The row now carries the error, the batch stops there unless `continueOnError`,
  and the batch answers with an `error`.
- **`bl_anim_insert_keys_bulk` takes `data_path` in its key rows.** A row spelled `data_path` instead of `dataPath`
  was refused with "keys: Field required", which reads as if the whole list were missing. Through `mif_call` a
  snake_case row key is now mapped to the declared name and the answer says so in `argsRenamed`; a row that really
  lacks a field is refused naming the field and its row, such as `keys[0].dataPath`.
- **The setup command names this release.** The 1.5.4 skill and README told you to run
  `uvx mifblender-mcp==1.5.3 setup`, the release before. They name the version they ship in now.
- **The README's images and licence link work on PyPI.** They were relative links, which PyPI resolves against its own
  pages.
- **Three tools keep to the write roots.** `bl_compose_maps` (`outFolder`), `bl_collect_vdb_frames` (`destination`) and
  `bl_open_for_review` (`capture`) now refuse a folder outside the places MifBlender may write, like every other tool
  that writes a file.
- **`bl_open_for_review` opens the file with its scripts off**, like `bl_open_file` and `bl_file_diff`: a .blend's own
  text blocks and Python drivers do not run, whatever Blender's Auto Run preference says.
- **The release checks read what is published.** The publish workflow now refuses a tag whose files differ from the
  build's manifest, whose versions disagree, or whose README links a relative path.
