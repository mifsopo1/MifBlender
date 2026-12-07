# Chapter 15. Blender versions: what was tested, and what moved

## What you'll be able to do after this chapter

- Say exactly which Blender builds MifBlender has a recorded test run on, and what "tested" means there.
- Explain how the version testing works, so you can judge a claim about a build that isn't on the list.
- Look up what changed between the tested builds, by area.
- Write version-safe instructions for your own agent.

## The table

These are the Blender builds with a recorded test run. Nothing else is claimed.

| Blender build | Status | The record |
|---|---|---|
| 3.6.23 | Tested | 507 suites: 505 passed, 2 skipped, none failed |
| 4.2.17 LTS | Tested | 507 suites: 505 passed, 2 skipped, none failed |
| 4.4.0 | Tested | 507 suites: 505 passed, 2 skipped, none failed |
| 5.0.1 | Tested | 507 suites: 505 passed, 2 skipped, none failed |
| 5.2.1 LTS | Tested | 507 suites: 505 passed, 2 skipped, none failed |
| 5.3.0 | Tested | 507 suites: 505 passed, 2 skipped, none failed |

Every row comes from one sweep: the suite records stamped with add-on commit 1628be958, recorded on 7 December 2026, on Windows. That is 3,042 suite runs, the same 507 suites on each build. The add-on's folder is the same at the commit MifBlender 1.5.3 was built from. Each row was counted by the suite's exit code. LTS marks Blender's long-term support releases; Blender reports the label as part of its version, and the builds above are written as Blender reported them.

The same two suites skipped on every build, on purpose, and a skip isn't counted as a pass. One opens Blender windows on the desktop, so it runs only when a person asks for it, and a sweep never does. The other checks that Python is refused while the add-on's run-Python switch is off. The sweep runs with that switch on, because another suite needs it, so that check skips and says so rather than pass a security gate it didn't test.

A rigid-body crash was first reported as a 5.3.0 issue: one long session running every MifBlender operation in turn crashed Blender on a frame change in 10 of 13 runs. It turned out to be Blender's own, reproduced in a plain script with no add-on, and it reaches every tested build. MifBlender's typed calls now hold it off; Chapter 11 has the details.

What the table does **not** say:

- **It isn't a range.** "3.6 to 5.3" would include builds nobody ran. A build between two rows, or a later patch of the same series, has no record. It may work. The record doesn't say.
- **It isn't other platforms.** Only Windows has been tested by MifBridge's own suites, and the package says so. From MifBlender 1.5.1, macOS is supported through a community contribution. On a Mac with Apple silicon and Blender 5.3, two things have been checked: an authenticated ping with the install check passing, and the memory guard stopping a job past its limit. The full suites haven't run on a Mac, and no row in this table comes from one. On a Mac, the add-on's guard on a background job's memory reads the job's physical footprint, where Windows reads its private commit and Linux its resident size. Before 1.5.1 a Mac read zero for every job, so no memory ceiling held there.
- **No build is listed as merely "loads".** The records hold no build in that state today. If one is added later with only an install check behind it, it should be listed that way and not as tested.

The add-on declares 3.6 as its minimum, which is the bottom of the tested set. For a while it declared 4.4 while every release was being tested on 3.6 and 4.2, so Blender's add-on list could tell a 3.6 user the add-on was written for a newer Blender. The release check now holds the declared minimum to the bottom of the tested set.

Two more runs are on record for the free package as a whole. At version 1.3.0, a live test on 3.6.23 and 5.2.1 passed 31 checks and compared 410 tools between the free server and the full one, all equal. Before 1.4.0, the installer's own live test passed 81 checks with none failing on the five builds, and the built package was run from a clean cache and used to create and read back a cube in Blender 5.2.1.

## How the testing works

A table like that is only worth what's behind it, so here is how each part works.

**One fresh Blender per suite.** The test runner starts a new Blender, with no window and with factory settings, for each suite, and waits for a real answer from the add-on before it runs anything. It starts Blender with factory settings and loads the add-on from the source folder, so a run always tests the source as it stands.

**Each result is stamped.** A result row records the version Blender itself reported, and the exact commit of the add-on it ran against. A row counts toward a release only when its stamp matches the add-on being released. Any change to the add-on's folder, even to a text file in it, makes every row stale until the run is repeated. That's deliberate.

**A pass has to mean something.** Chapter 3's rules were written from this test suite's own failures. Three examples from the Blender side: a check whose own timeout satisfied it, so four "passes" were the test giving up; a suite that chose its branch from one program's settings and then tested another program's; and a set of hand-off checks that were green on six engine versions with no Blender on the port at all.

**What the suites can't see.** They always test the add-on's source, never an installed copy. So they can't see a stale install, which is a real failure in interactive use. That's why the status reply (`bl_status`) carries a hash of the add-on's source: you can check the copy that's answering.

**The free server is tested against the paid one.** Every kept tool, except 11 slow ones, is called through both, on a fresh Blender each, and must answer the same.

## The rule for writing version-safe instructions

Three lessons, each paid for.

**Ask the running build. Don't compute from the version number.** The add-on asks Blender whether a feature is there and acts on the answer. Across the whole add-on there was one comparison against a version number. Wherever this book says "the tool resolves it on the running build", this is what it means.

**Test the middle builds.** A name that changed and changed back looks right on the oldest and the newest build.

**A higher number isn't a later build.** A fix landed in 4.2.17 that 4.4.0 doesn't have, because 4.2.17 was released later.

For your agent's instruction file, that comes to one line: *don't write a Blender identifier, enum value or property path from memory; ask the tool, or ask Blender.*

## What moved, by area

This is a lookup table. Every row names only tested builds. Where a row says "from" a build, it means that build and the tested builds after it.

### Rendering and color

| What | Older behavior | Newer behavior |
|---|---|---|
| EEVEE's identifier | One name on 3.6.23 | A second name on 4.2.17 and 4.4.0; the first name again on 5.0.1 |
| Default view transform | One on 3.6.23 | Another from 4.2.17 |
| Material blend setting | Four values on 3.6.23 | From 4.2.17, a stand-in that stores only two |
| Video output format | Set directly on 3.6.23, 4.2.17, 4.4.0 | From 5.0.1, needs the media type set to video first |
| Compositor's home | A tree on the scene, on 3.6.23, 4.2.17, 4.4.0 | Moved on 5.0.1 |
| Scene "use nodes" switch | A real switch on 3.6.23, 4.2.17, 4.4.0 | Fixed on, on 5.0.1 and 5.2.1 |
| Glare node's type | Not recorded for the older builds | An input socket on 5.2.1, and not the node property of that name |
| Denoising on the graphics card | No setting on 3.6.23 | Available from 4.2.17 |

### Lights

| What | Older behavior | Newer behavior |
|---|---|---|
| Light linking | Refused on 3.6.23 | Works on the four newer builds; EEVEE ignores it on 4.2.17 and honors it on 4.4.0, 5.0.1, 5.2.1 |
| Color temperature | Not on 4.4.0 or earlier | On 5.0.1 |
| Light probes | One kind of datablock for every type on 3.6.23 | A separate kind per type on 4.2.17 |
| "Cast shadow" on the base light type | Not there on 3.6.23 | Moved there later |
| Area light output | On 3.6.23 every area shape puts π/4 as much light on a surface for the same power | 4.2.17 and later give the full amount, within 0.2% of the exact form factor |
| Sky Texture types | Two analytic skies and one physical sky up to 4.4 | From 5.0, single-scattering and multiple-scattering skies in place of the physical one, beside the two analytic skies; dust density is renamed aerosol density |

### Meshes and modeling

| What | Older behavior | Newer behavior |
|---|---|---|
| Boolean solver names | Two on 3.6.23, 4.2.17, 4.4.0 | Three on 5.0.1, one renamed |
| Bevel clamp | Stops a bevel crossing itself on 3.6.23, 4.2.17 | Doesn't on 4.4.0, 5.0.1, 5.2.1 |
| Crease and bevel weight | Mesh layers on 3.6.23 | Named attributes on the newer builds |
| Automatic smoothing | A mesh setting on 3.6.23 | Removed by 5.0.1; a modifier or sharp edges do the job |
| Object size property | Reads the evaluated size on 3.6.23 | Reads wrong for two kinds of stack on newer builds |
| Sculpt mask storage | One place on 3.6.23 | A named attribute on 4.2.17 and 5.2.1 |
| A name collision on rename | 3.6.23 can rename the *other* object | 4.2.17 and later always rename the newcomer |
| Longest name | Cut to 63 bytes, with no error, on 3.6.23, 4.2.17, 4.4.0 | Cut to 255 bytes, also with no error, on 5.0.1, 5.2.1, 5.3.0 |

### Materials and nodes

| What | Older behavior | Newer behavior |
|---|---|---|
| Bump node's default height | 1.0 on 3.6.23, 4.2.17, 4.4.0 | 0.001 on 5.0.1, 5.2.1 |
| Noise node's output name | One name on 4.2.17 | Renamed by 5.2.1 |
| Geometry-node input identifiers | `Input_0` style on 3.6.23 | `Socket_2` style on 4.4.0 and later |
| Where modifier inputs are stored | On the modifier, on 3.6.23, 4.2.17, 4.4.0, 5.0.1 | Moved on 5.2.1; the old path raises |
| Repeat zone | Not on 3.6.23 | From 4.2.17 |
| For-each zone | Not on 3.6.23, 4.2.17 | From 4.4.0 |
| Simulation-zone bake with no window | Never completes on 3.6.23 | Works from 4.2.17 |

### Animation and rigging

| What | Older behavior | Newer behavior |
|---|---|---|
| A new shape key's value | 0 on 3.6.23, 4.2.17, 4.4.0 | 1 on 5.0.1, 5.2.1 |
| Action curves | Read directly | Through slots on 5.2.1; the direct path raises |
| Action slots | None | From 4.4.0 |
| Rig generator needs an interface row | Not on 3.6.23 | On 4.4.0 and 5.2.1 |
| Strip names from the strip tool | Ignored on 3.6.23, 4.4.0 | Honored on 4.2.17, 5.0.1, 5.2.1 |
| Default "only insert available" keying | Not recorded for the older builds | On, in 5.2.1's factory preferences; a keyed rig snap on a rig with no curves then writes no key |
| "Mute audio" property | True means muted on 3.6.23 | The same name means "play" from 4.2.17 |
| Video strip list's name | Old name on 3.6.23, 4.2.17 | New name from 4.4.0; old name gone on 5.0.1 |
| Sequencer strip retiming | None on 3.6.23 | From 4.2.17; Blender's own speed operator gave 10 frames at half speed as 21 frames on 4.2.17, 19 on 4.4.0 and 20 on 5.0.1 and 5.2.1, so `bl_vse_retime` corrects it and reads the length back |

### Simulation

| What | Older behavior | Newer behavior |
|---|---|---|
| Smoke swirl and dissolve | Applied in full at each solver step on 3.6.23, 4.4.0 | From 5.0 the swirl is scaled to the length of the step, as read in Blender's source; compared on 5.2.1 |
| Keying a flow's texture offset | Breaks the next update on 3.6.23, 4.2.17, 4.4.0 | Runs on 5.0.1 and 5.2.1 |
| Particle child count's name | One name on 3.6.23 | Another on the newer builds |
| Hair curves "add" call | Not on 3.6.23 | From 4.2.17 |
| A hidden source in a high-to-low bake | Skipped on 3.6.23, 4.2.17 | Baked on 4.4.0, 5.0.1, 5.2.1 |
| Audio mixdown without a window | Writes the file | On 5.2.1, answers before the file exists, and only the first one in a session is written |

### Export

| What | Older behavior | Newer behavior |
|---|---|---|
| USD: spot lights, armatures | Empty on 3.6.23 | Written from 4.2.17 |
| USD: text | Empty before | Written from 5.0.1 |
| Alembic: hair | Not on 3.6.23 | From 4.2.17 |
| Corner normals read | A different route on 3.6.23 | Direct on 5.2.1 |

### Blender 5.3

Blender 5.3 is supported: the add-on runs on 3.6 to 5.3, and each thing 5.3 moved is answered in the add-on's version branches. These were measured against 5.2.1.

| Thing | Before 5.3 | On 5.3.0 |
|---|---|---|
| Skin modifier data | Layers on the mesh | Point attributes. `bl_set_skin_vertices` writes loose on 5.3, which gives a new Skin modifier no loose layer |
| A packed link nothing local uses | Saved | Not saved. `bl_append_from_file` names these as `packedUnused` |
| Overriding a linked collection nothing in the scene holds | Made | Refused by Blender. `bl_library_override` MAKE does it |
| Minimum-stretch unwrap | Solves | Can collapse or flip faces on a creature with its limbs cut; `bl_unwrap_organic` redoes it with ANGLE and says so (`methodFallback`) |
| Cycles bake past an island | Writes the island's texels | Also writes the texels that only touch an island, on its low sides; the bake suites read their claims on the island texels |
| A pose asset's preview | Made | None without a scene camera; `bl_create_pose_asset` says why (`previewNote`) |
| Tracking after a proxy build, with no window | Cancelled | Works; the note in `bl_set_clip` stays for the earlier builds |

`bl_append_from_file` also finds and places what it brought in by identity now: a linked collection named like a local one was answered as placed and never linked, on every build. `bl_render_batch`'s contact sheet is saved through an absolute path.

## Crashes that belong to one build

These were each measured on the builds named. For some of them the other builds weren't tried. They're here so that you recognize them.

- **4.2.17, 4.4.0, 5.0.1:** adding a retiming key to a video strip through the data interface ends Blender. On 5.2.1 it works.
- **4.4.0:** reading an unsimulated gas domain's density grid ends Blender.
- **4.4.0:** the first fluid bake of one kind of guided gas domain raised a leftover solver error in 2 of 6 fresh sessions.
- **5.0.1:** using a held reference to a UV layer after a mesh was written back ends Blender. Look the layer up again.
- **4.2.17 and 5.2.1:** deleting rigid bodies and their joints one object at a time, after a bake was read and cleared, in the "wrong" order, which differs between the two. It didn't crash every time, and 3.6.23 died once in the same test.
- **3.6.23, 4.4.0 and 5.2.1, with no window:** one viewport refresh call, before a render has been made.

## What to do on a build that isn't in the table

1. Run the status call, `bl_status`. The reply names the build.
2. Treat every row above as unknown for that build.
3. Start with reads. Then one small write and a read-back, in each area you'll use.
4. Write down what you measured, with the build number, in your own project notes.

That's the method this whole table was built by.

## Reading the session you're driving

A build behaves differently with other add-ons beside it, other preferences, or less memory. From MifBlender 1.5.1, these tools read the session itself before you blame the build. Load the session pack (blender_utility in `MIF_TOOL_PACKS`). The undo tool is in the core pack.

- **What's installed.** `bl_list_addons` lists the add-ons, with their version, whether each is enabled, and where it came from: shipped with Blender, the user's own folder, an extension package from 4.2, or a script folder. On 4.2 and later it lists the extension repositories too, read from the listing their last sync left on disk. Nothing goes to the network.
- **Add-ons that collide.** `bl_addon_conflict_check` finds a module installed twice (Blender loads one), two key map items on one key bound to different operators, a menu entry appended twice, which is the sign of an add-on registered twice, and an entry left by an add-on that isn't enabled. In a Blender with no window, Blender's own key configuration holds almost nothing, 12 items as measured, so a clash with Blender's own keys shows only in a windowed session. The reply says so.
- **Preferences for this session only.** `bl_set_preferences` reads or sets the view, editing, input and system preferences, or one enabled add-on's own, and never saves them: it puts the preferences' changed flag back as it was, so this call alone never makes Blender write them. A later save of the preferences would keep the values, by hand or by the save on quit when something else changed them. It refuses the file paths, extensions, key maps and themes, online access, and MifBlender's own preferences.
- **How much undo.** `bl_undo_settings` reads or sets the undo steps (32 by default) and the undo memory ceiling, in one call, with the same never-saved rule. The ranges are the running build's. A heavy edit on a big mesh costs what the undo stack copies too, so fewer steps or a ceiling keeps a long session down. In the test, with 3 steps set, five writes left 3 steps to undo, not 5.
- **Where the memory went.** `bl_memory_report` gives Blender's own total (the figure its status bar shows), the operating system's figure for the process, the undo stack where the build reports it, and the heaviest image buffers and mesh attributes. It loads nothing to measure it. In the test, a 512 by 512 float image's buffer read 4,194,304 bytes, which is 512 times 512 times 4 channels times 4 bytes.
- **What's slow.** `bl_performance_profile` times how long each object takes to evaluate again, slowest first, and optionally a frame change to each frame of a range, and puts the frame back. Read it as a ranking and an order of size on this machine, not a benchmark. A frame range that would step a live simulation is refused unless you allow it. In the test, a cube under five levels of subdivision ranked slower than a plain cube.

## A prompt that works

> Call bl_status and tell me the exact Blender build. If it isn't one of 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 or 5.3.0, say so before doing anything else, and for each area this task touches, do one small write with a read-back and report the result before the real work.

## Checklist: versions

- [ ] You know the exact build your agent is driving, from a status reply (`bl_status`).
- [ ] If it isn't in the table, you've treated the table as unknown for it.
- [ ] Your instruction file tells the agent not to write identifiers from memory.
- [ ] Anything you measured on your own build is written down with the build number.
- [ ] Before a difference was blamed on the build, the add-on list and the add-on conflict check were read.
