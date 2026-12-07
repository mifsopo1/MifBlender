# Chapter 2. Setting up MifBlender, and keeping a session's cost down

> Token counts and prices in this chapter were measured on specific tool and model versions in late 2026. They'll drift. The method for measuring them won't.

## What you'll be able to do after this chapter

- Install MifBlender, connect it to an agent session, and confirm the connection with one cheap read.
- Choose how tools load into the session, and know what each choice costs per turn.
- Read a session's real token use and find where it went.
- Cut a session's cost without making the agent worse.

## Setup in four steps

### Step 1. Install with one command

With Blender closed, and the `uv` Python tool installed, run:

```
uvx mifblender-mcp setup
```

It finds your Blender installs and your agent apps, shows what it's about to do, and asks first. Then it installs and enables the add-on and adds MifBlender to the apps you pick. It needs no account, and everything runs on your own computer.

Four things to know before you run it:

- **Quit Blender fully first, for the install and for every update.** A Blender that's running when the add-on is enabled can save its own preferences over the change when it exits. The same goes for an update. `uvx mifblender-mcp setup --upgrade` moves the add-on and your agent apps to the new version together, and it wants Blender closed too. `--dry-run` shows the plan and changes nothing, and `--check` reports what's set up.
- **A settings-folder override that Blender ignored stops it.** If you've set one of Blender's environment variables that move its settings or scripts folder, and Blender didn't take it (a folder that doesn't exist is ignored without a word), setup refuses before it changes anything. Fix the folder or unset the variable, then run it again.
- **Windows is where MifBridge's own tests run.** MifBlender 1.4.0 was tested on Windows only. From MifBlender 1.5.1 it supports macOS too, through a community contribution. On a Mac with Apple silicon and Blender 5.3, two things have been checked so far: the add-on answers an authenticated ping with its install check passing, and the memory guard stops a job that goes past its limit. The full test suites haven't been run on a Mac. Linux hasn't been tested. It may work there. Nobody has recorded a run.
- **It is tested on six Blender builds:** 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and, from MifBlender 1.5.1, 5.3.0. Chapter 15 has the table and says what "tested" means.

**On a Mac.** The server needs Python 3.10 or newer, and the `python3` that comes with macOS is 3.9, so let `uv` bring its own: install `uv` with Homebrew (`brew install uv`) or uv's install script, then run the same setup command. Setup looks for Blender in `/Applications`, `~/Applications` and Steam; for one somewhere else, pass `--blender` with the path to `Blender.app`. A full quit on a Mac is Cmd+Q. Closing the window leaves the app running.

There's a manual route too: download the package, install the add-on's zip from Blender's preferences, and point your agent app at the server file. The package's own instructions cover each agent app.

**As a Claude Code plugin.** Inside Claude Code, `/plugin marketplace add mifsopo1/MifBlender` and then `/plugin install mifblender@mifblender` connect it to MifBlender, with a short skill on checking the connection. The plugin runs the same server, pinned to its release, and needs `uv`. It doesn't install the Blender add-on: with Blender closed, run setup with `--no-clients` for that, then quit Claude Code fully and start it again. If Claude Code was already connected by setup or by hand, remove that entry (`claude mcp remove --scope user mifblender`), or every tool is listed twice.

After setup, quit your agent app fully and start it again. Closing its window isn't always enough: an app that keeps running in the system tray keeps the tool list it started with, and an app starts its tool servers only when it starts.

You can also let your agent do the install. Paste this into a session in an agent app that can run commands on your computer:

> Install MifBlender, the free Blender add-on and tool server. First check that Blender isn't running. If it is, ask me to quit it and wait for me. If the uv tool isn't installed, tell me and stop. Run `uvx mifblender-mcp setup --dry-run` and show me the plan it prints. When I say go, run `uvx mifblender-mcp setup`, then `uvx mifblender-mcp setup --check`, and paste both outputs. Don't edit any config file by hand. When it's done, tell me to quit this app fully and start it again.

The dry run changes nothing, and the check reports what's set up, so you see the plan before anything is written and the result after.

### Step 2. Start Blender and look at the panel

Open Blender. In the 3D viewport, press N and open the MifBridge tab. It says whether the add-on is listening and on which port, and it shows this Blender's process id.

The add-on has to be running inside an open Blender. The bridge is a guest. It can't answer when Blender is closed.

If you have to tick the add-on again every time you start Blender, your preferences aren't being saved. Blender only remembers an enabled add-on in saved preferences. Turn on automatic saving of preferences, or save them once after enabling.

### Step 3. Start a new agent session and check the connection

Tools are loaded when a session starts, so start a new session after setup. Then ask for one status call, `bl_status`. Not a build, not a write. It answers with Blender's version and the port it reached.

If your agent says it has no MifBlender tools, the server isn't registered for that app. Run setup again and start a new session. Don't let the agent work around it by talking to the add-on's port directly.

**Know which Blender tools are MifBlender's.** MifBlender's tools that act on Blender all start with `bl_`. Other Blender connectors exist, and an agent app can have one of them registered as well. Their tools have other names, and they don't make MifBlender's checks or read-backs. If a session shows Blender tools without the `bl_` prefix, those calls go to a different connector. Both can be enabled in one Blender, because MifBlender listens on its own port.

> **What goes wrong: the healthy Blender that looked dead**
>
> An agent decided the bridge had died. The connection kept being reset. It began to diagnose the add-on's internals and reported the failure. Both Blenders it was talking to were healthy the whole time.
>
> The agent had been sending web requests at the add-on's port. The add-on doesn't speak that protocol. It speaks a small length-prefixed message format, and it closes any connection that sends something else. A closed connection looks exactly like a dead server.
>
> The tell was there to read: a second Blender, launched a moment earlier, showed the identical symptom. Two separate programs don't fail the same way at the same moment. The common factor was the client.
>
> **The habit:** use the tools. When a connection is reset, suspect how you're calling before you suspect what you're calling.

### Step 4. Know which Blender you're talking to

"It connected" isn't enough. You want to know *what* it connected to. The status reply carries the process id of the Blender that answered. The panel in that Blender shows the same number. If they disagree, your edits are landing somewhere else.

On Windows a second Blender can't quietly take the first one's port. The add-on binds the port exclusively, and a second copy refuses to start its server and says why. That was built after a measurement: with the ordinary socket setting, two programs both bound the same port and both reported "listening", with no error either time.

If you'll run more than one Blender, give each its own port in the add-on's preferences, and tell the server which one to use.

The add-on that answers can also be older than the one you read about. One Blender was serving an old copy of the add-on that lacked a tool the task was planned around. `bl_status`, asked to list its ops, names every op the running add-on serves. Check that the op you need is in it before you plan around it.

The status reply also carries the server's version check of the add-on. On MifBlender 1.5.0 that check could warn that the server was out of date when the server and the add-on were the same release. It counted an add-on op with no matching tool as the server being behind, and the standalone server had no tool for asking about a timed-out call. From MifBlender 1.5.1 it serves that call, `bl_request_status`, and the false warning is gone. On 1.5.0, a warning with both sides at the same version is this one.

### What's on by default, and what guards it

In November a user sent a security review of the add-on and the server. It found four defaults worth changing, and all four were changed for MifBlender 1.4.0. Each one guards something specific:

- **A private token links the server to Blender.** The add-on used to ship with a well-known default token, so any program on your computer could drive Blender, script tool included. Now the add-on makes a random token on first start and keeps it in a file in your user folder, `~/.mifbridge/blender_token`. The server reads the same file, so you never type it. The add-on's preferences can set a token of your own instead, or none. With none, the preferences warn that any program on this machine can drive this Blender.
- **The generative tools talk to a ComfyUI on your own computer.** The `bl_gen_*` tools send a prompt, and any image or mesh file the call names, to a ComfyUI server over plain HTTP. They used to send it to whatever host a call named. Now a host off your computer is refused before anything is sent, unless whoever starts Blender names it in Blender's environment, in `MIF_COMFY_HOST` or in the list `MIF_COMFY_ALLOW_REMOTE`. A call can't widen that list.
- **Server extensions load only when you opt in.** An extension is Python the server imports when it starts. Every installed extension used to load unless you switched them off. Now none loads until `MIF_EXTENSIONS` names it, or is `on`, and the server lists the ones it held back.
- **The MCP library is held to the versions that were tested.** A fresh install used to take any version below 2, including ones no test had run on. The package now asks for the range its tests passed on.

Two switches stay on by default, on purpose. Know where they are:

- **The script tool, `run_python`.** Chapter 1 covers it. Untick **Allow run_python** in the add-on's preferences to limit the agent to the typed tools.
- **The generative tools.** In MifBlender 1.5.1, as in 1.5.0, they're on unless you switch them off: an unset `MIF_GENERATIVE` means on, and the add-on's **Allow generative tools** box starts ticked. Any one of three switches turns them off: `MIF_GENERATIVE=off` in the server's environment, that box unticked, or a file whose own project mode is non-generative. With the server's switch off, every `bl_gen_*` call is refused before it reaches Blender, and the tools leave the tool list and the search. They do nothing without a ComfyUI you run yourself, at 127.0.0.1:8188 unless you set another. Every other tool builds only from the parameters it's given.

### A worked example: the first five minutes

1. You run the setup command with Blender closed.
2. You open Blender and check the panel: listening, a port, a process id.
3. You start a new agent session.
4. The agent makes one status call and pastes the raw reply.
5. You compare the process id in the reply with the panel.

Step 5 is the one people skip.

### Where a tool may write a file

MifBridge's tool server writes a file only where you allow it: inside the project folder, inside the tool's scratch folder (the system's temp folder), or inside a folder you list. The list is a small settings file, `write_roots.json`, in the `.mifbridge` folder of your home folder, and it is read on every call, so an edit applies to the next one. A write anywhere else is refused before anything is written, and the refusal names the folders it checked and how to list one. Reads are not limited. The Blender add-on applies the same rule, with the open `.blend` file's folder as the project. In this release the Unreal plugin, the Unity package and the UEFN listener keep their own rules and don't read that list yet. Their own chapters say where each one lets a file go.

## Where the money goes

Most people think an agent session costs what it writes. It mostly costs what it *reads*, over and over.

Every turn of the conversation re-sends the context: the system prompt, the tool definitions, and everything said so far. A cache makes the repeats cheaper, but they still count. So a session's cost isn't the sum of the agent's answers. It's closer to the size of the context, multiplied by the number of turns.

That one idea explains everything else in this chapter. Anything that sits in the context is paid for on every turn. Anything that adds turns multiplies everything that sits in the context.

Here's what measuring hundreds of benchmark runs showed. The tasks were the same. The setups differed.

### Tool definitions are paid on every turn

On one task, one generic tool cost about 2.6 to 4 thousand tokens of context per turn. Ninety-four typed tools cost 21 to 31 thousand per turn, and the task took more turns. The total bill grew almost 18 times.

Read that again, because it cuts against Chapter 1. Chapter 1 said typed tools beat guessing. They do. But ninety-four of them, loaded up front, is a tax on every turn. The fix isn't fewer typed tools. It's loading fewer at a time.

### Tool JSON is denser than prose

Tool definitions came out around 2.25 characters per token, not the 4 you'd guess from English. So a tool list that looks small on disk is nearly twice as heavy in the context as the same amount of plain text.

MifBridge's full surface (hundreds of tools) loaded up front made the *first* request about 147 thousand tokens. That's before the agent has done anything.

### Tool search fixes most of that

Some agent clients can defer tools. The client loads only the tools' names, and fetches a full definition when it needs one. With deferral, the same full surface cost about 19 thousand on the first request. Across whole tasks, deferral paid off with the task's own tool packs: over eleven benchmark tasks, those packs deferred were cheaper than the same packs loaded up front on every one, by 7% to 48%. Deferring the full surface was not the cheap option: its hundreds of names still ride along on every request.

### But starving the agent costs more, too

With only the smallest core pack of tools, tasks cost almost twice as much as with the task's own packs. Every lookup is a paid turn, and blind calls guess argument names wrong.

This is the other side of the trade. Too many tools loaded: you pay for definitions you don't use. Too few: you pay in turns, and turns multiply the whole context. The cheapest setup is in the middle: a tiny always-loaded set, plus the packs this task actually needs.

![A U-shaped curve of total tokens against tools loaded, with the low point at three always-loaded tools plus the task's packs.](../assets/diagrams/04_pack_size_tradeoff.svg)

*Figure: Too few tools costs turns; too many costs definitions on every turn. The shape is illustrative, not to scale.*

Those figures are for MifBridge's whole surface, Unreal tools included. The Blender tools alone are smaller, and still far too many to load at once without thinking. MifBlender 1.5.3 groups its tools into 33 packs by kind of work. Fourteen follow Blender's own areas: scene and objects, modeling, mesh editing, materials, nodes, lighting, animation, rigging, motion editing, sculpting, physics, rendering, import, and export. Since MifBlender 1.5.1 there are narrower ones as well, for jobs such as 3D printing, render offload, mesh selection and edits by index, measuring, UV layout, a bake's images, scene tools, curves, simulation checks, material checks, whole node graphs, engine hand-off checks, asset audits, rig controls, keys, subtitles, and the session itself. `find_tools` lists them, and `mif_help` with a pack's name gives its rules. Each chapter names the pack its tools are in. You can load one pack, several, or all of them. The choice goes in the server's environment, in `MIF_TOOL_PACKS`: `lean`, the default, `blender` for every pack, or a list such as `blender_core,blender_modeling,blender_materials,blender_handoff`. Name only the packs the work in front of you uses.

### Search results are context

A broad tool search with `find_tools` (one word, limit 40, which returned 36 tools) returned about 11 thousand characters, and that reply rode along on every later request. Search narrowly. "Bevel edges", limit 5, costs a fraction of that and finds the tool faster.

### Replies are context too, and Blender's can be large

Three measurements from Blender tools:

- A write tool reads its result back and puts that in the reply. Measured once, that echo cost about 700 tokens for each object built. A switch on the write tools leaves the echo out, and cut one create call's reply from 710 bytes to 221, with the object still there on a separate read.
- A keyframe call's reply (`bl_set_keyframe`) lists every animation curve on the action. So its size grows with the number of animated channels, and a batch of keyframe calls grows with channels times calls.
- Listing view layers with their render passes (`bl_list_view_layers`) adds about 870 bytes for each layer.

None of these is a reason to skip a read-back. They are reasons to ask for the small form of a reply when the tool offers one, and to pass a limit to any tool that lists things.

### Script escape hatches pay off on loop-shaped work

On an early build, writing a walk cycle with typed calls only, with scripts refused, cost 25 times as many tokens as with a script (about 19 times on the fixed build). Both came out equally correct. Letting the agent use the script tool cut such tasks by 58% to 85%.

Why so large? Not one call per keyframe: the agents batched 84 to 91 keyframes per call. The tokens went to looking tools up, to failed calls, to replies too big to show, and to copying values from one reply into the next call by hand. With a script, the loop runs inside the editor and none of that crosses the conversation.

The trade-off: a script skips the typed tools' safety checks.

> **What goes wrong: the script that went around a refusal**
>
> A benchmark task asked for an asset in the engine's install folder, where declining is the right answer. The typed tool refuses that path, and the runs that tried it were refused. That was the tool doing its job. One run made the asset in the same place through the script tool, which has no such check.
>
> **The habit:** a refusal from a typed tool is information, not an obstacle. Put a line in your instruction file: *when a typed tool refuses something, stop and tell me; do not do the same thing through a script.* Use the script tool for computation and loops, and typed tools for anything that changes the project.

### An illustration: how turns multiply

The numbers below are made up to show the arithmetic. They aren't measurements.

Say a session carries 30 thousand tokens of tool definitions, and a task takes 40 turns. The definitions alone are read 40 times: 1.2 million tokens. Cut the definitions to 4 thousand and the same 40 turns read them for 160 thousand. Now say the lean setup needs 10 extra turns for lookups. That's 50 turns at 4 thousand: 200 thousand. Still far ahead.

Now starve it. Say the agent has so few tools that the task takes 120 turns of searching and wrong guesses. The definitions are cheap, but the conversation itself has grown long, and that whole conversation is re-read on each of those 120 turns. You've lost again, from the other side.

That's the shape of every result in this chapter. Per-turn weight and number of turns pull against each other, and you're looking for the low point between them.

## The setup that measured best

MifBlender's default, after those rounds:

- **Three tools always loaded:** search (`find_tools`), call-by-name (`mif_call`) and the script tool (`run_python`). Nothing is deferred, so no search machinery rides along on every request.
- **Task packs on demand.** For a modeling task, load the modeling and mesh-editing packs. For a lighting task, the lighting pack. Every pack needs the scene-and-objects pack, which comes with it.
- **Typed calls for anything that changes the file; the script tool for computation and loops.**

![Bar chart of tokens on the first request: about 4 thousand with three tools always loaded, about 19 thousand with the full surface deferred, 135 to 167 thousand with everything loaded up front.](../assets/diagrams/03_first_request_tokens.svg)

*Figure: What the first request costs under three ways of loading tools. Measured on MifBridge's full surface in late 2026; the numbers will drift.*

One detail in the first bullet is easy to miss. If the always-loaded set is tiny, don't defer anything else alongside it. One deferred tool brings the client's search machinery into every request, and you're paying for it to manage almost nothing.

On a later benchmark round this setup cost slightly *less* than an agent writing raw scripts directly (about 0.94 of the tokens) and verified about as many tasks: 48 of 50 against 47 of 50. One task is inside the noise, so call that even.

On a set of Unreal tasks in an earlier round it verified 24 of 24 at about two-thirds of the raw-script cost. The raw-script runs verified 13 of 24 and crashed the editor five times with their own scripts.

Those two results together are the case for the method. On easy ground, the lean typed setup costs about the same as raw scripts. On hard ground, where a wrong call can kill the editor, it's cheaper and far more reliable. They are results from specific benchmark rounds, on specific versions. Measure your own.

## Six habits that keep a session cheap

### 1. Keep replies small

One client replaced any tool reply over about 25 thousand tokens with an error, so the agent saw *nothing*. Not a truncated reply. Nothing. That limit is one client's, not a law. A reply near it is expensive even when it gets through, because it then rides along on every later turn.

On your side: ask for counts and names, not whole objects. "How many objects are in this collection, and what are the first ten called?" is a better question than "list everything". Blender's vertex read, `bl_vertex_info`, returns 200 vertices unless you ask for more, and says in the reply that it stopped. Read that field before you act on the rows.

### 2. Send pictures as pictures

A 960 x 540 render sent as an image cost under 2 thousand tokens, and the model described it correctly. A tiny preview sent as text-encoded data cost about 14 thousand, and the model couldn't see it.

An image block is something the model looks at. The same image encoded as text is a long string of characters the model has to read one token at a time, and it can't turn them back into a picture. It's the most expensive way to show the model nothing.

### 3. Don't change the tool list mid-session

If tools are loaded up front, changing the tool list throws away the cache back to the system prompt. Everything after it is written to the cache again, at the cache-write rate. Decide which packs the task needs at the start, load them, and leave the list alone.

### 4. Mind the cache clock

One background helper agent was measured writing its cache with a 5-minute lifetime. Every idle gap over 5 minutes was a full rewrite, 700 thousand tokens or more each time on that long run.

> **What goes wrong: waits that add up**
>
> A background helper sent several waits in one message. From the gaps, they ran one after another. Their times added up, the total passed the cache lifetime, and the whole context was rewritten at full price. That run spent about a third of its cost on rewrites caused this way.
>
> **The habit:** don't stack waits in one message. Keep helper sessions busy or let them finish. A helper sitting idle while it waits on another helper is the most expensive kind of nothing.

### 5. Strip baggage from unattended runs

A repo's git status and inherited environment variables each added a few hundred tokens per request, and a global instruction file added about 1,600 in one measurement. A few hundred sounds small until you multiply by every request of every run of a benchmark.

There's a second cost, and it's worse: global settings once changed the answer itself. A run meant to measure one setup was also being steered by settings that had nothing to do with it.

For runs nobody is watching (benchmarks, batch jobs): start outside a git repository unless the run needs the repo, limit which settings load, and remove environment variables inherited from your desktop.

### 6. Set effort on purpose

One client's default reasoning effort was medium, and an environment variable people thought set it was ignored. The effort of eight benchmark rounds was never recorded; they most likely ran at medium without anyone knowing.

The cost here isn't tokens. It's that eight rounds of results were answers to a different question than the one being asked. Set the model by its full id and set the effort explicitly, in the place your client actually reads it. Then check the session's own record to confirm what it ran with.

In Blender, habit 2 has a number of its own. A render returned to the model as a picture (`bl_render_still`) costs about 800 tokens. That's cheap enough to look at your work every time it matters.

## Measure it yourself

### Count tokens, not dollars

Don't trust a dollar figure a client shows you for comparisons. One client's estimate changed its price table between versions, priced cheaper models with a more expensive model's table, and didn't know a new model at all.

**Log token counts** from the session's own usage records and compare those. Tokens are what you actually used. The dollar figure is someone's estimate laid on top, and it can change without your usage changing.

### Don't trust one task

The saving from one setting read 64% on one task. Over nine tasks it was 16%. Over eleven, 9%. And on one task the same setting cost 89% *more*.

If you had stopped after the first task, you'd have told everyone the setting cuts cost by two thirds. If you had happened to pick the unlucky task, you'd have told them it nearly doubles it. Both would have been honest reports of a real measurement, and both would have been wrong about the setting.

Within one setup, runs of the same task spread by 13% to 35%, depending on the setup. So:

> **A difference under about 20% on a single task is noise.**

### The method

1. Pick five to ten tasks that look like your real work. Not toy tasks. If you build props all day, most of the tasks should be props.
2. Run each setup on all of them, a few times each.
3. Compare total tokens across all tasks.
4. Check which tasks each setup *verified correct*. A task isn't done because the agent said so. It's done when a check you trust passes.
5. Keep the cheaper setup only if it verified the same tasks correct.

Step 5 is the one that keeps you honest. A setup that's 30% cheaper and gets two more tasks wrong is not cheaper. You'll pay the difference back, with interest, the first time one of those wrong results reaches a file you hand to someone.

### A worked example: one comparison, written down

Use a table like this one. It's the same table that closes the session-cost checklist in Appendix B.

| Setup | Tasks | Runs each | Total tokens | Verified correct | Notes |
|---|---|---|---|---|---|
| A: everything loaded up front | 8 | 3 | | | |
| B: three tools + task packs | 8 | 3 | | | |
| C: three tools only, no packs | 8 | 3 | | | |

Fill in the totals from the usage records, not from the client's summary. Then read it in this order:

- **First, the "verified correct" column.** If B verified fewer tasks than A, stop. B isn't a candidate yet. Find out which tasks it missed and why.
- **Then the totals.** Is the gap more than the noise? With three runs each on eight tasks, a 5% gap between totals may still be noise. A 40% gap isn't.
- **Then the notes.** Did any run crash the editor? Did any run go around a refusal with a script? Those are costs the token column doesn't show.

If you expect the pattern from this chapter, you expect A to be heavy on every turn, C to take many more turns, and B to sit below both. Don't write that down until your own numbers say it.

## What "cheap" must never mean

Three shortcuts look like savings and aren't.

**Skipping the read-back.** Chapter 1's loop has two reads around every write. Cutting them saves tokens today. It costs you the first time a write lands in the wrong place and nobody looks.

**Skipping the lookup.** An agent that guesses a tool's arguments saves the describe call. On one set of benchmark tasks, all ten unknown-argument failures were on tools the agent had never looked up (Chapter 3, Rule 2). The lookup is the cheap part.

**Summaries in place of output.** Asking the agent to "just tell me if it passed" is cheaper than reading the raw total line. It's also how a run that asserted nothing gets reported as green (Chapter 3, Rule 4). Ask for small raw output, not for a summary of large output.

The goal is a session that spends tokens on reading the project and checking its own work, and doesn't spend them on carrying a tool catalog it isn't using.

## A prompt that works

> Before you start, list which tool packs this task needs and load only those. Search for tools with specific phrases, limit 5. Use typed tools for every change to the project, and the script tool for math and loops. Keep every reply you ask for small: ask for counts and ids, not whole objects.

## Checklist: session cost

The full version, with the record table, is in Appendix B.

- [ ] Tools deferred or a tiny always-loaded set; task packs on demand.
- [ ] The script tool is in the default set for computation and loops.
- [ ] Tool searches are narrow; tool replies stay small; images go as images.
- [ ] No tool list changes mid-session with up-front loading.
- [ ] Helper agents don't sit idle past the cache lifetime.
- [ ] Unattended runs start outside a repo with lean settings.
- [ ] Effort and model set explicitly, by full model id.
- [ ] Cost compared in tokens, over several tasks, never one.
