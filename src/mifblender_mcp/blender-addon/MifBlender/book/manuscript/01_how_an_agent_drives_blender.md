# Chapter 1. How an AI agent drives Blender

## What you'll be able to do after this chapter

- Name the three parts of an agent session (the model, the bridge and Blender) and say what each one owns.
- Say why a typed call through a bridge beats a free-form script the model writes and runs.
- Read a call's result correctly, including why a refused call doesn't always mean "nothing changed".
- Recognize the two silent killers of an agent session in Blender: a busy main thread and an unsaved file.

## Three programs, three jobs

When people say "the AI built my scene", three different programs did three different jobs.

**The model** reads your request, plans steps and decides which call to make next. It has never seen your scene. It knows a great deal about Blender in general and nothing about the state of your file right now. Everything it knows about your file, it learns by asking.

**The bridge** is the program in the middle. In this book that is MifBlender: an add-on inside Blender that listens on your own machine, plus a small server that your agent app starts and that offers Blender's actions to the model as tools. A tool has a name, typed arguments and a typed result. "Create this primitive at this place." "Read this object." "Render this frame and show it to me."

**Blender** is the program that owns the truth. The objects, the meshes, the keyframes and the file all live there. They don't live in the model's head, and they don't live in the bridge.

The rule that falls out of this:

> **The model proposes. The bridge checks. The editor decides. The model reads the answer back.**

Most failures you'll see in this book come from skipping that last step.

![Three boxes in a row: the model proposes, the bridge checks, Blender decides, and a dashed arrow shows the model reading the answer back.](../assets/diagrams/01_three_parts.svg)

*Figure: The three parts of an agent session. The dashed arrow is the step that gets skipped.*

### A worked example: one small change, traced

Say you ask the agent to make a lamp in your scene brighter. Here is what a careful session does, call by call.

1. **Ask for status.** One cheap call, `bl_status`, says which Blender answered, its version and its process id.
2. **Find the tool.** The agent doesn't know the name of the tool that changes a light. It asks the bridge's search tool, `find_tools`, for "set a light's power". The search answers with a short list.
3. **Ask for the shape.** Before the first use, the agent asks the bridge what arguments that tool accepts (`bl_describe_op`). MifBlender's tools name the object argument two ways: `object_name` on some (the modifier tools) and `object` on others (the constraint and transform tools). A constraint or a modifier has its own, differently named argument. It could not have guessed that.
4. **Read the current state.** It reads the light and prints its power. Now there is a "before".
5. **Make one change.** It writes the new power.
6. **Read the result fields.** The reply says `ok: true`. The agent also reads the other fields the reply carries, such as a note that the name was taken and a suffix was added.
7. **Read the target back.** A separate read of the same light. It prints before and after, side by side.
8. **Save.**

Eight steps for one number. It looks slow on paper. In practice it's a few seconds, and it's the difference between "the agent says it changed the lamp" and "the lamp is changed, here is the evidence, and it's on disk".

![Sequence diagram of one typed call between the model, the bridge and the editor: find the tool, ask for its arguments, read, write, read the result fields, read the target back, save.](../assets/diagrams/02_typed_call_round_trip.svg)

*Figure: One small change, traced. The read-back is a separate call, not part of the write's reply.*

## Why typed calls beat guessing

You can let a model write a Python script and run it inside Blender. It works often enough to be tempting. Three things go wrong.

**It guesses names.** Blender renames things between versions. The EEVEE render engine has one identifier on Blender 3.6.23, a different one on 4.2.17 and 4.4.0, and the first one again on 5.0.1. A script that hardcodes either name works on some of those builds and fails on the others.

**It guesses shapes.** On Blender 5.2.1 the inputs of a geometry-nodes modifier moved. The value now lives under a key called `value`. A script that writes to `default_value` instead doesn't fail. It creates a new, unused key, and reading that key back returns exactly what was written. Blender goes on using the old value.

**It can't see what it did.** A free script returns whatever it prints. If it prints nothing, the model assumes it worked.

A typed tool doesn't stop a model from guessing. It makes guessing unnecessary, and it makes a wrong guess visible. The bridge can describe each tool's accepted arguments (`bl_describe_op`) before the first call. It refuses a value of the wrong type instead of quietly converting it. It returns a structured result with fields the model can check.

That last sentence was paid for. For a while the add-on read some true-or-false arguments loosely, so the text `"false"` counted as true. Three of the tools that did this destroyed or moved work: one deleted a cutter object it had been told to keep. It reads flags strictly now. The same pass found number arguments that accepted a "not a number" value and stored it, and those are refused now too.

> **What goes wrong: the name that was already taken**
>
> Blender never refuses a name that's in use. Ask for a light called `Key` when one exists and you get `Key.001`, with `ok: true`. Run a build step twice and you have two key lights, both shining, and the scene is twice as bright as you meant.
>
> Deleting the first one doesn't always free the name, either. The deleted object's data can keep it, so the next create still comes back with the suffix, and every later lookup by the plain name finds nothing.
>
> **The habit:** use the name the reply returns, not the name you asked for. Check the reply's "name was suffixed" field. To change something that exists, call the tool that changes it and don't create it again.

### The bridge keeps a journal

Every call that goes through MifBlender is logged. A start record is written to disk before the call runs, so if Blender dies in the middle of a call, the log names the call it died in. The add-on's side panel shows how many calls, refusals and writes there have been, and which agent app made them.

That gives you something a pasted script never does: a record, in order, of what an agent did to your file. When a session goes wrong at two in the morning, the journal is how you find out what happened without taking the agent's word for it.

## The lean tool set: search, call, script

MifBlender 1.5.5 has 741 tools. Loading all of them into a session costs tokens on every turn. Chapter 2 measures how much. So the default set is three:

- **A search (`find_tools`).** "Find me the tool that does X."
- **A caller (`mif_call`).** "Call tool X with these arguments."
- **A script tool (`run_python`).** Run a short Python script inside Blender.

The model searches, finds the typed tool and calls it by name.

The script tool is an escape hatch. Typed tools come first for anything that changes the project. When the agent does fall back to a script, it says which tool was missing, so the gap can be closed. That last part matters: a script used silently hides a hole in the tool set, and the next session falls into the same hole.

There is a second place scripts earn their keep: computation and loops. Working out forty positions on a circle is math, and a script is the right tool for it. Chapter 2 has the cost numbers. So the book's rule has two halves, and they don't conflict:

- **For changing the project:** typed tools first. A script is a recorded exception.
- **For math and loops:** a script is the right tool.

In Blender the script tool has one more property you should know before you start. **It is on by default.** It runs any Python inside Blender with your user's rights. There's no sandbox. You can switch it off in the add-on's preferences, and then the agent is limited to the typed tools. With the switch off, the typed tools don't leave a side door open. Opening a .blend through `bl_open_file` keeps the file's own scripts off unless the call asks for them, and asking needs the switch; the reply's `scriptsRun` says which happened. A driver whose expression Blender would run as Python is refused and taken off again, while plain arithmetic on the driver's variables still works.

## Reading a result: `ok` is not the end of the story

This is the most important habit in the book.

**`ok: true` is not proof.** A write can succeed and not be what you meant. Three examples from Blender, all measured:

- You move an object whose position is animated. The write reads back correctly. At the next frame change the animation puts its own value back.
- You ask for a bevel of a certain width. Blender's overlap clamp, which is on by default, can cap it, and the tool answers `ok`. The width that was actually applied is in a separate field of the reply.
- You cut an opening with a boolean, a difference with the exact solver. The cut is right. On Blender 5.0.1, a part of the cutter that never touched the target was also left behind in the result, wearing the target's material. The reply reported success.

After every write, read the target back and look at it.

**`ok: false` does not always mean nothing changed.** A good tool checks every argument first and only then touches the scene. MifBlender's tools are held to that now. They weren't always. Eighteen of them once refused a bad value *after* their first write, and the write stayed. The worst case: an import was called with "clear the scene first" and a typo in another argument. It deleted every object in the file, and then refused the typo.

A batch (`bl_batch`) is the sharpest case. A batch that fails partway keeps what it already applied, so running it again makes duplicates. One undo call (`bl_undo`) takes the whole batch back. The batch also has a dry run, which avoids the half-applied state: it writes nothing and answers a preview id, and committing that id applies every entry or rolls every one back (Chapter 4).

> **What goes wrong: a refusal that said "nothing was changed", and was wrong**
>
> A tool that sets several properties of a node, `bl_set_node_property`, wrote them one at a time. Given one good property and one that doesn't exist, it wrote the good one, met the bad one, and refused with a sentence that said the node was left alone. It wasn't.
>
> A second tool that sets a material's settings, `bl_set_material_settings`, did the same thing: it changed the blend mode, then judged a later key invalid, and refused with "nothing was changed".
>
> **The fix in the bridge:** check every input first, then write. A refusal that says nothing was changed has to be true.
>
> **The habit for you:** after any refused call, re-read the target. Read the `error` and the other fields, not just `ok`.

So the loop is always:

1. Read the current state.
2. Make one change.
3. Read the result fields, not just `ok`: the error, the outcome, any "nothing modified" flag.
4. Read the target back.
5. Save.

Write it on a sticky note. Put it in your project's instruction file (Chapter 3 shows how). An agent that follows these five steps makes slower mistakes, and slower mistakes are cheap.

## The two silent killers

### A busy main thread

The add-on does its work on Blender's main thread, one job at a time. While that thread is busy, every other call waits behind it. A long bake, a render, a file browser left open or a simulation holds the line, and from the model's side calls time out while Blender looks alive.

This is why the status call, `bl_status`, is special. It doesn't wait in the queue the way other calls do. It gives up on the line after 5 seconds and answers with the call that is holding the line and for how long. Every other call can wait minutes.

Two time limits matter, and their order matters more. The add-on gives up on a job after 150 seconds by default. The tool server gives up waiting after 180 seconds. The add-on has to give up first. When those two were the wrong way around, the server told the agent a call had failed while Blender went on changing the scene for several more minutes.

![Three calls waiting in one queue for Blender's main thread, a status call that steps around the queue, and four time limits on a scale: 3, 5, 150 and 180 seconds.](../assets/diagrams/09_one_line_in.svg)

*Figure: One line into Blender. The status call is the only one that doesn't wait in it.*

> **What goes wrong: a timed-out call that ran 23 minutes later**
>
> A script asked for a texture bake and gave up waiting after ten minutes. It moved on and swapped in the material the bake was supposed to produce. Twenty-three minutes after the bake was first requested, Blender ran it, on a scene that had since changed. The maps came out with black holes in them.
>
> The cause was the queue. That Blender was running without a window, and in that mode the add-on serves one connection until it closes. The script was holding a connection open while a helper process sent the bake request on a second one. The request sat waiting. Nothing in it said its sender had stopped listening.
>
> **The fix in the bridge:** every request now carries a deadline. A request that arrives after its sender gave up is refused and logged, with a field that says nothing was written.
>
> **The habit:** a timeout means the outcome is unknown. It doesn't mean "no". Before you retry, ask the call log (`bl_call_log`) what happened to the first call.

### An unsaved file

Nothing an agent builds outlives the Blender process until the file is saved. So:

> **Save after every stage.** Never batched up for the end. Build, check, save. Then the next stage.

Saving has a trap of its own in Blender. A save throws away datablocks nothing uses: a material you made and haven't assigned yet, a node group nothing points at. That's data loss caused by a successful operation. The tools that clear a scene do the same sweep across the whole file, not only over what the call removed.

Assign a thing before you save or clear. And take a copy of the file before any large rebuild. A save protects you from a crash. A copy protects you from the edit.

### A related trap: the picture that looks like nothing happened

Blender's Solid viewport shading ignores materials and lights by design. A scene with dozens of materials and lights looks flat gray in it. An agent can build a correct lighting pass, and you can look at your screen and see none of it.

Before anyone builds more, read the viewport's shading mode. Only the rendered mode shows what will render.

## Destructive operations have no undo you can count on

Some calls are hard to take back:

| Kind of call | The hazard |
|---|---|
| Importing a mesh with the default "clear the scene first" | It deletes the objects of the scene it imports into, before it imports. An object also linked into another scene is kept. Asked for the whole file (`clear_scope`), it deletes every object in every scene. The reply lists what was deleted. |
| Clearing a scene, or purging unused data | The sweep covers the whole file. A material made but not yet assigned goes too. |
| Running a script | Arbitrary. It sits outside every guarantee in this chapter. |
| Anything, in a file that holds a fluid simulation | No undo steps are recorded while the file holds a fluid domain. |

MifBlender has an undo tool, `bl_undo`. It steps back one bridge call at a time, and no further than Blender's own undo limit, which is 32 steps by default. Files that were exported, rendered or saved stay as they are. Undo is a convenience. It isn't a backup.

**Know what's on disk and what isn't.** Before your first session, write two lists: what you can get back (from git, from a copy of the file) and what you can't. Back up the second list.

## When the bridge can't see it, say so

Some things can't be read through the Blender tools: what a game engine does with your file after import, how a store's reviewer will judge it, whether a shape looks right. The honest move for an agent is to say "I can't verify this from here" and name who or what can. The dishonest move, which models make without meaning to, is to reason from file names or from what a tool is called.

Looks are the hard case in Blender. An agent can measure a dimension, a count or a distance. It can't judge a material or a silhouette without rendering and looking, and under pressure it skips the look. MifBlender can return a render to the model as a picture (`bl_render_still`), so "render it and look at it" is a tool call, not a favor you have to do.

Put this in your instruction file as a rule: *if you can't verify something through a tool, say so and tell me how I could check it.*

## What's free and what isn't

**MifBlender is free.** It's the add-on and a Blender-only tool server. You install it with one command from the Python package index, and you don't need Unreal Engine or anything paid to use it. Everything in Chapters 4 to 13 of this book that happens inside Blender uses only MifBlender.

**MifBridge is the paid product.** It adds the Unreal Engine side: a plugin inside Unreal Editor, one server that drives both programs, and the hand-off tools that send a model from Blender to Unreal and check what arrived. Those hand-off tools are left out of the free server, because each one is half Unreal. Parts of Chapters 13 and 14 need MifBridge, and each of those parts says so.

The Blender tools are one body of code. The free server is derived from the paid one automatically, and a test calls every kept tool except 11 slow ones through both and requires the same answer.

![Two columns: MifBlender, free, with the add-on, a Blender-only server and every Blender tool; MifBridge, paid, adding the Unreal plugin, one server for both programs and the hand-off tools.](../assets/diagrams/08_free_and_paid.svg)

*Figure: What's free and what needs MifBridge.*

## A worked example: reading a session transcript

Here is a short, made-up exchange in the style of a real session. Read it the way you'll read your own agent's output. The comments on the right are what you should be thinking.

```
agent> status                              # a cheap read first
bridge> ok: true, Blender 5.2.1, pid 4120

agent> search "set a light's power"        # find the tool, don't guess it
bridge> 3 matches ...

agent> describe the light tool             # ask for the shape before first use
bridge> accepts: name, energy, color, ...

agent> read  Key
bridge> ok: true, energy 600               # the "before"

agent> write Key energy = 900
bridge> ok: true                           # ok is not the end

agent> read  Key
bridge> ok: true, energy 900               # the "after", from a separate read

agent> save
bridge> ok: true
```

Now the same change, going wrong:

```
agent> create light Key energy = 900
bridge> ok: true, name: Key.001, nameWasSuffixed: true
```

A careless agent reports "the key light is now 900". A careful one reads the suffix field, sees that it made a second light, deletes the copy and calls the tool that changes the first one. If your agent's transcript doesn't show it reading that field, your instruction file is missing a line.

And a third version:

```
agent> write Key energy = 900
(no reply for 180 seconds)
```

A careless agent retries. A careful one calls status (`bl_status`), which answers even when Blender is busy and names the call holding the line. When the line is free, it asks the call log (`bl_call_log`) whether the write ran, or reads the light. Chapter 3, Rule 8, explains why.

## A prompt that works

> Before you change anything, read the current state of the thing you're about to change and print it. Make one change. Then read it back and print the before and after side by side. If any call returns `ok: false`, re-read the target before deciding what happened. Save after each stage.

## Checklist: before you let an agent touch Blender

- [ ] Blender is open, the add-on is enabled, and its panel says it's listening.
- [ ] One status call (`bl_status`) answered, and the process id in the reply matches the panel.
- [ ] You know which three tools are the lean default, and whether the script tool is on.
- [ ] You know what you can get back and what you can't, and you've copied what you can't.
- [ ] The agent's instructions say: read back every write; after a refused call, re-read the target; use the name the reply returns.
- [ ] The agent saves after every stage.
- [ ] You know that a timeout means "unknown", and that the status call and the call log (`bl_call_log`) are how you find out.
