# Chapter 3. The rules that save you

## What you'll be able to do after this chapter

- Name the eight rules behind almost every expensive mistake in agent-driven 3D work.
- Spot each failure from its symptom, before it costs a day.
- Write the rules into your project's instruction file, so the agent follows them without being reminded.

Every rule here was paid for. Each comes with the incident behind it: what it looked like, what was actually wrong, the fix and the habit that prevents it.

A word on how to read the incidents. Some of them happened in a game engine's editor or in a test harness, not in Blender. That's on purpose. The rules aren't about one program. Each one is about a way that a confident, capable worker (a model, or you) reaches a wrong conclusion and then builds on it. After each rule there's a short section, "In Blender terms", with the same failure as it was measured in Blender.

## Rule 1. Measure before you edit. Reproduce before you explain.

### The incident

One editor operation kept killing the editor. A guard was added that refused the call in the case everyone believed was the trigger: a map among the things that referenced the asset. The guard fired correctly all night. Then the editor died again, in a case with no map involved at all. The guard could not have fired, and the editor died anyway.

Two days had gone by with the crash treated as something only a debugger could answer. The notes listed three candidate causes. All three were wrong, and each would have produced a guard that looked complete. The first guard was itself the lesson: it had been written from one test case in which a map happened to be involved, so it encoded "map" when the real condition had nothing to do with maps.

The real cause was a five-link chain inside the engine. The bridge runs every call in the engine's unattended mode, on purpose, so that a dialog can't freeze it. The engine function being called builds a report dialog and shows it unconditionally. In unattended mode, the engine's window code returns at once without showing anything. The dialog's code then reads a result that was never filled in. An internal check fails on the empty value, and the editor is gone.

Maps had nothing to do with it. Three searches of the engine's source found the whole chain, once someone looked.

### The habit

- Before you write "the cause is X", reproduce X.
- A mechanism has to explain the case that *didn't* fail, too. If your cause would also have killed the run that survived, it isn't the cause yet.
- When you're told to "read the evidence before widening the fix", do that. The instruction was in the notes all along.

### The second incident: four failures, each different

An agent was building ground for a level. A stretched plane looked wrong. Mixed materials looked wrong. A tile grid looked wrong. Two thousand instanced rock meshes looked wrong. Each attempt failed *differently*, which kept suggesting the next parameter to tweak.

Then a simple measurement gave a strange answer. A mesh was spawned so its size could be read. The call said `ok: true` and returned a valid path. The bounds read back as zero by zero by zero, for every mesh tried. The obvious reading was that these meshes couldn't be loaded. That was wrong, too. The spawn call had never read its mesh argument at all. It spawned an empty actor and reported success. A different, bulk spawn tool did honor the argument, which is why nobody had noticed.

> **When repeated attempts at one goal each fail in a new way, stop tuning and ask what capability is missing.**

![A loop: reproduce, name a cause that explains the surviving run, make one change, read back, with an exit to stop tuning when each attempt fails in a new way.](../assets/diagrams/05_measure_before_edit.svg)

*Figure: Rule 1 as a loop. Nothing is edited until the failure has been reproduced.*

### In Blender terms

- **Three wrong diagnoses of one boolean.** A cut for a vehicle's grille rendered as a blank slab across the whole front. Three causes were named and each was disproved by a measurement: the shell is open (it wasn't), the cutter breaks through the panel (re-sized from measured vertices, no change), the cut is doing a union (a cube cut from a cube was clean). The real cause was four vertices of the cutter's front face left outside the body. A wrong idea of a failure survives if you only measure the thing you suspect.
- **Four rounds on a pattern that should not exist.** A painted metal surface looked cloudy. Four rounds went into narrowing a two-color mix. None could work, because the target was one flat color and a mix can only get narrower. "Less of it" and "none of it" are different instructions.
- **"The engine ignores this setting."** A report said bounce did nothing on one Blender build. Measured in a clean scene, bounce worked, and faded as the simulation's step rate rose. The scene had fixed the step rate at a value where bounce is gone. Judge "the program ignores X" only after you've varied what the scene held still.

## Rule 2. Never guess a shape. Ask for it.

### The incident

An agent wanted to check whether one call kept a promise its own hint made. It took four attempts.

| What was guessed | What was true | What the reply looked like |
|---|---|---|
| A tool name | It doesn't exist | "Not an endpoint on this build", which reads as a removed feature |
| One key name for an actor | The key has a different name | "Missing path", which reads as a broken argument |
| The right key for the wrong kind of target | This call needs a different id | A refusal that gave a *count* where a list of names was expected |
| A plural argument name | The argument is singular | "0 found", which reads as an empty project |

Three of the four failures looked like real bugs in the product. The third was the dangerous one. It looked exactly like a real defect the same project had found that week, and it was written up as a finding before the fourth attempt showed that the call had never been asked the right question.

The rule "ask, don't guess" is usually sold on efficiency: one call instead of three. That undersells it. The real cost of guessing isn't the wasted calls. It's a **plausible wrong answer about your project**.

### The habit

- Ask the bridge for a call's accepted arguments before the first use. MifBridge has a describe call for this.
- If an argument is rejected, ask again. Don't try aliases.
- On one set of benchmark tasks, all ten unknown-argument failures were on tools the agent had never looked up.

There's a second lesson hiding in the same incident. Asked correctly, the first good reply came back with an empty list, because that particular object really had nothing in it. An empty list is what you'd see if the field worked. It's also what you'd see if the field were always empty. Only a subject that *has* something in it tells the two apart. That's Rule 3.

### In Blender terms

- **A key that accepts anything.** Chapter 1 told this one: on Blender 5.2.1, writing a modifier input under the wrong key name succeeds and reads back. The rule covers the name of a dictionary key as much as the name of an argument.
- **An identifier that differs by build.** The same geometry-nodes input is called `Input_0` on Blender 3.6.23 and `Socket_2` on 4.4.0. On the older builds a write under the wrong one doesn't raise. It creates an unused property. Take the identifier from the tool that lists the group's interface.
- **Radians.** Rotations are in radians on the transform tool and on every create call. A small angle in degrees goes through without a word: 20 is read as 20 radians. Only a value past a full turn draws a refusal on a create call or a warning on the transform tool.

## Rule 3. An empty result must fail.

### The incidents

**The check that passed on nothing.** Three times in one day a test was written, run, reported green, and proved nothing. One looked a field up under the wrong name, found nothing, compared nothing with an empty value, and passed. One checked that a field was present on every row, and it was: present on every row, and wrong on 301 of 1,475. Two were caught only because a different assertion beside them failed loudly. The shape behind them is mechanical. Over an empty list, "all rows carry the right value" is true. So a call that returns nothing at all, which is very often the exact failure the test was written to catch, passes every check written to inspect its result.

**The count that was a number.** A describe call reported how many nodes a graph held. On newer engine versions it answered 0 for every graph, because the engine had moved the data to a new field and left the old one in place, emptied. The old field was *found* and *empty*. The test suite passed on three engine versions, because it checked that the count "is a number", and 0 is a number. Its "pick the graph with the most nodes" loop compared counts that were all 0, took the first, and passed.

**The scanner that couldn't see the bug.** A scanner was written to find messages that advise using a tool that doesn't exist. It printed "no findings". Minutes later, three live mentions of a non-existent tool turned up in the very files it had scanned. The scanner looked for a verb next to the name ("use X", "call X"). The bad mentions were in menus, which have no verb.

### The habit

- **Assert the value, not the presence.** "Is a number" isn't a check. "Is 31" is.
- **Test against known content.** A zero is only visibly wrong against something you *know* has things in it.
- **A checker that reports "clean" has proved nothing until you've run it against a known instance of the bug it hunts.** Plant one. Watch the checker find it. Then trust its silence.

### A special case: both reads failed

Read a value, do a thing, read it again, assert they match. It's the most natural test shape there is. When the read is a bridge call that can fail, "nothing equals nothing" is green.

One probe compared an object's position before and after an operation and printed "unmoved, the guard held". Both reads had failed. It compared an empty reply with an empty reply, and would have printed that line whatever happened.

Two rules, and the second is the one that saves you:

1. Assert the read *succeeded*, then assert what it says.
2. Prefer a claim the failing path can't satisfy: a concrete expected number, or a count that could only come from the code path you mean. "Zero objects were moved" beats "the position didn't change", because a broken read can't fake it.

### In Blender terms

You'll see this rule again in every later chapter:

- The placement audit, `bl_audit_placement`, runs only the tests you switch on. Called bare, it answers `ok` with every total at zero, having compared nothing. That's a clean bill of health over a scene nobody audited.
- A count of the sequencer strips in a scene read 0 on Blender 5.0.1 and 5.2.1 in scenes that had strips. Blender had renamed the list, and the code read the old name with a "default to empty" fallback.
- A mesh statistics read, `bl_mesh_stats`, has an "evaluated" block that is empty when the object has no modifiers. Code that read triangles from that block, with a fallback to an empty value, silently dropped every such object.
- The mesh quality check, `bl_mesh_quality`, doesn't list open edges among its concerns. A hole shows up only in one count, which you have to read.

![Two rows: a scan of nothing reported as clean, and the same check run on known content that fails when the result is empty.](../assets/diagrams/06_empty_result_must_fail.svg)

*Figure: Rule 3. A check that passes over nothing has proved nothing.*

## Rule 4. A success code is not evidence.

### The incidents

**Three suites that asserted nothing.** A guard was added around a section of three test files. Two of them then exited with code 0, which was what the author was looking for, and they were nearly recorded as verified. They had printed no pass-and-fail line at all. The guard had accidentally swallowed the last lines of the program, including the line that returns the failure count. On one branch the program fell off its end, returned nothing, and "nothing" became exit code 0. A suite that found failures would have reported success.

**Output sent to nowhere.** A cleanup script deleted an old object before making a new one, and sent the call's output to nowhere to keep the log tidy. The delete needed a confirm argument and was being refused every time. Nobody saw the refusal. The script then printed "removed" regardless, because the transfer tool it used exits 0 on any reply at all, including a reply that says the call failed. Three whole terrains piled up on top of each other, with a leftover sky on top. The flickering and the black sky that resulted were blamed on the terrain's material for several rounds.

**`executed: false`.** A recorded clip asked for slow motion with a console command. The call answered `ok: true, executed: false`. Nothing read `executed`. The clock never changed, and a whole clip went out at full speed: the moment it was made to show lasted five frames.

**A failure written as a note.** Six tools each checked their own result, found it wrong, and reported that as a text note on a success reply. One note literally said to treat the reply as a failure despite `ok: true`. Any caller writing the ordinary "if ok" got a silent false success.

### The habit

- Read the summary line, not the exit code.
- **Exit code 0 with no output is a result to stop and read.**
- Never send a state-changing call's output to nowhere.
- A failure must be a failure (`ok: false`), not a note attached to a success. If you find a tool that does otherwise, report it.

### The opposite trap: "ok, not verified"

Some calls have no way to read their own effect back. They can answer "ok, not verified". That isn't a failure.

On one game, the build marked a terrain clear as failed for that reason. An agent called it once more "to see the reply". The second call cleared 607,370 cells of freshly built islands. Rebuilding took 7 minutes.

> **Never re-send a destructive call to look at its answer.** Judge it by `ok`, and check its effect another way: count the cells.

### In Blender terms

Blender's own operators answer "finished" in cases where nothing happened. Each of these was measured:

- A render returns finished whether or not a file appeared. The render tools check the disk and report whether a file was written.
- A texture bake with no image to bake into returns finished, writes nothing and reports no error. The bake tool, `bl_bake_texture`, fills its target with a marker color first and refuses if the marker is still there afterward.
- On Blender 5.2.1 an audio mixdown answers finished before a byte exists on disk.
- A knife projection run without a real window answers finished and cuts nothing.
- Blender's own operator for moving a modifier in its stack doesn't raise when it declines the move. `bl_set_modifier` compares the stack before and after and refuses a declined move. Read the stack back (`bl_list_modifiers`).

The habit is the same each time. Don't ask "did it say finished". Ask for the thing that only exists if the work happened: the file's size, the stored frame count, the new vertex count.

## Rule 5. Verify the right thing.

### The incidents

**Verified, and garbage.** Chapter 1 told this one. A value was written to a geometry-nodes modifier under the wrong key. The read-back returned exactly what had been written, so the check said success. The write landed. Blender never used it. The check and the write shared an input: both used the same wrong key, so both agreed on the same wrong answer.

**Verified, and gone.** Three terrain writers answered ok, and one of them added "verified: every sample was read back and matches what was sent". Later the edit was simply gone. On that kind of terrain, the surface the tools wrote to is an *output*. The engine regenerates it from layers whenever something asks for a rebuild. The write lasted until the next rebuild. The read-back ran before that, so it passed.

This one lived for two weeks because of two correct measurements, both misread. On one engine version, a write was gone two seconds later. On a newer version, the same experiment waited ten seconds, found the write still standing, and concluded the hazard was absent there. It wasn't. Nothing had asked for a rebuild during those ten seconds.

> **Waiting is not the event.**

### The habit

- A check must not share an input with the thing it checks.
- "The write landed" isn't "the value was understood".
- A persistence test must *cause* the event that would destroy the write: the rebuild, the reload, the rejoin. Waiting a while proves nothing.

### In Blender terms

- **A range that reads back and isn't held.** A cloth cache was baked for frames 1 to 60, then asked for 1 to 120 without being cleared. Every field said the bake held 1 to 120, and it was marked baked. The count of frames actually stored was still 60. Only that count and a warning told the truth.
- **A particle cache.** Measured on Blender 4.4.0, a particle cache bakes over the scene's frame range, whatever range you write on the cache. One scene went out with its fountain frozen at the nozzle from frame 251 of 600, and stills taken at three points in the clip could not show it. A still can't show that nothing moves.
- **A check in the wrong process.** A guard stepped a simulation inside the live session and passed. The clip was rendered by a second Blender from the saved file, where an unbaked rigid body doesn't move. The guard and the render were different programs. Chapter 11 covers this.

## Rule 6. Ports belong to whoever is listening.

### The incidents

**A day-old Blender.** A test that had always passed failed during a routine sweep. The test assumed a fresh scene with one closed cube. The mesh it found had open edges. The sweep had no way to start a Blender, so it had used whatever was already answering on the port. The status reply (`bl_status`) named a process id, and that process had been started the evening before. It had been through hours of unrelated work.

**Two listeners, one port.** With the ordinary socket setting on Windows, two programs both bound the same port and both began listening, with no error. Two Blenders set up that way would both say "listening", and calls would reach one of them at random. The add-on now binds its port exclusively, so the second one refuses to start.

**The copy that wasn't the code.** New tools were added to the add-on and were "not there" in Blender. Blender loads an add-on from its own folder, not from wherever the files are being edited, and the installed copy was days old. Work had been checked against code that was not the code anyone was reading. The status reply now carries a hash of the add-on's source, so "which copy is answering" is a field you can read.

A port collision doesn't look like an error. It looks like a tool that connects, answers, and quietly talks to the wrong program.

### The habit

- Every Blender gets its own port, set *before* a session uses it.
- When a call answers strangely, check who owns the port. The status reply carries the process id, and the add-on's panel shows the same number.
- Close only what you opened, by its process id.

### Ownership is a measurement, not a list

It's tempting to keep a table: this port is the main editor, that one is the test editor, everything else is scratch. Tables go stale. A port belongs to whatever process is listening on it *right now*. Read the process id and the program before you drive anything.

A stale ownership table is worse than none, because it grants permission the machine never gave. "Everything else is scratch" is the sentence that lets an agent write into a live editor it had never heard of.

![Two sessions, two ports and two Blenders, each with its process id, and a third Blender whose attempt to take a port in use is refused.](../assets/diagrams/07_port_and_pid.svg)

*Figure: Rule 6. Read the process id before you drive a port.*

## Rule 7. Validate before you create. An ignored argument is worse than a rejected one.

### The incidents

Chapter 1 told two of these: the import that deleted every object in the file and then refused a typo, and the refusals that said "nothing was changed" after something had been.

A third: a curve was created, and on the next line one of its settings was given a value Blender rejects. Blender raised the error with the curve already made. The call failed, the leftover curve stayed in the file with no users, and it held its name, so the next attempt to create the curve under that name got a suffix.

A fourth, the ignored kind: a batch entry (`bl_batch`) written in the flat form, with its arguments beside the tool's name instead of inside the entry's parameters, ran the tool with no arguments at all. The add-on read parameters from one place only and ignored everything else in the entry.

### The habit

These three are written for people who build tools, and MifBridge follows them:

- Check every input first, then create, then apply.
- Parse into scratch memory and publish only on success.
- Every optional argument is either acted on or refused with a reason.

For you, as the person running the agent, the rule is shorter:

> **After any failure, re-read the target.**

And when you ask an agent to write a tool, a build script or an export step for your own project, hold it to the same three lines.

## Rule 8. A timeout isn't a "no". A busy main thread is a queue, not a crash.

### The incidents

Chapter 1 told the first: the texture bake that timed out for its caller and ran 23 minutes later on a changed scene.

Here's a second, from Blender. Two bake passes at a large size, run at a high sample count, each ran past the add-on's 150-second limit. The driver treated each refused pass as a failed material and threw away the whole set, including the passes that had finished. Those two passes read one value per texel and gain nothing from more samples. At 2 samples both finished and the set was usable. The "failure" was a setting.

And a third that isn't about Blender at all.

**The crash that wasn't.** A background service that turns bug reports into work had not run for five days. Nobody noticed, because a watcher that isn't running makes the same output as a watcher with nothing to do: silence. Its log ended with three network errors and then nothing. That was written up as "the service exits on a network error". It's a tidy story, and the log itself disproves it. The service recovered from the first two errors and logged the third. A program that exits on an error can't log the one after it. The real cause was a wait. When a report arrived with no editor running, the service stood waiting for one for a quarter of an hour, printing "waiting" lines to its console the whole time. That looked like a program that had wedged, so a person stopped it, which is the right response to a wedged program. The "waiting" lines were printed but never logged, so the file anyone would inspect afterward was clean.

The fix was to ask once and tell "there is no editor" apart from "the editor is still coming up". Only the second is worth waiting for.

### The habit

- **A call that timed out may have run.** A call that ran past the time limit may still finish. A timeout tells you the outcome is unknown. It doesn't tell you the outcome is "no".
- **Ask the call log (`bl_call_log`).** It lists each call's result once it ends, and after a crash it names the call Blender died in.
- **Don't retry blind.** If the first call did run, a second one does the thing twice. In Blender that usually means a duplicate with a suffix on its name.
- **When calls time out and Blender looks alive, call status (`bl_status`).** It names what holds the line.
- **For work that's long by nature, use the tools built for it.** Animation renders (`bl_render_animation`) and multi-map bakes (`bl_bake_texture_set`) run in a second Blender and are polled for status. They aren't held inside one call.
- **Silence is not health.** If something is supposed to run on its own, make it say so regularly, and notice when it stops.

## The meta-rule: a second reader

The best defect finder in all of this wasn't a tool. It was a second, independent reader: another agent session, given the code and *not* the first reader's conclusions.

Why not the conclusions? Because a reader handed a conclusion tends to hand it back confirmed. A reader handed only the code has to form its own view. When the two views disagree, one of them is wrong, and finding out which is where the defect is.

Disagreements between two readers surfaced two real defects in one night.

In Blender work the second reader is often a second *instrument*. A checker and the thing it checks shouldn't share a blind spot. One thumbnail renderer had no surroundings for a surface to reflect, so every metal looked nearly black in it, and two wrong conclusions about materials came out of one pass before the same textures were seen in a lit scene.

## Put the rules where the agent reads them

Rules in your head don't help the agent. Put them in the project's instruction file: for Claude Code, `CLAUDE.md`; for Codex, `AGENTS.md`. The agent reads it at the start of every session.

Three things make an instruction file work:

- **Short.** One line per rule. Under 60 lines for the whole file.
- **The habit, not the story.** The stories are in this book. The agent needs "after any failed call, re-read the target", not three paragraphs about a canceled transaction.
- **Updated the same day.** When a new rule gets paid for, add it that day. A rule you mean to write down later is a rule you'll pay for twice.

### A worked example: the rules section of an instruction file

This is a sketch. Yours will grow its own lines.

```
## Rules

- Call status first. Tell me the Blender version and the process id.
- Read the current state before changing anything. Read it back after.
- A refused call may still have changed something. Re-read the target.
- Ask the bridge for a tool's arguments before first use. Never guess names.
- Use the name a create call returns. Check whether a suffix was added.
- Rotations are radians.
- Assert values, not presence. An empty result fails.
- "Finished" is not evidence. Check the file, the frame count, the vertex count.
- A timed-out call may have run. Ask the call log before retrying.
- Bake physics, then save, then render. Never render an unbaked simulation.
- Look at a render before you judge how something looks.
- Save after every stage. Assign a material before you save or clear.
- When a typed tool refuses, stop and tell me. Don't route around it with a script.
- If you can't verify something through a tool, say so and say who can.
- Never publish, upload or post anything. I do that.

## Crashers found on this project

- (sequence) -> (safe alternative)   # add the same day one is found
```

Appendix C (job 00) has the prompt that makes an agent write this file for you.

### How to tell whether it's working

Read a transcript. You're looking for the habits, not for obedience in general:

- Is there a describe or search call before the first use of each tool?
- Is there a read before and after each write?
- After a failed call, is the next call a read of the target?
- When a test "passed", did the agent paste the total line, or only say so?
- When something couldn't be checked, did the agent say that in plain words?

If one of these is missing, don't scold the agent in chat. Add or sharpen the line in the instruction file. A chat correction helps this session. A line in the file helps every session after it.

## A prompt that works

> Before you tell me the cause of this bug, reproduce it and show me the reproduction. Then show me why the cases that didn't fail didn't fail. If your explanation doesn't cover those, it isn't the cause yet.

## Checklist: the rules in your project file

- [ ] Reproduce before you explain; a cause must explain the case that survived.
- [ ] Ask for a call's arguments before the first use; never try aliases.
- [ ] Assert values, not presence; test checkers against a known bad case.
- [ ] Read the summary, not the exit code; exit code 0 with no output means stop.
- [ ] A check doesn't share an input with what it checks; persistence tests cause the destroying event.
- [ ] Every editor has its own port; close only what you opened, by process id.
- [ ] After any failed call, re-read the target.
- [ ] A timeout may have run: call status (`bl_status`), then ask the call log (`bl_call_log`), before any retry.
