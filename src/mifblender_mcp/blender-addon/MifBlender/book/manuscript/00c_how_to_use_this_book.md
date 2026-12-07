# How to use this book

## Who it's for

You use Blender, or you're learning it, and you want an AI agent to do real work in it: build props, set up materials, rig, animate, light, render and export. You're comfortable in a terminal. You don't need to write Python. You do need to know Blender well enough to look at a result and say whether it's right.

## What the book is

It's a field manual. It was written from the working files of real projects: the bridge's own documents, a long log of things that went wrong and what fixed them, and a record of several hundred facts about Blender's behavior, each one measured and dated.

Almost every rule in the book was paid for. Someone lost an afternoon, a render or a night's work, and then wrote down what would have prevented it. You get the rule and the story behind it, so you can tell when the rule applies to you.

It's the first book in a series of five. The others cover Unreal Engine, Unity, UEFN and Roblox. Chapters 1 to 3 of every book in the series teach the same method, adapted to that book's program. If you've read them in another book, skim them here for the Blender parts: the "In Blender terms" sections in Chapter 3, and the setup in Chapter 2.

## What's free and what isn't

**MifBlender is free.** It's the Blender add-on and a Blender-only tool server, installed with one command. Chapters 1 to 12, the file exports, scene audits, print tools and Roblox checks in Chapter 13, and the checks in Chapter 14 need nothing else.

**MifBridge is paid.** It adds Unreal Engine and the tools that hand a model from Blender to Unreal and check what arrived. One section of Chapter 13, one tool in its Roblox section that plays a clip in Roblox Studio, and parts of Chapter 14 need it. Each says so.

## How each chapter is built

Every chapter has the same parts:

- **What you'll be able to do.** Three or four plain goals.
- **The method.** What to do and why, in order.
- **Worked examples.** A short session or a plan with checkpoints. Examples marked "made-up" are illustrations, not measurements.
- **"What goes wrong" boxes.** Real incidents. Each one says what it looked like, what was actually wrong, and the habit that prevents it.
- **A prompt that works.** One prompt you can paste. It teaches the agent the habit the chapter is about.
- **The chapter checklist.** Tick a line only when you have evidence for it.

## Three ways to read it

**Front to back, building as you go.** Read Chapters 1 to 3 before you let an agent touch Blender. Build your first scene with Chapter 4. Then take Chapters 5 to 12 in the order your work needs them. Export with Chapter 13. Read Chapter 14 only if you make assets for a game you don't have the source project for. Chapter 15 is the version table.

**As a reference.** Something broke. Go to Appendix B, find the symptom in "Find a check by what went wrong", and read the section it points to.

**As a script for your agent.** Appendix C holds the guided prompts: eight jobs, split into steps, each with a checkpoint. Paste one step at a time. Don't paste the next step until the checkpoint passes.

## Words the book uses carefully

- **Build** means make or prepare. A build step puts something into the scene.
- **Export** means write a file for another program.
- **Release** means make a version available to testers or users.
- **Publish** means go live. Always by a person.

- **The agent** is the AI model running in an agent app such as Claude Code or Codex, with tools.
- **The bridge** is MifBlender: the add-on inside Blender, plus the small server that offers Blender's actions to the agent as tools. MifBridge is the larger product it's part of.
- **A build**, as in "Blender build", is one exact version of Blender, such as 5.2.1.
- **You** are the person. You decide what gets made, you judge how it looks, and you decide what gets released.

## What you need

- Blender. The book's tests ran on five builds, listed in Chapter 15.
- MifBlender, installed (Chapter 2).
- An agent app that can use tools. The book names Claude Code and Codex where their file names differ. The method doesn't depend on either.
- For one section of Chapter 13 and parts of Chapter 14: MifBridge and Unreal Editor. For the Studio clip tool in Chapter 13: MifBridge and Roblox Studio.

## A note on honesty

Where a claim in this book rests on a single measurement, on one machine or on one Blender build, it says so. When you write your own project notes, do the same. A notes file that separates "measured" from "guessed" is worth ten that don't.
