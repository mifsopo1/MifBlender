# Contents

**Front matter**

- Title page
- Disclaimer
- How to use this book
- Contents

**Part 1. The method**

*Chapter 1. How an AI agent drives Blender*

- Three programs, three jobs
- Why typed calls beat guessing
- The lean tool set: search, call, script
- Reading a result: `ok` is not the end of the story
- The two silent killers
- Destructive operations have no undo you can count on
- When the bridge can't see it, say so
- What's free and what isn't
- A worked example: reading a session transcript
- Checklist: before you let an agent touch Blender

*Chapter 2. Setting up MifBlender, and keeping a session's cost down*

- Setup in four steps
- Where the money goes
- The setup that measured best
- Six habits that keep a session cheap
- Measure it yourself
- What "cheap" must never mean
- Checklist: session cost

*Chapter 3. The rules that save you*

- Rule 1. Measure before you edit. Reproduce before you explain.
- Rule 2. Never guess a shape. Ask for it.
- Rule 3. An empty result must fail.
- Rule 4. A success code is not evidence.
- Rule 5. Verify the right thing.
- Rule 6. Ports belong to whoever is listening.
- Rule 7. Validate before you create. An ignored argument is worse than a rejected one.
- Rule 8. A timeout isn't a "no". A busy main thread is a queue, not a crash.
- The meta-rule: a second reader
- Put the rules where the agent reads them
- Rules
- Crashers found on this project
- Checklist: the rules in your project file

**Part 2. Building in Blender**

*Chapter 4. Your first scene, start to finish*

- The shape of a session that works
- Step 1: status
- Step 2: read the scene
- Step 3: build one thing
- Step 4: read it back
- Step 5: look
- Step 6: save
- Taking it back: undo, batch and delete
- A worked example: a desk lamp, with checkpoints
- Proving what the session did
- Checklist: first scene

*Chapter 5. Modeling*

- What an agent models well
- Three meshes in one object
- Building blocks: primitives and modifiers
- Booleans
- Bevels
- Working on part of a mesh
- The game-ready check
- Contact, overlap and placement
- Placing and arranging objects
- Building to reference images
- Where roofs meet
- The builders
- Geometry along a path
- Lattices, metaballs and text
- Far from the origin
- Sculpting, briefly
- Shaping a model to a drawing
- Checklist: modeling

*Chapter 6. Materials, UVs and baking*

- How a material is put together
- Procedural textures and their three defaults
- UVs
- Baking
- Vertex colors
- Toon and stylized looks: the engine decides
- One look across many files
- Judging a material
- Checklist: materials, UVs and baking

*Chapter 7. Rigging*

- Bones
- Binding and weights
- Changing an armature after it's built
- Generating a control rig
- Posing, and the twist nobody measured
- Auditing a rig
- Shape keys
- A stylized character on an existing Unreal skeleton
- Exporting a rigged mesh
- Checklist: rigging

*Chapter 8. Animation*

- A key lives on a datablock
- Where is it, really?
- Actions
- Editing a clip without changing its motion
- Keys, channels and markers
- Layering motion
- Drivers
- Modifiers on curves
- Baking motion
- Limbs through the body
- The frame range
- Shape keys and geometry-node inputs
- Sound, briefly
- Reading an animation's timing
- Getting animation out
- Grease Pencil from animation
- Checklist: animation

*Chapter 9. Lights, cameras and the world*

- Lights
- Cameras
- The world
- Reading the result
- Lights and cameras don't travel with meshes
- Checklist: lights, cameras and the world

*Chapter 10. Geometry nodes*

- What the node tools do
- The object that vanishes
- Links
- Inputs
- What generated geometry doesn't carry
- Zones
- Mesh attributes
- Working on a whole graph
- The shader side
- A worked example: scatter stones on a ground plane
- Checklist: geometry nodes

*Chapter 11. Physics and particles*

- A simulation is stepped, cached and baked
- Bake, then save, then render
- Proving a bake
- Rigid bodies
- Soft bodies and cloth
- Force fields
- Keeping a simulation without simulating
- Particles
- Smoke, fire and liquid
- Painted surfaces
- Checklist: physics and particles

*Chapter 12. Rendering and compositing*

- Look first
- Choosing an engine
- Measuring before the long render
- Stills
- Animations
- Review renders
- Running Blender with no window
- Color management
- View layers and passes
- The compositor
- Drawn lines
- Cutting in the sequencer
- Comparing against a reference
- Checklist: rendering and compositing

**Part 3. Getting it out**

*Chapter 13. Export and hand-off*

- A file can be valid and empty
- The mesh export tool writes FBX, on purpose
- Where a point lands in Unreal
- Where an object stood becomes part of the asset
- Sweeping the scene before export
- Getting a mesh ready for a game
- Lights
- Checking a file before an engine reads it
- Carrying data, placement and motion as data
- Importing into Unreal by hand
- Getting a model ready for Godot
- Printing a model
- Keeping the file
- Sending to Unreal and checking what arrived (needs MifBridge)
- Getting a model ready for Roblox
- Checklist: export and hand-off

*Chapter 14. Assets for a game you can only mod*

- What "cooked" changes
- The round trip loses things, quietly
- Matching scale and axes
- Matching material slots
- Matching a skeleton
- Matching levels of detail and collision
- Checking the import
- UEFN
- Checklist: assets for a game you can only mod

*Chapter 15. Blender versions: what was tested, and what moved*

- The table
- How the testing works
- The rule for writing version-safe instructions
- What moved, by area
- Crashes that belong to one build
- What to do on a build that isn't in the table
- Reading the session you're driving
- Checklist: versions

**Back matter**

- Appendix A. Glossary
- Appendix B. Index of checklists, with "find a check by what went wrong", the session-cost checklist and the checklist for a file leaving Blender
- Appendix C. The guided prompts: eight jobs, step by step, with checkpoints
