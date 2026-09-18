### GENERAL SKILLS ###

Strategies that apply to every ScienceWorld task regardless of domain.

1. Focus Is Scored, Not Incidental: `focus on X` is how you declare the object the task
is about, and most tasks award a large share of their score for focusing on the correct
target — and permanently lose it for focusing on the wrong one. Focus deliberately,
once you are confident, and never as a way of inspecting an object.

2. Read the Task Before Moving: The task description names the target, the destination,
and often the required apparatus. Extract all three before the first action; the score
is partial, so an episode that never identifies the destination cannot finish scoring
even if every other step is right.

3. Teleport Rather Than Walk: `teleport to <room>` moves in one action from anywhere.
Walking through doors costs actions and can strand you behind a closed door. Decide
which room holds the apparatus and teleport straight there.

4. Know Where Apparatus Lives: kitchen (stove, sink, fridge, thermometer), workshop
(battery, wires, light bulbs, ultra-low-temperature freezer), greenhouse (flower pots,
seeds, shovel, water), foundry (blast furnace, high-temperature oven), art studio
(paints), bathroom/bedroom/living room (household objects), outside (plants, animals,
soil). Going to the right room first is usually the largest single saving.

5. Containers Must Be Opened: A closed door, cupboard, drawer, or fridge hides its
contents entirely. `open X` before concluding an object is absent.

6. Activate Devices, Do Not Merely Place: Heat sources, freezers, and sinks do nothing
until activated. The pattern is: move the object into the device, then `activate` the
device, then wait for the state to change.

7. Waiting Is a Real Action: State changes (heating, freezing, growing, mixing) take
simulated time. `wait` or `wait1` lets them progress. Re-issuing the action that
started the process does not speed it up and usually wastes the step budget.

8. Read Instruments Instead of Guessing: `use thermometer on X` reports a temperature;
`read X` reports a sign, label, or seed packet. Measurements are cheap and the task
often scores the act of measuring. Never assert a physical value you have not read.

9. The Score Is Partial and Monotone Where It Matters: Reward here is the per-step
change in a 0-100 progress score. Sub-goals credited early stay credited, so complete
sub-goals in dependency order rather than attempting the whole task in one gesture.

10. Negative Score Means Unrecoverable: ScienceWorld terminates an episode on a
negative score — typically after an irreversible mistake such as destroying the target
or focusing on the wrong object. Treat irreversible actions as the point requiring the
most care.

11. Budget Steps Against Episode Length: The step limit is tight relative to these
procedures. Prefer teleport over walking, one decisive focus over exploratory focusing,
and reading over trial and error.

12. Re-observe After Every State Change: `look around` after activating a device or
moving between rooms; the observation text is the only channel reporting that a
substance melted, a plant sprouted, or a bulb lit. It is also where ScienceWorld
reports an unrecognised command, so an unchanged observation often means the last
action was not understood.
