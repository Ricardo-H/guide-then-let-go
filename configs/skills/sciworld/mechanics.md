### MECHANICS AND INCLINED PLANES ###

Covers: inclined-plane-determine-angle, inclined-plane-friction-named-surfaces,
inclined-plane-friction-unnamed-surfaces.

1. These Are Timing Experiments: The apparatus is a ramp with a selectable surface and a
block to release. Friction is inferred from how long the block takes to travel — there
is no friction readout to query.

2. Run the Comparison, Do Not Assert It: Release the block on the first surface, time
it, then repeat on the second under otherwise identical conditions. The slower descent
is the higher-friction surface. This holds for the unnamed-surfaces variant too, where
material identity is withheld precisely so the ranking must come from measurement.

3. Hold Everything Else Constant: Same block, same angle, same starting position between
trials. A comparison across two different angles measures nothing about friction.

4. Use the Clock the Environment Provides: Read the stopwatch or timer object rather
than counting actions; step count is not a reliable proxy for simulated elapsed time.

5. Angle Tasks Are Read, Not Computed: For inclined-plane-determine-angle, inspect the
ramp and read the angle the environment reports, then focus on or report that value. Do
not derive it trigonometrically from distances.

6. Repeat Only If the Result Is Ambiguous: Each trial is expensive against the step
budget. Two clean, controlled trials beat several rushed ones.

7. Focus on the Surface or Angle Under Test: The block and the timer are instruments;
the task scores the surface identified as higher or lower friction, or the angle
determined.
