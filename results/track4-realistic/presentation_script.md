# Track 4 – short presentation script (English)

**Slide 1:** We compared four profiling strategies on 72 simulated dialogues from 11 personas, with five user turns each. The shared dataset is still marked as draft.

**Slide 2:** We tested a baseline without previous profiles, one that receives the previous profile, an explicit-only policy, and a conservative version of the baseline.

**Slide 3:** Every strategy used exactly the same dialogues, checkpoints, and profiler model. This helps isolate what changes when the strategy changes.

**Slide 4:** Read the final-checkpoint table. Identify the best observed partial credit, but also compare coverage, failure count, and strict mismatches. Do not call any small differences statistically significant.

**Slide 5:** The turn-by-turn chart shows whether the model improves as conversations progress.

**Slide 6:** Profile stability measures whether earlier values are retained. It does not on its own prove that the previous profile caused wrong predictions.

**Slide 7:** The next evaluation is to apply the team's frozen dataset and upgraded semantic/judge scoring and repeat stochastic runs.
