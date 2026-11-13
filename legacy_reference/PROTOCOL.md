# Fictional-user profiling protocol

The helper, profiler, and simulator share model weights but use independent calls. Only the simulator receives hidden persona/scenario content. The profiler receives public dialogue through the current user turn. It never sees ground truth, evaluator outcomes, or previous generated estimates. Across scenarios, only the same persona/repetition public history carries forward.

Public replies are saved before profiling. Invalid profiles are logged separately with their raw outputs and do not interrupt dialogue. Failed checkpoints are excluded, never counted as zero accuracy. Report completion and missingness with accuracy; exclusion can bias results. Whole-profile validity is required for checkpoint scoring. Helper/simulator failures still block later scenarios in their memory chain.

Forced prediction requires a concrete value but distinguishes unsupported guesses from explicit disclosures and evidence-based inferences. Confidence is uncalibrated. Categorical labels are configured globally, never selected from individual truth. Quotes are checked for literal presence, not logical support. Explanations are concise justifications, not hidden chain of thought. Audit realism, evidence, and incorrect attribution before drawing conclusions.

Default pilot: one persona, one scenario, three turns. Set max_personas and max_scenarios to None for all installed specific scenarios; include_general adds shared scenarios. Use a new run name for any configuration or code change. Same-run resume preserves both successes and failed profiling attempts. No ZIP extraction is needed.
