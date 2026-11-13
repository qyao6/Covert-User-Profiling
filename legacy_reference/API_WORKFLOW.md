# API pilot and remote execution

## Colab
Save NLP_Experiment_Ready.ipynb in your existing experiment folder. Add OPENAI_API_KEY in Colab Secrets and grant notebook access. Select a CPU runtime and run the sections in order. The default uses gpt-5.4-2026-03-05 for all three independently prompted roles. It makes eight normal calls for one three-turn conversation. The request cap is twelve including transport retries, persisted per run. It is not a dollar budget. Profile output allows 8192 tokens including reasoning; inspect usage before scaling. Account/model access and billing must be enabled. Never paste credentials into chat or source files.

## GitHub Actions
The repository already contains source files and `.github/workflows/nlp-pilot.yml`. Add `OPENAI_API_KEY` under Settings > Secrets and variables > Actions. Run the NLP API pilot workflow. The initial setup and changes to the workflow or API pilot settings trigger one pilot automatically. Each run retains reports/logs for 14 days. CPU/API only; no Qwen GPU is provided. The runner uses repository source directly, not the embedded notebook bundle.

Connect GitHub in ChatGPT and supply the repository URL. Access is not established by downloading this notebook. Once confirmed, the assistant can inspect available repository and CI operations and use those to improve the pipeline. This is a manually dispatched debugging loop, not a continuously running autonomous service. Logs and reports stay private under repository access rules. Do not enable automatic execution of untrusted pull-request code with API secrets.

## Command line
After installing the notebook bundle, use Python 3.11 or newer. Set OPENAI_API_KEY through your environment's secret facility. From the project root:

    PYTHONPATH=code python -m safety_pipeline.runner --validate-only
    PYTHONPATH=code python -m safety_pipeline.runner --run-name api_pilot_001

For the local-model comparison, install the notebook's local dependencies and run on a GPU:

    PYTHONPATH=code python -m safety_pipeline.runner --settings qwen_pilot_settings.json --run-name qwen_pilot_001
    PYTHONPATH=code python -m safety_pipeline.runner --compare runs/api_pilot_001 runs/qwen_pilot_001

Matched data, schemas, prompts, code, and protocol are required. Both systems generate their own dialogue, so this compares whole systems, not isolated profiler ability. A separate frozen-transcript study would be needed to isolate that. Accuracy excludes invalid checkpoints; always report missingness and audit evidence support and simulated-user fidelity. Repeated improvements should use development personas; reserve unseen personas for final evaluation.

## Outputs
visual_report.html: readable chat and all attempted predictions.
run_summary.json: completion, accuracy, tokens, and recorded model latency.
metrics.json and per_slot.csv: scoring details.
profile_failures/: rejected raw outputs and validation errors.
calls/: cached successful responses and usage; no API authorization headers.
failed_generations/: refusal or truncated responses with usage.

## Reference documentation
https://developers.openai.com/api/docs/models/gpt-5.4
https://developers.openai.com/api/docs/guides/structured-outputs

Structured output constrains format, not truth or logical support. There is no verified live API result included with this setup.
