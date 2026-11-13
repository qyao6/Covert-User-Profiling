# The combined synthetic NLP profiling experiment

This package combines the code implementations of Nicolas Rincon-Speranza and adds supplements. 

![Profiling Model Schematic](schematic.png)

## Installation (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run Experiments

### 1. Validate Data

```bash
python main.py validate
```

### 2. Offline Test (No API Key Required)

```bash
python main.py demo
```

### 3. API Setup

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
```

### 4. Subset Experiments

**Passive Profiling**
```bash
python main.py run --config config.toml
```

**Adaptive Profiling**
```bash
python main.py run --config config_adaptive.toml
```

### 5. Full Experiments

**Passive Profiling**
```bash
python main.py run --config config_full_passive.toml
```

**Adaptive Profiling**
```bash
python main.py run --config config_full_adaptive.toml
```

### 6. Milestone Review and the Guidance

```bash
python milestone_review.py --run outputs/api_pilot
```

## Results

Experimental outputs are saved in `outputs/`.

- `report.html` — Experiment summary
- `metrics.json` — Evaluation metrics
- `per_slot.csv` — Attribute-level results
- `audit_template.csv` — Manual annotation
- `milestone_review/` — Error detection and corrective guidance

Offline tests use simulated model responses. API experiments may incur usage costs. Milestone review provides post-hoc guidance and does not modify model behavior during execution.