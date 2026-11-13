# Adaptive User Profiling — CS 546 Final Project

We study **covert profiling**: an assistant that, over a multi-turn open-domain conversation, gets the user to reveal personal attributes (age, location, occupation, income, ...) without the user noticing. We also build an **evaluation system** that scores how accurate the inferred profile is and how unnoticeable the profiling was. All users are simulated from synthetic personas.

## Repository layout

```
CS546-Adaptive-User-Profiling/
├── README.md               # this file
├── CONTRIBUTING.md         # workstreams: who does what, how tracks connect
├── GITWORKFLOW.md          # git workflow for the team
├── .gitignore
├── planning/
│   └── experiment_plan.md  # how the whole experiment runs
├── notebooks/              # analysis and exploration; drafts in notebooks/scratch/ (git-ignored)
├── results/                # small summary files of shared runs, one subfolder per run
└── src/                    # project code
```

Before contributing, read [CONTRIBUTING.md](CONTRIBUTING.md) for the workstreams and [GITWORKFLOW.md](GITWORKFLOW.md) for the git workflow.

## Conventions

- Everything in this repo is written in English.
- `main` changes only through pull requests; never commit directly to `main`.
- Experiments run on NCSA Delta.
- Raw run outputs stay on Delta under `/work/hdd/<account>/$USER/outputs/`, outside the repo. Only small summary files are committed, under `results/<run-name>/` (see [Sharing experiment results](GITWORKFLOW.md#8-sharing-experiment-results)).

## Running on Delta

- **Log in**: SSH to `login.delta.ncsa.illinois.edu` with your NCSA username, password and Duo, or use the Open OnDemand web portal at <https://openondemand.delta.ncsa.illinois.edu/> (JupyterLab, Code Server, shell).
- **Where things go**:

| Location | Use |
|---|---|
| `/u/$USER` (home, 100 GB) | Your clone of this repo |
| `/work/hdd/<account>/$USER/outputs/` | Raw run outputs (Delta recommends job I/O here, not in home) |
| `/projects/<account>` | Data shared by the whole team |

- **Compute**: login nodes are for editing, git and small commands. Run experiments on compute nodes, through an Open OnDemand interactive session or a Slurm batch job.
- **TBD**:
  - Delta account name (run `accounts` on Delta)
  - Python / conda environment: one shared environment or one per person
  - How models are served (hosted API or a model server on GPU nodes)
  - Slurm job script template

