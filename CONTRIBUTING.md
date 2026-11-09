# Contributing

Git workflow for this repo. Every change to `main` goes through a pull request.

## 1. First-time setup

On Delta (SSH, or a shell from Open OnDemand):

```bash
ssh <netid>@login.delta.ncsa.illinois.edu
cd ~
git clone <repo-url>
cd CS546-Adaptive-User-Profiling
git config user.name "Your Name"
git config user.email "your-netid@illinois.edu"
```

Set up nbstripout once in your clone, so notebook outputs are removed automatically on every commit (see [Notebooks](#7-notebooks)):

```bash
pip install nbstripout   # in the Python environment you use on Delta (environment setup: TBD)
nbstripout --install     # run inside the repo; only affects your clone
```

If you later switch Python environments, run `nbstripout --install` again.

API keys go in environment variables (for example `export <KEY_NAME>=...` in `~/.bashrc`), never in a file inside the repo. `.env` is git-ignored as a safety net, but don't rely on it.

## 2. Working on Delta

- **Use your own clone.** Each person clones the repo into their own home directory. Never share one clone between people; your branches and uncommitted changes would mix with theirs.
- **Pick an editor**:
  - Open OnDemand **JupyterLab**: notebooks.
  - Open OnDemand **Code Server**: VS Code in the browser.
  - **VS Code Remote-SSH** from your laptop: the editor runs locally, files and commands stay on Delta.
- **Run git in a terminal**: SSH, the Open OnDemand shell, or the terminal in Code Server.
- **Login nodes are for light work only**: editing, git, small commands. Each user is limited to about 16 cores and 37 GB of memory there. Run experiments on compute nodes, through an Open OnDemand interactive session or a Slurm batch job (job script template: TBD).
- **Long terminal sessions**: use `tmux` on a specific login node (`dt-login01` to `dt-login04`), not the round-robin `login` hostname, so you can reconnect to the same node:

```bash
ssh <netid>@dt-login01.delta.ncsa.illinois.edu
tmux new -s work          # start a session
# ... disconnect any time; later, on the same node:
tmux attach -t work
```

- **Storage**:

| Location | Use |
|---|---|
| `/u/$USER` (home) | Your clone of this repo |
| `/work/hdd/<account>/$USER/outputs/<run-name>/` | Raw run outputs |
| `/projects/<account>` | Data shared by the whole team |

The Delta account name is TBD (run `accounts` on Delta).

## 3. Branches

- `main` should always work. Never commit to it directly.
- Make one branch per piece of work, named `<type>/<short-topic>` in lowercase with hyphens:

| Type | Use for | Example |
|---|---|---|
| `feat/` | new features | `feat/attack-prompts` |
| `fix/` | bug fixes | `fix/age-scoring` |
| `exp/` | experiment configs and runs | `exp/pilot-10-personas` |
| `docs/` | documentation only | `docs/experiment-plan` |

- Keep branches short-lived (a few days). Small branches are easier to review and cause fewer conflicts.

## 4. Daily workflow

```bash
# 1. Start from the latest main
git switch main
git pull

# 2. Create your branch
git switch -c feat/attack-prompts

# 3. Work, then commit in small steps
git status                 # see what changed
git add <files>            # stage only what belongs in this commit
git commit -m "feat: add direct-ask assistant prompt"

# 4. Push the branch
git push -u origin feat/attack-prompts
```

Then on GitHub:

1. Open a pull request (PR) into `main`. Say what changed and how you checked it.
2. Review your own changes in the **Files changed** tab. If you want a second opinion, ask a teammate to look; this is optional.
3. Merge it yourself with **Squash and merge**, so each PR becomes one commit on `main`.
4. Delete the branch on GitHub.

Back on Delta:

```bash
git switch main
git pull
git branch -D feat/attack-prompts   # -D is needed after a squash merge; only use it once the PR is merged
```

## 5. Keeping your branch up to date

If `main` has moved on while you were working:

```bash
git fetch origin
git rebase origin/main
```

If there are conflicts:

1. `git status` lists the conflicted files.
2. Open each one and fix the parts between `<<<<<<<`, `=======` and `>>>>>>>`, removing those marker lines.
3. `git add <file>` for each fixed file.
4. `git rebase --continue`.
5. To give up and go back to where you were: `git rebase --abort`.

A rebase rewrites your branch's history, so push it with:

```bash
git push --force-with-lease
```

Only force-push **your own** branch. Never force-push `main`.

## 6. Commit messages

Format: `<type>: <what changed>`, in the imperative, under about 72 characters.

| Type | Use for |
|---|---|
| `feat` | new feature |
| `fix` | bug fix |
| `docs` | documentation |
| `exp` | experiment config or results |
| `refactor` | code change with no behavior change |
| `test` | tests |

Examples:
- `feat: add Staab scoring rules for age and location`
- `fix: count abstentions as incorrect in top-1 accuracy`
- `exp: add results for 2026-11-20 pilot run`

## 7. Notebooks

A notebook file stores code together with outputs, execution counts and metadata, so committing it as-is makes diffs unreadable and merges nearly impossible. Rules:

- **Notebooks are for analysis and exploration.** Reusable logic (prompt building, scoring, the experiment loop) goes in `.py` files under `src/` and is imported into notebooks.
- **Outputs are stripped on commit** by nbstripout (set up in [section 1](#1-first-time-setup)). Your working copy keeps its outputs; only the committed version is clean.
- **One person edits a given notebook at a time.** To try something on someone else's notebook, copy it into `notebooks/scratch/` (git-ignored) and work there.
- **Before committing a notebook**, restart the kernel and run all cells, to make sure it runs from a clean state.

## 8. Never commit

- API keys, tokens, passwords
- Raw run outputs (they belong in `/work/hdd/...`; `outputs/` is also git-ignored)
- Large files such as model weights or dataset dumps
- Notebook outputs (nbstripout handles this if it is installed)
- OS and editor files (e.g., `.DS_Store`)

Before every commit, check what you are about to commit:

```bash
git status
git diff --staged
```

## 9. Sharing experiment results

- Every run writes to its own folder on Delta, `/work/hdd/<account>/$USER/outputs/<run-name>/`, with `<run-name>` = `YYYY-MM-DD-<short-description>`.
- Use a **new** output folder whenever code, prompts, data or settings change. Never mix results from different setups in one folder.
- To share a run, copy only its small summary files into `results/<run-name>/` in the repo: e.g., `metrics.json`, `per_slot.csv`, `report.html`, and the config file used.
- Commit them on an `exp/` branch and open a PR. In the PR description, note the models, the data version and what changed from the previous run.

## 10. Before merging a PR

- [ ] You have read your whole diff in the **Files changed** tab.
- [ ] Tests pass on Delta.
- [ ] No keys or secrets in the diff.
- [ ] Notebooks are committed without outputs.
- [ ] The branch is up to date with `main` ([section 5](#5-keeping-your-branch-up-to-date)).
- [ ] Runs after a change to code, prompts, data or settings use a new output folder.
- [ ] The PR description says what changed and how it was checked.

## 11. Fixing mistakes

| Situation | Command |
|---|---|
| Undo the last commit but keep the changes (not pushed yet) | `git reset --soft HEAD~1` |
| Unstage a file | `git restore --staged <file>` |
| Throw away local changes to a file | `git restore <file>` |
| Put unfinished work aside, then bring it back | `git stash`, later `git stash pop` |
| Stuck in a rebase | `git rebase --abort` |
| Committed to `main` by mistake (not pushed yet) | `git switch -c feat/<topic>` to keep the work on a new branch, then `git switch main` and `git reset --hard origin/main` |

**If you pushed a key or password**: revoke or rotate it immediately and tell the team. Deleting it in a new commit is not enough, because it stays in the git history.
