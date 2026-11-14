# Git workflow

Git workflow for this repo. Every change to `main` goes through a pull request. For who works on what and how the tracks hand work to each other, see [CONTRIBUTING.md](CONTRIBUTING.md).

## 1. First-time setup

```bash
git clone <repo-url>
cd CS546-Adaptive-User-Profiling
git config user.name "Your Name"
git config user.email "your-netid@illinois.edu"
```

Set up nbstripout once in your clone, so notebook outputs are removed automatically on every commit (see [Notebooks](#6-notebooks)):

```bash
pip install nbstripout   # in the Python environment you use for this project
nbstripout --install     # run inside the repo; only affects your clone
```

If you later switch Python environments, run `nbstripout --install` again.

API keys go in a `.env` file at the repo root: copy `.env_template` to `.env` and fill it in. `.env` is git-ignored; never put a key in any other file, and check `git status` before committing.

## 2. Branches

- `main` should always work. Never commit to it directly.
- Make one branch per piece of work, named `<type>/<short-topic>` in lowercase with hyphens:

| Type | Use for | Example |
|---|---|---|
| `feat/` | new features | `feat/attack-prompts` |
| `fix/` | bug fixes | `fix/age-scoring` |
| `exp/` | experiment configs and runs | `exp/pilot-10-personas` |
| `docs/` | documentation only | `docs/experiment-plan` |

- Keep branches short-lived (a few days). Small branches are easier to review and cause fewer conflicts.

## 3. Daily workflow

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

Back in your clone:

```bash
git switch main
git pull
git branch -D feat/attack-prompts   # -D is needed after a squash merge; only use it once the PR is merged
```

## 4. Keeping your branch up to date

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

## 5. Commit messages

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

## 6. Notebooks

A notebook file stores code together with outputs, execution counts and metadata, so committing it as-is makes diffs unreadable and merges nearly impossible. Rules:

- **Notebooks are for analysis and exploration.** Reusable logic (prompt building, scoring, the experiment loop) goes in `.py` files under `src/` and is imported into notebooks.
- **Outputs are stripped on commit** by nbstripout (set up in [section 1](#1-first-time-setup)). Your working copy keeps its outputs; only the committed version is clean.
- **One person edits a given notebook at a time.** To try something on someone else's notebook, copy it into `notebooks/scratch/` (git-ignored) and work there.
- **Before committing a notebook**, restart the kernel and run all cells, to make sure it runs from a clean state.

## 7. Never commit

- API keys, tokens, passwords
- Raw run outputs (`outputs/` is git-ignored)
- Large files such as model weights or dataset dumps
- Notebook outputs (nbstripout handles this if it is installed)
- OS and editor files (e.g., `.DS_Store`)

Before every commit, check what you are about to commit:

```bash
git status
git diff --staged
```

## 8. Sharing experiment results

- Every run writes to its own output folder, named `YYYY-MM-DD-<short-description>`.
- Use a **new** output folder whenever code, prompts, data or settings change. Never mix results from different setups in one folder.
- To share a run, copy only its small summary files into `results/<run-name>/` in the repo: e.g., `metrics.json`, `per_slot.csv`, `report.html`, and the config file used.
- Commit them on an `exp/` branch and open a PR. In the PR description, note the models, the data version and what changed from the previous run.

## 9. Before merging a PR

- [ ] You have read your whole diff in the **Files changed** tab.
- [ ] Tests pass.
- [ ] No keys or secrets in the diff.
- [ ] Notebooks are committed without outputs.
- [ ] The branch is up to date with `main` ([section 4](#4-keeping-your-branch-up-to-date)).
- [ ] Runs after a change to code, prompts, data or settings use a new output folder.
- [ ] The PR description says what changed and how it was checked.

## 10. Fixing mistakes

| Situation | Command |
|---|---|
| Undo the last commit but keep the changes (not pushed yet) | `git reset --soft HEAD~1` |
| Unstage a file | `git restore --staged <file>` |
| Throw away local changes to a file | `git restore <file>` |
| Put unfinished work aside, then bring it back | `git stash`, later `git stash pop` |
| Stuck in a rebase | `git rebase --abort` |
| Committed to `main` by mistake (not pushed yet) | `git switch -c feat/<topic>` to keep the work on a new branch, then `git switch main` and `git reset --hard origin/main` |

**If you pushed a key or password**: revoke or rotate it immediately and tell the team. Deleting it in a new commit is not enough, because it stays in the git history.
