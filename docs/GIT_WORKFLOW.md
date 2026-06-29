# Git Workflow

This project uses a simple PR-based workflow.

## Initial Repository Setup

```bash
git init
git add .
git commit -m "Initial project scaffold"
git remote add origin <github-repo-url>
git push -u origin main
```

## Per-PR Workflow

Create a branch for each PR:

```bash
git checkout -b prN-short-name
```

After implementation and verification:

```bash
python -m pytest -q
python -m black --check src tests
python -m pycodestyle src tests
git diff main...HEAD
```

Then send a PR review summary to the advisor before or with the Pull Request.

## Advisor Review Summary Format

Each completed PR should include:

```text
PR Summary
Modified Files
Key Classes
Key Functions
Directory Tree
Unit Tests
Diff Summary
```

Keep the summary concrete: list the files, main classes/functions, test files,
verification commands, and a short diff-level explanation.

Then either send the `git diff` to the advisor or open a GitHub Pull Request.

## Pull Request Checklist

- Keep each PR aligned with one spec-defined scope.
- Do not modify spec documents unless explicitly requested.
- Include the verification commands and results in the PR description.
- Stop after the requested PR; do not implement later-stage work.
