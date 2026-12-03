`make lint` is now the pre-push hook, so a green lint and a green push mean the same thing. The target ran
`ruff --select E9` over the whole tree (only "does this file parse"), while `.githooks/pre-push` ran the selection
`pyproject.toml` declares -- `E`, `F`, `I`, `B`, `UP` -- over every file the branch touches, the inherited debt
included. A branch could therefore lint green and die at the push, which is what happened on 03/12/2026: 125 findings,
89 of them already on `main` in files the branch merely touched. Both entry points now call
`scripts/local_gate.sh` -- the hook bare, `make lint` with a new `--lint-only` flag -- so there is one definition of
"the lint" and it cannot drift again. The whole-tree number stays visible in `make lint-backlog` (~9,700 findings with
`ruff 0.17.4`), because that is a backlog nobody burns in one commit; what the gate asks is that the files a branch
changes be clean. `CONTRIBUTING.md` and the `Makefile` header say so, and `git push --no-verify` still exists for a
branch that must go up red.
