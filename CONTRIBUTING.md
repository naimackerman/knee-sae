# Contributing

Questions and bug reports are welcome as GitHub issues.

- Run `make test` and `make verify` before opening a pull request.
- Files in `results/` back the published numbers. Do not edit them by hand. If a
  rerun changes one, say which command produced it and update
  `scripts/check_results.py` and the README table in the same pull request.
- Never commit radiographs, OAI image identifiers, model weights or access tokens.
- Use the environment variables in `docs/DATA.md` instead of absolute paths.
