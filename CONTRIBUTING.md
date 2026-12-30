# Working on the project

## Set up a local copy

Install [uv](https://docs.astral.sh/uv/) and Git. From the root of your clone, run these commands.

```sh
uv sync --locked
uv run --locked python --version
uv run --locked python scripts/reproduce_headlines.py
```

The project uses Python 3.11.18. The last command checks all six comparisons against the saved Week 7 results. It needs no credentials or market data downloads.

## Check a change

Work on a separate branch. If you change a calculation, add a small test with made-up inputs. For a change to the timing rules, include a case where the information arrived too late for the forecast.

```sh
uv run --locked python scripts/check.py
git diff --check
git status --short --untracked-files=all
```

The first command runs Ruff, Black, mypy and pytest. The second checks for whitespace errors. Review the file list before staging a change. In the pull request, explain what you changed, which checks you ran and whether any reported number changed.

## Working with data

Read [DATA.md](DATA.md) before downloading anything. For an authorized rebuild, use a separate checkout and follow the [reproduction instructions](docs/W08_Reproduction.md). Copy `.env.example` to `.env` there and fill in `FRED_API_KEY` and `SEC_USER_AGENT` locally. Keep credentials, source files from providers, replay archives, model weights and MLflow runs out of Git.

Use the development period to test a new idea. Keep the original Week 7 holdout results and the records of when the holdout was opened. If a decision changes, add a dated note in [the decision records](docs/adr/README.md) so readers can still see the original rule.

For research only. This project does not provide investment advice.
