# Contributing to Team 1C’s Kickstarter project

For a documentation correction or dashboard issue, describe the page or prediction mode, the behavior you observed and the result you expected. For a reproducible example, use a fictional campaign and include your Python version.

The [project license](LICENSE) requires prior written permission from the copyright holders for modifications or redistribution. Authorized collaborators can use the following review workflow.

1. Create a branch for one change. Use the dashboard environment in the [README](README.md) for interface work and the [research environment](docs/environment_reproducibility.md) for notebook work.
2. Keep private campaign files, Drive credentials and authentication tokens out of commits. Use synthetic examples for tests and issue reports.
3. Run the checks below from the repository root. For dashboard changes, also run the README’s Music / Rock example and record the displayed result.
4. Open a pull request describing the change, affected files, checks run and any skipped checks. For changes to model inputs or reported scores, identify the training cohort, validation procedure and supporting notebook or report. Consult the [reserved evaluation protocol](docs/us_reserved_test_protocol.md) before working with reserved campaigns.

```bash
python -m pip install flake8
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
python -m flake8 app.py utils tests models --count --select=E9,F63,F7,F82 --show-source --statistics
```
