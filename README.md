# Beyond the 40-Yard Dash

Translating route-running mechanics into NFL wide receiver performance — NFL Big Data Bowl 2027.

## Research overview

The study evaluates whether approach speed, speed retention and reacceleration rate extracted from standardized dagger-route tracking improve rookie-year performance predictions beyond six traditional Combine measurements. The analytical sample contains 53 receivers from the 2023–2025 draft classes. OLS, Ridge (primary) and exploratory Random Forest models are evaluated against a training-mean baseline using repeated nested cross-validation.

## Findings

Traditional measurements provided modest predictive value for average separation. Adding movement features produced limited and inconsistent improvements in Ridge regression. Exploratory Random Forest improvements did not establish strong absolute predictive performance. The study supports further investigation of movement profiles as complementary scouting diagnostics, not validated prospect rankings.

![Incremental predictive value](files/figure_2_incremental_value.png)

## Repository

- `project.ipynb`: complete analysis with saved outputs.
- `auxiliary/`: supporting functions and figure access.
- `data/`: original supplied CSVs (subject to competition data terms).
- `files/`: six figures extracted from notebook outputs.
- `tests/`: structural and small synthetic-data checks.
- `.github/workflows/`: automated checks and optional full execution.

## Environment and execution

```bash
conda env create -f environment.yml
conda activate nfl-receiver-research
python -m pytest -q
jupyter lab project.ipynb
```

The notebook uses local `data/` when available and otherwise discovers Kaggle input files. Generated figures and checkpoints use local paths outside Kaggle. Saved outputs can be viewed without executing the notebook. Full nested cross-validation is computationally expensive; CI runs lightweight checks by default. The optional full-execution workflow requires authorized access to the data and sufficient runner resources. The environment is a compatible specification, not an exact Kaggle lockfile. Full execution has not been retested.

## Data access

Source: [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027). Raw files are included in the local submission archive as supplied. Confirm competition redistribution permissions before pushing them to any GitHub repository. Git LFS is configured for CSVs; `game_tracking_2023.csv` exceeds GitHub's ordinary 100 MiB file limit. Install Git LFS and run `git lfs install` before staging files. If redistribution is not permitted, omit the raw files from the remote and obtain them through Kaggle instead.

## Limitations

Small sample, predominantly single trials, one route type, contextual receiving outcomes and internal rather than external validation limit generalizability. Cross-validation repetitions are not independent experiments.
