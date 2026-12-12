# stat139_final

What makes listeners skip? A study of Spotify track skips by audio characteristics.

## Setup

The raw data are gitignored. Download `log_mini.csv` and `tf_mini.csv` from
[rachaelmmccue/Spotify-Sequential-Skip-Prediction](https://github.com/rachaelmmccue/Spotify-Sequential-Skip-Prediction)
(`data/training_set/` and `data/track_features/`) into `data/`, then:

```sh
uv sync
uv run python main.py eda     # cleans, aggregates, writes figures to assets/
uv run python main.py model   # fits the baseline WLS, writes figures and CSV tables to assets/
```

The final paper also uses figures and tables from the analysis scripts. Run them from
the repo root after `main.py eda`:

```sh
for s in model_analysis model_comparison model_robustness model_final final_sensitivity \
  proposal_tests model_interactions model_session_check model_logistic model_regularized \
  non_linearity wls_logistic_comparison paper_numbers; do uv run python -m scripts.$s; done
```

## Reports

All reports are written in [Typst](https://typst.app). The proposal is self-contained;
the EDA report and the final paper read figures from `assets/` and must be compiled
from the repo root. The final paper uses the `charged-ieee` package, which Typst
downloads on first compile.

```sh
typst compile proposal/main.typ
typst compile --root . reports/eda/main.typ
typst compile --root . reports/final/main.typ
```
