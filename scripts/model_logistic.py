"""Fits a logistic regression on skip counts."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from scripts.model_analysis import CONTROLS
from scripts.model_robustness import AUDIO, PREDICTORS, prepare_data
from src.model import design

ASSETS = Path("assets")


def load_tracks() -> pd.DataFrame:
    tracks = prepare_data()
    return tracks.loc[tracks["n_plays"] >= 5].dropna(
        subset=list(PREDICTORS) + ["skip_2_rate"]
    )


def skip_counts(tracks: pd.DataFrame) -> np.ndarray:
    skips = (tracks["skip_2_rate"] * tracks["n_plays"]).round().astype(int)
    fails = tracks["n_plays"] - skips
    return np.column_stack([skips, fails])


def fit_glm(
    counts: np.ndarray,
    tracks: pd.DataFrame,
    columns: tuple[str, ...],
    cov_type: str = "nonrobust",
) -> sm.GLM:
    model = sm.GLM(counts, design(tracks, columns), family=sm.families.Binomial())
    base_fit = model.fit(cov_type=cov_type)
    if cov_type != "nonrobust":
        return base_fit
    phi = max(1.0, base_fit.pearson_chi2 / base_fit.df_resid)
    return model.fit(scale=phi)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)

    tracks = load_tracks()
    counts = skip_counts(tracks)

    full = fit_glm(counts, tracks, PREDICTORS)
    reduced = fit_glm(counts, tracks, CONTROLS)

    print("=== Quasibinomial Logistic Model ===")
    print(f"Tracks: {len(tracks)}")
    print(f"Dispersion (Pearson chi2 / df): {full.scale:.3f}")

    k = len(AUDIO)
    f_stat = ((reduced.deviance - full.deviance) / k) / full.scale
    p_value = stats.f.sf(f_stat, k, full.df_resid)

    print()
    print("=== Audio Block Test (drop-in-deviance F) ===")
    print(f"F({k}, {int(full.df_resid)}) = {f_stat:.4f}, p = {p_value:.4e}")

    full_robust = fit_glm(counts, tracks, PREDICTORS, cov_type="HC0")
    idx = [full_robust.params.index.get_loc(c) for c in AUDIO]
    R = np.eye(len(full_robust.params))[idx]
    test = full_robust.wald_test(R, scalar=True)

    print()
    print("=== Audio Block Test (robust Wald, HC0) ===")
    print(f"chi2({k}) = {float(test.statistic):.2f}, p = {float(test.pvalue):.4e}")

    # After looking at se_ratio in wls_logistic_comparison, we choose robust errors for remaining analysis
    ci = full_robust.conf_int()
    odds = pd.DataFrame(
        {
            "logit_coef": full_robust.params,
            "se": full_robust.bse,
            "p": full_robust.pvalues,
            "odds_ratio": np.exp(full_robust.params),
            "or_lo": np.exp(ci[0]),
            "or_hi": np.exp(ci[1]),
        }
    ).drop(index="const")

    print()
    print("=== Odds Ratios (per 1 SD) ===")
    print(odds.round(4).to_string())
    odds.to_csv(ASSETS / "logistic_odds_ratios.csv")


if __name__ == "__main__":
    main()
