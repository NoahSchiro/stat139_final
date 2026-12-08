"""Nonlinearity check for Model B, whether any audio feature has a nonlinear effect on skip rate."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import multipletests

from scripts.model_logistic import load_tracks
from scripts.model_robustness import AUDIO, PREDICTORS
from src.eda import save_fig
from src.model import design

ASSETS = Path("assets")


def fit_wls(y: pd.Series, x: pd.DataFrame, weights: pd.Series) -> sm.WLS:
    return sm.WLS(y, x, weights=weights).fit(cov_type="HC3")


def plot_partial_residuals(fit: sm.WLS, x: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(16, 11))

    for ax, feature in zip(axes.flat, AUDIO):
        partial = fit.resid + fit.params[feature] * x[feature]
        ax.scatter(x[feature], partial, s=3, alpha=0.2, color="C0")

        xs = np.linspace(x[feature].min(), x[feature].max(), 100)
        ax.plot(
            xs, fit.params[feature] * xs, color="k", ls="--", lw=1.5, label="Linear fit"
        )

        smooth = lowess(partial, x[feature], frac=0.3)
        ax.plot(smooth[:, 0], smooth[:, 1], color="C3", lw=2, label="LOWESS")

        ax.set_title(feature)
        ax.set_xlabel("standardized value")

    axes.flat[0].legend(loc="best", frameon=True)
    axes.flat[-1].axis("off")

    fig.suptitle("Partial residuals for Model B (red: LOWESS, dashed: linear fit)")
    save_fig(fig, "partial_residuals")


def squared_term_tests(
    y: pd.Series, x: pd.DataFrame, weights: pd.Series, base_r2: float
) -> pd.DataFrame:
    """Add one squared audio feature at a time. HC3 test and delta R^2 vs Model B. Applies Benjamini-Hochberg false discovery rate."""
    rows = []
    for feature in AUDIO:
        x_sq = x.copy()
        x_sq[f"{feature}_sq"] = x[feature] ** 2
        fit = fit_wls(y, x_sq, weights)
        rows.append(
            {
                "feature": feature,
                "sq_coef": fit.params[f"{feature}_sq"],
                "sq_p": fit.pvalues[f"{feature}_sq"],
                "linear_coef": fit.params[feature],
                "delta_r2": fit.rsquared - base_r2,
            }
        )
    results = pd.DataFrame(rows).set_index("feature")
    results["sq_p_fdr"] = multipletests(results["sq_p"], method="fdr_bh")[1]
    return results


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    tracks = load_tracks()

    x = design(tracks, PREDICTORS)
    y = tracks["skip_2_rate"]
    weights = tracks["n_plays"]

    # Step 1. Model B and partial-residual plots
    fit = fit_wls(y, x, weights)
    plot_partial_residuals(fit, x)

    # Step 2. Squared-term tests
    results = squared_term_tests(y, x, weights, fit.rsquared)
    print()
    print("=== Squared-Term Tests (HC3, Model B) ===")
    print(f"Model B R^2: {fit.rsquared:.4f}")
    print(results.round(5).to_string())
    results.to_csv(ASSETS / "nonlinearity_tests.csv")

    # Step 3. Which squared terms are significant?
    significant = results[results["sq_p_fdr"] < 0.05]
    print()
    print("=== Significant Squared Terms (FDR < 0.05) ===")
    if significant.empty:
        print("None.")
    else:
        print(significant[["sq_p_fdr", "delta_r2"]].round(5).to_string())


if __name__ == "__main__":
    main()
