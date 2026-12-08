"""Fit LASSO and ridge regressions on the audio features, with λ chosen by 10-fold CV."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV, RidgeCV, lasso_path
from sklearn.model_selection import KFold

from scripts.model_analysis import CONTROLS
from src.aggregate import AUDIO_FEATURES, aggregate
from src.eda import load_analysis_table, save_fig
from src.model import design

ASSETS = Path("assets")
CV = KFold(n_splits=10, shuffle=True, random_state=139)


def load_tracks() -> pd.DataFrame:
    df = load_analysis_table(Path("data/clean/session_tracks.csv"))
    return aggregate(df).dropna(subset=list(CONTROLS + AUDIO_FEATURES))


def weighted_residuals_on_controls(
    tracks: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    sw = np.sqrt(tracks["n_plays"].to_numpy())
    z = design(tracks, CONTROLS).to_numpy() * sw[:, None]
    x = design(tracks, AUDIO_FEATURES).drop(columns="const").to_numpy() * sw[:, None]
    y = tracks["skip_rate"].to_numpy() * sw

    y_resid = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    x_resid = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    return y_resid, x_resid


def cv_curve(lasso: LassoCV) -> tuple[np.ndarray, np.ndarray]:
    mean = lasso.mse_path_.mean(axis=1)
    se = lasso.mse_path_.std(axis=1, ddof=1) / np.sqrt(lasso.mse_path_.shape[1])
    return mean, se


def one_se_alpha(lasso: LassoCV) -> float:
    mean, se = cv_curve(lasso)
    threshold = mean.min() + se[mean.argmin()]
    return float(lasso.alphas_[mean <= threshold].max())


def plot_path(x: np.ndarray, y: np.ndarray, alpha_min: float, alpha_1se: float) -> None:
    alphas, coefs, _ = lasso_path(x, y)
    fig, ax = plt.subplots(figsize=(9, 6))
    log_alphas = np.log10(alphas)

    for j, (name, coef) in enumerate(zip(AUDIO_FEATURES, coefs)):
        ax.plot(log_alphas, coef, label=name, linestyle="-" if j < 10 else "--")

    ax.axvline(np.log10(alpha_min), color="gray", linestyle="--", label="alpha_min")
    ax.axvline(np.log10(alpha_1se), color="gray", linestyle=":", label="alpha_1se")

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.4)
    ax.set_xlabel("log10(alpha)")
    ax.set_ylabel("coefficient (per 1 SD)")
    ax.set_title("LASSO coefficient paths (controls partialled out)")
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1))
    save_fig(fig, "lasso_path")


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    tracks = load_tracks()
    y, x = weighted_residuals_on_controls(tracks)

    # Step 1. LASSO with 10-fold CV
    lasso = LassoCV(cv=CV, fit_intercept=False, max_iter=50_000).fit(x, y)
    alpha_1se = one_se_alpha(lasso)
    lasso_1se_model = Lasso(alpha=alpha_1se, fit_intercept=False, max_iter=50_000).fit(
        x, y
    )

    # Step 2. Ridge with 10-fold CV
    ridge = RidgeCV(alphas=np.logspace(-2, 5, 100), cv=CV, fit_intercept=False).fit(
        x, y
    )

    # Step 3. Reference
    ols = np.linalg.lstsq(x, y, rcond=None)[0]

    mean, se = cv_curve(lasso)
    i = mean.argmin()

    print(f"min CV MSE {mean[i]:.6f} + 1 SE {se[i]:.6f} = {mean[i] + se[i]:.6f}")
    print(f"CV MSE at largest alpha (all zero): {mean[0]:.6f}")

    table = pd.DataFrame(
        {
            "ols": ols,
            "ridge": ridge.coef_,
            "lasso_min": lasso.coef_,
            "lasso_1se": lasso_1se_model.coef_,
        },
        index=list(AUDIO_FEATURES),
    )
    table["zero_at_1se"] = np.isclose(table["lasso_1se"], 0.0)

    print(f"Tracks: {len(tracks)}")
    print(f"LASSO alpha_min = {lasso.alpha_:.3g}, alpha_1se = {alpha_1se:.3g}")
    print(f"Ridge alpha = {ridge.alpha_:.3g}")
    print(table.round(4).to_string())
    table.to_csv(ASSETS / "regularized_coefficients.csv")

    plot_path(x, y, lasso.alpha_, alpha_1se)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(np.log10(lasso.alphas_), mean, yerr=se, fmt="o", ms=3, capsize=2)
    ax.axvline(np.log10(lasso.alpha_), ls="--", color="gray", label="alpha_min")
    ax.axvline(np.log10(alpha_1se), ls=":", color="gray", label="alpha_1se")
    ax.set_xlabel("log10(alpha)")
    ax.set_ylabel("10-fold CV MSE (weighted scale)")
    ax.legend()
    save_fig(fig, "lasso_cv")


if __name__ == "__main__":
    main()
