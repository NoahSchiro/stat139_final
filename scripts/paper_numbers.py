"""Numbers and figures for the final paper that the other scripts do not print.

- Model B coefficient table with model-based, HC3, and bootstrap 95% intervals
  (same bootstrap as scripts/model_robustness.py: 1,000 resamples, seed 139)
- Model B coefficient plot (assets/model_b_coefficients.png)
- exact F-tests for the Model B audio block and for the dropped features
- ANOVA degrees of freedom and effect size (eta squared)

Run from the repo root: uv run python -m scripts.paper_numbers
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scripts.model_analysis import CONTROLS
from scripts.model_robustness import AUDIO, PREDICTORS, prepare_data
from src.aggregate import AUDIO_FEATURES
from src.eda import save_fig
from src.model import design

ASSETS = Path("assets")


def model_b_table(tracks: pd.DataFrame) -> pd.DataFrame:
    """Model B coefficients with three kinds of 95% interval."""
    x = design(tracks, PREDICTORS)
    y = tracks["skip_2_rate"]
    w = tracks["n_plays"]
    classic = sm.WLS(y, x, weights=w).fit()
    robust = sm.WLS(y, x, weights=w).fit(cov_type="HC3")

    # Same resampling as scripts/model_robustness.py, kept for every coefficient
    xa, ya, wa = x.to_numpy(), y.to_numpy(), w.to_numpy()
    rng = np.random.default_rng(139)
    draws = []
    for _ in range(1000):
        idx = rng.integers(0, len(tracks), len(tracks))
        sw = np.sqrt(wa[idx])
        draws.append(
            np.linalg.lstsq(xa[idx] * sw[:, None], ya[idx] * sw, rcond=None)[0]
        )
    boot = np.asarray(draws)

    table = pd.DataFrame(
        {
            "coef": classic.params,
            "se": classic.bse,
            "p": classic.pvalues,
            "lo": classic.conf_int()[0],
            "hi": classic.conf_int()[1],
            "hc3_se": robust.bse,
            "hc3_p": robust.pvalues,
            "hc3_lo": robust.conf_int()[0],
            "hc3_hi": robust.conf_int()[1],
            "boot_lo": np.percentile(boot, 2.5, axis=0),
            "boot_hi": np.percentile(boot, 97.5, axis=0),
        }
    ).drop(index="const")
    return table


def plot_model_b(table: pd.DataFrame) -> None:
    """Dot plot of Model B with HC3 (thick) and bootstrap (thin) intervals."""
    t = table.sort_values("coef")
    pos = np.arange(len(t))
    colors = ["C3" if f in AUDIO else "C0" for f in t.index]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.hlines(
        pos + 0.18,
        t["boot_lo"] * 100,
        t["boot_hi"] * 100,
        colors=colors,
        lw=1,
        alpha=0.6,
    )
    ax.hlines(pos, t["hc3_lo"] * 100, t["hc3_hi"] * 100, colors=colors, lw=2.5)
    ax.scatter(t["coef"] * 100, pos, c=colors, zorder=3, s=22)
    ax.set_yticks(pos, t.index)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("change in skip rate per 1 SD (percentage points)")
    ax.set_title(
        "Model B: red = audio features, blue = controls\n"
        "thick = HC3 95% CI, thin = bootstrap 95% CI",
        fontsize=10,
    )
    save_fig(fig, "model_b_coefficients")


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    tracks = prepare_data()
    tracks = tracks.loc[tracks["n_plays"] >= 5].dropna(
        subset=list(PREDICTORS) + ["skip_2_rate"]
    )
    print(f"Model B tracks: {len(tracks)}")

    table = model_b_table(tracks)
    table.to_csv(ASSETS / "model_b_table.csv")
    with pd.option_context("display.width", 200):
        print(table.round(4).to_string())
    plot_model_b(table)

    # Nested F-tests on the same tracks (classical WLS)
    full_cols = CONTROLS + tuple(AUDIO_FEATURES)
    tracks_full = tracks.copy()
    raw = pd.read_csv("data/clean/session_tracks.csv")
    extra = [f for f in AUDIO_FEATURES if f not in tracks_full.columns]
    firsts = raw.groupby("track_id_clean")[extra].first()
    tracks_full = tracks_full.join(firsts)

    def wls(
        cols: tuple[str, ...],
    ) -> sm.regression.linear_model.RegressionResultsWrapper:
        return sm.WLS(
            tracks_full["skip_2_rate"],
            design(tracks_full, cols),
            weights=tracks_full["n_plays"],
        ).fit()

    controls = wls(CONTROLS)
    model_b = wls(PREDICTORS)
    full = wls(full_cols)
    f1, p1, d1 = model_b.compare_f_test(controls)
    f2, p2, d2 = full.compare_f_test(model_b)
    f3, p3, d3 = full.compare_f_test(controls)
    print()
    print(
        f"R2 controls {controls.rsquared:.4f}, Model B {model_b.rsquared:.4f} "
        f"(adj {model_b.rsquared_adj:.4f}), full {full.rsquared:.4f}"
    )
    print(
        f"Model B audio block: F({int(d1)}, {int(model_b.df_resid)}) = {f1:.3f}, "
        f"p = {p1:.3g}"
    )
    print(
        f"Dropped five features: F({int(d2)}, {int(full.df_resid)}) = {f2:.3f}, "
        f"p = {p2:.3g}, delta R2 = {full.rsquared - model_b.rsquared:.4f}"
    )
    print(
        f"Full audio block: F({int(d3)}, {int(full.df_resid)}) = {f3:.3f}, p = {p3:.3g}"
    )

    # HC3 Wald test of the Model B audio block
    robust = sm.WLS(
        tracks["skip_2_rate"], design(tracks, PREDICTORS), weights=tracks["n_plays"]
    ).fit(cov_type="HC3")
    idx = [robust.params.index.get_loc(c) for c in AUDIO]
    wald = robust.wald_test(np.eye(len(robust.params))[idx], scalar=True)
    print(
        f"Model B audio block, HC3 Wald: stat = {float(wald.statistic):.3f}, "
        f"p = {float(wald.pvalue):.3g}"
    )

    # ANOVA degrees of freedom and eta squared
    df = raw.copy()
    df["skip_2"] = df["skip_2"].astype(int)
    s = df.groupby(["session_id", "context_type"], as_index=False).agg(
        skip_rate=("skip_2", "mean"), n_plays=("skip_2", "size")
    )
    s = s[s["n_plays"] >= 3]
    grand = s["skip_rate"].mean()
    ssb = (
        s.groupby("context_type")["skip_rate"]
        .apply(lambda g: len(g) * (g.mean() - grand) ** 2)
        .sum()
    )
    sst = ((s["skip_rate"] - grand) ** 2).sum()
    k, n = s["context_type"].nunique(), len(s)
    print()
    print(
        f"ANOVA: {n} obs, {s['session_id'].nunique()} sessions, "
        f"df = ({k - 1}, {n - k}), eta^2 = {ssb / sst:.4f}"
    )


if __name__ == "__main__":
    main()
