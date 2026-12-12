"""Model comparison of WLS and logistic models. Checks whether the WLS and logistic models agree on each audio feature."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.model_logistic import fit_glm, load_tracks, skip_counts
from scripts.model_robustness import PREDICTORS, fit_model

ASSETS = Path("assets")


def main() -> None:
    ASSETS.mkdir(exist_ok=True)

    tracks = load_tracks()
    skip_count = skip_counts(tracks)
    wls = fit_model(tracks, "skip_2_rate")
    logit = fit_glm(skip_count, tracks, PREDICTORS)
    logit_robust = fit_glm(skip_count, tracks, PREDICTORS, cov_type="HC0")

    p_bar = float(np.average(tracks["skip_2_rate"], weights=tracks["n_plays"]))

    comparison = pd.DataFrame(
        {
            "wls_coef": wls.params,
            "wls_p": wls.pvalues,
            "logit_coef": logit.params,
            "logit_as_rate": logit.params * p_bar * (1 - p_bar),
            "logit_p": logit.pvalues,
            "logit_robust_p": logit_robust.pvalues,
        }
    ).drop(index="const")
    comparison["same_sign"] = np.sign(comparison["wls_coef"]) == np.sign(
        comparison["logit_coef"]
    )
    comparison["nonrobust_both_significant"] = (comparison["wls_p"] < 0.05) & (
        comparison["logit_p"] < 0.05
    )

    comparison["robust_both_significant"] = (comparison["wls_p"] < 0.05) & (
        comparison["logit_robust_p"] < 0.05
    )

    comparison["se_ratio"] = (logit_robust.bse / logit.bse).drop("const")

    print()
    print("=== WLS vs Logistic (Model B) ===")
    print(f"Tracks: {len(tracks)}, mean skip rate: {p_bar:.3f}")
    print(comparison.round(4).to_string())
    comparison.to_csv(ASSETS / "logistic_vs_wls.csv")


if __name__ == "__main__":
    main()
