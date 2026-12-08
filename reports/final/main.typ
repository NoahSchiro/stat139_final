// Final paper (Milestone 5). IEEE layout from the charged-ieee package.
// Compile from the repo root: typst compile --root . reports/final/main.typ
//
// This is a skeleton. Every section holds a `todo` block listing what to write.
// Delete each block once its section is drafted. Numbers quoted in the blocks
// come from reports/eda/main.typ (baseline) or from the scripts/ outputs; re-run
// the script named in the block before copying a number into the prose.

#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [What Makes Listeners Skip? Audio Characteristics, Listening Context, and
    Track Skip Rates on Spotify],
  abstract: [
    // TODO abstract (150--250 words). One or two sentences each:
    // - Question: which audio features are associated with skip rate after adjusting
    //   for popularity and listening context, and does that differ by context.
    // - Data: public mini sample of the Spotify Music Streaming Sessions Dataset,
    //   167,880 plays, 10,000 sessions; analysis on 5,397 tracks with >= 5 plays.
    // - Method: WLS weighted by play count, nested F-test, reduced "Model B",
    //   one-way ANOVA across contexts, feature x context interactions.
    // - Main result: audio features jointly significant (F(16, 5370) = 9.96) but
    //   small (R^2 0.063 -> 0.090); context variables dominate.
    // - Interaction answer (fill in from scripts/model_interactions.py).
    // - Caveat: observational, associations only.
    Abstract to be written.
  ],
  authors: (
    (name: "Elaine Zhang", organization: [Harvard University], location: [Cambridge, MA]),
    (name: "Franco Valencia", organization: [Harvard University], location: [Cambridge, MA]),
    (name: "Gabriel Gonzalez", organization: [Harvard University], location: [Cambridge, MA]),
    (name: "Noah Schiro", organization: [Harvard University], location: [Cambridge, MA]),
    (name: "Debra Ritter", organization: [Harvard University], location: [Cambridge, MA]),
  ),
  index-terms: (
    "music streaming", "skip behavior", "audio features", "weighted least squares",
    "listening context",
  ),
  bibliography: bibliography("refs.bib", style: "ieee"),
  figure-supplement: [Fig.],
)

// The template asks for TeX Gyre Termes, which is not installed here or in CI.
// New Computer Modern is what the proposal and EDA report use, so use it here too.
#set text(font: "New Computer Modern")

// A figure from assets/ with an adjustable width. Same helper as reports/eda/main.typ.
#let fig(name, caption, width: 100%) = figure(
  image("../../assets/" + name, width: width),
  caption: caption,
)

// Build tables from row tuples. Same helper as reports/eda/main.typ.
#let rows-of(rows) = rows.map(
  row => row.map(cell => [#cell])
).flatten()

// Writing notes. Delete each block when its section is drafted.
#let todo(body) = block(
  width: 100%, inset: 7pt, radius: 2pt,
  fill: rgb("#fff3e0"), stroke: 0.5pt + rgb("#e0a050"),
  text(size: 8pt, fill: rgb("#5a3a00"))[*To write:* #body],
)

= Introduction and Motivation

#todo[
  - Open with the stakes: roughly half of all plays in the sample end in a skip
    (51.7% `skip_2`). Reuse the proposal's first paragraph, trimmed to four or five
    sentences.
  - Frame the tension: is a skip about the music (energy, tempo, mood, length) or about
    where the listener heard it (own collection vs. radio vs. playlist)?
  - Prior work: the dataset paper @brost2019sessions and the WSDM Cup skip-prediction
    challenge @chang2019skip treated skips as a prediction target. Our question is
    inferential, not predictive, which is what makes it new for this dataset.
  - State the two research questions exactly as in the proposal: (1) after adjusting
    for popularity and listening context, which audio characteristics are associated
    with how often a track is skipped; (2) does that association differ across
    listening contexts.
  - One paragraph previewing the answer and the structure of the paper (Sections
    II--V).
]

Everyday, millions of people listen to 

= Data and Exploratory Analysis

== Source and cleaning

#todo[
  - Source: public mini sample of the Spotify Music Streaming Sessions Dataset
    @brost2019sessions, obtained from @mccue2021mini. Two files: `log_mini.csv`
    (167,880 plays, 10,000 sessions, 18 days) and `tf_mini.csv` (50,704 tracks). The
    join on track ID matched every play.
  - Define play, track, session, and listening context (six levels) in one sentence
    each. Reuse the EDA report's overview paragraph.
  - Cleaning (`src/clean.py`): impossible values masked as missing (tempo 0, 26
    tracks; loudness at or below $-60$ dB, 1 track; time signature 0, 28 tracks); no
    rows dropped; 3,145 plays (1.9%) carry no skip flag.
  - One compact table of the variables used (outcome, audio features, controls). Cut
    the EDA report's full summary table to the columns that matter; the full version
    can go in the appendix.
]

== Outcome definition

#todo[
  - Three nested skip flags plus `not_skipped`; keep the small table of observed flag
    combinations (EDA report, Table 4) or describe it in two sentences.
  - Primary outcome is `skip_2` (brief listen), the challenge's definition; 51.7% of
    plays. `skip_1` and `skip_3` are sensitivity outcomes.
  - Unit of analysis: the track with at least five plays. 5,397 tracks (10.6% of
    tracks) covering 101,875 plays (60.7%). Thresholds of 10 and 20 plays keep 2,233
    and 920 tracks (sensitivity).
  - Track skip rate: mean 0.526, median 0.524, SD 0.190; 1.4% never skipped, 2.0%
    always skipped. Spread narrows with play count (SD 0.218 for 5--9 plays, 0.108
    for 20+), which motivates weighting by $n_i$. Reuse `24_track_skip_rate.png`.
]

== Play-level patterns

#todo[
  - Skips are autocorrelated within a session: 74.9% after a skip vs. 28.0% after a
    full play. Opening track skipped 37.7% vs. 52.7% at positions 2--20. These justify
    aggregating to tracks and adding mean session position as a control.
  - Context effect (research question 2): personalized playlists and catalog about
    45%; own collection, radio, charts about 55%. Reuse `08_skip_rate_by_context.png`
    or the small context table.
  - Shuffle: within the user's own collection 50.7% sequential vs. 60.6% on shuffle,
    the largest shuffle gap of any context; radio is never shuffled. This is why
    shuffle share is a control.
  - Session-level view for the ANOVA: 11,556 session--context pairs with at least
    three plays; group SDs 0.26--0.30; sizes very unbalanced (4,329 own collection vs.
    163 charts). Reuse `27_session_skip_by_context.png`.
]

== Audio features and skip rate

#todo[
  - No single feature correlates strongly with track skip rate (all $|r| < 0.09$):
    `dyn_range_mean` $+0.087$, `bounciness` and `speechiness` $+0.081$, `duration`
    $+0.068$, `acousticness` $-0.054$. Reuse `25_track_skip_vs_features.png` (maybe a
    four-panel cut for the two-column layout).
  - Collinearity clusters that drive the feature reduction in Methods: `bounciness`,
    `beat_strength`, `dyn_range_mean`, `danceability` pairwise $r$ 0.79--0.96;
    `mechanism` vs. `organism` $-0.88$; `organism` vs. `acousticness` 0.75; `energy`
    vs. `loudness` 0.69. Reuse the right panel of
    `26_track_feature_correlations.png`.
  - Degenerate features to flag: `instrumentalness` is near zero for almost every
    track; `flatness` and `loudness` sit in narrow bands.
  - Budget: this whole section should be about one and a half pages with three or four
    figures. Everything else goes to the appendix.
]

= Methods

== Baseline weighted least squares

#todo[
  - Write the model: $"skip rate"_i = beta_0 + bold(x)_i^top bold(beta)_"audio" +
    bold(z)_i^top bold(gamma) + epsilon_i$ with $"Var"(epsilon_i) prop 1 \/ n_i$,
    where $n_i$ is the play count. Copy the equation from the EDA report, Section 7.1.
  - Predictors standardized so coefficients are change in skip rate per SD. Controls:
    `us_popularity_estimate`, `release_year`, context shares (own collection omitted),
    shuffle share, premium share, mean session position.
  - Why WLS: the outcome is a proportion whose variance is $p(1-p)\/n$; weighting by
    $n_i$ matches that. Note the linear model is fine here because fitted values stay
    inside $[0.35, 0.70]$; the logistic comparison is in the appendix.
  - Research question 1 is tested with a nested F-test: full model (16 audio features
    plus controls) vs. controls only. Code: `src/model.py`.
]

== Feature reduction

#todo[
  - Baseline VIFs: `bounciness` 78, `organism` 60, `beat_strength` 37, `mechanism`
    33, `dyn_range_mean` 22, `acousticness` 17, `danceability` 7. Individual
    coefficients are not interpretable at these levels.
  - Reduction rule: drop the Spotify-internal `mechanism` and `organism`; keep one
    rhythm feature from the `bounciness` / `beat_strength` / `dyn_range_mean` /
    `danceability` cluster. Four candidate specs A--D differ only in that choice
    (`scripts/model_comparison.py`).
  - Model B (rhythm feature = `bounciness`) is the selected model: 11 audio features
    (`acousticness`, `bounciness`, `energy`, `flatness`, `instrumentalness`,
    `liveness`, `loudness`, `speechiness`, `tempo`, `valence`, `duration`) plus the
    ten controls. State the selection criterion used (fit, VIF, interpretability) and
    report the post-reduction maximum VIF (`scripts/model_analysis.py`).
]

== Context comparison

#todo[
  - One-way ANOVA of session--context skip rates across the six contexts
    (`scripts/proposal_tests.py`). State the assumptions checked (similar group SDs;
    unbalanced sizes) and why a permutation test is reported alongside.
  - Pairwise comparisons: Bonferroni-adjusted with session-clustered standard errors
    (replaced Tukey; say why in one sentence).
  - Grouped F-tests for feature families (rhythm, mood, acoustic) if they are kept in
    the paper.
]

== Feature-by-context interactions

#todo[
  - Play-level model with `context_type` (reference: own collection) interacted with
    `bounciness`, `energy`, `duration`, `speechiness` (`scripts/model_interactions.py`).
    Say why these four (largest or most interpretable main effects).
  - Multiple-testing correction used (name it: Bonferroni or Benjamini--Hochberg, see
    the script) and the number of interaction terms tested.
  - Plays within a track and within a session are not independent: report inference
    with track-clustered and session-clustered standard errors
    (`scripts/model_session_check.py`) and say which one the paper treats as primary.
]

== Robustness and sensitivity

#todo[
  - Alternative outcomes `skip_1` and `skip_3`; thresholds of 10 and 20 plays;
    bootstrap confidence intervals for Model B (1,000 resamples, seed 139)
    (`scripts/model_robustness.py`).
  - Effect of dropping the 3,145 unlabeled plays (`scripts/final_sensitivity.py`).
  - Diagnostics for Model B: residuals vs. fitted, QQ, Cook's distance, VIF
    (`scripts/model_final.py`).
  - Optional extensions, only if the `gabe-modeling-analysis` branch is merged:
    logistic regression on plays, ridge/lasso as a check on feature selection,
    non-linearity checks (`scripts/model_logistic.py`, `model_regularized.py`,
    `non_linearity.py`, `wls_logistic_comparison.py`). These belong in the appendix.
  - Software: Python with pandas, statsmodels and scipy; code submitted with the paper.
]

= Results

== Audio features add explanatory power

#todo[
  - Nested F-test: $F_(16, 5370) = 9.96$, $p approx 3 times 10^(-25)$; $R^2$ 0.063
    (controls only) to 0.090 (full), adjusted 0.086. Reject the null that no audio
    feature is associated with skip rate; the effect is small (under 3% of variance).
  - One short table with those fit statistics (EDA report, Table 6).
  - Individually significant audio terms in the baseline: `duration` $+0.010$ per SD,
    `loudness` $-0.011$, `acousticness` $-0.021$, `energy` $+0.008$. Note that
    `bounciness` ($+0.056$) and `beat_strength` ($-0.042$) have opposite signs with
    inflated SEs, a collinearity symptom and the reason for Model B.
]

== Reduced model (Model B)

#todo[
  - Main results table: Model B coefficients with model-based 95% CI and bootstrap 95%
    CI side by side. Fill from `scripts/model_robustness.py` output. Keep it to the
    11 audio features plus the three or four largest controls; the full table goes in
    the appendix.
  - Coefficient plot for Model B (make one in the style of
    `28_baseline_coefficients.png`, or reuse that figure if Model B's is not
    generated).
  - Context controls are the largest effects: shuffle share $+0.030$ per SD, mean
    session position $+0.019$, radio share $+0.017$ (baseline numbers; update to
    Model B).
  - Popularity and release year are not significant once context is controlled;
    mention the compressed popularity scale (median 99.99, IQR 0.085).
]

== Skip rates differ by listening context

#todo[
  - ANOVA $F$ and $p$; permutation $p$; which pairwise differences survive
    Bonferroni with clustered SEs. Fill from `scripts/proposal_tests.py`.
  - Direction: deliberate contexts (personalized playlist, catalog) about 45%; own
    collection, radio, charts about 55%.
]

== Do feature effects differ by context?

#todo[
  - Report the interaction terms that survive the multiple-testing correction, with
    sign and size, under track-clustered and session-clustered SEs. Fill from
    `scripts/model_interactions.py` and `scripts/model_session_check.py`.
  - State plainly whether the answer to research question 2 is yes, no, or only for
    specific features (for example `duration` on radio).
  - One figure: interaction slopes by context for the features that matter, or a
    forest plot of the interaction coefficients.
]

== Robustness and diagnostics

#todo[
  - Sensitivity table: Model B coefficient signs and significance across `skip_1`,
    `skip_2`, `skip_3` and thresholds 5, 10, 20. Summarize as "which effects are
    stable" rather than printing every number.
  - Bootstrap CIs vs. model-based CIs: agree or not.
  - Dropping unlabeled plays: does anything change.
  - Diagnostics in two sentences: residuals centered with constant spread, QQ near
    linear with mild heavy tails, max Cook's distance below 0.001, fitted values in
    $[0.35, 0.70]$, post-reduction VIFs (give the maximum). Figure to the appendix.
]

= Conclusion and Discussion

#todo[
  - Answer research question 1 in one paragraph: audio features are jointly
    associated with skip rate, but they explain under 3% of the variance beyond
    context and popularity; longer, louder-is-less, more acoustic-is-less, more
    energetic-is-more (confirm signs under Model B).
  - Answer research question 2 in one paragraph from the interaction results.
  - The bigger story: how a track is reached (shuffle, session position, radio)
    matters more than what it sounds like. Connect to the ANOVA.
  - Limitations: observational data, so associations only; no user IDs, so session
    clustering is handled with clustered SEs but user-level dependence is not; 18-day
    window; the five-play threshold skews the sample toward popular tracks; the
    popularity measure is nearly constant; `mechanism` and `organism` are undocumented
    Spotify measures; a linear model on a bounded outcome (fitted values stayed well
    inside the unit interval; logistic comparison in the appendix).
  - Challenges faced (the guidelines ask for this): sparsity of plays per track,
    severe multicollinearity among audio features, dependence between plays within
    sessions, and deciding on one rhythm feature.
  - Future work: full dataset (130M sessions), user-level or mixed-effects models,
    richer context such as playlist type.
]

// Appendix goes before the reference list, as in IEEE papers.
#heading(numbering: none)[Appendix A: Full baseline model]

#todo[
  - Full standardized coefficient table for the 16-feature baseline (EDA report,
    Table 7) and the VIF table (EDA report, Table 8).
  - Baseline diagnostics figure `29_baseline_diagnostics.png`.
]

#heading(numbering: none)[Appendix B: Model comparison and diagnostics]

#todo[
  - Table comparing specs A--D: $R^2$, adjusted $R^2$, max VIF, rhythm-feature
    coefficient (`scripts/model_comparison.py`).
  - Model B diagnostics and influential tracks (`scripts/model_final.py`).
]

#heading(numbering: none)[Appendix C: Robustness tables]

#todo[
  - Full sensitivity tables: alternative outcomes, thresholds, bootstrap CIs,
    unlabeled-play exclusion.
  - Interaction tables with both clustering choices.
]

#heading(numbering: none)[Appendix D: Additional models]

#todo[
  - Logistic regression on plays and the WLS vs. logistic comparison; ridge and lasso
    coefficient paths; non-linearity checks. Only if those scripts reach `master`.
]

#heading(numbering: none)[Appendix E: Additional exploratory figures]

#todo[
  - A short selection from the EDA report's appendix: pause combinations
    (`10_skip_rate_by_pause.png`), hour of day (`12_hour_of_day.png`), duration by
    context (`16_duration_by_context.png`), popularity (`18_popularity.png`).
]
