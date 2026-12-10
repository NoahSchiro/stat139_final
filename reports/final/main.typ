// Final paper (Milestone 5). IEEE layout from the charged-ieee package.
// Compile from the repo root: typst compile --root . reports/final/main.typ

#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [What Makes Listeners Skip? Audio Characteristics, Listening Context, and
    Track Skip Rates on Spotify],
  abstract: [
    We ask which audio characteristics of a track are associated with how often
    listeners skip it on Spotify, after adjusting for popularity and listening
    context, and whether those associations differ by context. The data are the
    public mini sample of the Spotify Music Streaming Sessions Dataset: 167,880 plays
    in 10,000 listening sessions. We aggregate plays to the 5,397 tracks with at least
    five plays and model each track's skip rate with weighted least squares, weighting
    by play count. A nested F-test shows that the sixteen audio features are jointly
    associated with skip rate ($F(16, 5370) = 9.96$, $p < 10^(-24)$), but the
    association is weak: $R^2$ rises from 0.063 with the controls alone to 0.090.
    After removing collinear features, longer and more speech-like tracks are skipped
    more often, with bootstrap confidence intervals that exclude zero. Skip rates
    differ sharply across listening contexts (one-way ANOVA $F = 44.7$,
    $p < 10^(-45)$), from 44% in catalog browsing to 54% on radio and charts, and the
    share of a track's plays on shuffle is the strongest single predictor.
    Feature-by-context interactions are jointly significant ($p = 2 times 10^(-5)$),
    driven by track duration, whose association with skipping is strongest in the
    listener's own collection, but the evidence weakens once standard errors are
    clustered by session. The data are observational, so these are associations
    rather than causal effects.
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

// Horizontal rules only, as in reports/eda/main.typ.
#set table(inset: (x: 5pt, y: 3pt), stroke: (x: none, y: 0.4pt + luma(170)))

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

Every day, millions of Spotify users decide in just a few seconds whether a song is
worth their attention. In the Spotify listening data we analyze, about half of all plays
end with the listener skipping the track almost immediately, which says a lot about
listener satisfaction. Yet, we know surprisingly little about why some tracks get
skipped, and others hold our attention. Is it something about the music itself, such as
its energy, tempo, mood, or length? Could it be more so about simply where the song is
heard? The dataset paper @brost2019sessions and the skip prediction challenge
@chang2019skip treated skips as a prediction target. In contrast we take an inferential
approach. We are specifically concerned with which audio characteristics are associated
with how often a track is skipped and how that association differs across listening
contexts.

= Data and Exploratory Analysis

== Source and cleaning

Our source is a public mini sample of the Spotify Music Streaming Sessions Dataset
@brost2019sessions, obtained from @mccue2021mini. In particular our data comes from two
csv files. The `log_mini.csv` contains info about session plays, with 167,880 plays and
10,000 sessions over 18 days. The `tf_mini.csv` file contains info about 50,704 tracks.
They are joined into one dataframe on track ID matched by every play, totaling 167,880.
We define a _play_ as one row of the log (one track played once in one session), a
_track_ is a song, and the _listening context_ is where the play came from: the user's
own collection, catalog browsing, an editorial playlist, a personalized playlist, radio,
or charts.

We clean our data in the file `src/clean.py`. Tracks with impossible values are
flagged, such as having zero tempo (26 tracks), loudness at or below $-60$ dB (one
track), or time signature 0 (28 tracks). No rows are dropped. 3,145 plays carry no skip
flag.

@tab-variables lists the variables that enter the analysis, grouped by their role in
the model. Play-level summary statistics for every numeric variable are in Appendix A
(@tab-summary).

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    table.header([Role], [Variables]),
    ..rows-of((
      ([Outcome], [`skip_2` rate: the share of a track's plays that ended after a
        brief listen (51.7% of all plays). `skip_1` and `skip_3` rates are used for
        sensitivity checks.]),
      ([Weight], [`n_plays`, the track's play count (at least five).]),
      ([Audio features (16)], [`acousticness`, `beat_strength`, `bounciness`,
        `danceability`, `dyn_range_mean`, `energy`, `flatness`, `instrumentalness`,
        `liveness`, `loudness`, `mechanism`, `organism`, `speechiness`, `tempo`,
        `valence`, `duration`.]),
      ([Track controls], [`us_popularity_estimate`, `release_year`.]),
      ([Context controls], [Share of the track's plays in each `context_type`
        (catalog, editorial playlist, personalized playlist, radio, charts; the
        user's own collection is the omitted level), share on shuffle, share by
        premium users, and mean `session_position`.]),
    )),
  ),
  caption: [Variables used in the analysis. Audio features and track controls come
    from `tf_mini.csv`. The outcome, weight, and context controls are aggregated
    per track from `log_mini.csv`.],
) <tab-variables>

== Outcome definition

@tab-flags lists every combination of the skip flags observed in the data. `skip_1`
corresponds to a very brief listen, `skip_2` a brief listen, and `skip_3` a skip after
most of the track has been played. The flags are nested: an observation with `skip_1`
implies `skip_2` and `skip_3`, and an observation with `skip_2` implies `skip_3`. 3,145
plays (1.9%) carry no flag at all, so we cannot tell how long they were played. We keep
the one play that violates the nesting and treat the unflagged plays as not skipped,
which is how the raw `skip_2` flag records them. @sec-robustness checks whether dropping
them changes the results.

Our primary outcome is `skip_2`, matching the definition used by the Spotify Sequential
Skip Prediction Challenge @chang2019skip. It splits the plays almost in half (86,824
plays, 51.7%). Of the plays that are skipped at all, 65% are `skip_1`. Both `skip_1`
and `skip_3` are kept for sensitivity analyses.

The unit of analysis is the track, not the play. Plays within a session are strongly
dependent (@sec-play), and most of the 50,704 distinct tracks in the log appear only
once or twice. We therefore keep tracks with at least five plays: 5,397 tracks (10.6% of
tracks) account for 101,875 plays (60.7% of the data). Stricter thresholds of 10 and 20
plays keep 2,233 and 920 tracks (48.6% and 38.3% of plays) and serve as sensitivity
checks. Each qualifying track is collapsed to one row with its `skip_2` rate, its play
count, its audio features, and the context controls in @tab-variables.

@fig-track-rate shows the outcome. Across the 5,397 tracks the skip rate averages 0.526
(median 0.524, SD 0.190) and is roughly symmetric, with small spikes at the fractions
that a handful of plays can produce (0.4, 0.5, 0.6). Interestingly, 1.4% of tracks are
never skipped and 2.0% always are. The right panel shows why we weight by play count:
the spread of skip rates narrows as plays accumulate (SD 0.218 for tracks with 5--9
plays, 0.160 for 10--19, 0.108 for 20 or more).

#figure(
  table(
    columns: 6,
    align: (center, center, center, center, right, left),
    table.header([`skip_1`], [`skip_2`], [`skip_3`], [`not_skipped`], [Plays], [Reading]),
    ..rows-of((
      ("✓", "✓", "✓", "—", "70,762", "very brief listen"),
      ("—", "✓", "✓", "—", "16,061", "brief listen"),
      ("—", "—", "✓", "—", "22,027", "most of track played"),
      ("—", "✓", "—", "—", "1", "nesting violation"),
      ("—", "—", "—", "✓", "55,884", "completed"),
      ("—", "—", "—", "—", "3,145", "no flag set"),
    )),
  ),
  caption: [Observed combinations of the skip flags across all 167,880 plays. The
    primary outcome counts a play as a skip when `skip_2` is set (86,824 plays,
    51.7%).],
) <tab-flags>

#fig(
  "24_track_skip_rate.png",
  [Left: distribution of the track-level skip rate for the 5,397 tracks with at least
    five plays. Right: skip rate against play count. The spread shrinks as the play
    count grows, motivating weights proportional to the play count.],
) <fig-track-rate>

== Play-level patterns <sec-play>

Plays are not independent. Within a session, skipping is strongly autocorrelated: the
skip rate is 74.9% when the previous track was skipped and 28.0% when it was played
through. Session position matters too. The opening track of a session is skipped 37.7%
of the time, against 52.7% averaged over positions 2 to 20, which is consistent with
listeners choosing their first track deliberately and then browsing. Both facts justify
aggregating plays to tracks rather than modeling plays directly, and the position effect
is why mean session position is a control in the regression.

@tab-context shows the context effect that motivates our second research question. Plays
from contexts the listener chose deliberately, personalized playlists and catalog
browsing, have the lowest skip rates, about 45%. Plays from the user's own collection,
radio, and charts have the highest, about 55%. It is surprising that a listener's own
collection is skipped as often as radio. The shuffle columns suggest part of the reason:
within the user's own collection the skip rate is 50.7% when playing in order and 60.6%
on shuffle, the largest shuffle gap of any context. Radio is never shuffled. The share of
a track's plays on shuffle is therefore a control as well.

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Context type], [Plays], [Skip rate], [Sequential], [Shuffle]),
    ..rows-of((
      ("personalized_playlist", "2,976", "45.2%", "44.1%", "46.7%"),
      ("catalog", "38,263", "45.7%", "44.8%", "48.1%"),
      ("editorial_playlist", "35,663", "50.8%", "50.9%", "50.7%"),
      ("user_collection", "67,430", "54.6%", "50.7%", "60.6%"),
      ("radio", "21,107", "55.4%", "55.4%", "—"),
      ("charts", "2,441", "55.5%", "55.1%", "56.1%"),
    )),
  ),
  caption: [`skip_2` rate by listening context, sorted ascending, and the same rate
    split by shuffle mode. Radio is never shuffled.],
) <tab-context>

The ANOVA in @sec-anova compares skip rates across the six contexts, with each session's
skip rate within a context as one observation. @fig-session-context shows those
distributions for the 11,556 session--context pairs with at least three plays. The
ordering of medians matches @tab-context, and the group standard deviations are similar
(0.26 to 0.30), but group sizes are very unbalanced: 4,329 observations for the user's
collection against 163 for charts.

#fig(
  "27_session_skip_by_context.png",
  [Per-session skip rate by listening context for session--context pairs with at
    least three plays. Boxes show quartiles, triangles the mean, and the dashed line
    the overall play-level rate.],
) <fig-session-context>

== Audio features and skip rate

@fig-track-features plots the track skip rate against each of the sixteen audio
features, with decile means and 95% confidence intervals over the raw scatter. The
gradients are small but several are monotone. Skip rate rises with `duration` (from
0.50 in the shortest decile to 0.56 in the longest), `speechiness`, `bounciness`,
`beat_strength`, `dyn_range_mean`, and `danceability`, and falls slightly with
`acousticness` and `organism`. `energy`, `tempo`, `valence`, `loudness`, and `liveness`
show no trend. Two features have distributions that matter for modeling:
`instrumentalness` is essentially zero for almost every track, and `flatness` and
`loudness` are concentrated in narrow bands, so neither can carry much signal.

#figure(
  placement: top,
  scope: "parent",
  image("../../assets/25_track_skip_vs_features.png", width: 100%),
  caption: [Track skip rate by audio feature. Gray points are tracks; red points are
    decile means with 95% confidence intervals. The y-axis is restricted to
    0.3--0.75 to make the gradients visible.],
) <fig-track-features>

@fig-track-corr quantifies this. No single feature has a strong correlation with
track skip rate (all $|r| < 0.09$). The largest are `dyn_range_mean` ($r = +0.087$),
`bounciness` and `speechiness` ($+0.081$), `duration` ($+0.068$), `beat_strength`
($+0.066$), and `acousticness` ($-0.054$). No feature on its own explains more than
one percent of the variance in skip rate. Any association will have to come from the
features jointly, which is why the main hypothesis is tested with a nested F-test on
the whole block rather than feature by feature.

The right panel of @fig-track-corr shows the multicollinearity among the features.
`bounciness`, `beat_strength`, `dyn_range_mean`, and `danceability` have pairwise
correlations between 0.79 and 0.96; `mechanism` and `organism` are nearly mirror
images ($r = -0.88$); `organism` correlates with `acousticness` (0.75); and `energy`
correlates with `loudness` (0.69) and against `flatness` ($-0.63$). The baseline model
keeps all sixteen features so that the joint test answers the first research question,
but the individual coefficients in that model are not interpretable. @sec-reduction
reduces the set before any coefficient is read.

#figure(
  placement: top,
  scope: "parent",
  image("../../assets/26_track_feature_correlations.png", width: 85%),
  caption: [Left: Pearson correlation of each audio feature (and the two track-level
    controls) with the track skip rate. Right: correlation matrix of the audio
    features at the track level.],
) <fig-track-corr>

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

== Feature reduction <sec-reduction>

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

== Context comparison <sec-anova>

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

== Robustness and sensitivity <sec-robustness>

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
#heading(numbering: none)[Appendix A: Variable summary]

@tab-summary gives play-level summary statistics for the numeric variables in
@tab-variables, computed over all 167,880 plays after cleaning. `loudness` and
`tempo` have a few missing values because impossible readings were masked;
`us_popularity_estimate` is concentrated at the top of its range (median 99.99, IQR
0.085); and `instrumentalness` has a median of exactly zero, since most tracks are
vocal with a small tail of instrumental ones.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    table.header([Variable], [Non-missing], [Missing], [Mean], [Median], [SD], [IQR]),
    ..rows-of((
      ("session_position", "167,880", "0", "9.33", "9.00", "5.46", "9.00"),
      ("session_length", "167,880", "0", "17.65", "20.00", "3.42", "5.00"),
      ("hour_of_day", "167,880", "0", "14.19", "15.00", "6.00", "8.00"),
      ("duration (s)", "167,880", "0", "215.9", "212.0", "60.2", "57.3"),
      ("release_year", "167,880", "0", "2013.4", "2017", "9.74", "3.00"),
      ("us_popularity_estimate", "167,880", "0", "99.74", "99.99", "0.89", "0.085"),
      ("acousticness", "167,880", "0", "0.218", "0.115", "0.246", "0.306"),
      ("beat_strength", "167,880", "0", "0.548", "0.551", "0.159", "0.232"),
      ("bounciness", "167,880", "0", "0.580", "0.594", "0.179", "0.273"),
      ("danceability", "167,880", "0", "0.669", "0.687", "0.159", "0.224"),
      ("dyn_range_mean", "167,880", "0", "9.10", "8.97", "2.54", "3.54"),
      ("energy", "167,880", "0", "0.627", "0.631", "0.182", "0.247"),
      ("flatness", "167,880", "0", "1.008", "1.014", "0.039", "0.045"),
      ("instrumentalness", "167,880", "0", "0.032", "0.000", "0.143", "0.000"),
      ("liveness", "167,880", "0", "0.190", "0.125", "0.151", "0.136"),
      ("loudness (dB)", "167,878", "2", "-7.05", "-6.51", "3.16", "3.15"),
      ("mechanism", "167,880", "0", "0.597", "0.639", "0.208", "0.305"),
      ("organism", "167,880", "0", "0.348", "0.306", "0.189", "0.265"),
      ("speechiness", "167,880", "0", "0.142", "0.086", "0.133", "0.161"),
      ("tempo (BPM)", "167,845", "35", "122.7", "123.9", "29.8", "47.1"),
      ("valence", "167,880", "0", "0.459", "0.442", "0.229", "0.346"),
    )),
  ),
  caption: [Play-level summary of the numeric variables used in the analysis
    (167,880 plays). The eight latent `acoustic_vector` dimensions are omitted
    because they are excluded from the model.],
) <tab-summary>

#heading(numbering: none)[Appendix B: Full baseline model]

#todo[
  - Full standardized coefficient table for the 16-feature baseline (EDA report,
    Table 7) and the VIF table (EDA report, Table 8).
  - Baseline diagnostics figure `29_baseline_diagnostics.png`.
]

#heading(numbering: none)[Appendix C: Model comparison and diagnostics]

#todo[
  - Table comparing specs A--D: $R^2$, adjusted $R^2$, max VIF, rhythm-feature
    coefficient (`scripts/model_comparison.py`).
  - Model B diagnostics and influential tracks (`scripts/model_final.py`).
]

#heading(numbering: none)[Appendix D: Robustness tables]

#todo[
  - Full sensitivity tables: alternative outcomes, thresholds, bootstrap CIs,
    unlabeled-play exclusion.
  - Interaction tables with both clustering choices.
]

#heading(numbering: none)[Appendix E: Additional models]

#todo[
  - Logistic regression on plays and the WLS vs. logistic comparison; ridge and lasso
    coefficient paths; non-linearity checks. Only if those scripts reach `master`.
]

#heading(numbering: none)[Appendix F: Additional exploratory figures]

#todo[
  - A short selection from the EDA report's appendix: pause combinations
    (`10_skip_rate_by_pause.png`), hour of day (`12_hour_of_day.png`), duration by
    context (`16_duration_by_context.png`), popularity (`18_popularity.png`).
]
