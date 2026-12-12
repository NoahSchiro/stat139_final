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
    (name: "Franco Miguel Valencia", organization: [Harvard University], location: [Cambridge, MA]),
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

We model the skip rate of track $i$ as

$ "skip rate"_i = beta_0 + bold(x)_i^top bold(beta)_"audio" + bold(z)_i^top bold(gamma) + epsilon_i, quad "Var"(epsilon_i) = sigma^2 \/ n_i, $

where $bold(x)_i$ holds the sixteen audio features, $bold(z)_i$ holds the ten controls in
@tab-variables, and $n_i$ is the track's play count. Every predictor is standardized to
mean zero and standard deviation one, so each coefficient is the change in skip rate for
a one-SD change in that predictor with the others held fixed. The user's own collection
is the omitted context. The six context shares add up to one, so including all six
would make the design matrix singular.

We fit the model by weighted least squares (WLS) with weights $n_i$. A track's skip rate
is an average of $n_i$ yes-or-no outcomes. If every play of the track had the same
chance $p_i$ of being skipped, the rate would have variance $p_i (1 - p_i) \/ n_i$. Over
the range of skip rates we see, $p_i (1 - p_i)$ hardly changes (it stays between 0.227
and 0.25 for $p_i$ between 0.35 and 0.65), so the variance is roughly proportional to
$1 \/ n_i$. That is exactly what weighting by $n_i$ assumes, and the right panel of
@fig-track-rate shows the spread shrinking in this way. A linear model for a proportion
could in principle predict values below zero or above one. Here every fitted value lies
between 0.36 and 0.69, so this is not a practical problem. A logistic model, which
respects the bounds by construction, is reported as a check in Appendix E.

The first research question asks whether the audio features, as a group, are associated
with skip rate once the controls are held fixed. We answer it with a nested F-test that
compares the full model to a model with only the controls. The null hypothesis is that
all sixteen audio coefficients are zero. The baseline is fitted in `src/model.py`.

== Feature reduction <sec-reduction>

The baseline answers the joint question, but its individual coefficients cannot be
trusted. Several features measure nearly the same thing (@fig-track-corr), and their
variance inflation factors (VIFs) are far above the usual cutoff of 5 to 10:
`bounciness` 78, `organism` 60, `beat_strength` 37, `mechanism` 33, `dyn_range_mean` 22,
`acousticness` 17, and `danceability` 7 (Appendix B). A VIF of 78 means the variance of
that coefficient is 78 times what it would be if the feature were unrelated to the
others, so its estimate is unstable and its sign can flip from sample to sample.

We reduced the feature set with two rules. First, we dropped `mechanism` and
`organism`. Spotify does not document what they measure, they are close to mirror images
of each other ($r = -0.88$), and `organism` overlaps with `acousticness` ($r = 0.75$).
Second, we kept only one of the four rhythm features (`bounciness`, `beat_strength`,
`dyn_range_mean`, `danceability`), whose pairwise correlations are between 0.79 and
0.96. This gives four candidate models, A to D, that differ only in which rhythm feature
they keep (`scripts/model_comparison.py`; @tab-specs in Appendix C).

The four candidates fit almost equally well ($R^2$ between 0.0824 and 0.0832), and each
has a largest VIF of about 4.4, so collinearity is no longer a problem in any of them.
We chose Model B, which keeps `bounciness`, because it has the highest adjusted $R^2$
(0.0796) and the lowest AIC ($-3373.6$). Model D, which keeps `dyn_range_mean`, is
practically tied (AIC $-3373.5$). We preferred `bounciness` because it had the highest
VIF in the baseline, meaning it is the feature best explained by the rest of its
cluster, so it carries most of what the cluster measures. Model B has eleven audio
features (`acousticness`, `bounciness`, `energy`, `flatness`, `instrumentalness`,
`liveness`, `loudness`, `speechiness`, `tempo`, `valence`, `duration`) and the same ten
controls. Its largest VIF is 4.44, for `energy` (`scripts/model_analysis.py`).

The reduction has a cost, which we report. Adding the five dropped features back to
Model B still explains a little more variance ($F_(5, 5370) = 8.45$,
$p = 6 times 10^(-8)$, $Delta R^2 = 0.007$). We accept this because the purpose of
Model B is to give coefficients that can be read, and it keeps about three quarters of
the audio features' contribution to $R^2$ (0.020 of 0.027).

*Inference for Model B.* The WLS weights assume that binomial sampling noise is the only
reason skip rates scatter around the model. That is unlikely to be fully true. Two
tracks with the same features can have genuinely different skip probabilities, and the
logistic model in Appendix E estimates the variance at about 1.3 times the binomial
value. When the weights are not quite right, the usual WLS standard errors are too
small. For Model B we therefore report heteroskedasticity-consistent (HC3) standard
errors @mackinnon1985hc, which stay valid when the error variance differs from what the
weights assume. As a second check that relies on no variance formula at all, we computed
percentile bootstrap intervals by resampling tracks with replacement 1,000 times
(seed 139) and refitting the model each time (`scripts/model_robustness.py`).

*Grouped tests.* To see which kinds of features matter, we also tested families of
features with nested F-tests and HC3 Wald tests: mood (`valence` and `energy`, plus
`danceability` in the baseline), timing (`tempo` and `duration`), and, in the baseline
only, rhythm (`beat_strength`, `bounciness`, `dyn_range_mean`). Within each model the
p-values are adjusted with the Benjamini--Hochberg false discovery rate (FDR) procedure
@benjamini1995fdr.

== Context comparison <sec-anova>

To compare skip rates across the six listening contexts, we use session--context pairs
as the unit. For each session we compute the skip rate of its plays within each context
and keep pairs with at least three plays. This gives 11,556 observations from the 10,000
sessions. We compare the six group means with a one-way ANOVA.

Each ANOVA assumption needs a check. Equal variances look reasonable, since the group
SDs range only from 0.26 to 0.30. However, the group sizes are very unbalanced (163
for charts, 4,329 for the user's collection), and the classical F-test is most
sensitive to unequal variances when sizes are unbalanced, so we also report Welch's
ANOVA @welch1951anova, which does not assume equal variances. The outcome is a bounded,
lumpy proportion (with three plays it can only be 0, 1/3, 2/3, or 1), so normality is
doubtful. A permutation test that shuffles the context labels 2,000 times (seed 139)
gives a p-value that does not depend on normality. Finally, the observations are not
independent, because one session can contribute up to six of them, one per context. We
refit the ANOVA as a regression on context indicators with standard errors clustered by
session and test all context effects together with a Wald test
(`scripts/proposal_tests.py`).

For pairwise comparisons we use the same session-clustered regression, test all 15
pairs, and apply a Bonferroni correction. We used Bonferroni rather than Tukey's HSD
because Tukey's method assumes independent observations with a common variance, while
Bonferroni can be applied directly to the clustered tests.

== Feature-by-context interactions

The second research question asks whether the link between a feature and skipping
depends on context. To answer it we need skip rates for the same track in different
contexts, so we split each track's plays by context. This gives 14,727 track--context
cells covering the same 5,397 tracks and 101,875 plays. For each cell we compute the
skip rate, the share of plays on shuffle, the share by premium users, and the mean
session position. We then fit a WLS model, weighted by the cell's play count, with the
Model B audio features, the two track controls, the three cell-level controls, context
indicators (reference: the user's collection), and interactions between context and
four of the features (`scripts/model_interactions.py`).

Each feature adds five interaction terms, so we limited the test to four features to
keep the number of tests manageable. `duration` and `speechiness` have the clearest
main effects in Model B. `bounciness` is the retained rhythm feature, and the rhythm
cluster had the largest coefficients in the baseline. `energy` was the only mood
feature that was individually significant in the baseline. Together they give
$4 times 5 = 20$ interaction terms.

A track appears in up to six cells, so cells from the same track are not independent.
Our primary analysis therefore uses standard errors clustered by track. We test the 20
interaction terms jointly with a Wald test, then test each feature's five terms
together, and finally look at the 20 terms one at a time. The feature-level tests and
the single terms are each corrected with the Benjamini--Hochberg procedure. To make the
results easier to read, we also report each feature's slope within each context, which
is its main effect plus the matching interaction term.

Plays in the same session are also dependent (@sec-play), but each cell mixes plays from
many sessions, so we cannot cluster by session at the cell level. As a check, we refit
the same model at the play level as a linear probability model with one row per play
(101,875 plays from 8,964 sessions) and compute standard errors clustered two ways, by
track and by session @cameron2011multiway (`scripts/model_session_check.py`). We treat
the track-clustered cell model as the main result and the two-way clustered play-level
model as a stricter check. The check is repeated for `skip_1` and `skip_3`, and the cell
model is also refit keeping only cells with at least three or at least five plays.

== Robustness and sensitivity <sec-robustness>

We check Model B in five ways. First, we refit it with `skip_1` and `skip_3` as the
outcome and with minimum play counts of 10 and 20, using HC3 standard errors throughout
(`scripts/model_robustness.py`). Second, we compare the HC3 and bootstrap intervals.
Third, we drop the 3,145 plays with no skip flag and refit on the tracks that still
have at least five plays (`scripts/final_sensitivity.py`). Fourth, we look at residuals
against fitted values, a normal QQ plot, Cook's distance, and VIFs, and refit without
the most influential track (`scripts/model_final.py`). Fifth, we fit three alternative
models: a quasi-binomial logistic regression on each track's skip counts
(`scripts/model_logistic.py` and `scripts/wls_logistic_comparison.py`); lasso and ridge
regressions @tibshirani1996lasso with the penalty chosen by 10-fold cross-validation
after removing the controls' effect (`scripts/model_regularized.py`); and Model B with
one squared term added at a time to look for curvature (`scripts/non_linearity.py`).
Their results are in Appendix E.

All analyses use Python with pandas, statsmodels @seabold2010statsmodels, SciPy, and
scikit-learn, and the code is submitted with the paper. Numbers that the scripts above
do not print (the Model B intervals table, exact F-tests, and the ANOVA effect size)
come from `scripts/paper_numbers.py`.

= Results

== Audio features add explanatory power

@tab-fit summarizes the main test. Adding the sixteen audio features to the controls
raises $R^2$ from 0.063 to 0.090, and the nested F-test rejects the null hypothesis that
none of them is associated with skip rate ($F_(16, 5370) = 9.96$,
$p = 2.9 times 10^(-25)$). Model B gives the same answer with eleven features
($F_(11, 5375) = 10.57$, $p = 1.7 times 10^(-19)$), and so does an HC3 Wald test that
does not depend on the weights being right ($chi^2_11 = 67.8$,
$p = 3.2 times 10^(-10)$).

The association is real but small. The audio features add 2.7 percentage points of
$R^2$, and the full model explains only about 9% of the variation in track skip rates.
Most of what makes one track get skipped more than another is captured neither by its
audio features nor by the controls.

#figure(
  table(
    columns: 2,
    align: (left, right),
    table.header([Quantity], [Value]),
    ..rows-of((
      ("Tracks / plays", "5,397 / 101,875"),
      ([$R^2$, controls only], "0.063"),
      ([$R^2$, controls + 16 features], "0.090"),
      ([$R^2$ (adjusted), Model B], "0.083 (0.080)"),
      ("Nested F, all 16 features", [$F_(16, 5370) = 9.96$, $p = 2.9 times 10^(-25)$]),
      ("Nested F, Model B features", [$F_(11, 5375) = 10.57$, $p = 1.7 times 10^(-19)$]),
      ("HC3 Wald, Model B features", [$chi^2_11 = 67.8$, $p = 3.2 times 10^(-10)$]),
    )),
  ),
  caption: [Tests of the first research question. Each test compares a model with the
    audio features to the controls-only model.],
) <tab-fit>

In the baseline, four audio features are individually significant, with signs that
match the EDA: `duration` ($+0.010$ per SD), `loudness` ($-0.011$), `acousticness`
($-0.021$), and `energy` ($+0.008$) (@tab-baseline in Appendix B). The two largest audio
coefficients, `bounciness` ($+0.056$) and `beat_strength` ($-0.042$), point in opposite
directions and have standard errors three to five times those of the other features.
Two features that are correlated at 0.9 are unlikely to have opposite effects on
skipping. This is the pattern collinearity produces, and it is why we read
coefficients only from Model B.

The grouped tests tell a consistent story. Timing (`tempo` and `duration`) matters in
both models (Model B: $F_(2, 5375) = 14.4$, FDR-adjusted HC3 $p < 0.001$), and rhythm
matters in the baseline ($F_(3, 5370) = 5.69$, FDR-adjusted HC3 $p = 0.043$). Mood
(`valence` and `energy`) does not (FDR-adjusted HC3 $p = 0.39$ in Model B).

== Reduced model (Model B)

@tab-modelb and @fig-modelb show the Model B estimates. To make them easier to read, the
coefficients are given in percentage points of skip rate per one-SD change in the
predictor.

Two audio features have intervals that exclude zero under both the HC3 and the
bootstrap method. A track about a minute longer than average (one SD of `duration` is
57 seconds) is skipped 1.1 percentage points more often (HC3 95% CI 0.6 to 1.7). A track
one SD higher in `speechiness` (0.13 on Spotify's 0-to-1 scale) is also skipped 1.1
points more often (0.4 to 1.9). `loudness` is borderline. Louder tracks are skipped
less, by 1.0 point per SD (2.8 dB), but the HC3 interval just reaches zero
($p = 0.055$). The other eight audio features have small coefficients with intervals
that include zero.

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Predictor], [Coef.], [HC3 95% CI], [Bootstrap 95% CI], [HC3 $p$]),
    ..rows-of((
      ("duration", "+1.13", "[0.60, 1.67]", "[0.64, 1.63]", "<0.001"),
      ("speechiness", "+1.13", "[0.36, 1.90]", "[0.39, 1.82]", "0.004"),
      ("loudness", "−1.01", "[−2.03, 0.02]", "[−1.93, 0.01]", "0.055"),
      ("energy", "+0.60", "[−0.71, 1.92]", "[−0.64, 1.79]", "0.368"),
      ("bounciness", "+0.55", "[−0.49, 1.58]", "[−0.26, 1.50]", "0.301"),
      ("acousticness", "−0.49", "[−1.20, 0.23]", "[−1.11, 0.20]", "0.183"),
      ("valence", "−0.42", "[−1.20, 0.36]", "[−1.12, 0.24]", "0.290"),
      ("tempo", "−0.11", "[−0.71, 0.50]", "[−0.72, 0.44]", "0.724"),
      ("instrumentalness", "−0.10", "[−0.89, 0.68]", "[−0.84, 0.67]", "0.793"),
      ("liveness", "+0.04", "[−0.94, 1.02]", "[−0.75, 0.83]", "0.931"),
      ("flatness", "+0.01", "[−1.11, 1.12]", "[−1.10, 0.99]", "0.988"),
      ("prop_shuffle", "+3.05", "[2.33, 3.77]", "[2.41, 3.76]", "<0.001"),
      ("mean_position", "+1.86", "[0.98, 2.74]", "[0.98, 2.63]", "<0.001"),
      ("prop_radio", "+1.59", "[0.88, 2.29]", "[0.91, 2.22]", "<0.001"),
      ("prop_premium", "−0.66", "[−1.26, −0.06]", "[−1.22, −0.04]", "0.031"),
      ("prop_charts", "−0.41", "[−0.66, −0.16]", "[−0.65, −0.16]", "0.001"),
    )),
  ),
  caption: [Model B estimates in percentage points of skip rate per 1 SD of the
    predictor: all eleven audio features and the five controls with the largest
    effects. The full table, with classical standard errors, is @tab-modelb-full in
    Appendix C.],
) <tab-modelb>

#fig(
  "model_b_coefficients.png",
  [Model B coefficients with HC3 (thick) and bootstrap (thin) 95% intervals, in
    percentage points per 1 SD. Red: audio features; blue: controls.],
) <fig-modelb>

The choice of standard error matters here. With classical WLS standard errors,
`acousticness`, `bounciness`, and `loudness` would also be significant at the 5% level
(@tab-modelb-full). For the audio features, the HC3 standard errors are 1.3 to 2.5
times larger, and the
bootstrap intervals are almost identical to the HC3 ones. Two methods that work in
different ways agree with each other, which suggests the classical standard errors are
too small because the weights do not capture all the variation between tracks. We
therefore treat only `duration` and `speechiness` as clearly supported.

The controls have larger effects than any audio feature. A track whose share of plays
on shuffle is one SD higher (24 percentage points of its plays) is skipped 3.1 points
more often. A track that tends to be played later in a session (one SD is about two
positions) is skipped 1.9 points more, and a higher share of radio plays adds 1.6
points. Higher shares of premium and chart plays go with slightly lower skip rates. The
negative charts coefficient may look odd given the high skip rate of chart plays in
@tab-context, but only 1.5% of plays come from charts, so we do not read much into it.
Popularity and release year are not significant. For popularity this is expected,
because almost every track sits at the top of the scale (median 99.99, IQR 0.085) and
there is little variation for the model to use.

== Skip rates differ by listening context

@tab-anova lists the session--context skip rates by context. These means are a little
lower than the play-level rates in @tab-context because each session counts once,
however many plays it has. The six means differ far more than chance would allow
($F_(5, 11550) = 44.7$, $p = 8 times 10^(-46)$). Every check agrees. Welch's ANOVA gives
$F = 45.1$ and $p = 4 times 10^(-42)$. None of the 2,000 permuted datasets produced an
F-statistic as large as the observed one, so the permutation p-value is the smallest
possible, $1 \/ 2001 approx 0.0005$. The session-clustered Wald test gives
$p = 9 times 10^(-49)$. The difference is clear but not large: context accounts for 1.9%
of the variation in session skip rates ($eta^2 = 0.019$).

#figure(
  table(
    columns: 4,
    align: (left, right, right, right),
    table.header([Context type], [Sessions], [Mean], [SD]),
    ..rows-of((
      ("catalog", "2,880", "0.439", "0.265"),
      ("personalized_playlist", "217", "0.458", "0.272"),
      ("editorial_playlist", "2,399", "0.497", "0.277"),
      ("user_collection", "4,329", "0.524", "0.262"),
      ("radio", "1,568", "0.538", "0.295"),
      ("charts", "163", "0.542", "0.277"),
    )),
  ),
  caption: [Skip rate per session--context pair (pairs with at least three plays), the
    unit of the ANOVA.],
) <tab-anova>

After the Bonferroni correction, 9 of the 15 pairs differ (@tab-pairwise in Appendix D).
The contexts fall into a low group and a high group. Catalog browsing (43.9%) and
personalized playlists (45.8%) have the lowest rates and do not differ from each other.
The user's collection (52.4%), radio (53.8%), and charts (54.2%) have the highest rates
and do not differ from one another. Each of the six low-versus-high comparisons is
significant, with gaps from 6.6 to 10.4 percentage points. Editorial playlists (49.7%)
sit in between. They are significantly above catalog (by 5.8 points) and below radio
(4.2) and the user's collection (2.8). Their gaps to charts and to personalized
playlists are not significant after correction, partly because those two groups are
small. In short, listeners skip least when they look for something specific or get a
playlist made for them, and most when they play from their own library, the radio, or
the charts.

== Do feature effects differ by context?

Yes, but only modestly, and most clearly for `duration`. In the track-clustered cell
model, the 20 interaction terms are jointly significant ($chi^2_20 = 56.8$,
$p = 2.2 times 10^(-5)$), although they raise $R^2$ only from 0.061 to 0.065.
@tab-interactions breaks the test down by feature. `duration` and `bounciness` both have
significant interactions after the FDR correction (adjusted $p = 0.021$ for each), while
`energy` and `speechiness` show no evidence that their association changes with context.

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Feature], [$chi^2_5$], [Track $p$], [Track FDR], [Two-way FDR]),
    ..rows-of((
      ("duration", "15.22", "0.009", "0.021", "0.107"),
      ("bounciness", "15.01", "0.010", "0.021", "0.107"),
      ("energy", "7.35", "0.196", "0.261", "0.423"),
      ("speechiness", "5.54", "0.354", "0.354", "0.441"),
    )),
  ),
  caption: [Feature-by-context interaction tests for `skip_2` (five terms per
    feature). Track: cell model with track-clustered SEs. Two-way: play-level model
    with SEs clustered by track and session. FDR: Benjamini--Hochberg across the four
    features. Joint test of all 20 terms: $chi^2_20 = 56.8$, $p = 2.2 times 10^(-5)$
    (track); $p = 0.004$ (two-way).],
) <tab-interactions>

@fig-slopes shows what the interactions mean. Longer tracks are skipped more in every
context, but the slope is about twice as steep in the listener's own collection as
anywhere else: $+2.05$ percentage points per SD (95% CI 1.33 to 2.76,
$p = 2 times 10^(-8)$), against $+0.37$ to $+1.10$ in the other five contexts, none of
which is distinguishable from zero. Two of the single interaction terms survive the FDR
correction, and both say the same thing: the duration slope is smaller in catalog
browsing (by 1.5 points) and in editorial playlists (by 1.7 points) than in the user's
collection (adjusted $p = 0.038$ for each). The `bounciness` pattern is weaker. Its
slope is positive only in editorial playlists ($+1.44$ points, CI 0.10 to 2.77), and
that single interaction term just misses the FDR cutoff (adjusted $p = 0.055$).

#figure(
  placement: top,
  scope: "parent",
  image("../../assets/interaction_slopes.png", width: 80%),
  caption: [Slope of each feature within each listening context (main effect plus
    interaction), in percentage points of skip rate per 1 SD, with track-clustered 95%
    confidence intervals.],
) <fig-slopes>

The evidence is weaker once session dependence is taken into account. In the
play-level model with standard errors clustered by both track and session, the 20 terms
are still jointly significant ($p = 0.004$), but no single feature survives the FDR
correction: `duration` has $p = 0.048$ and `bounciness` $p = 0.054$ before correction,
and both have adjusted $p = 0.107$. The `duration` interaction is strongest for `skip_3`,
where it survives even two-way clustering (adjusted $p = 0.002$). The joint test also
holds when the cell model keeps only cells with at least three plays ($p = 10^(-5)$) or
five plays ($p = 0.0008$). Taken together, the results support some context dependence
in how features relate to skipping, mainly for `duration` in the user's collection, but
they are not strong enough to pin down which individual interactions are real.

== Robustness and diagnostics

*Alternative outcomes and thresholds.* @tab-robust in Appendix D refits Model B for the
three skip definitions and the three play thresholds. The audio block is significant in
all nine fits (HC3 $p < 10^(-6)$). `duration` is positive and significant in all nine.
Its coefficient is about three times larger for `skip_3` (3.2 to 3.7 points per SD),
which makes sense, because a longer track gives the listener more time to skip before
reaching the end. `speechiness` is positive in all nine and significant in six.
`loudness` is negative in all nine and significant in six, including all three fits
with the 20-play threshold. `bounciness` is positive in all nine but significant in
only one. $R^2$ rises with the threshold (from 0.083 to 0.218 for `skip_2`), as
expected, since rates based on more plays carry less sampling noise.

*Unlabeled plays.* Dropping the 3,145 plays with no skip flag leaves 5,305 tracks with at
least five plays. The conclusions do not change: `duration` drops from $+1.11$ to
$+0.86$ points but stays significant ($p = 0.002$), `speechiness` barely moves
($+1.13$ to $+1.09$), and `loudness` becomes significant ($-1.12$, $p = 0.035$)
(@tab-unlabeled).

*Diagnostics.* The weighted residuals are centered on zero with no funnel shape, and the
fitted values stay between 0.36 and 0.69 (@fig-final-diag in Appendix C). The QQ plot is
close to a straight line with somewhat heavy tails (kurtosis 4.5), which is one more
reason to rely on HC3 and bootstrap intervals. The largest VIF is 4.44. Cook's distance
picks out one track with much more influence than the rest ($D = 0.70$; the next largest
is 0.11). It is the most-played track in the data (1,427 plays, skip rate 34%), so it
carries the largest weight. Refitting without it lowers $R^2$ from 0.083 to 0.078 and
leaves `duration` ($+1.15$), `speechiness` ($+0.95$), and `loudness` ($-0.96$)
essentially unchanged. Only `bounciness` moves noticeably, from $+0.55$ to $+0.95$.

*Alternative models.* The quasi-binomial logistic model agrees closely with WLS
(@tab-logistic). All 21 coefficients have the same sign, and after converting the
logistic coefficients to the rate scale they differ from the WLS ones by at most 0.03
percentage points. The audio block is again significant (robust
$chi^2_11 = 72.1$, $p = 5 times 10^(-11)$), and the same three features stand out:
`duration` and `speechiness` (odds ratio 1.047 per SD each) and `loudness` (0.960,
$p = 0.044$). The lasso keeps `duration` and `speechiness` among its largest
coefficients, but its cross-validation curve is almost flat, and a model with no audio
features predicts within one standard error of the best one. The audio features help
explain skip rates but add very little predictive accuracy. Finally, none of the eleven
squared terms is significant after the FDR correction (smallest adjusted $p = 0.30$), so
straight-line effects describe the data adequately.

= Conclusion and Discussion

*Audio features and skipping.* The audio features of a track are associated with how
often it is skipped, even after accounting for popularity, release year, and the
contexts in which it is played. The association is small. Together, the features
explain under 3% of the variation in track skip rates beyond the controls, and no single
feature moves the skip rate by more than about one percentage point per standard
deviation. Two effects hold up under every check we ran: longer tracks and more
speech-like tracks are skipped more often. Louder tracks are probably skipped a little
less, but that effect sits at the edge of significance. The effects of acousticness,
bounciness, and energy that appeared in the baseline do not survive once collinearity
is removed and the standard errors account for extra variation between tracks.

*Context and the feature effects.* Context also shapes these associations, but only
modestly. The clearest case is duration. Its link to skipping is about twice as strong
when listeners play from their own collection as in any other context. One possible
reason is that listeners in their own collection already know the song, so they move on
quickly if it is long. The joint interaction test is significant under every
clustering choice, but once session dependence is accounted for we cannot say with
confidence which individual feature-by-context combinations differ.

*How a track is reached matters more than how it sounds.* The largest effects in the
model belong to the controls. A track's share of plays on shuffle, its typical position
in the session, and its share of plays on radio each move the skip rate by 1.6 to 3.1
points per SD, more than any audio feature. The ANOVA tells the same story from the
session side: listeners skip about 44% of tracks when they browse the catalog and about
54% on radio and charts. For a streaming service, this suggests that when and how a
track is served may matter more for skips than what the track sounds like.

*Limitations.* The data are observational, so all of these results are associations,
not causal effects. A longer track might be skipped more because of its length, or
because long tracks tend to be played in settings where people skip more. The public
sample has no user identifiers, so we can account for dependence within tracks and
within sessions but not within users who listen across several sessions. The data cover
only 18 days. The five-play threshold keeps 10.6% of the tracks, so the sample leans
toward tracks that are played often. The popularity measure is nearly constant, so it
controls for popularity only weakly. `mechanism` and `organism` are undocumented, so we
could not interpret them. Finally, we used a linear model for a bounded outcome. All
fitted values stayed well inside the unit interval, and a logistic model gave the same
conclusions.

*Challenges.* Four problems shaped the analysis. Most tracks are played only once or
twice, so we had to aggregate to the track level and choose a minimum play count, and
we then checked that choice with two stricter thresholds. The audio features are
strongly collinear, which made the baseline coefficients impossible to interpret and
forced us to choose a single rhythm feature among four candidates that fit almost
equally well. Plays in the same session are strongly dependent, which led us to cluster
the standard errors in more than one way. Finally, the classical and robust standard
errors disagreed for several features, and we resolved this with a bootstrap.

*Future work.* The full Music Streaming Sessions Dataset has about 130 million sessions
@brost2019sessions, enough to estimate the context interactions precisely and to use
lower play thresholds. With user identifiers, a mixed-effects model with random effects
for users, sessions, and tracks would handle the dependence directly instead of through
clustered standard errors. Richer information about context, such as the type of
playlist or the time since the session started, could help explain the more than 90% of
the variation that our model leaves unexplained.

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

@tab-baseline gives the full baseline model with all sixteen audio features, and
@tab-vif lists the VIFs above 2.5. @fig-baseline-diag shows its diagnostics. The
Cook's distances in that figure ignore the weights. Computed on the weighted fit, as in
Appendix C, the largest Cook's distance is 0.64, for the same most-played track that
dominates Model B.

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Predictor], [Coef.], [SE], [$t$], [$p$]),
    ..rows-of((
      ("us_popularity_estimate", "-0.0015", "0.0024", "-0.61", "0.544"),
      ("release_year", "+0.0050", "0.0032", "+1.56", "0.119"),
      ("prop_catalog", "-0.0073", "0.0031", "-2.38", "0.017"),
      ("prop_editorial_playlist", "+0.0016", "0.0025", "+0.63", "0.531"),
      ("prop_personalized_playlist", "-0.0003", "0.0028", "-0.09", "0.927"),
      ("prop_radio", "+0.0165", "0.0030", "+5.47", "<0.001"),
      ("prop_charts", "-0.0039", "0.0007", "-5.29", "<0.001"),
      ("prop_shuffle", "+0.0301", "0.0027", "+11.24", "<0.001"),
      ("prop_premium", "-0.0074", "0.0025", "-2.94", "0.003"),
      ("mean_position", "+0.0185", "0.0025", "+7.52", "<0.001"),
      ("acousticness", "-0.0209", "0.0076", "-2.76", "0.006"),
      ("beat_strength", "-0.0416", "0.0108", "-3.86", "<0.001"),
      ("bounciness", "+0.0556", "0.0144", "+3.85", "<0.001"),
      ("danceability", "+0.0061", "0.0049", "+1.25", "0.212"),
      ("dyn_range_mean", "-0.0085", "0.0067", "-1.26", "0.209"),
      ("energy", "+0.0077", "0.0039", "+1.99", "0.047"),
      ("flatness", "+0.0003", "0.0035", "+0.09", "0.927"),
      ("instrumentalness", "-0.0000", "0.0028", "-0.01", "0.991"),
      ("liveness", "+0.0011", "0.0020", "+0.54", "0.587"),
      ("loudness", "-0.0108", "0.0031", "-3.53", "<0.001"),
      ("mechanism", "+0.0100", "0.0105", "+0.95", "0.344"),
      ("organism", "+0.0253", "0.0139", "+1.81", "0.070"),
      ("speechiness", "+0.0047", "0.0027", "+1.73", "0.083"),
      ("tempo", "-0.0033", "0.0028", "-1.18", "0.238"),
      ("valence", "-0.0030", "0.0026", "-1.18", "0.240"),
      ("duration", "+0.0104", "0.0021", "+4.88", "<0.001"),
    )),
  ),
  caption: [Baseline WLS model with classical standard errors (change in skip rate per
    1 SD). The first ten rows are controls, the rest audio features.],
) <tab-baseline>

#figure(
  table(
    columns: 2,
    align: (left, right),
    table.header([Predictor], [VIF]),
    ..rows-of((
      ("bounciness", "78.2"),
      ("organism", "60.2"),
      ("beat_strength", "36.8"),
      ("mechanism", "33.1"),
      ("dyn_range_mean", "21.5"),
      ("acousticness", "16.5"),
      ("danceability", "7.2"),
      ("energy", "4.7"),
      ("flatness", "3.2"),
      ("loudness", "2.7"),
    )),
  ),
  caption: [Variance inflation factors above 2.5 in the baseline model.],
) <tab-vif>

#figure(
  placement: top,
  scope: "parent",
  image("../../assets/29_baseline_diagnostics.png", width: 100%),
  caption: [Baseline diagnostics. Left: weighted residuals against fitted values.
    Center: normal QQ plot of the weighted residuals. Right: Cook's distance by track,
    computed without the weights.],
) <fig-baseline-diag>

#heading(numbering: none)[Appendix C: Model comparison and diagnostics]

@tab-specs compares the four reduced specifications. Each drops `mechanism` and
`organism` and keeps one rhythm feature. @tab-modelb-full gives the complete Model B
with classical and HC3 standard errors, and @fig-final-diag shows its diagnostics.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    table.header([Model], [$R^2$], [Adj. $R^2$], [AIC], [Max VIF], [Audio $F$],
      [Rhythm coef.]),
    ..rows-of((
      ("A: danceability", "0.0828", "0.0792", "−3371.3", "4.44", "10.36", "+0.35"),
      ("B: bounciness", "0.0832", "0.0796", "−3373.6", "4.44", "10.57", "+0.55"),
      ("C: beat_strength", "0.0824", "0.0788", "−3369.2", "4.44", "10.16", "+0.10"),
      ("D: dyn_range_mean", "0.0832", "0.0796", "−3373.5", "4.47", "10.57", "+0.50"),
    )),
  ),
  caption: [Reduced specifications A to D. Audio $F$ is the nested F-test of each
    model's eleven audio features against the controls ($p < 10^(-17)$ for all four).
    The rhythm coefficient is in percentage points per SD; its classical $p$-values are
    0.130, 0.033, 0.677, and 0.034. For reference, the full baseline has $R^2 = 0.0903$
    and AIC $-3405.9$.],
) <tab-specs>

#figure(
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    table.header([Predictor], [Coef.], [SE], [$p$], [HC3 SE], [HC3 $p$]),
    ..rows-of((
      ("us_popularity", "−0.21", "0.24", "0.371", "0.25", "0.388"),
      ("release_year", "+0.55", "0.31", "0.074", "0.34", "0.108"),
      ("prop_catalog", "−0.71", "0.31", "0.021", "0.39", "0.068"),
      ("prop_editorial", "+0.20", "0.25", "0.433", "0.29", "0.500"),
      ("prop_personalized", "+0.01", "0.28", "0.985", "0.29", "0.986"),
      ("prop_radio", "+1.59", "0.30", "<0.001", "0.36", "<0.001"),
      ("prop_charts", "−0.41", "0.07", "<0.001", "0.13", "0.001"),
      ("prop_shuffle", "+3.05", "0.27", "<0.001", "0.37", "<0.001"),
      ("prop_premium", "−0.66", "0.25", "0.009", "0.31", "0.031"),
      ("mean_position", "+1.86", "0.25", "<0.001", "0.45", "<0.001"),
      ("acousticness", "−0.49", "0.22", "0.027", "0.37", "0.183"),
      ("bounciness", "+0.55", "0.26", "0.033", "0.53", "0.301"),
      ("energy", "+0.60", "0.38", "0.108", "0.67", "0.368"),
      ("flatness", "+0.01", "0.34", "0.981", "0.57", "0.988"),
      ("instrumentalness", "−0.10", "0.28", "0.709", "0.40", "0.793"),
      ("liveness", "+0.04", "0.20", "0.826", "0.50", "0.931"),
      ("loudness", "−1.01", "0.30", "<0.001", "0.52", "0.055"),
      ("speechiness", "+1.13", "0.23", "<0.001", "0.39", "0.004"),
      ("tempo", "−0.11", "0.19", "0.557", "0.31", "0.724"),
      ("valence", "−0.42", "0.25", "0.098", "0.40", "0.290"),
      ("duration", "+1.13", "0.21", "<0.001", "0.27", "<0.001"),
    )),
  ),
  caption: [Full Model B in percentage points per 1 SD, with classical and HC3
    standard errors. 5,397 tracks, $R^2 = 0.083$. Shortened names:
    `us_popularity` is `us_popularity_estimate`; `prop_editorial` and
    `prop_personalized` are the playlist context shares.],
) <tab-modelb-full>

#figure(
  placement: top,
  scope: "parent",
  image("../../assets/final_model_diagnostics.png", width: 100%),
  caption: [Model B diagnostics. Left: weighted residuals against fitted values.
    Center: normal QQ plot of the weighted residuals. Right: Cook's distance from the
    weighted fit; the dashed line is $4 \/ n$. The isolated point near 0.7 is the
    most-played track (1,427 plays).],
) <fig-final-diag>

#heading(numbering: none)[Appendix D: Robustness tables]

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: 8,
    align: (left, right, right, right, right, right, right, right),
    table.header([Outcome], [Min. plays], [Tracks], [$R^2$], [`duration`],
      [`speechiness`], [`loudness`], [`bounciness`]),
    ..rows-of((
      ("skip_1", "5", "5,397", "0.098", "+1.21*", "+0.86*", "−0.97", "+0.70"),
      ("skip_2", "5", "5,397", "0.083", "+1.13*", "+1.13*", "−1.01", "+0.55"),
      ("skip_3", "5", "5,397", "0.117", "+3.68*", "+1.30*", "−1.30*", "+1.07*"),
      ("skip_1", "10", "2,233", "0.153", "+1.01*", "+0.86", "−1.12", "+0.67"),
      ("skip_2", "10", "2,233", "0.133", "+0.94*", "+1.10*", "−1.25*", "+0.55"),
      ("skip_3", "10", "2,233", "0.173", "+3.47*", "+1.34*", "−1.43*", "+0.89"),
      ("skip_1", "20", "920", "0.239", "+0.85*", "+0.50", "−1.52*", "+0.81"),
      ("skip_2", "20", "920", "0.218", "+0.80*", "+0.84", "−1.64*", "+0.59"),
      ("skip_3", "20", "920", "0.272", "+3.20*", "+1.06*", "−1.98*", "+0.80"),
    )),
  ),
  caption: [Model B under alternative skip definitions and minimum play counts.
    Coefficients in percentage points per 1 SD; \* marks HC3 $p < 0.05$. The HC3 Wald
    test of all eleven audio features has $p < 10^(-6)$ in every row.],
) <tab-robust>

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Feature], [All plays], [$p$], [Labeled only], [$p$]),
    ..rows-of((
      ("duration", "+1.11", "<0.001", "+0.86", "0.002"),
      ("speechiness", "+1.13", "0.004", "+1.09", "0.006"),
      ("loudness", "−1.00", "0.058", "−1.12", "0.035"),
      ("bounciness", "+0.54", "0.309", "+0.63", "0.227"),
    )),
  ),
  caption: [Model B with and without the 3,145 unlabeled plays, on the 5,305 tracks
    that keep at least five plays either way. Percentage points per 1 SD, HC3
    $p$-values. $R^2$ is 0.084 with all plays and 0.080 with labeled plays only.],
) <tab-unlabeled>

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Comparison], [Diff.], [SE], [$p$], [Bonf. $p$]),
    ..rows-of((
      ("charts − catalog", "+10.35", "2.22", "<0.001", "<0.001"),
      ("editorial − catalog", "+5.80", "0.75", "<0.001", "<0.001"),
      ("personalized − catalog", "+1.94", "1.91", "0.309", "1.000"),
      ("radio − catalog", "+9.99", "0.87", "<0.001", "<0.001"),
      ("collection − catalog", "+8.57", "0.63", "<0.001", "<0.001"),
      ("editorial − charts", "−4.55", "2.24", "0.042", "0.630"),
      ("personalized − charts", "−8.41", "2.83", "0.003", "0.044"),
      ("radio − charts", "−0.37", "2.29", "0.873", "1.000"),
      ("collection − charts", "−1.78", "2.20", "0.420", "1.000"),
      ("personalized − editorial", "−3.86", "1.93", "0.046", "0.687"),
      ("radio − editorial", "+4.19", "0.93", "<0.001", "<0.001"),
      ("collection − editorial", "+2.78", "0.69", "<0.001", "<0.001"),
      ("radio − personalized", "+8.04", "1.98", "<0.001", "<0.001"),
      ("collection − personalized", "+6.63", "1.88", "<0.001", "0.006"),
      ("collection − radio", "−1.41", "0.84", "0.095", "1.000"),
    )),
  ),
  caption: [Pairwise differences in session skip rate between contexts (percentage
    points), with session-clustered standard errors and Bonferroni-adjusted $p$-values
    over the 15 pairs. "Editorial" and "personalized" are the two playlist contexts;
    "collection" is the user's own collection.],
) <tab-pairwise>

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Interaction], [Coef.], [SE], [$p$], [FDR $p$]),
    ..rows-of((
      ("bounciness × catalog", "−0.65", "0.55", "0.231", "0.463"),
      ("bounciness × charts", "−1.97", "1.34", "0.141", "0.386"),
      ("bounciness × editorial", "+1.55", "0.59", "0.008", "0.055"),
      ("bounciness × personalized", "+0.54", "1.97", "0.785", "0.826"),
      ("bounciness × radio", "+1.00", "0.70", "0.154", "0.386"),
      ("energy × catalog", "−0.69", "0.57", "0.227", "0.463"),
      ("energy × charts", "+1.50", "1.45", "0.304", "0.539"),
      ("energy × editorial", "+0.53", "0.54", "0.323", "0.539"),
      ("energy × personalized", "−3.14", "2.04", "0.123", "0.386"),
      ("energy × radio", "+0.05", "0.70", "0.946", "0.946"),
      ("speechiness × catalog", "+0.32", "0.48", "0.511", "0.601"),
      ("speechiness × charts", "+0.34", "0.98", "0.728", "0.809"),
      ("speechiness × editorial", "+0.46", "0.52", "0.374", "0.575"),
      ("speechiness × personalized", "−1.74", "2.21", "0.431", "0.601"),
      ("speechiness × radio", "−1.22", "0.69", "0.075", "0.298"),
      ("duration × catalog", "−1.51", "0.52", "0.004", "0.038"),
      ("duration × charts", "−0.94", "1.31", "0.472", "0.601"),
      ("duration × editorial", "−1.67", "0.58", "0.004", "0.038"),
      ("duration × personalized", "−1.21", "1.79", "0.498", "0.601"),
      ("duration × radio", "−1.44", "0.64", "0.023", "0.117"),
    )),
  ),
  caption: [The 20 interaction terms from the track--context cell model (percentage
    points per 1 SD, relative to the user's collection), with track-clustered standard
    errors and Benjamini--Hochberg adjusted $p$-values.],
) <tab-inter-coef>

#figure(
  table(
    columns: 5,
    align: (left, left, right, right, right),
    table.header([Outcome], [Feature], [Track $p$], [Two-way $p$], [Two-way FDR]),
    ..rows-of((
      ("skip_1", "bounciness", "0.014", "0.100", "0.133"),
      ("skip_1", "energy", "0.015", "0.054", "0.108"),
      ("skip_1", "duration", "0.006", "0.029", "0.108"),
      ("skip_1", "speechiness", "0.740", "0.751", "0.751"),
      ("skip_2", "bounciness", "0.010", "0.054", "0.107"),
      ("skip_2", "energy", "0.195", "0.317", "0.423"),
      ("skip_2", "duration", "0.009", "0.048", "0.107"),
      ("skip_2", "speechiness", "0.352", "0.441", "0.441"),
      ("skip_3", "bounciness", "0.036", "0.126", "0.168"),
      ("skip_3", "energy", "0.659", "0.717", "0.717"),
      ("skip_3", "duration", "<0.001", "<0.001", "0.002"),
      ("skip_3", "speechiness", "0.066", "0.117", "0.168"),
    )),
  ),
  caption: [Feature-level interaction tests in the play-level linear probability model,
    with standard errors clustered by track only or by track and session. Joint tests
    of all 20 terms (track / two-way): `skip_1` $p = 3.5 times 10^(-5)$ / 0.008;
    `skip_2` $2.3 times 10^(-5)$ / 0.004; `skip_3` $3.1 times 10^(-7)$ / 0.0002.],
) <tab-session>

#heading(numbering: none)[Appendix E: Additional models]

*Logistic regression.* We fit a binomial GLM with a logit link to each track's skip
and non-skip counts, with the same predictors as Model B. The Pearson dispersion is
1.32, so the model is fitted as quasi-binomial. The audio block is significant by a
drop-in-deviance F-test ($F_(11, 5375) = 10.54$, $p = 2 times 10^(-19)$) and by a robust
Wald test ($chi^2_11 = 72.1$, $p = 5 times 10^(-11)$). @tab-logistic compares it to WLS.
Robust standard errors are 1.0 to 2.2 times the model-based ones, which agrees with what
we saw for WLS.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    table.header([Feature], [WLS], [Logit (rate)], [OR], [OR 95% CI], [Robust $p$]),
    ..rows-of((
      ("duration", "+1.13", "+1.14", "1.047", "[1.025, 1.069]", "<0.001"),
      ("speechiness", "+1.13", "+1.14", "1.047", "[1.017, 1.077]", "0.002"),
      ("loudness", "−1.01", "−1.02", "0.960", "[0.923, 0.999]", "0.044"),
      ("energy", "+0.60", "+0.61", "1.025", "[0.975, 1.077]", "0.337"),
      ("bounciness", "+0.55", "+0.55", "1.022", "[0.985, 1.061]", "0.249"),
      ("acousticness", "−0.49", "−0.49", "0.981", "[0.954, 1.008]", "0.163"),
      ("valence", "−0.42", "−0.42", "0.983", "[0.955, 1.013]", "0.258"),
      ("tempo", "−0.11", "−0.11", "0.996", "[0.973, 1.018]", "0.699"),
      ("instrumentalness", "−0.10", "−0.10", "0.996", "[0.966, 1.027]", "0.787"),
      ("liveness", "+0.04", "+0.04", "1.002", "[0.968, 1.037]", "0.920"),
      ("flatness", "+0.01", "+0.01", "1.000", "[0.959, 1.043]", "0.986"),
    )),
  ),
  caption: [WLS versus quasi-binomial logistic regression for the Model B audio
    features. The WLS and "logit (rate)" columns are in percentage points per 1 SD; the
    logistic coefficients are converted with $hat(p)(1 - hat(p))$, where
    $hat(p) = 0.513$ is the weighted mean skip rate. OR is the odds ratio per 1 SD, with
    a robust (HC0) interval.],
) <tab-logistic>

*Lasso and ridge.* To check the feature selection from a different angle, we removed the
controls' effect from the weighted outcome and from all sixteen audio features, and then
fit lasso and ridge regressions with the penalty chosen by 10-fold cross-validation
(@tab-regularized, @fig-lasso). The cross-validation curve is nearly flat. The model
with every audio coefficient set to zero has a CV error of 0.3329, within one standard
error of the minimum ($0.3280 + 0.0078 = 0.3358$), so the one-SE rule sets every
coefficient to zero. At the minimum-error penalty, the largest lasso coefficients are
`duration`, `speechiness`, `mechanism`, `acousticness`, and `bounciness`. The features
carry a real but small signal that is easy to detect in a hypothesis test but hard to
use for prediction.

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Feature], [OLS], [Ridge], [Lasso (min)], [Lasso (1 SE)]),
    ..rows-of((
      ("acousticness", "−2.09", "−0.66", "−0.56", "0"),
      ("beat_strength", "−4.16", "−0.21", "0", "0"),
      ("bounciness", "+5.56", "+0.47", "+0.49", "0"),
      ("danceability", "+0.61", "+0.34", "0", "0"),
      ("dyn_range_mean", "−0.85", "+0.34", "+0.11", "0"),
      ("energy", "+0.77", "+0.32", "0", "0"),
      ("flatness", "+0.03", "−0.03", "0", "0"),
      ("instrumentalness", "0.00", "0.00", "0", "0"),
      ("liveness", "+0.11", "+0.08", "0", "0"),
      ("loudness", "−1.08", "−0.57", "−0.39", "0"),
      ("mechanism", "+1.00", "−0.68", "−0.69", "0"),
      ("organism", "+2.53", "+0.29", "0", "0"),
      ("speechiness", "+0.47", "+0.65", "+0.80", "0"),
      ("tempo", "−0.33", "+0.06", "0", "0"),
      ("valence", "−0.30", "−0.27", "−0.04", "0"),
      ("duration", "+1.04", "+0.82", "+0.87", "0"),
    )),
  ),
  caption: [Penalized regressions on all sixteen audio features after removing the
    controls' effect (percentage points per 1 SD). The ridge penalty and the lasso
    penalties at the minimum CV error and by the one-SE rule were chosen by 10-fold
    cross-validation.],
) <tab-regularized>

#fig(
  "lasso_path.png",
  [Lasso coefficient paths for the sixteen audio features after removing the
    controls' effect. The vertical lines mark the minimum-CV-error penalty (dashed) and
    the one-SE penalty (dotted).],
) <fig-lasso>

*Curvature.* @tab-nonlinear adds one squared term at a time to Model B. None is
significant after the FDR correction, and none raises $R^2$ by more than 0.0024. The
partial residual plots in @fig-partial show LOWESS curves that follow the straight-line
fits closely.

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header([Feature], [Squared coef.], [HC3 $p$], [FDR $p$], [$Delta R^2$]),
    ..rows-of((
      ("acousticness", "+0.24", "0.406", "0.690", "0.0003"),
      ("bounciness", "−0.62", "0.067", "0.304", "0.0024"),
      ("energy", "+0.20", "0.502", "0.690", "0.0002"),
      ("flatness", "−0.20", "0.485", "0.690", "0.0010"),
      ("instrumentalness", "−0.26", "0.083", "0.304", "0.0010"),
      ("liveness", "+0.06", "0.768", "0.931", "0.0000"),
      ("loudness", "−0.03", "0.854", "0.931", "0.0000"),
      ("speechiness", "+0.01", "0.931", "0.931", "0.0000"),
      ("tempo", "−0.24", "0.314", "0.690", "0.0004"),
      ("valence", "+0.40", "0.140", "0.384", "0.0008"),
      ("duration", "−0.22", "0.075", "0.304", "0.0009"),
    )),
  ),
  caption: [Model B with one squared audio feature added at a time (squared
    coefficient in percentage points), with HC3 and Benjamini--Hochberg adjusted
    $p$-values.],
) <tab-nonlinear>

#figure(
  placement: top,
  scope: "parent",
  image("../../assets/partial_residuals.png", width: 90%),
  caption: [Partial residuals for the eleven Model B audio features. Dashed: the
    linear fit; red: LOWESS smooth.],
) <fig-partial>

#heading(numbering: none)[Appendix F: Additional exploratory figures]

@fig-pause, @fig-hour, @fig-duration-context, and @fig-popularity are selected from the
EDA report. They describe patterns that did not enter the models directly.

#fig(
  "10_skip_rate_by_pause.png",
  [Skip rate by the combination of pauses before the play.],
) <fig-pause>

#fig(
  "12_hour_of_day.png",
  [Skip rate by hour of day.],
) <fig-hour>

#fig(
  "16_duration_by_context.png",
  [Track duration by listening context.],
) <fig-duration-context>

#fig(
  "18_popularity.png",
  [Distribution of `us_popularity_estimate`, which is concentrated near the top of
    its range.],
) <fig-popularity>
