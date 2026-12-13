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
end with the listener skipping the track after only a brief listen.  Is it something about the music itself, such as
its energy, tempo, mood, or length? Could it be moreso about in what context the song is
heard--whether it was encountered as listener’s own collection, a playlist, or radio? The dataset paper @brost2019sessions and associated skip prediction challenge
@chang2019skip treated skips as a prediction target. In contrast, we take an inferential
approach. We are specifically concerned with which audio characteristics are associated
with how often a track is skipped and how that association differs across listening
contexts.

We ask two questions: (1) Are audio features jointly associated with track skip rates after adjusting for popularity, release year, and listening context? (2) Do these associations differ across listening contexts? We first compare overall skip rates across contexts, then estimate adjusted audio-feature associations and feature-by-context interactions.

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
listeners choosing their first track deliberately and then browsing. We aggregate plays to tracks because our primary question concerns differences in track-level skip rates. Repeated plays provide an estimate of each track’s skip rate, although tracks observed in the same sessions may remain dependent.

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
show no trend. Three features have distributions that matter for modeling.
`instrumentalness` is essentially zero for almost every track, and `flatness` and
`loudness` are concentrated in narrow bands. For `flatness` that leaves little room for
a signal. `loudness` is different: despite its flat decile means here, it has a
negative coefficient once the other features and the controls are held fixed, and that
coefficient is borderline significant in the reduced model (@sec-reduced).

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

We model each track's skip rate as follows:

$ "skip rate"_i = beta_0 + bold(x)_i^top bold(beta)_"audio" + bold(z)_i^top bold(gamma) + epsilon_i $

$ quad "Var"(epsilon_i) = sigma^2 \/ n_i $

Here, $bold(x)_i$ contains the sixteen audio features, $bold(z)_i$ contains the ten controls in @tab-variables, and $n_i$ is the track's play count. We standardize all predictors, so coefficients represent the change in skip rate associated with a one-SD increase in a predictor, holding the other predictors fixed. We use the user's own collection as the reference category and include the other five context shares as predictors.

We fit the model using WLS with weights $n_i$. If we model each play of track $i$ as an independent Bernoulli trial with skip rate $p_i$, a track's observed skip rate (sample mean) has variance $p_i (1 - p_i) \/ n_i$. For probabilities between 0.35 and 0.65, $p_i (1 - p_i)$ ranges from approximately 0.227 to 0.25, so the variance is roughly proportional to to $1 \/ n_i$, which satisfies the weight assumption of WLS. Tracks with more plays have more precisely estimated skip rates, which motivates giving them greater weight (@fig-track-rate). Because play count may not fully capture differences in variability across tracks, we also report HC3 standard errors and bootstrap confidence intervals.

A linear model can predict skip rates below zero or above one, although
all fitted values here lie between 0.36 and 0.69. We also fit a logistic
model, which constrains fitted probabilities to $[0, 1]$, to check whether
our conclusions depend on using a linear model.

We test the first research question by comparing the full model with all 16 features with a controls-only model using a nested F-test. The null hypothesis $H_0$ is that all sixteen audio coefficients are zero; no audio feature is associated with skip rate @null.

$ H_0: bold(beta)_"audio" = bold(0) "(none associated)" $ <null>
$ H_A: bold(beta)_"audio" != bold(0) "(at least one associated)" $

== Feature reduction <sec-reduction>

The baseline model tests the audio features jointly, but multicollinearity limits the precision of individual coefficient estimates. Several VIFs are high, including 78 for `bounciness`, 60 for `organism`, 37 for `beat_strength`, and 33 for `mechanism`. Appendix B reports the full data. Under standard linear-model assumptions, a VIF of 78 indicates that collinearity inflates the coefficient's variance by a factor of 78 compared to an uncorrelated predictor.

Our results motivate feature engineering. We reduced the predictor set in two steps. First, we excluded `mechanism` and `organism` because their definitions are undocumented by Spotify, and they are strongly negatively correlated. Second, we retained only one of the four highly correlated rhythm features. We compared four candidate models that differed only in the rhythm feature retained (@tab-specs).

All four candidate models had nearly identical fit and maximum VIFs of about 4.4. We selected Model B, which retains `bounciness`, because it had the lowest AIC ($-3373.6$) and highest adjusted $R^2$ $(0.0796)$. The model that kept `dyn_range_mean` instead of `bounciness` was effectively tied in AIC and an almost identical rhythm coefficient, so the choice between them makes little difference. Model B contains eleven audio features (`acousticness`, `bounciness`, `energy`, `flatness`, `instrumentalness`, `liveness`, `loudness`, `speechiness`, `tempo`, `valence`, and `duration`) and the original ten controls.

Adding the five excluded features back improves fit ($F_(5, 5370) = 8.45$, $p = 6 times 10^(-8)$), but increases $R^2$ by only 0.007. We retained Model B because it reduces multicollinearity while preserving approximately three quarters of the audio features' contribution to $R^2$ $(0.020 "of" 0.027)$.

*Inference for Model B.* The WLS variance assumption may be inadequate if tracks with similar predictors still differ in their true underlying skip probabilities. In that case, total variance includes a component that does not shrink as play count $n_i$ increases. Consequently, weights strictly proportional to $n_i$ may place excessive emphasis on frequently played tracks, and the classical standard errors may be too small. The logistic model's Pearson dispersion of 1.32 is consistent with extra-binomial variation.

We therefore report HC3 (robust) standard errors @mackinnon1985hc and percentile bootstrap intervals from 1,000 track-level resamples using seed 139. HC3 accounts for heteroskedasticity, while the bootstrap provides a non-parametric check on the sampling variability across tracks. However, neither procedure accounts for potential dependence among tracks played within the same listening session.

*Grouped tests.* We also test groups of related audio features using nested F-tests and HC3 Wald tests. These groups comprise mood (`valence`, `energy`, and, in the baseline, `danceability`), timing (`tempo`, `duration`), and rhythm (`beat_strength`, `bounciness`, `dyn_range_mean`, in the baseline only). To account for multiple comparisons, we adjust the group-test p-values within each model using the Benjamini--Hochberg false discovery rate (FDR) procedure, which controls the expected proportion of false positives among significant findings @benjamini1995fdr. We use this because our tests are exploratory, and family-wise error rate methods, such as Bonferroni correction, would be overly conservative across many tests.

== Alternative models <sec-moremodels>

We used two additional approaches to assess the WLS results. First, we fit a quasi-binomial logistic regression to each track's skip and non-skip counts using the same predictors as Model B. This checks whether the estimated associations depend on modeling skip rate as a linear function of the predictors.

Second, we fit ridge and lasso regressions @tibshirani1996lasso using all sixteen audio features. To keep the track and context controls in the model without penalizing them, we first regressed the outcome and each audio feature on the controls (weighted by plays) and fit the penalized models to the residuals. We selected penalties using ten-fold cross-validation. These models assess how regularization changes the coefficients and whether the audio features improve out-of-sample prediction beyond the controls. Appendix E reports the full comparisons.

== Context comparison <sec-anova>

We compare listening contexts using the skip rate for each session--context pair with at least three plays. This produces 11,556 observations, which we analyze using a one-way ANOVA.

We assess whether the data suits the ANOVA assumptions in several ways. Group SDs are similar, ranging from 0.26 to 0.30, but unequal sample sizes can increase sensitivity to heteroscedasticity. We therefore also report the results from Welch's ANOVA @welch1951anova. Because pairs with few plays can take on only a limited set of discrete skip-rate values (e.g., 0, 1/3, 2/3, or 1 for three plays), the distribution is far from normal. We therefore also ran a permutation test, which does not assume normality, by shuffling the context labels 2,000 times (seed 139).

A session can contribute observations to multiple contexts. To account for this dependence, we also fit a regression on context indicators and test their joint association using a Wald test with session-clustered standard errors. The unclustered ANOVA and permutation results serve as supplementary comparisons.

We tested all 15 pairwise differences across contexts with the clustered regression model using a shared session-clustered covariance matrix. The p-values were adjusted via Bonferroni correction to account for multiple comparisons.

== Feature-by-context interactions

To assess whether audio-feature associations vary by context, we calculate skip rates separately for each track--context combination. This gives 14,727 cells covering 5,397 tracks and 101,875 plays. For each cell, we calculate the skip rate, shuffle share, premium-user share, and mean session position.

We fit a WLS model weighted by cell play count:

$ y_(i c) = & beta_0 + bold(x)_i^top bold(beta) + bold(z)_(i c)^top bold(gamma) + alpha_c \
  & + sum_(j in S) delta_(j c) x_(i j) + epsilon_(i c) $
  
  where $y_(i c)$ is the skip rate of track $i$ in context $c$, $bold(x)_i$ contains Model B's audio features, $bold(z)_(i c)$ the track and cell-level controls, and $alpha_c$ the context effects. $S$ is the set of four features that interact with context, and $"Var"(epsilon_(i c)) = sigma^2 \/ n_(i c)$. With the user's collection as the reference category ($alpha_c = delta_(j c) = 0$), the slope of feature $j$ in context $c$ is $beta_j + delta_(j c)$.

We examine duration and speechiness because they have the clearest associations in Model B, bounciness because it is the retained rhythm feature, and energy because it is significant in the baseline model. Each feature contributes five interaction terms, giving twenty terms in total.

Because tracks appear in multiple cells, we cluster standard errors by track. We test all twenty terms jointly, each feature's five terms jointly, and individual terms. We apply the Benjamini--Hochberg correction separately to the feature-level and individual-term tests. For interpretation, we report the estimated slope of each feature within each context.

Cells combine plays from multiple sessions, so the cell model cannot be clustered by session. We therefore also fit a play-level linear probability model with standard errors clustered by both track and session @cameron2011multiway. This analysis includes 101,875 plays across 8,964 sessions. We repeat it for `skip_1` and `skip_3` and assess the cell model using minimum cell sizes of three and five plays.


== Robustness and sensitivity <sec-robustness>

We refit Model B using `skip_1` and `skip_3`, minimum track play counts of ten and twenty, and a sample excluding the 3,145 unflagged plays. We examine residual plots, a QQ plot, Cook's distance, and VIFs, and refit the model without the most influential track. To assess non-linear relationships, we add one polynomial audio-feature term at a time and adjust the resulting p-values for multiple testing.

= Results

== Audio features add explanatory power and are significant

Adding the sixteen audio features increases $R^2$ from 0.063 to 0.090 (@tab-fit). The nested F-test rejects the null hypothesis that all audio coefficients are zero ($F_(16, 5370) = 9.96$, $p = 2.9 times 10^(-25)$). Model B's eleven audio features are also jointly significant under both the classical F-test and the HC3 Wald test. However, the increase in explained variation is small. The full model explains approximately 9% of the weighted variation in track skip rates, compared with 6.3% for the controls alone.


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

In the baseline model, `duration`, `loudness`, `acousticness`, and `energy` are individually significant using classical standard errors (@tab-baseline). Bounciness and beat strength have large, opposing coefficients, but their strong correlation makes these estimates difficult to interpret separately. We therefore focus on Model B when interpreting individual associations.

The grouped tests provide evidence of an association for timing features (tempo and duration) in both the baseline model and Model B. In Model B, the timing test gives $F_(2, 5375) = 14.4$, with an FDR-adjusted HC3 p-value below 0.001. Rhythm features are jointly significant in the baseline model after adjustment ($p = 0.043$), while the mood test is not significant in either model ($p = 0.36$ and $0.39$).

== Reduced model (Model B) <sec-reduced>

Duration and speechiness have positive coefficients with both heteroskedasticity-consistent (HC3) and bootstrap confidence intervals excluding zero (@tab-modelb, @fig-modelb). Holding all other predictors constant, a one-SD increase in duration (57 seconds) is associated with a 1.1-percentage-point increase in skip rate (HC3 95% CI 0.6--1.7). Similarly, a one-SD increase in speechiness, equivalent to 0.13 on its 0--1 scale, is also associated with a 1.1-point increase (95% CI 0.4--1.9).

The loudness coefficient is negative. A one-SD increase of 2.8 dB is associated with a 1.0-percentage-point decrease in skip rate, although the HC3 interval includes zero ($p = 0.055$). This adjusted association differs from the weak marginal pattern in the EDA. The remaining eight audio features have confidence intervals that include zero, so the data is consistent with no association for these features.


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
  caption: [Model B estimates in percentage points of skip rate per 1 SD: all eleven
    audio features and the five controls with the largest effects. The full table, with
    classical standard errors, is @tab-modelb-full in Appendix C.],
) <tab-modelb>



#fig(
  "model_b_coefficients.png",
  [Model B coefficients with HC3 (thick) and bootstrap (thin) 95% intervals, in
    percentage points per 1 SD. Red: audio features; blue: controls.],
) <fig-modelb>

Inference for several features depends on the standard-error estimator. Acousticness, bounciness, and loudness are significant at the 5% level with classical WLS standard errors, but not with HC3 standard errors (@tab-modelb-full). For the audio features, HC3 standard errors are 1.3 to 2.5 times larger than the classical estimates. The bootstrap intervals are similar to the HC3 intervals, so when interpreting the results, we should exercise greater caution.

Several context controls have larger standardized coefficients than the audio features. A one-SD increase in shuffle share (24 percentage points) is associated with a 3.1-percentage-point increase in skip rate, compared to 1.9 and 1.6 percentage points for mean session position and radio share, respectively. In contrast, premium-user share and chart share show negative associations. Because context shares sum to one, the chart coefficient represents an increase in chart share accompanied by a decrease in the omitted collection share, holding the other included predictors fixed. However, because only 1.5% of plays originate from charts, we interpret this estimate cautiously. Finally, neither popularity nor release year is statistically significant ($p = 0.39$ and $0.11$). For popularity, limited variation (median = 99.99, IQR = 0.085) makes its effect difficult to assess.


== Comparison with logistic and regularized regression

The quasi-binomial logistic model closely agrees with WLS. All 21 coefficients have the same sign, and their approximate rate-scale equivalents differ from the WLS estimates by at most 0.03 percentage points. Duration and speechiness remain positively associated with skipping, with odds ratios of 1.047 per SD. The loudness estimate is also similar, although its robust p-value is 0.044 in the logistic model and 0.055 in WLS. The audio features remain jointly significant under a robust Wald test ($chi^2_11 = 72.1$, $p = 5 times 10^(-11)$).

Ridge and lasso substantially shrink several large coefficients from the full WLS model. While `duration` and `speechiness` remain among the largest lasso coefficients at the minimum-error penalty, the cross-validation curve is nearly flat. Applying the one-standard-error rule, a popular model selection heuristic, selects a model with all audio coefficients set to zero, retaining only the contribution of the controls. These results are consistent with the small increase in $R^2$ and suggest limited predictive improvement from the inclusion of audio features. Appendix E provides the full comparisons (@tab-logistic, @tab-regularized).

== Skip rates differ by listening context

The session--context pair means in @tab-anova differ from the play-level rates because each qualifying session--context pair receives equal weight, regardless of its play count. There is strong evidence that the six means differ ($F_(5, 11550) = 44.7$, $p = 8 times 10^(-46)$). Welch's ANOVA gives a similar result ($F = 45.1$, $p = 4 times 10^(-42)$). None of the 2,000 permutations reaches the observed F statistic, giving a permutation p-value of approximately 0.0005. The session-clustered Wald test also rejects equality of the context means ($p = 9 times 10^(-49)$). Despite this strong statistical evidence of significance, context accounts for only 1.9% of the variation in session--context skip rates ($eta^2 = 0.019$). 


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

Nine of the fifteen pairwise comparisons are significant after Bonferroni correction (@tab-pairwise). Catalog browsing and personalized playlists have the lowest mean skip rates, at 43.9% and 45.8%, with no statistically significant difference between them. The user's collection, radio, and charts have higher means of 52.4%, 53.8%, and 54.2%, respectively, with no significant pairwise differences within this group.

All six comparisons between these lower- and higher-rate groups are significant, with differences of 6.6--10.4 percentage points. Editorial playlists have an intermediate mean of 49.7%, significantly above catalog browsing and below radio and the user's collection.

== Feature-by-context interactions

The interaction tests provide evidence that audio-feature associations vary across contexts, but conclusions about individual features depend on how within-session dependence is handled. In the track-clustered cell model, the twenty interaction terms are jointly significant ($chi^2_20 = 56.8$, $p = 2.2 times 10^(-5)$), while increasing $R^2$ from 0.061 to 0.065. Duration and bounciness have significant feature-level tests after FDR adjustment ($p = 0.021$ each). The corresponding tests for `energy` and `speechiness` are not significant (@tab-interactions).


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

The estimated duration slope is positive in every listening context and largest in the user's collection, at 2.05 percentage points per SD (95% CI 1.33--2.76). Estimates in other contexts range from 0.37 to 1.10 points, with intervals that include zero (@fig-slopes). The duration slope is lower in catalog browsing by 1.5 points and in editorial playlists by 1.7 points relative to the user's collection. Both interaction terms survive FDR correction ($p = 0.038$).

For bounciness, the estimated slope is positive in editorial playlists, at 1.44 points per SD (95% CI 0.10--2.77, unadjusted). However, the difference between this slope and the slope in the user's collection does not survive FDR correction ($p = 0.055$).


#figure(
  placement: top,
  scope: "parent",
  image("../../assets/interaction_slopes.png", width: 80%),
  caption: [Slope of each feature within each listening context (main effect plus
    interaction), in percentage points of skip rate per 1 SD, with track-clustered 95%
    confidence intervals.],
) <fig-slopes>

With standard errors clustered by track and session, the twenty terms remain jointly significant for `skip_2` ($p = 0.004$), but none of feature-level tests survives FDR correction. The adjusted p-values for duration and bounciness are both 0.107. Duration shows stronger evidence of context dependence for `skip_3`, where its feature-level test remains significant under two-way clustering and FDR adjustment ($p = 0.002$). The joint cell-model test also remains significant when requiring at least three plays ($p = 5 times 10^(-6)$) or five plays ($p = 0.0008$) per cell.

Overall, while the joint tests support context dependence, evidence for specific feature-by-context interactions on the primary outcome is inconclusive.

== Robustness and diagnostics

*Outcomes and thresholds.* Across the three skip definitions and three minimum-play thresholds, the audio features remain jointly significant in all nine models (HC3 $p < 10^(-6)$). Duration is positive and significant throughout, with coefficients approximately three times larger for `skip_3` than for the earlier skip definitions. Speechiness is positive in all nine models and significant in six. Loudness is negative throughout and significant in six models, while bounciness is significant in only one model (@tab-robust). For `skip_2`, $R^2$ increases from 0.083 to 0.218 as the play threshold rises. This is consistent with less sampling noise in rates based on more plays, although the retained track sample also changes.

*Unflagged plays.* Excluding unflagged plays preserves the positive duration and speechiness associations. On the 5,305 tracks that satisfy the play threshold under both definitions, the duration coefficient decreases from 1.11 to 0.86 percentage points per SD but remains significant ($p = 0.002$). The speechiness estimate changes from 1.13 to 1.09 points. The loudness estimate becomes slightly more negative, at $-1.12$ points, with $p = 0.035$ (@tab-unlabeled).

*Model Diagnostics.* The weighted residual plot exhbits no clear funnel pattern, while the QQ plot indicates moderately heavy tails, with kurtosis of 4.5 (@fig-final-diag). The largest VIF is 4.44. The most frequently played track, with 1,427 plays and a skip rate of 34%, also has the largest Cook's distance at 0.70 and is the most influential observation. Its large weight gives it high leverage. Excluding it decreases $R^2$ from 0.083 to 0.078. Duration ($+1.15$), speechiness ($+0.95$), and loudness ($-0.96$) remain close to their original estimates, while the bounciness coefficient increases from 0.55 to 0.95 percentage points per SD.

*Non-linearity.* Adding squared audio-feature terms provides no clear evidence of non-linearity after multiple-testing adjustment. The smallest adjusted p-value is 0.30, and no term increases $R^2$ by more than 0.0024 (@tab-nonlinear).

= Conclusion and Discussion

Audio features are associated with track skip rates after adjustment for popularity, release year, and listening context, but their additional explanatory power is small. Adding all sixteen audio features increases $R^2$ by approximately 0.027. Duration shows the most consistent positive association across models. Speechiness is also consistently positive, although its statistical significance varies with the outcome definition and play threshold. Logistic regression gives similar estimates, while the regularized models suggest limited predictive improvement beyond the controls.

Several listening-context measures have larger standardized associations with skipping than the audio features. Shuffle share, mean session position, and radio share are associated with differences of approximately 1.6--3.1 percentage points per SD. The session--context comparison also shows substantial differences in mean skip rates, from approximately 44% in catalog browsing to 54% on radio and charts. These findings suggest that listening context is relevant when interpreting track-level skipping patterns.

The interaction analyses provide evidence that audio-feature associations vary by context. Duration has its largest estimated slope in the user's collection, but the evidence for individual feature-by-context differences weakens when standard errors account for both track and session dependence. For the primary outcome (`skip_2`), the joint interaction test remains significant under two-way clustering, but none of the individual feature-level tests survive multiple-testing adjustment.

*Limitations.* The observational design does not establish causal effects, and unmeasured listening conditions may act as confounding variables to influence both track selection and skipping. The sample covers only eighteen days, and applying the five-play threshold retains only 10.6% of observed tracks. Popularity varies little, limiting our ability to assess its association with skipping. The absence of user identifiers prevents us from accounting for dependence across sessions belonging to the same listener.

Our uncertainty estimates also have limitations. HC3 standard errors and the track-level bootstrap do not directly address dependence between tracks that share sessions. We examine session dependence separately in the interaction analysis. In addition, we selected the reduced model and interaction features using the same data, and the reported intervals do not incorporate all uncertainty from those choices.

*Challenges.* The main project challenges were sparse play counts,  multicollinearity, and dependence among observations. We addressed sparse play counts through weighting and a minimum-play threshold, alongside sensitivity analyses restricted to tracks with at least 10 or 20 plays. We limited multicollinearity by comparing reduced models, and accounted for dependence with clustered standard errors, though dependence was ultimately only partly addressed. Throughout, we emphasized robust uncertainty estimates.

*Future work.* The full Music Streaming Sessions Dataset contains about 160 million sessions @brost2019sessions. Using a larger sample could improve precision and extend the analysis to less frequently played tracks. With user identifiers, a mixed-effects model could account for variation across users, sessions, and tracks. More detailed measures of playlist characteristics and listening intent could also help explain variation not captured by the current predictors.

// Appendix goes before the reference list, as in IEEE papers.

= Code Availability

Analyses were conducted in Python using pandas, statsmodels @seabold2010statsmodels, SciPy, and scikit-learn. The analysis code is available at #link("https://github.com/NoahSchiro/stat139_final")[github.com/NoahSchiro/stat139_final]

= Acknolwedgement

Thank you to James and the STAT 139 course staff for an awesome semester!

#heading(numbering: none)[Appendix A: Variable summary]

@tab-summary reports play-level summary statistics for the numeric variables after cleaning. Loudness and tempo contain a small number of missing values because invalid readings were masked. Popularity is concentrated near the upper end of its range, with a median of 99.99 and an IQR of 0.085. Instrumentalness has a median of zero and a strongly right-skewed distribution.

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

@tab-specs compares the four reduced models. Each drops `mechanism` and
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
  caption: [Reduced models A to D. Audio $F$ is the nested F-test of each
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
error of the minimum ($0.3280 + 0.0078 = 0.3358$), so the one-SE rule sets all audio-feature
coefficients to zero. At the minimum-error penalty, the largest lasso coefficients are
`duration`, `speechiness`, `mechanism`, `acousticness`, and `bounciness`. Our Ridge/Lasso results show that a null model falls within one standard error of the best-performing regularized model. The audio features are indeed jointly associated with skip rate, but the cross-validation results indicate that their predictive contribution beyond the controls is small. 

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

*Curvature.* @tab-nonlinear adds one squared term at a time to Model B to test non-linearity. After false discovery rate (FDR) correction, all squared terms are not significant, and none of them raise $R^2$ by more than 0.0024. The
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
EDA report. These figures provide additional descriptive summaries of skip rates by pause
pattern and time of day, track duration across listening contexts, and the
distribution of track popularity.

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
