# Final report: new and expanded sections

Written to drop into the midway report ("stat 453 midway report", Google Doc), in the same
style. Numbers come from `results/feature_sets.csv`, `results/temporal_results.csv` and
`results/feature_importance.csv` (regenerated with `bash run_all.sh`).

## Methods: Deep Learning (replaces the "TODO" in the midway report)

- **Sentence-BERT.** Each message is encoded with `all-MiniLM-L6-v2` (Reimers & Gurevych, 2019)
  into a 384-dimensional vector. The model is frozen; nothing is fine-tuned.
- **Emotion.** Each message is scored by a DistilRoBERTa classifier for anger, disgust, fear,
  joy, neutral, sadness and surprise (Hartmann, 2022). 78% of messages come out as mainly
  neutral; "box box" is neutral in 46 of 54 cases.
- **Combining messages.** A driver-race has 1 to 32 messages, so they must be pooled into one
  vector. We compare five ways for SBERT: the mean, the element-wise max, mean and max side by
  side, a mean that weights later messages more (weight exp(3 × (share of race elapsed − 1))),
  and joining all messages into one text before encoding. For emotion we compare the mean, the
  max, and both. SBERT vectors are reduced to 10 principal components; emotion stays at 7 (or
  14) scores.
- **Choosing.** The best SBERT and emotion pooling is chosen on cross-validation alone, averaged
  over both models. The 2024–25 test set is reported for every option but never used to choose.
- **Team strength (changed).** The team's mean grid position over all its cars in this and
  earlier races of the season. The midway version averaged the whole season after dropping
  non-finishers, which used future races and filtered on the outcome.

## Results

**Radio barely improves on starting information.** The baseline (grid, qualifying, pit-lane
start, team strength) misses the finishing position by 2.37 places on average under race-grouped
cross-validation (Ridge 2.378, gradient boosting 2.368). Table 1 gives the change in error when
each radio feature set is added, on the same 25 folds.

| Feature set added | Ridge ΔMAE | folds better | Gradient boosting ΔMAE | folds better |
|---|---|---|---|---|
| Keywords | −0.020 | 84% | +0.004 | 48% |
| SBERT mean | −0.006 | 60% | +0.025 | 36% |
| SBERT max | −0.015 | 84% | +0.018 | 36% |
| SBERT mean+max | −0.015 | 80% | +0.011 | 40% |
| SBERT late-weighted | −0.008 | 68% | +0.044 | 24% |
| SBERT joined text | −0.016 | 80% | +0.024 | 24% |
| Emotion mean | −0.006 | 56% | +0.001 | 52% |
| Emotion max | −0.021 | 84% | −0.001 | 44% |
| Emotion mean+max | −0.017 | 80% | −0.001 | 44% |
| Keywords + SBERT mean+max + emotion max | −0.026 | 84% | +0.003 | 48% |

*Table 1. Change in cross-validated MAE vs the baseline (negative = better). Source:
`results/feature_sets.csv`, figure `results/fig_pooling.png`.*

The best set improves Ridge by 0.026 places, about 1%, and wins in 21 of 25 folds. Gradient
boosting, which has the better baseline, gains nothing from any set. Max pooling helps Ridge
more than mean pooling, for both SBERT and emotion. Weighting late messages, a guess that
end-of-race radio matters most, is the worst SBERT option for gradient boosting. On the 2024–25
temporal test, the lowest errors are gradient boosting with SBERT max (2.160 vs 2.210 for its
baseline) and Ridge with SBERT on the joined text (2.172 vs 2.214), but neither was chosen on that
basis, and the same sets do not beat the baseline under cross-validation for gradient boosting.

Permutation importance on the temporal test still ranks team strength (1.23), grid (0.83) and
qualifying (0.28) far above any radio feature; the message count is the top radio feature (0.03).

**Most of the apparent radio signal is the grid.** Message count correlates with finishing
position (Spearman ρ = −0.39), but only ρ = −0.13 with the baseline's out-of-fold error: grid
and team explain 88% of the squared correlation (ρ² 0.15 → 0.02). Coverage explains why: in races with any
radio, 97% of top-three starters are heard, against 70% of those starting 16th or lower, and
they get 8.2 messages per race against 2.4 (`results/fig_coverage.png`).

**One signal survives: mood by mid-race.** To keep the final result out of the radio, we used
only messages from the first half of the race and correlated each feature with the baseline's
out-of-fold error (15 features, Bonferroni-corrected). Two pass: message count (ρ = −0.087) and
joy (ρ = −0.085, p = 5 × 10⁻⁴); joy also passes a correction for all 45 window-by-feature tests.
This is not a pure forecast: a driver already gaining places by mid-race sounds happier and
tends to finish ahead of prediction for the same reason. Drivers in the most joyful quartile of
first-half radio finished 0.45 places better than predicted, and those in the least joyful
quartile 0.27 places worse, rising step by step across the quartiles. The 0.71-place gap has a
95% race-clustered bootstrap interval of 0.25 to 1.11 places. Using only the first third of the
race, no feature passes the correction.

**The aviation complexity rule does not carry over.** 3.9% of messages carry five or more
information units, almost exactly the 4% Cardosi (1993) found for en-route controllers, where
those messages account for 26% of errors. In F1, the share of complex messages is not related
to finishing worse than expected (ρ = −0.05, p = 0.02, not significant after correction).
(`results/radio_signal_correlations.csv`, `results/radio_signal_summary.csv`)

## Discussion

The short answer to our question is no: once grid, qualifying and team strength are known, team
radio adds almost nothing to predicting where a driver finishes. This holds across three kinds
of features (keywords, sentence embeddings, emotion), five ways of pooling messages, and two
model families. The best combination is about 1% better, and only for the linear model. That
is consistent with the F1 literature, where the car explains most of the result (Bell et al.,
2016; van Kesteren & Bergkamp, 2023), leaving little for anything else to explain.

Why doesn't radio help more? First, what we hear is chosen by the broadcaster. Coverage rises
steeply with grid position, so radio features partly re-encode the grid, which the baseline
already has. Second, the radio reacts to the race. The one signal that survives, joy in
first-half radio, appears only by mid-race and not in the first third, which points to
engineers and drivers reacting to things that have already gone well, a good stop or a pass,
rather than radio foreseeing them. Third, the emotion model was not trained on racing radio and
reads most clipped instructions as neutral, so it can only pick up the more expressive moments.

The aviation comparison is the most surprising result. F1 teams send dense, multi-part
messages at almost the same rate as air traffic controllers, yet we see no sign that those
messages cost places. Rubio López (2025) found that F1 teams rarely miscommunicate because they
keep messages short and direct. Our guess is that a small, rehearsed vocabulary ("box",
"plan B", "strat 5") makes an F1 message with five numbers and instructions far easier to take
in than a controller's clearance to a pilot. Another is that our outcome is coarse: a misheard message
might cost tenths of a second without changing the finishing order.

What would make radio more useful? Full, unbroadcast team radio would remove the selection
problem; a speaker label would separate the driver's stress from the engineer's instructions;
and the audio itself (tone, pitch, speech rate, wav2vec 2.0 as planned) may carry pressure that
the transcripts flatten. A lap-by-lap target, such as positions gained in the next five laps,
would also match the timescale on which radio actually acts.

## Notes for the team: numbers that changed

"Before" = the results committed to the repo before this round (old team strength). Two
changes move the numbers: the corrected `team_strength`, and regenerating everything in one
pinned environment (`requirements.txt`). The conclusion does not change.

| Grouped CV MAE | Before | Final |
|---|---|---|
| Gradient boosting, baseline | 2.307 | 2.368 |
| Gradient boosting, + keywords | 2.345 | 2.372 |
| Ridge, baseline | 2.372 | 2.378 |
| Ridge, + keywords | 2.351 | 2.359 |
| Gradient boosting, + keywords + SBERT | 2.363 | 2.391 |
| Ridge, + keywords + SBERT | 2.351 | 2.360 |

| Temporal test MAE (2024–25) | Before | Final |
|---|---|---|
| Ridge, baseline | 2.228 | 2.214 |
| Gradient boosting, baseline | 2.315 | 2.210 |
| Ridge, + keywords | 2.264 | 2.259 |
| Gradient boosting, + keywords | 2.299 | 2.200 |

The baseline's CV error rose because the old team strength used later races in the same
season. The "about 2.3 positions" in the midway abstract becomes "about 2.4". The midway
report's description of team strength (Methods, Features) should be updated as above.

## Related Works (expanded)

Keep the existing two paragraphs (aviation: Cardosi, 1993; Prinzo et al., 2006; F1 radio
language: Tyrkkö & Limatius, 2019; Rubio López, 2025) and add:

- **Predicting F1 results.** Statistical work on F1 results asks how much of the finishing order
  comes from the car and how much from the driver. Bell et al. (2016) fit a multilevel model to
  results from 1950 to 2014 and found that team effects outweigh driver effects, and that the gap
  has grown over time. van Kesteren and Bergkamp (2023) reached the same conclusion for the
  2014–2021 hybrid era with a Bayesian model of race results, where the constructor explains most
  of the variation in finishing position. This is why our baseline already contains grid,
  qualifying and team strength, and why we only ask what radio adds on top of them. Neither study
  uses anything said during the race.
- **Emotion from text.** Our emotion features use a DistilRoBERTa classifier fine-tuned to
  predict Ekman's six basic emotions (anger, disgust, fear, joy, sadness, surprise) plus neutral
  (Ekman, 1992; Hartmann, 2022). Ekman's categories are a standard, if debated, way to label
  short texts. The model was trained on general English text, not on racing radio, so we use it
  as a frozen feature extractor and do not treat its labels as ground truth.
- **Evaluating small effects.** With about 2,100 driver-races, the differences between feature
  sets are a fraction of a position. Varoquaux (2018) shows that cross-validation error bars on
  small samples are wide, and that the spread across folds understates them. We therefore
  compare every feature set on the same folds, report paired differences and how often a set
  wins, and choose pooling methods on cross-validation only, keeping the 2024–25 test untouched.

New references to add to the list:

- Bell, A., Smith, J., Sabel, C. E., & Jones, K. (2016). Formula for success: Multilevel modelling
  of Formula One driver and constructor performance, 1950–2014. *Journal of Quantitative Analysis
  in Sports, 12*(2), 99–112. https://doi.org/10.1515/jqas-2015-0050
- Ekman, P. (1992). An argument for basic emotions. *Cognition and Emotion, 6*(3–4), 169–200.
  https://doi.org/10.1080/02699939208411068
- van Kesteren, E.-J., & Bergkamp, T. (2023). Bayesian analysis of Formula One race results:
  Disentangling driver skill and constructor advantage. *Journal of Quantitative Analysis in
  Sports, 19*(4), 273–293.
- Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars.
  *NeuroImage, 180*(Pt A), 68–77.

## Limitations

- **Broadcast selection.** MikCil only has the radio clips that were aired on TV, and
  broadcasters pick the leaders and the drama. In races that have any radio, 97% of drivers who
  started in the top three have at least one message, compared with 70% of those who started 16th
  or lower. Front-runners also get 8.2 messages per race against 2.4 at the back
  (`results/fig_coverage.png`). So the number of messages partly measures how interesting a
  driver's race was to the broadcaster, not how the team talked. That is why `n_msgs` is the most
  useful radio feature, and why we read it as coverage, not communication.
- **What we see is only part of the conversation.** Teams talk to drivers for the whole race,
  but only a handful of clips per driver were aired. The aired clips skew toward incidents,
  overtakes and complaints, so averages over them are not averages over the real conversation.
- **Missing and partial seasons.** There is no 2022 radio, and 2025 is only partly covered (45%
  of driver-races have radio, against 80–93% in other seasons). The temporal test set
  (2024–25) is therefore thinner and more front-runner-heavy than the training years.
- **Who is speaking.** Each clip mixes the driver and the engineer, and the transcripts do not
  say who said what. Features such as frustration words or questions cannot tell a driver's
  complaint from an engineer's instruction.
- **Transcription noise.** Transcripts are automatic and miss jargon, names and numbers in
  noisy cockpit audio. Keyword counts are most exposed to this; sentence embeddings and the
  emotion model are somewhat more robust but still read the errors as text.
- **Off-domain emotion model.** The emotion classifier was trained on general English text. Short
  racing messages such as "box box" or "copy, plan B" are mostly scored as neutral, and anger or
  fear scores for clipped commands may not mean what they mean in everyday text.
- **Pooling choices.** Each driver-race's messages have to be combined into one fixed-length
  vector. We tried mean, max, mean and max together, a late-race weighted mean, and encoding all
  messages joined as one text. The joined text is cut at 256 tokens by the SBERT model, so a few
  very talkative driver-races lose their last messages.
- **PCA on all seasons.** The SBERT dimensions are reduced with PCA fitted on every driver-race,
  including the 2024–25 test races. PCA never sees finishing positions, so this cannot leak the
  target, but the test texts do shape the components.
- **Finishers only.** The target is finishing position for classified finishers, so the models
  say nothing about retirements, which are often where radio is most dramatic.
- **Small effects, wide error bars.** Differences between feature sets are a few hundredths of a
  position, while the spread across folds is about a tenth. Even with paired comparisons on the
  same folds, small gains should not be read as real without the share of folds that agree
  (Varoquaux, 2018).
- **Team strength (changed since the midway report).** The midway report defined team strength
  as a team's mean grid position over the whole season, computed after removing non-finishers.
  That uses races that had not happened yet and is filtered on the outcome. It is now the team's
  mean grid over all its starters in the current and earlier races of the season. Grid is set
  before the race, so no result or future race is used. All numbers in this report use the new
  definition.
- **Audio not used.** The midway report planned audio emotion features from wav2vec 2.0. We did
  not get to them; tone of voice may carry pressure signals the transcripts miss, and this is the
  most natural next step.
