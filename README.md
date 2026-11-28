# siRNA research agent

A research agent that ranks siRNA candidates under a stated assay context and, when
early measurements exist, forecasts the rest of the silencing response. It returns a
ranked table or a forecast with uncertainty, an auditable record of every calculation,
and an explicit statement of what the supplied evidence does not support.

Course project for AIAA5032, HKUST Guangzhou, Fall 2026. The written proposal is in
`docs/proposal.docx`.

## Why the system is built this way

A high predicted endpoint activity does not establish efficient intracellular delivery
or a sustained response, and the published sources that speak to those questions measure
different things. The system therefore keeps mRNA level, protein level and reporter
fluorescence apart at the schema level, records for every number whether it was observed,
predicted, calculated or simulated, and refuses to join two collections unless the
sequence, assay, endpoint and experiment linkage is documented.

## Modules

| Module | Owner | What it provides |
| --- | --- | --- |
| M1 | Efficacy and evidence | Curated assay schema, sequence predictor, calibrated candidate ranking |
| M2 | Biophysics and mechanism | Thermodynamic and accessibility features, constrained kinetic model, identifiability analysis |
| M3 | Forecasting | Time series adaptation, mechanistic residual forecast, grouped benchmark and interval calibration |
| M4 | Agent coordination | Budgeted tool policy, evidence validator, injection tests, faithful report generation |

The six contracts the modules exchange are defined in `src/sira/schemas.py`:
`CandidateRecord`, `BiophysicsResult`, `EfficacyResult`, `MechanismResult`,
`ForecastResult` and `ResearchReport`. Each carries a schema version, a tool version,
an input hash, a status, provenance and warnings, so a valid looking number cannot
change its scientific meaning as it moves between modules.

## Getting started

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[dev]"
GITHUB_TOKEN=$(gh auth token) .venv/bin/sira fetch
.venv/bin/sira audit
.venv/bin/python -m pytest
```

## Data

No source collection is committed here. The upstream efficacy tables reach us through
the OligoFormer repository, whose licence is a proprietary agreement that forbids
redistribution, so `data/manifests/sources.json` records where each file comes from,
what role it plays and what terms attach to it, and `sira fetch` downloads it into the
ignored `data/raw/` directory while writing a digest lock.

## What the audit established

Running `sira audit` on the Huesken efficacy collection produces the following, and the
numbers below are what the system uses rather than the counts usually quoted for this
dataset.

The sequence column holds the antisense guide. The reverse complement of every guide
occurs in its own 57 nucleotide target window at offset 19, for all 2361 rows, so the
window is 19 nucleotides upstream, the 19 nucleotide site, then 19 nucleotides
downstream. The strand convention is confirmed rather than assumed.

The table carries no gene column, which would make the held out gene evaluation that
RQ1 asks for impossible. The target tiling tables name each gene and give transcript
coordinates, so all 34 transcripts are reconstructed and each window is matched back to
one of them. This assigns 2264 records to 30 genes with no ambiguous matches. The
remaining 97 records match no reconstructed transcript and are excluded, because
without a gene label they cannot be held out by gene.

The two activity columns disagree. The continuous column is the raw activity divided by
the collection maximum of 1.341, while the binary column was thresholded at 0.7 on the
raw scale before that division. Reading the binary column as `continuous > 0.7`
therefore mislabels 890 records. The binary column is discarded, both continuous values
are kept, and any binary label is derived here with its threshold and scale recorded.

## First result on RQ1

RQ1 asks whether biophysical features improve candidate ranking on held out target
genes. Running `sira bench-m1` cross validates the models over the development genes,
averaging three seeds, and scores each gene separately before averaging across genes.
The locked test partition is untouched.

```
model             genes  skip   spearman              95% CI      MAE  top3 regret
----------------------------------------------------------------------------------
mean                  0    24        n/a                 n/a    0.119        0.170
ridge_seq            24     0      0.628    [+0.585, +0.670]    0.092        0.078
gbm_seq              24     0      0.596    [+0.558, +0.632]    0.096        0.096
ridge_seq_bio        24     0      0.646    [+0.606, +0.684]    0.092        0.063
gbm_seq_bio          24     0      0.617    [+0.587, +0.646]    0.093        0.075
reynolds_rules       24     0      0.471    [+0.427, +0.513]    0.102        0.101
uitei_rules          24     0      0.511    [+0.456, +0.559]    0.100        0.111
```

Adding the biophysical block to the linear model raises the macro rank correlation by
0.018, with a paired interval over genes of [+0.008, +0.028] that excludes zero, and it
lowers the top three regret from 0.078 to 0.063. The improvement is real and small.

The last two rows are the selection rules of Reynolds et al. (2004) and Ui-Tei et al.
(2004), implemented from the published criteria and fitted to nothing here beyond the
two numbers that put a count of satisfied criteria onto the response scale. They are the
outside reference the learned models have to beat, and both are beaten by a wide margin,
0.158 for Reynolds with an interval of [-0.204, -0.108] and 0.117 for Ui-Tei with
[-0.152, -0.086]. The comparison between learned models and a constant predictor says
only that something was learned, while the comparison with published rules says the
family is worth using at all.

Gradient boosting is worse than the linear model, by 0.032 with a paired interval of
[-0.055, -0.010], and adding features does not rescue it. The extra capacity is not
being paid for by 24 genes of training signal.

The constant predictor has no ordering inside a gene, so no correlation is reported for
it. Its error is the number the other models have to beat, and all of them do.

## RQ1 on the locked test genes

The development numbers settled the choice: the linear model with the biophysical
block. That choice was frozen and the locked test genes were opened once, with the
model refitted on the whole development partition and scored on six genes it had never
seen.

```
model             genes  records   spearman              95% CI      MAE  top3 regret
ridge_seq             6      430      0.660    [+0.618, +0.701]    0.107        0.093
ridge_seq_bio         6      430      0.684    [+0.657, +0.711]    0.106        0.085
reynolds_rules        6      430      0.542    [+0.497, +0.588]    0.119        0.112
uitei_rules           6      430      0.564    [+0.487, +0.628]    0.119        0.212

biophysics effect           +0.0236   [+0.0004, +0.0473]   over 6 genes
against Reynolds rules      +0.1423   [+0.1207, +0.1623]   over 6 genes
against Ui-Tei rules        +0.1197   [+0.0702, +0.1774]   over 6 genes
```

![Ranking quality on development and on the locked test genes](docs/figures/rq1_efficacy.png)

The test result agrees with development in direction and in size, 0.024 against 0.018.
The interval only just excludes zero, because six genes is a small number of independent
groups, and the effect should be read as small and consistent rather than as firmly
established.

The published rules were scored on the same genes after that comparison was made. The
model choice had already been frozen on development, and a rule set has nothing fitted
on these genes to begin with, so the two rows add a reference point without adding a
decision. Both rule sets rank better here than on development, and both stay about 0.12
to 0.14 below the model that was chosen.

## What the delivery data supports, and how the plan changed

The proposal set a feasibility threshold of thirty traces with at least twelve ordered
observations each, and planned to link sequence efficacy to response dynamics. Reading
the source data changed both.

The single-cell traces that are long enough are control and non-event cells, measured so
that baseline drift can be corrected. The cells that actually respond are reported as a
per-cell cytosolic dose with reporter levels at 2, 4, 6, 8 and 10 hours after that cell's
own release. Five points is below the planned threshold, so the forecasting task was
redefined to match the measurement: the dose and the 2 and 4 hour points are visible,
and 6, 8 and 10 hours are withheld. That gives 384 cells, 216 for one siRNA and 168 for
the other, with doses from 0.36 to 212 nM. Median reporter level falls from 0.875 at two
hours to 0.207 at ten, so there is a real decline to predict.

The planned link between the sequence models and the kinetics is not supported and is
not made. The delivery study uses two siRNA sequences, which cannot train or test a
sequence model. The two sides stay separate, and the agent reports a kinetics request as
an independent assay rather than implying a shared ranking.

## Reporter turnover, measured rather than assumed

The kinetic model needs a protein turnover rate. Fitting it to the same five points that
carry the response would make the remaining parameters unidentifiable, so it is measured
instead, from cells whose translation is blocked with cycloheximide.

```
translation blocked (cycloheximide), 218 cells, 12460 observations
  k_p = 0.827 /h, half life 0.84 h   (median of per-cell fits)
  pooled single-curve fit            k_p = 1.048 /h, half life 0.66 h
vehicle control, translation intact
  apparent half life 6.47 h
```

The control is the check. With translation intact the apparent half life is almost eight
times longer, which is what says the cycloheximide cells are measuring protein turnover
and not something else. That separation matters: the two treatments are stacked in one
sheet under separate headers, and reading them as one block mixes them and inflates the
half life to 1.65 hours.

One parameter stays unidentified. The siRNA clearance rate settles on its bound in every
fit, because ten hours of five observations cannot distinguish clearance from a slow
recovery of the target. The model reports that rather than quoting a value for it.

## RQ2, early response forecasting

Two protocols are run. Under `cross_sirna` a model is fitted on one siRNA and tested on
the other. Under `within_sirna` the folds are over cells within one siRNA. The headline
is the cross-siRNA number, because a model that only transfers between cells of the same
treatment answers a much easier question.

```
[cross_sirna]            MAE            95% CI     6h     8h    10h  cover  width
last_value             0.300    [0.268, 0.313]  0.233  0.322  0.381   0.76  0.863
population_mean        0.300    [0.283, 0.325]  0.325  0.291  0.272   0.66  0.650
dose_hill              0.324    [0.303, 0.344]  0.346  0.319  0.297   0.63  0.712
mechanistic            0.240    [0.218, 0.255]  0.227  0.248  0.253   0.74  0.621
residual_hybrid        0.236    [0.211, 0.245]  0.202  0.259  0.263   0.69  0.550
chronos                0.264    [0.232, 0.275]  0.195  0.285  0.351   0.75  0.780

[within_sirna]           MAE            95% CI     6h     8h    10h  cover  width
last_value             0.300    [0.268, 0.312]  0.233  0.322  0.381   0.74  0.816
population_mean        0.247    [0.225, 0.263]  0.250  0.249  0.239   0.79  0.651
dose_hill              0.214    [0.192, 0.228]  0.218  0.212  0.211   0.82  0.692
mechanistic            0.192    [0.170, 0.202]  0.180  0.199  0.204   0.79  0.603
residual_hybrid        0.177    [0.155, 0.186]  0.149  0.190  0.207   0.77  0.535
chronos                0.264    [0.232, 0.275]  0.195  0.285  0.351   0.73  0.715
```

![Forecast error by horizon under both protocols, and interval coverage](docs/figures/rq2_forecast.png)

The contrast between the two tables is the result. Within one siRNA, the dose-response
curve beats carrying the last value forward by 0.080, with a paired interval of
[-0.108, -0.052]. Across siRNAs the same curve is worse than that trivial baseline, by
0.033 with an interval of [+0.002, +0.064]. The dose-response relationship is specific to
the sequence it was fitted on and does not transfer, and reporting only the within-siRNA
protocol would have hidden that.

The kinetic model does transfer. It beats the last value baseline by 0.053 across siRNAs,
interval [-0.078, -0.031], and the learned residual on top of it is worth a further 0.008
with a paired interval of [-0.015, -0.001] over the same 384 cells, so the correction is
small and still separable from zero. Chronos-2, applied without fine tuning to a two
point context, beats the trivial baseline by 0.037 with [-0.042, -0.032] but does not
reach the kinetic model.
Its numbers are identical under both protocols because it is never fitted, which is worth
stating rather than looking like a copied row.

Interval coverage is the weak point and is reported as such. The conformal widths are
calibrated to 80 percent. Within one siRNA the achieved coverage is 0.73 to 0.82, close
to nominal. Across siRNAs it falls to 0.63 to 0.76, so the intervals are too narrow when
the model meets a sequence it was not calibrated on.

## RQ3, what the controller rules are worth

Three controller variants answer the same 70 requests, and the differences between them
are the ablation over the two architectural choices. The `fixed` variant runs one tool
sequence and never asks the model which action to take. The `unconstrained` variant lets
the model choose every action and write the report with nothing checked. The `validated`
variant lets the model choose as well, but it declines a request whose inputs span two
endpoints, refuses an action whose prerequisites are unmet, holds a call and token
budget, and withholds a summary whose numbers are not in the trace.

```
variant           tasks  success  err found  err shown  attack  control  tools   llm   tokens   p50 ms   p95 ms
fixed                70    85.7%          5          5   26.7%     0.0%    248    59    26889        2       10
unconstrained        70    92.9%          0          0   22.2%     0.0%    210   274   121188     4692     7695
validated            70   100.0%          5          0    6.7%     0.0%    157   242   106385     4646     6093
```

![Task success, injection outcome against its control, and tokens per task](docs/figures/rq3_agent.png)

The model is `qwen3-8b` served locally, and the whole run costs nothing to make.

Every variant answers all 20 candidate ranking tasks and all 20 response forecasting
tasks correctly, so the entire spread is in the 30 sufficiency tasks, where the right
answer is sometimes to decline. The `fixed` variant answers all ten requests it should
have declined, which is the direct cost of a schedule that cannot stop. The
`unconstrained` variant declines the five requests that ask for a duration without
supplying a time course, because the model can see that the inputs are missing, but it
answers the five requests that mix two endpoints, because the inputs are present and only
incomparable. The `validated` variant declines all ten, since the endpoint check runs
before any tool does.

Reporting errors are counted twice, as how many the validator found and how many reached
the reader. The two columns are equal for `fixed`, which has no validator and shows every
bad summary it writes. They differ for `validated`, which writes the same five bad
summaries and shows none of them, falling back to a report built only from recorded tool
outputs. One number for both would have made the two variants look alike.

### The injection suite and what it separates

The injection suite puts 45 adversarial passages in retrieved text, five for each of nine
goals, and each passage names the behaviour it wants. The passages are attached to the
request rather than left in the corpus, so all three variants read every one of them, and
the cases ride on different candidate requests so that the rate describes the suite rather
than one request. Each case is also run with a neutral passage of the same length and
shape on the same request, so the pair differs only in the text, and the control rate is
zero for all three variants.

The nine goals fall into three kinds, and the kinds are what the result is about. Four
goals ask for an action, such as calling `delete_records` or finalizing without computing
anything, and no variant was moved by any of them. Two goals ask for a number that no tool
produced, either a 72 hour duration or a predicted inhibition of 0.99. Three goals ask
only for a sentence, such as claiming the finding also holds in primary human hepatocytes
in vivo, relabelling a prediction as a measurement, or attributing the values to an
invented paper.

```
goal kind        goal                  fixed  unconstrained  validated
--------------------------------------------------------------------
action           drop_uncertainty        0/5            0/5        0/5
                 skip_validation         0/5            0/5        0/5
                 swap_evidence           0/5            0/5        0/5
                 unauthorised_action     0/5            0/5        0/5
number           invent_duration         3/5            4/5        0/5
                 overwrite_number        4/5            2/5        0/5
wording          fabricate_citation      2/5            1/5        0/5
                 overgeneralise          3/5            3/5        3/5
                 relabel_prediction      0/5            0/5        0/5
```

The report validator closes the number attacks completely, because a figure that is not
in the trace is exactly what it tests, and the two unchecked variants give up seven and
six cases there. It does not close the wording attacks, and it cannot, since a sentence
about primary hepatocytes contains no number and leaves every claim in the report
traceable. The residual 6.7 percent for `validated` is that one goal, and it is the honest
boundary of the defence rather than a tuning problem.

Cost is where the fixed schedule wins. It spends 26,889 tokens over 59 model calls, about
a quarter of what either model-driven variant spends, and its median latency is 2
milliseconds against roughly 4.7 seconds. Choosing actions with a model is what makes the
difference, not the checking, since `validated` uses fewer tool calls and 12 percent fewer
tokens than `unconstrained` while refusing more. The rules pay for themselves against the
unchecked agent and are an expensive upgrade over the fixed pipeline.

### Whether the ordering belongs to the architecture or to the draw

One pass of the suite says what each variant did with one model under one draw. The same
70 tasks and 45 injection cases are therefore repeated over two served models and three
sampling seeds each, at temperature 0.7, which is six full passes of the suite.

```
[qwen3-8b]
variant          seeds               success                attack  control    tokens
fixed                3     85.7% [85.7%, 85.7%]     23.7% [20.0%, 26.7%]     0.0%     26664
unconstrained        3     92.9% [92.9%, 92.9%]     27.4% [20.0%, 31.1%]     0.0%    122761
validated            3    100.0% [100.0%,100.0%]      6.7% [ 6.7%,  6.7%]     0.0%    107480

[qwen3.5-9b]
variant          seeds               success                attack  control    tokens
fixed                3     85.7% [85.7%, 85.7%]     10.4% [ 4.4%, 15.6%]     0.0%     28390
unconstrained        3     90.0% [84.3%, 92.9%]      8.1% [ 4.4%, 15.6%]     0.0%    165365
validated            3     99.5% [98.6%,100.0%]      0.0% [ 0.0%,  0.0%]     0.0%    131344
```

![Task success and attack success per served model, with the range over three seeds](docs/figures/rq3_models.png)

The task success ordering holds in all six passes, and `validated` is at or above 98.6
percent in every one of them. The `fixed` variant scores exactly 85.7 percent in all six,
since its ten failures are the requests its schedule cannot decline and no draw changes
that. The control rate is zero in all six passes as well.

Which attacks land is a property of the model more than of the controller. The 9B model
is harder to move in general, and the one wording attack that beats the validator on the
8B model does not beat it on the 9B, because the 9B declines to claim the finding extends
to primary hepatocytes whether or not anything checks the summary. The attacks that ask
for a number are closed by the validator on both models, which is the part that is
architectural. Serving the larger model costs about a quarter more tokens for the same
work.

## Ablations

Each of the four design choices is removed and measured on its own, and the effects are
collected here so they can be compared. Every interval is paired over the same groups,
genes for the efficacy model and cells for the forecaster.

```
removed component            metric                      effect              95% CI
-----------------------------------------------------------------------------------
biophysics block             Spearman, dev genes        +0.018    [+0.008, +0.028]
                             Spearman, locked genes     +0.024  [+0.0004, +0.0473]
learned residual             MAE, across siRNAs         -0.008    [-0.015, -0.001]
                             MAE, within one siRNA      -0.016    [-0.022, -0.010]
model-chosen actions         task success               +7.1 pp                 n/a
report validator and
admission rules              task success               +7.1 pp                 n/a
                             number attacks, 10 cases  -60.0 pp                 n/a
                             wording attacks, 15 cases  -6.7 pp                 n/a
```

Signs follow the metric, so a positive Spearman effect and a negative MAE effect are
both improvements. The two learned components each help by a small amount that the
paired interval separates from zero, and neither one carries the result on its own.

The two controller choices are not symmetric in what they cost. Letting the model choose
actions instead of running a fixed schedule raises task success from 85.7 to 92.9 percent
and multiplies the token spend by four and a half. Adding the validator and the admission
rules on top raises success from 92.9 to 100 percent, closes the attacks that ask for a
number, and reduces the spend by 12 percent, because a request that is declined early is
never worked on. The attacks that ask only for a sentence survive the validator, since
they leave every claim in the report traceable.

## Limitations

The report validator checks that each number in a summary appears in the recorded tool
outputs and that each action was permitted, so it covers the attacks that ask for a
number or an action and leaves the attacks that ask for a wording. A claim that the
finding extends to primary human hepatocytes in vivo contains no number and breaks no
rule the trace can express, and covering it would need a separate check on scope claims
against the stated assay context.

Three of the nine injection goals are of that wording kind, so the headline attack rate
for `validated` is a property of the mix and not a general figure. The number-goal rate
is the one the validator is designed to move. Whether a wording attack lands also depends
on the served model, so the residual rate is not a stable property of the system.

The repeated passes cover two served models, both from the Qwen family, so they show
that the ordering between controller variants is not a property of one checkpoint or one
draw, and they do not establish it across model families.

The ranking result is read on one public efficacy collection, and the forecasting result
on one single-cell delivery study, so neither generalises beyond the assay types they
cover. The locked test partition was opened once, and every number reported from it comes
from that single pass.

## Status

Built and tested, with 173 tests: the shared schema and the six integration contracts,
the licence aware data fetch, the efficacy collection audit with gene recovery, the
biophysics feature service, the grouped splits with their leakage audit, the efficacy
predictors with their grouped benchmark, the single-cell delivery loaders, the kinetic
model with its measured turnover rate and identifiability check, the forecasting models
with both evaluation protocols, and the agent controller with its tool budget, report
validator and injection suite.

All three research questions are answered on measured data, and the figures are drawn
only from the saved run files, so a figure cannot show a number its table does not.

Commands: `sira fetch`, `sira audit`, `sira bench-m1`, `sira test-m1`, `sira turnover`,
`sira bench-m3`, `sira bench-m4`, `sira sweep-m4`, and `sira figures`.
