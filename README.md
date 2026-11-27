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

## Status

Built and tested: the shared schema and the six integration contracts, the licence aware
data fetch, and the efficacy collection audit with gene recovery.

Next: the biophysics feature service, the grouped splits and the efficacy predictor, the
forecasting module, and the agent controller.
