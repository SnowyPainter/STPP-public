# STPP Count-Failure Reproducibility Repository

This repository contains the code and retained experiment outputs for
**"The right counts for the wrong histories: A failure mode of spatio-temporal
point-process generators"** ([ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0950705126021027)).

The research studies a failure mode in spatio-temporal point-process (STPP)
generators: models may match marginal event counts while failing to respond to
the history that produced those counts. It separates marginal count accuracy
from history-conditioned forecasts and evaluates the gap across synthetic and
real-world event data.

## Main findings

- Marginal count calibration alone does not establish conditional correctness.
- Forecast quality should be evaluated against the same histories, rather than
  by pooling histories or using incompatible count semantics.
- Wrong history-conditioned counts can still lead to plausible aggregate counts
  and can affect downstream decisions such as capacity planning and alarms.
- The repository includes controlled history-pairing interventions and
  fair-history CRPS analyses to detect these failures.

## Acknowledgment

During the early stages of this project, model implementations from
[SEAHORSE: A Unified Benchmarking Framework for Spatiotemporal Event Modeling](https://arxiv.org/abs/2607.01022)
were used to establish the initial benchmarking pipeline and explore
spatio-temporal point-process models.

The experiments reported in the published paper were conducted using
the respective official implementations of EventFlow, Point Set Diffusion
(PSD), and Detecting the Future (DEF).

SEAHORSE-derived model code remains in `models/`. Its provenance,
source license, and attribution information are documented in
[`models/SEAHORSE_PROVENANCE.md`](models/SEAHORSE_PROVENANCE.md),
[`models/LICENSE-SEAHORSE`](models/LICENSE-SEAHORSE), and
[`models/NOTICE-SEAHORSE`](models/NOTICE-SEAHORSE).

We thank the SEAHORSE authors for making their work publicly available.
