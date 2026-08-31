# Digital Twins as Synthetic Control Arms
### Does a Model Trained on One Population Correctly Predict a Different Population's Real Outcomes? A Credibility Test on Real Censored Survival Data

**Author:** Ahmed Fawaz &nbsp;|&nbsp; Port Said University &nbsp;|&nbsp; github.com/ahmedfawaz879

---

## Abstract

**The idea, and the honest limit of what this notebook can test.**
Digital twins as synthetic control arms (device-repurposing review, Sec.
20, citing Unlearn.AI's 2026 methodology) predict what a specific
enrolled trial patient would likely have experienced under standard
care — a personalized counterfactual, generated from a model trained on
a reference population, standing in for part of a real control arm. The
appeal for device- and drug-repurposing evidence is obvious: fewer real
patients need to be recruited into a comparator arm at all.

**But a counterfactual, by definition, is never directly observable** —
you cannot check "what this exact patient would have experienced under
the arm they weren't in" against ground truth, because that ground truth
doesn't exist. What *is* checkable, with real data, is the assumption
the whole method depends on: **does a model trained on one population's
covariate→outcome relationship correctly predict a genuinely different,
held-out population's *real, observed* aggregate outcomes?** If it
doesn't, the synthetic-control substitution is not trustworthy for that
population, full stop — this is the actual credibility question, and
it's exactly the ASME V&V-style verification/validation split the review
applies to in-silico trials in Section 19, applied here to a digital
twin instead of a physics-based device model.

**Data — real, no credentialing.** SUPPORT2 (Knaus et al., 1995) — 9,105
critically ill patients across 5 US academic medical centers, real
right-censored survival outcomes, freely available via the UCI Machine
Learning Repository (`ucimlrepo`, no account, no DUA).

**Design.** SUPPORT2 is **observational, not a randomized trial** — this
notebook does not pretend otherwise, and draws no causal treatment-effect
conclusion from it. Two real, clinically distinct subgroups (full-code
vs. DNR-order patients — an actual, extensively studied comparison in
the original SUPPORT literature, driven by real clinical decisions, not
randomization) serve as two genuinely different populations. For each:
split into a reference set (trains the digital twin) and a held-out set
(never seen in training). Generate synthetic per-patient survival
predictions for the held-out set from baseline covariates alone, and
check them against the held-out set's real outcomes — **once within the
same population** (the sanity check a synthetic-control method must
pass), and **once across populations** (train on one, predict the
other's held-out set) — the actual stress test.

**The complexity gradient, once more.** Tier A: Cox Proportional Hazards
(the field's standard, interpretable). Tier B: a small discrete-time
neural survival model in the DeepHit family — the same survival-modeling
approach used in the companion ICU thesis this portfolio builds on.

## Key Finding

Within-population calibration (Experiment 1: Full-Code reference →
Full-Code holdout) placed the mean predicted survival inside the real
Kaplan-Meier 95% CI at **1 of 8** checkpoint/tier combinations (Tier A:
CoxPH 1/4; Tier B: DeepHit-style 0/4). Cross-population calibration
(Experiment 2: DNR reference → Full-Code holdout — the actual
digital-twin-as-synthetic-control scenario) placed it inside the CI at
**0 of 8** combinations.

Coverage does not improve from Experiment 1 to Experiment 2 (if
anything, it's already poor within-population) — see
[`reports/CREDIBILITY_ASSESSMENT.md`](reports/CREDIBILITY_ASSESSMENT.md)
for the full verification/validation write-up and
[`src/data/README_DATA_ACCESS.md`](src/data/README_DATA_ACCESS.md) for
how to reproduce this by re-running `run_experiment.py`.

> **Note:** these numbers come from the run archived alongside the
> source notebook (`results (5).zip` → `digital_twin_calibration.csv`),
> which predates `src/models/tier_a_coxph.py`'s current implementation
> (see Known Issues below) and has not been independently re-verified
> against it. Re-run `run_experiment.py` followed by
> `reports/generate_credibility_assessment.py` to regenerate this
> section from a fresh run.

## Known Issues (flagged during extraction)

This repository is a pure extraction/scaffolding pass from the source
notebook. Two genuine bugs in the notebook were found; the second is
**deliberately left as documentation of the mismatch, not fixed**:

1. **`fit_coxph` was never defined in the source notebook**, despite
   being called in the calibration experiments and referenced by name in
   the docstring of `coxph_predict_survival_at` (a real, verbatim-extracted
   notebook function). The repo owner supplied a standalone implementation
   after the fact — `src/models/tier_a_coxph.py::fit_coxph` — which fits
   CoxPH on `StandardScaler`-transformed reference features (paired with
   its own `predict_survival_at`/`predict_risk`), rather than the raw,
   median-imputed-only features the notebook's own `coxph_predict_survival_at`
   expected. Since that extracted function is no longer part of the active
   pipeline (superseded end-to-end by the new `predict_survival_at`), it
   was removed from `tier_a_coxph.py` to avoid two incompatible CoxPH
   prediction paths coexisting in the same module; the archived numbers
   above predate this change.
2. **The documented data-access path is never implemented.** Sec. 2 of
   the notebook says `fetch_ucirepo(id=880)` is the primary,
   no-credentialing loading method — but the actual code only implements
   a Kaggle-directory loader. See
   [`src/data/README_DATA_ACCESS.md`](src/data/README_DATA_ACCESS.md).

## Repository layout

See the source notebook's "Production Repository Blueprint" cell for the
target layout this repository follows. `run_experiment.py` at the repo
root is the pipeline entry point (not named in the blueprint, but
required to make Sec. 8's experiment loops and Sec. 9's report
generation actually runnable as a package rather than notebook cells).

## Limitations, Ethics, and Scope

- **Not a causal claim, anywhere in this notebook.** SUPPORT2 is
  observational; DNR status is confounded with illness severity by
  construction (sicker patients are more likely to have a DNR order).
  Nothing here estimates a treatment effect — only whether a model's
  predictions match real outcomes.
- **A counterfactual is fundamentally unverifiable** (Abstract) — this
  notebook does not attempt to validate "what a specific patient would
  have experienced under the other arm," only the checkable proxy: does
  a model trained on one population predict a different population's
  real, observed, aggregate outcomes correctly.
- **Median imputation, not SUPPORT's own published normal-value table**
  (Sec. 3) — a stated simplification from the original study's specific
  imputation convention.
- **Coarse time discretization** (Tier B, `n_time_bins=20`) trades
  resolution for a simpler, more stable discrete-time likelihood — a
  finer-grained or fully continuous-time neural survival model (e.g.
  DeepSurv, a proper multi-risk DeepHit) would be a natural extension.
- **Single dataset, single observational cohort standing in for "the
  digital-twin transfer question" in general** — SUPPORT2's five centers
  give some real heterogeneity, but this cannot separate "digital twins
  transfer poorly across populations in general" from "this particular
  DNR/Full-Code split in this particular cohort is unusually different."

## References

1. Knaus WA, Harrell FE, Lynn J, et al. The SUPPORT prognostic model: objective estimates of survival for seriously ill hospitalized adults. Ann Intern Med. 1995;122(3):191-203.
2. Bertolini D, Fuller F, Smith AM, Walsh JR, Zhuang R. Digital Twins as Synthetic Controls in Single-Arm Trials. Unlearn.AI. arXiv:2605.12832, 2026.
3. [Device repurposing literature review, Sections 19-20 — in-silico trial credibility frameworks and digital-twin synthetic controls referenced throughout this notebook.]
4. Lee C, Zame W, Yoon J, van der Schaar M. DeepHit: a deep learning approach to survival analysis with competing risks. AAAI 2018.
5. Katzman JL, Shaham U, Cloninger A, Bates J, Jiang T, Kluger Y. DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. BMC Med Res Methodol. 2018;18:24.
6. Harrell FE, Califf RM, Pryor DB, Lee KL, Rosati RA. Evaluating the yield of medical tests. JAMA. 1982;247(18):2543-2546. (concordance index)
