"""Run Experiment 1 (same-population sanity check) and Experiment 2
(cross-population stress test), and persist calibration + concordance
results to results/tables/ and results/figures/ on every run.

This ties together the modules extracted from the source notebook's
Sec. 8 (cell 16: calibration experiments) and the discrimination loop
in Sec. 7 (cell 17: C-index). See reports/CREDIBILITY_ASSESSMENT.md
for the verification/validation write-up these numbers feed into.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import CFG, SEED
from src.data.support2_loader import SUPPORT2_FEATURES, SUPPORT2_KAGGLE_DIR, load_support2_kaggle
from src.data.cohort_splits import fit_and_transform_features, make_reference_holdout_split, split_by_arm
from src.models.tier_a_coxph import fit_coxph, predict_survival_at
from src.models.tier_b_deephit_style import deephit_predict_survival_at, make_time_bins, train_discrete_time_model
from src.evaluation.survival_calibration import calibration_report
from src.evaluation.concordance import compute_concordance_index_pair

RESULTS_DIR = Path(__file__).parent / "results"


def main() -> None:
    support2 = load_support2_kaggle(SUPPORT2_KAGGLE_DIR)
    full_code, dnr = split_by_arm(support2)

    fc_ref, fc_holdout = make_reference_holdout_split(full_code, CFG.test_size, SEED)
    dnr_ref, dnr_holdout = make_reference_holdout_split(dnr, CFG.test_size, SEED)

    results_all = []

    # ---- Experiment 1: same-population (Full-Code trained on itself) ----
    ref_X_fc, [holdout_X_fc], scaler_fc, medians_fc = fit_and_transform_features(fc_ref, fc_holdout)
    cph_fc, cph_scaler_fc, cph_medians_fc = fit_coxph(fc_ref, SUPPORT2_FEATURES)
    bin_edges_fc = make_time_bins(fc_ref["duration"].values, CFG.n_time_bins)
    dh_fc = train_discrete_time_model(ref_X_fc, fc_ref["duration"].values, fc_ref["event"].values, bin_edges_fc, CFG)

    pred_cph_exp1 = predict_survival_at(cph_fc, fc_holdout, SUPPORT2_FEATURES, cph_scaler_fc, cph_medians_fc, CFG.checkpoints)
    pred_dh_exp1 = deephit_predict_survival_at(dh_fc, holdout_X_fc, bin_edges_fc, CFG.checkpoints)

    for name, preds in [("Tier A: CoxPH", pred_cph_exp1), ("Tier B: DeepHit-style", pred_dh_exp1)]:
        r = calibration_report(name, "Exp.1 same-population (FC ref -> FC holdout)", preds,
                                fc_holdout["duration"].values, fc_holdout["event"].values, CFG)
        results_all.append(r)

    # ---- Experiment 2: cross-population (DNR-trained twin predicts Full-Code holdout) ----
    ref_X_dnr, [fc_holdout_X_via_dnr_scaler], scaler_dnr, medians_dnr = fit_and_transform_features(dnr_ref, fc_holdout)
    cph_dnr, cph_scaler_dnr, cph_medians_dnr = fit_coxph(dnr_ref, SUPPORT2_FEATURES)
    bin_edges_dnr = make_time_bins(dnr_ref["duration"].values, CFG.n_time_bins)
    dh_dnr = train_discrete_time_model(ref_X_dnr, dnr_ref["duration"].values, dnr_ref["event"].values, bin_edges_dnr, CFG)

    pred_cph_exp2 = predict_survival_at(cph_dnr, fc_holdout, SUPPORT2_FEATURES, cph_scaler_dnr, cph_medians_dnr, CFG.checkpoints)
    pred_dh_exp2 = deephit_predict_survival_at(dh_dnr, fc_holdout_X_via_dnr_scaler, bin_edges_dnr, CFG.checkpoints)

    for name, preds in [("Tier A: CoxPH", pred_cph_exp2), ("Tier B: DeepHit-style", pred_dh_exp2)]:
        r = calibration_report(name, "Exp.2 cross-population (DNR ref -> FC holdout)", preds,
                                fc_holdout["duration"].values, fc_holdout["event"].values, CFG)
        results_all.append(r)

    calibration_results = pd.concat(results_all, ignore_index=True)

    RESULTS_DIR.joinpath("tables").mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.joinpath("figures").mkdir(parents=True, exist_ok=True)
    calibration_results.to_csv(RESULTS_DIR / "tables" / "digital_twin_calibration.csv", index=False)

    # ---- Discrimination (Harrell's C-index) for both experiments ----
    c_index_rows = []
    for exp_name, cph, dh, X, bin_edges, cph_scaler, cph_medians in [
        ("Exp.1 same-population", cph_fc, dh_fc, holdout_X_fc, bin_edges_fc, cph_scaler_fc, cph_medians_fc),
        ("Exp.2 cross-population", cph_dnr, dh_dnr, fc_holdout_X_via_dnr_scaler, bin_edges_dnr, cph_scaler_dnr, cph_medians_dnr),
    ]:
        c_cph, c_dh = compute_concordance_index_pair(
            cph, dh, X, bin_edges, cph_scaler, cph_medians, fc_holdout, SUPPORT2_FEATURES,
        )
        c_index_rows.append({
            "experiment": exp_name,
            "Tier A: CoxPH": c_cph,
            "Tier B: DeepHit-style": c_dh,
        })
    c_index_results = pd.DataFrame(c_index_rows)
    c_index_results.to_csv(RESULTS_DIR / "tables" / "digital_twin_concordance.csv", index=False)

    # ---- Figure: predicted vs. real Kaplan-Meier ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, exp_name in zip(axes, calibration_results["target"].unique()):
        sub = calibration_results[calibration_results["target"] == exp_name]
        for model_name, group in sub.groupby("model"):
            ax.errorbar(group["checkpoint_days"], group["real_km_survival"],
                         yerr=[group["real_km_survival"] - group["real_km_ci_lo"],
                               group["real_km_ci_hi"] - group["real_km_survival"]],
                         fmt="-", capsize=4, color="black", label="Real KM (95% CI)" if model_name == sub["model"].iloc[0] else None)
            ax.plot(group["checkpoint_days"], group["mean_predicted_survival"], "o--", label=f"{model_name} prediction")
        ax.set_title(exp_name.split("(")[0].strip(), fontsize=10)
        ax.set_xlabel("Days")
    axes[0].set_ylabel("Survival probability")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.suptitle("Predicted (digital twin) vs. real Kaplan-Meier survival: same- vs. cross-population")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "figures" / "digital_twin_calibration.png", dpi=150, bbox_inches="tight")

    print(calibration_results)
    print(c_index_results)


if __name__ == "__main__":
    main()
