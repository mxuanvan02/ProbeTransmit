"""Lightweight pytest smoke tests for the ProbeTransmit public release."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path_entry in (ROOT / "src", ROOT / "scripts", ROOT):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from new_algorithm import CorrVoUProbe  # noqa: E402
from probe_transmit.channel import CHANNELS  # noqa: E402
from probe_transmit.forecast import AR1Model  # noqa: E402
from probe_transmit.policies import DebtAwarePayload, TwoStagePolicy, build  # noqa: E402
from probe_transmit.simulator import run_window  # noqa: E402
from scripts.verify.probe_transmit_verify import make_panel  # noqa: E402


EXPECTED_SUMMARY_CSVS = [
    "exp1_cross_dataset_summary.csv",
    "exp1_intel_danger_ablation.csv",
    "exp1_intel_exogenous_excursion_summary.csv",
    "exp1_intel_sota_summary.csv",
    "exp1_singlethread_runtime.csv",
    "exp2_scalability_summary.csv",
    "exp2_sensitivity_summary.csv",
    "exp3a_intel_connectivity_summary.csv",
    "exp3b_correlated_fading_summary.csv",
    "exp4_volatile_summary.csv",
    "exp5_energy_pareto.csv",
    "theory_debt_intel.csv",
    "theory_debt_prop3.csv",
    "theory_debt_theorem2.csv",
    "theory_two_stage_bridge.csv",
]


def test_canonical_accumulating_smoke() -> None:
    """Verify baseline two-stage scheduler runs with grace-period accumulating debt."""
    data = make_panel()
    ar = AR1Model.fit(data[:80])
    policy = build("active", V=1.0, mode="balanced")
    result = run_window(
        data=data,
        ar=ar,
        channel=CHANNELS["burst"],
        policy=policy,
        start=80,
        horizon=60,
        seed=11,
        b_probe=3,
        b_payload=3,
        metadata_noise=0.05,
        metadata_loss=0.0,
        debt_mode="accumulating",
        grace_mult=2.0,
    )
    assert np.isfinite(result["loss_mean"])
    assert np.isfinite(result["rmse_mean"])
    assert 0.0 <= result["payload_fairness_jain"] <= 1.0
    assert result["debt_mode"] == "accumulating"


def test_caw_vou_ecdf_grace_smoke() -> None:
    """Verify canonical CAW-VoU (pre-sorted ECDF + grace accumulating debt) runs cleanly."""
    data = make_panel()
    train = data[:80]
    ar = AR1Model.fit(train)
    ar.set_empirical_residuals(train[1:] - (train[:-1] * ar.alpha + ar.beta))
    policy = TwoStagePolicy(
        "CAW-VoU",
        CorrVoUProbe(
            corr=None,
            lambda_safety=6.0,
            w_debt=0.05,
            metadata_noise_std=0.25,
            use_correlation_credit=False,
        ),
        DebtAwarePayload(V=1.0, w_debt=1.0),
    )
    result = run_window(
        data=data,
        ar=ar,
        channel=CHANNELS["severe_burst"],
        policy=policy,
        start=80,
        horizon=60,
        seed=17,
        b_probe=3,
        b_payload=3,
        metadata_noise=0.25,
        metadata_loss=0.0,
        debt_mode="accumulating",
        grace_mult=2.0,
    )
    assert np.isfinite(result["loss_mean"])
    assert np.isfinite(result["rmse_mean"])
    assert 0.0 <= result["payload_fairness_jain"] <= 1.0
    assert result["debt_mode"] == "accumulating"


def test_processed_summary_tables_present() -> None:
    """Verify all processed summary CSV tables cited by the manuscript exist."""
    docs_dir = ROOT / "docs"
    for filename in EXPECTED_SUMMARY_CSVS:
        csv_path = docs_dir / filename
        assert csv_path.is_file(), f"Missing summary table: {csv_path}"
        assert csv_path.stat().st_size > 0, f"Empty summary table: {csv_path}"
