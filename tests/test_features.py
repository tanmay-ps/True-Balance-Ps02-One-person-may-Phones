"""Unit tests for Layer 4: 3-tier feature extractor & causal Poisson surprise."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detector.features import (  # noqa: E402
    FEATURE_COLUMNS,
    SENTINEL_DT_MINS,
    extract_feature_bundle,
    extract_features,
)
from detector.graph import build_application_graph  # noqa: E402


def _make_row(
    app_id: str,
    ts: datetime,
    *,
    amount: float = 5000.0,
    channel: str = "android",
    pin: str = "781001",
    branch: str = "SBIN0001234",
    session: str = "",
    dev: str = "",
    sim: str = "",
    acct: str = "",
    person: str = "",
    max_name_sim: float = 0.0,
) -> dict[str, object]:
    return {
        "application_id": app_id,
        "ts": ts.isoformat(),
        "amount": amount,
        "channel": channel,
        "pin_code": pin,
        "ifsc": branch,
        "res_branch_id": branch,
        "res_session_id": session,
        "res_device_id": dev,
        "res_sim_id": sim,
        "res_account_id": acct,
        "res_person_id": person,
        "er_max_name_sim": max_name_sim,
        "er_branch_15m_count": 0,
        "er_branch_60m_count": 0,
        "er_pin_15m_count": 0,
        "er_pin_60m_count": 0,
    }


class TestFeatureExtractor(unittest.TestCase):
    def test_poisson_cold_start_k0_k1_and_busy_vs_quiet_burst(self) -> None:
        t0 = datetime(2026, 9, 1, 0, 0, 0)
        rows = []
        # Day 1 cold start: k=0 then k=1 on brand new branch should NOT spike wildly.
        rows.append(_make_row("CS0", t0, branch="HDFC0000001", pin="110001", dev="d_cs0", sim="s_cs0", acct="a_cs0", person="p_cs0"))
        rows.append(_make_row("CS1", t0 + timedelta(minutes=5), branch="HDFC0000001", pin="110001", dev="d_cs1", sim="s_cs1", acct="a_cs1", person="p_cs1"))

        # Build 40 days of steady traffic on BUSY branch + background noise across other branches.
        idx = 0
        for day in range(1, 41):
            base = t0 + timedelta(days=day, hours=10)
            for j in range(3):
                rows.append(
                    _make_row(
                        f"BUSY_BG_{idx}",
                        base + timedelta(hours=j * 2),
                        branch="SBIN000BUSY",
                        pin="400001",
                        dev=f"d_bb{idx}",
                        sim=f"s_bb{idx}",
                        acct=f"a_bb{idx}",
                        person=f"p_bb{idx}",
                    )
                )
                idx += 1
            for k in range(2):
                rows.append(
                    _make_row(
                        f"NOISE_{idx}",
                        base + timedelta(minutes=k * 30),
                        branch=f"ICIC00{day:02d}{k:03d}",
                        pin=f"50{day:02d}0{k}",
                        dev=f"d_n{idx}",
                        sim=f"s_n{idx}",
                        acct=f"a_n{idx}",
                        person=f"p_n{idx}",
                    )
                )
                idx += 1

        # On day 41, inject identical sudden 3-prior-row burst (k=3 on 4th row) into BUSY vs QUIET.
        burst_ts = t0 + timedelta(days=41, hours=2)
        for m in range(4):
            rows.append(
                _make_row(
                    f"BUSY_BURST_{m}",
                    burst_ts + timedelta(minutes=m * 4),
                    branch="SBIN000BUSY",
                    pin="400001",
                    amount=25000.0,
                    dev=f"d_bxb{m}",
                    sim=f"s_bxb{m}",
                    acct=f"a_bxb{m}",
                    person=f"p_bxb{m}",
                )
            )
            rows.append(
                _make_row(
                    f"QUIET_BURST_{m}",
                    burst_ts + timedelta(minutes=m * 4),
                    branch="PUNB00QUIET",
                    pin="799001",
                    amount=25000.0,
                    dev=f"d_bxq{m}",
                    sim=f"s_bxq{m}",
                    acct=f"a_bxq{m}",
                    person=f"p_bxq{m}",
                )
            )

        g_res = build_application_graph(rows)
        bundle = extract_feature_bundle(rows, g_res.pruned_graph)
        df = bundle.features

        self.assertEqual(tuple(df.columns), FEATURE_COLUMNS)
        self.assertTrue(np.all(np.isfinite(df.to_numpy())))
        # k=0 gives exactly 0.0 surprise.
        self.assertEqual(df.loc["CS0", "branch_poisson_surprise_30m"], 0.0)
        self.assertEqual(df.loc["CS0", "pin_poisson_surprise_30m"], 0.0)
        # k=1 cold start stays modest (< 1.5).
        self.assertLess(df.loc["CS1", "branch_poisson_surprise_30m"], 1.5)
        # Quiet branch burst scores strictly higher surprise than busy branch burst.
        s_busy = df.loc["BUSY_BURST_3", "branch_poisson_surprise_30m"]
        s_quiet = df.loc["QUIET_BURST_3", "branch_poisson_surprise_30m"]
        self.assertGreater(s_quiet, s_busy)
        self.assertEqual(df.loc["QUIET_BURST_3", "branch_30m_same_amt_count"], 3.0)
        self.assertEqual(df.loc["QUIET_BURST_3", "pin_ifsc_30m_count"], 3.0)
        self.assertEqual(df.loc["QUIET_BURST_3", "is_odd_hour"], 1.0)
        self.assertEqual(df.loc["QUIET_BURST_3", "is_round_amount"], 1.0)

    def test_blank_ids_never_merge_and_isolated_defaults(self) -> None:
        t0 = datetime(2026, 9, 1, 10, 0, 0)
        rows = [
            _make_row("BLK1", t0, dev="", sim="", acct="", person="", branch="", pin=""),
            _make_row("BLK2", t0 + timedelta(minutes=2), dev="", sim="", acct="", person="", branch="", pin=""),
        ]
        g_res = build_application_graph(rows)
        df = extract_features(rows, g_res.pruned_graph)
        self.assertTrue(np.all(np.isfinite(df.to_numpy())))
        for col in (
            "device_app_count",
            "device_distinct_persons",
            "sim_app_count",
            "sim_distinct_pins",
            "account_app_count",
            "person_app_count",
            "node_degree",
            "node_2hop_count",
            "comp_edge_type_count",
            "comp_same_branch_ratio",
            "comp_same_pin_ratio",
            "comp_2hop_density",
            "is_in_pruned_hairball",
        ):
            self.assertEqual(df.loc["BLK1", col], 0.0)
            self.assertEqual(df.loc["BLK2", col], 0.0)
        self.assertEqual(df.loc["BLK1", "comp_size"], 1.0)
        self.assertEqual(df.loc["BLK1", "comp_min_dt_mins"], SENTINEL_DT_MINS)
        self.assertEqual(df.loc["BLK1", "comp_median_dt_mins"], SENTINEL_DT_MINS)
        self.assertEqual(df.loc["BLK1", "node_min_edge_dt_mins"], SENTINEL_DT_MINS)


if __name__ == "__main__":
    unittest.main()
