"""Unit tests for Layer 3: weighted application graph & anti-hairball pruning."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detector.graph import build_application_graph  # noqa: E402


def _make_er_row(
    app_id: str,
    ts: datetime,
    *,
    dev: str = "",
    sim: str = "",
    acct: str = "",
    person: str = "",
    pin: str = "781001",
    ifsc: str = "SBIN0001234",
    branch: str = "SBIN0001234",
    session: str = "sess:1",
) -> dict[str, object]:
    return {
        "application_id": app_id,
        "ts": ts.isoformat(),
        "res_device_id": dev,
        "res_sim_id": sim,
        "res_account_id": acct,
        "res_person_id": person,
        "pin_code": pin,
        "ifsc": ifsc,
        "res_branch_id": branch,
        "res_session_id": session,
    }


class TestApplicationGraph(unittest.TestCase):
    def test_typed_weights_decay_and_reinforcement(self) -> None:
        t0 = datetime(2026, 9, 1, 10, 0, 0)
        rows = [
            # Device pair 10 days apart -> 0.9
            _make_er_row("A1", t0, dev="dev:d1", sim="sim:s1", acct="acct:a1", person="per:p1"),
            _make_er_row("A2", t0 + timedelta(days=10), dev="dev:d1", sim="sim:s2", acct="acct:a2", person="per:p2"),
            # Device pair 35 days apart (single anchor) -> 0.4
            _make_er_row("B1", t0, dev="dev:d2", sim="sim:s3", acct="acct:a3", person="per:p3"),
            _make_er_row("B2", t0 + timedelta(days=35), dev="dev:d2", sim="sim:s4", acct="acct:a4", person="per:p4"),
            # Device + SIM reinforced pair 35 days apart -> exempt from decay (< 0.9 blocked)
            _make_er_row("C1", t0, dev="dev:d3", sim="sim:sr", acct="acct:a5", person="per:p5"),
            _make_er_row("C2", t0 + timedelta(days=35), dev="dev:d3", sim="sim:sr", acct="acct:a6", person="per:p6"),
            # Account pair 60 days apart -> 1.0
            _make_er_row("D1", t0, dev="dev:d4", sim="sim:s7", acct="acct:ashared", person="per:p7"),
            _make_er_row("D2", t0 + timedelta(days=60), dev="dev:d5", sim="sim:s8", acct="acct:ashared", person="per:p8"),
        ]
        res = build_application_graph(rows)
        g = res.pruned_graph
        self.assertAlmostEqual(g["A1"]["A2"]["weight"], 0.9, places=6)
        self.assertFalse(g["A1"]["A2"]["reinforced"])
        self.assertAlmostEqual(g["B1"]["B2"]["weight"], 0.4, places=6)
        self.assertFalse(g["B1"]["B2"]["reinforced"])
        self.assertAlmostEqual(g["C1"]["C2"]["weight"], 0.9, places=6)
        self.assertTrue(g["C1"]["C2"]["reinforced"])
        self.assertEqual(g["C1"]["C2"]["num_anchor_types"], 2)
        self.assertAlmostEqual(g["D1"]["D2"]["weight"], 1.0, places=6)

    def test_soft_fields_never_create_edges(self) -> None:
        t0 = datetime(2026, 9, 1, 10, 0, 0)
        rows = [
            _make_er_row(
                f"S{i}",
                t0 + timedelta(minutes=i),
                dev=f"dev:u{i}",
                sim=f"sim:u{i}",
                acct=f"acct:u{i}",
                person=f"per:u{i}",
                pin="781001",
                ifsc="SBIN0001234",
                branch="SBIN0001234",
                session="sess:shared",
            )
            for i in range(6)
        ]
        res = build_application_graph(rows)
        self.assertEqual(res.raw_graph.number_of_edges(), 0)
        self.assertEqual(res.pruned_graph.number_of_edges(), 0)
        self.assertEqual(res.candidate_clusters, {})

    def test_relay_chain_of_length_6_remains_intact(self) -> None:
        t0 = datetime(2026, 9, 1, 10, 0, 0)
        rows = [
            _make_er_row("R0", t0, dev="dev:1", sim="sim:a", acct="acct:0", person="per:0"),
            _make_er_row("R1", t0 + timedelta(minutes=10), dev="dev:1", sim="sim:b", acct="acct:1", person="per:1"),
            _make_er_row("R2", t0 + timedelta(minutes=20), dev="dev:2", sim="sim:b", acct="acct:2", person="per:2"),
            _make_er_row("R3", t0 + timedelta(minutes=30), dev="dev:3", sim="sim:c", acct="acct:2", person="per:3"),
            _make_er_row("R4", t0 + timedelta(minutes=40), dev="dev:4", sim="sim:d", acct="acct:4", person="per:3"),
            _make_er_row("R5", t0 + timedelta(minutes=50), dev="dev:4", sim="sim:e", acct="acct:5", person="per:5"),
        ]
        res = build_application_graph(rows)
        self.assertEqual(len(res.clusters_by_id), 1)
        cluster_members = next(iter(res.clusters_by_id.values()))
        self.assertEqual(cluster_members, ["R0", "R1", "R2", "R3", "R4", "R5"])
        self.assertEqual(res.pruned_edges_log, [])

    def test_hairball_18_splits_via_tarjan_weak_bridge(self) -> None:
        t0 = datetime(2026, 9, 1, 10, 0, 0)
        rows = []
        # Clique 1: 9 nodes on acct:c1 at day 0 (plus bridge node sharing dev:bridge)
        for i in range(9):
            rows.append(
                _make_er_row(
                    f"C1_{i}",
                    t0 + timedelta(minutes=i),
                    dev="dev:bridge" if i == 8 else f"dev:c1_{i}",
                    sim=f"sim:c1_{i}",
                    acct="acct:c1",
                    person=f"per:c1_{i}",
                )
            )
        # Clique 2: 9 nodes on acct:c2 at day 40 (single old >30d device bridge)
        t2 = t0 + timedelta(days=40)
        for i in range(9):
            rows.append(
                _make_er_row(
                    f"C2_{i}",
                    t2 + timedelta(minutes=i),
                    dev="dev:bridge" if i == 0 else f"dev:c2_{i}",
                    sim=f"sim:c2_{i}",
                    acct="acct:c2",
                    person=f"per:c2_{i}",
                )
            )
        res = build_application_graph(rows)
        self.assertEqual(res.raw_graph.number_of_nodes(), 18)
        self.assertEqual(len(res.pruned_edges_log), 1)
        self.assertEqual(res.pruned_edges_log[0]["reason"], "weak_bridge_cut")
        self.assertEqual(len(res.clusters_by_id), 2)
        sizes = sorted(len(c) for c in res.clusters_by_id.values())
        self.assertEqual(sizes, [9, 9])
        self.assertEqual(len(res.pruned_hairball_nodes), 18)

    def test_dense_hairball_no_weak_bridge_triggers_leiden_fallback(self) -> None:
        t0 = datetime(2026, 9, 1, 10, 0, 0)
        rows = []
        # Two dense 9-node cliques joined by TWO strong (account/person) bridges (no weak cut-edge).
        for i in range(9):
            person_tag = "per:br1" if i == 7 else ("per:br2" if i == 8 else f"per:a_{i}")
            rows.append(
                _make_er_row(
                    f"L_{i}",
                    t0 + timedelta(minutes=i),
                    dev=f"dev:l_{i}",
                    sim=f"sim:l_{i}",
                    acct="acct:left",
                    person=person_tag,
                )
            )
        for i in range(9):
            person_tag = "per:br1" if i == 0 else ("per:br2" if i == 1 else f"per:b_{i}")
            rows.append(
                _make_er_row(
                    f"R_{i}",
                    t0 + timedelta(minutes=20 + i),
                    dev=f"dev:r_{i}",
                    sim=f"sim:r_{i}",
                    acct="acct:right",
                    person=person_tag,
                )
            )
        res = build_application_graph(rows)
        # No weak cut-edge exists -> Leiden splits cleanly into two dense communities.
        self.assertTrue(
            any(e["reason"] == "leiden_community_split" for e in res.pruned_edges_log)
        )
        self.assertEqual(len(res.clusters_by_id), 2)
        sizes = sorted(len(c) for c in res.clusters_by_id.values())
        self.assertEqual(sizes, [9, 9])

    def test_hub_safeguard_prevents_quadratic_blowup(self) -> None:
        t0 = datetime(2026, 9, 1, 10, 0, 0)
        n = 120
        rows = [
            _make_er_row(
                f"H{i:03d}",
                t0 + timedelta(minutes=i),
                dev="dev:mega_hub",
                sim=f"sim:h{i}",
                acct=f"acct:h{i}",
                person=f"per:h{i}",
            )
            for i in range(n)
        ]
        res = build_application_graph(rows, hub_threshold=40, enable_leiden=False)
        # O(H) chain + link-to-first produces 2*(n-1)-1 = 237 edges, not 120*119/2 = 7140!
        self.assertEqual(res.raw_graph.number_of_edges(), 2 * n - 3)
        self.assertIn("device:dev:mega_hub", res.hub_metadata)
        self.assertEqual(res.hub_metadata["device:dev:mega_hub"]["bucket_size"], n)


if __name__ == "__main__":
    unittest.main()
