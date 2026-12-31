"""Unit test suite for Spec V3.1 Causal Entity Resolution (detector/er.py)."""

from __future__ import annotations

import csv
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path
import random
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detector.er import (  # noqa: E402
    HARD_ANCHOR_COLUMNS,
    PERMITTED_COLUMNS,
    SOFT_CONTEXT_COLUMNS,
    CausalEntityResolver,
    _ro_ratio,
    _token_mask_info,
    clean_value,
    damerau_levenshtein,
    is_default_dob,
    loose_dob_match,
    normalize_name,
    phonetic_skeleton,
    resolve_applications,
    strict_dob_match,
)


def make_app(
    app_id: str,
    ts: str,
    *,
    name: str = "Ramesh Kalita",
    dob: str = "1994-03-11",
    pin_code: str = "781001",
    device_id: str = "d_dev1",
    sim_hash: str = "sim1",
    payout_account_hash: str = "acct1",
    ifsc: str = "SBIN0001234",
    amount: str = "5000",
    channel: str = "android",
    **extra: object,
) -> dict[str, object]:
    row: dict[str, object] = {
        "application_id": app_id,
        "ts": ts,
        "name": name,
        "dob": dob,
        "pin_code": pin_code,
        "device_id": device_id,
        "sim_hash": sim_hash,
        "payout_account_hash": payout_account_hash,
        "ifsc": ifsc,
        "amount": amount,
        "channel": channel,
    }
    row.update(extra)
    return row


class TestEntityResolutionSpecV31(unittest.TestCase):
    def test_compliance_and_null_hygiene(self) -> None:
        for raw, expected in (
            ("", ""),
            ("   \t\n ", ""),
            ("null", ""),
            (" NULL ", ""),
            ("none", ""),
            ("NaN", ""),
            ("NA", ""),
            (None, ""),
            ("  SBIN0001234 ", "SBIN0001234"),
        ):
            self.assertEqual(clean_value(raw), expected)

        rows = [
            make_app(
                "A1",
                "2026-10-01T10:00:00",
                name="null",
                dob="NA",
                pin_code="  ",
                device_id="None",
                sim_hash="nan",
                payout_account_hash="NULL",
                ifsc="na",
                channel="  ",
                contacts=["12345"],
                call_logs="forbidden",
                sms_body="otp",
            ),
            make_app(
                "A2",
                "2026-10-01T10:05:00",
                name="  ",
                dob="",
                pin_code="null",
                device_id="",
                sim_hash="none",
                payout_account_hash="nan",
                ifsc="SHORT",
                channel="na",
            ),
        ]
        res = resolve_applications(rows)
        self.assertEqual(len(res), 2)
        allowed_keys = set(PERMITTED_COLUMNS) | set(HARD_ANCHOR_COLUMNS) | set(
            SOFT_CONTEXT_COLUMNS
        )
        for out in res:
            self.assertEqual(set(out.keys()), allowed_keys)
            self.assertNotIn("contacts", out)
            self.assertNotIn("call_logs", out)
            self.assertNotIn("sms_body", out)
            self.assertEqual(out["res_account_id"], "")
            self.assertEqual(out["res_device_id"], "")
            self.assertEqual(out["res_sim_id"], "")
            self.assertEqual(out["res_person_id"], "")
            self.assertEqual(out["res_branch_id"], "")
            self.assertEqual(out["res_session_id"], "")
            self.assertEqual(out["er_max_name_sim"], 0.0)
            self.assertEqual(out["er_branch_15m_count"], 0)
            self.assertEqual(out["er_branch_60m_count"], 0)
            self.assertEqual(out["er_pin_15m_count"], 0)
            self.assertEqual(out["er_pin_60m_count"], 0)

    def test_strict_causality_and_determinism(self) -> None:
        r_late = make_app(
            "A02",
            "2026-10-01T10:10:00",
            name="Ramesh Kalita",
            dob="1994-03-11",
            device_id="d_2",
            sim_hash="s_2",
            payout_account_hash="a_2",
        )
        r_tie_b = make_app(
            "A01B",
            "2026-10-01T10:00:00",
            name="Suresh Das",
            dob="1990-05-12",
            device_id="d_1b",
            sim_hash="s_1b",
            payout_account_hash="a_1b",
        )
        r_tie_a = make_app(
            "A01A",
            "2026-10-01T10:00:00",
            name="Ramesh Kalita",
            dob="1994-03-11",
            device_id="d_1a",
            sim_hash="s_1a",
            payout_account_hash="a_1a",
        )

        out = resolve_applications([r_late, r_tie_b, r_tie_a])
        self.assertEqual([r["application_id"] for r in out], ["A01A", "A01B", "A02"])
        self.assertEqual(out[0]["er_max_name_sim"], 0.0)
        self.assertEqual(out[0]["er_branch_15m_count"], 0)
        self.assertEqual(out[1]["er_branch_15m_count"], 1)
        self.assertEqual(out[2]["er_branch_15m_count"], 2)
        self.assertEqual(out[2]["er_max_name_sim"], 1.0)
        self.assertEqual(out[0]["res_person_id"], out[2]["res_person_id"])

        # Order invariance under permutation & preserve_order option.
        perm = resolve_applications([r_tie_b, r_late, r_tie_a])
        self.assertEqual(out, perm)

        orig_order = resolve_applications([r_late, r_tie_b, r_tie_a], preserve_order=True)
        self.assertEqual([r["application_id"] for r in orig_order], ["A02", "A01B", "A01A"])
        self.assertEqual(
            {r["application_id"]: r for r in orig_order},
            {r["application_id"]: r for r in out},
        )

    def test_account_branch_and_device_rules(self) -> None:
        rows = [
            make_app(
                "A1",
                "2026-10-01T09:00:00",
                name="Alice Das",
                dob="1990-04-05",
                device_id="D_ABC123",
                sim_hash="S1",
                payout_account_hash="ACCT_01",
                ifsc="sbin0001234",
            ),
            make_app(
                "A2",
                "2026-10-01T09:10:00",
                name="Bob Nair",
                dob="1988-08-19",
                device_id="d_def456",
                sim_hash="S2",
                payout_account_hash="ACCT_02",
                ifsc="SBIN0001234",
            ),
            make_app(
                "A3",
                "2026-10-01T09:20:00",
                name="Carol Sen",
                dob="1985-02-14",
                device_id="d_ghi789",
                sim_hash="S3",
                payout_account_hash="ACCT_03",
                ifsc="INVALID",
            ),
        ]
        res = resolve_applications(rows)
        self.assertEqual(res[0]["res_account_id"], "acct:acct_01")
        self.assertEqual(res[0]["res_device_id"], "dev:d_abc123")
        self.assertEqual(res[0]["res_branch_id"], "SBIN0001234")
        self.assertEqual(res[1]["res_branch_id"], "SBIN0001234")
        self.assertEqual(res[2]["res_branch_id"], "")
        # Shared branch never merges accounts or people.
        self.assertNotEqual(res[0]["res_account_id"], res[1]["res_account_id"])
        self.assertEqual(len({r["res_person_id"] for r in res}), 3)

    def test_trai_90_day_sim_reassignment_split(self) -> None:
        rows = [
            # Day 0: initial SIM session _s0.
            make_app(
                "A1",
                "2026-01-01T10:00:00",
                name="Ramesh Kalita",
                dob="1994-03-11",
                device_id="d_1",
                sim_hash="SIM_XYZ",
                payout_account_hash="acct_1",
            ),
            # Exactly 90 days later: NOT > 90 days -> stays _s0 even with new device/account/person.
            make_app(
                "A2",
                "2026-04-01T10:00:00",
                name="Suresh Nair",
                dob="1989-07-22",
                device_id="d_2",
                sim_hash="SIM_XYZ",
                payout_account_hash="acct_2",
            ),
            # 90 days + 1 second after A2, zero overlap -> splits to _s1 and clears session sets.
            make_app(
                "A3",
                "2026-06-30T10:00:01",
                name="Priya Sharma",
                dob="1992-09-14",
                device_id="d_3",
                sim_hash="SIM_XYZ",
                payout_account_hash="acct_3",
            ),
            # > 90 days after A3, shares d_3 with session _s1 -> stays _s1.
            make_app(
                "A4",
                "2026-10-05T10:00:00",
                name="Deepak Patel",
                dob="1987-12-03",
                device_id="d_3",
                sim_hash="SIM_XYZ",
                payout_account_hash="acct_4",
            ),
            # > 90 days after A4, shares d_1 from cleared _s0 ONLY (not _s1!) -> splits to _s2!
            make_app(
                "A5",
                "2027-01-10T10:00:00",
                name="Anjali Verma",
                dob="1995-04-18",
                device_id="d_1",
                sim_hash="SIM_XYZ",
                payout_account_hash="acct_5",
            ),
        ]
        res = resolve_applications(rows)
        self.assertEqual(
            [r["res_sim_id"] for r in res],
            [
                "sim:sim_xyz_s0",
                "sim:sim_xyz_s0",
                "sim:sim_xyz_s1",
                "sim:sim_xyz_s1",
                "sim:sim_xyz_s2",
            ],
        )

    def test_text_and_phonetic_normalization(self) -> None:
        n_hon = normalize_name("Late Shri Dr. Mr. Md. Ramesh Kumari")
        self.assertEqual(n_hon.tokens, ("mohammed", "ramesh", "kumari"))
        self.assertFalse(n_hon.initial_only)

        n_mohd = normalize_name("Mohd. Salim")
        n_muhammad = normalize_name("Muhammad Salim")
        self.assertEqual(n_mohd.tokens, ("mohammed", "salim"))
        self.assertEqual(n_muhammad.tokens, ("mohammed", "salim"))

        n_sk = normalize_name("SK Sharma")
        self.assertEqual(n_sk.tokens, ("s", "k", "sharma"))
        self.assertTrue(n_sk.initial_only)

        for keep in ("Km Devi", "Kr Das", "Ch Rao"):
            nk = normalize_name(keep)
            self.assertEqual(len(nk.tokens), 2)
            self.assertFalse(nk.initial_only)

        self.assertEqual(phonetic_skeleton("lakshmi"), "laxmi")
        self.assertEqual(phonetic_skeleton("phani"), "fani")
        self.assertEqual(phonetic_skeleton("sharma"), "sarma")
        self.assertEqual(phonetic_skeleton("bharati"), "barati")
        self.assertEqual(phonetic_skeleton("dhoni"), "doni")
        self.assertEqual(phonetic_skeleton("ghosh"), "gos")
        self.assertEqual(phonetic_skeleton("jhaveri"), "jaweri")
        self.assertEqual(phonetic_skeleton("khanna"), "kana")
        self.assertEqual(phonetic_skeleton("thakur"), "takur")
        self.assertEqual(phonetic_skeleton("gopalakreeshnan"), "gopalakrisnan")
        self.assertEqual(phonetic_skeleton("kalitaa"), "kalita")
        self.assertEqual(phonetic_skeleton("pooja"), "puja")
        self.assertEqual(phonetic_skeleton("zoya"), "joia")
        self.assertEqual(phonetic_skeleton("carlos"), "karlos")
        self.assertEqual(phonetic_skeleton("chandra"), "chandra")

    def test_dob_gates_and_tier_a_vs_default_dob(self) -> None:
        self.assertTrue(is_default_dob(date(1985, 1, 1)))
        self.assertFalse(is_default_dob(date(1985, 1, 2)))
        self.assertTrue(strict_dob_match(date(1994, 3, 11), date(1994, 3, 11)))
        self.assertTrue(loose_dob_match(date(1994, 3, 11), date(1994, 3, 12)))
        self.assertTrue(loose_dob_match(date(1994, 3, 11), date(1994, 11, 3)))
        self.assertFalse(loose_dob_match(date(1994, 3, 11), date(1994, 3, 13)))
        self.assertFalse(loose_dob_match(None, date(1994, 3, 11)))

        rows = [
            # Tier A anchor-free merge across completely different hardware/account.
            make_app(
                "A1",
                "2026-10-01T10:00:00",
                name="Mr. Mohd. Karim",
                dob="1991-05-14",
                device_id="d_a1",
                sim_hash="s_a1",
                payout_account_hash="p_a1",
            ),
            make_app(
                "A2",
                "2026-10-02T10:00:00",
                name="Muhammad Karim",
                dob="1991-05-14",
                device_id="d_a2",
                sim_hash="s_a2",
                payout_account_hash="p_a2",
            ),
            # Default YYYY-01-01 DOB excluded from Tier A across distinct hardware/account.
            make_app(
                "B1",
                "2026-10-03T10:00:00",
                name="Rahul Kumar",
                dob="1988-01-01",
                device_id="d_b1",
                sim_hash="s_b1",
                payout_account_hash="p_b1",
            ),
            make_app(
                "B2",
                "2026-10-04T10:00:00",
                name="Rahul Kumar",
                dob="1988-01-01",
                device_id="d_b2",
                sim_hash="s_b2",
                payout_account_hash="p_b2",
            ),
            # Default DOB STILL merges via Tier B when sharing device/SIM/account.
            make_app(
                "B3",
                "2026-10-05T10:00:00",
                name="Rahul Kumar",
                dob="1988-01-01",
                device_id="d_b1",
                sim_hash="s_b3",
                payout_account_hash="p_b3",
            ),
        ]
        res = {r["application_id"]: r for r in resolve_applications(rows)}
        self.assertEqual(res["A1"]["res_person_id"], res["A2"]["res_person_id"])
        self.assertNotEqual(res["B1"]["res_person_id"], res["B2"]["res_person_id"])
        self.assertEqual(res["B1"]["res_person_id"], res["B3"]["res_person_id"])

    def test_sibling_and_first_letter_guards(self) -> None:
        # Neha / Sneha blocked on shared device without shared account.
        blocked_rows = [
            make_app(
                "N1",
                "2026-10-01T10:00:00",
                name="Neha Sharma",
                dob="1996-07-08",
                device_id="d_fam",
                sim_hash="s_n1",
                payout_account_hash="p_n1",
            ),
            make_app(
                "N2",
                "2026-10-01T10:05:00",
                name="Sneha Sharma",
                dob="1996-07-08",
                device_id="d_fam",
                sim_hash="s_n2",
                payout_account_hash="p_n2",
            ),
        ]
        res_blocked = resolve_applications(blocked_rows)
        self.assertNotEqual(
            res_blocked[0]["res_person_id"], res_blocked[1]["res_person_id"]
        )
        self.assertGreaterEqual(res_blocked[1]["er_max_name_sim"], 0.88)

        # Neha / Sneha merges when sharing payout account + loose DOB.
        allowed_rows = [
            make_app(
                "M1",
                "2026-10-01T10:00:00",
                name="Neha Sharma",
                dob="1996-07-08",
                device_id="d_m1",
                sim_hash="s_m1",
                payout_account_hash="p_shared",
            ),
            make_app(
                "M2",
                "2026-10-01T10:05:00",
                name="Sneha Sharma",
                dob="1996-07-09",
                device_id="d_m2",
                sim_hash="s_m2",
                payout_account_hash="p_shared",
            ),
        ]
        res_allowed = resolve_applications(allowed_rows)
        self.assertEqual(
            res_allowed[0]["res_person_id"], res_allowed[1]["res_person_id"]
        )

    def test_initial_only_gates_and_uniqueness(self) -> None:
        # 1. Initial-first R. Nair followed by Rajesh Nair blocked without shared account.
        rows_no_acct = [
            make_app(
                "I1",
                "2026-10-01T10:00:00",
                name="R. Nair",
                dob="1993-04-10",
                device_id="d_shared",
                sim_hash="s_1",
                payout_account_hash="acct_a",
            ),
            make_app(
                "I2",
                "2026-10-01T10:10:00",
                name="Rajesh Nair",
                dob="1993-04-10",
                device_id="d_shared",
                sim_hash="s_2",
                payout_account_hash="acct_b",
            ),
        ]
        res_no_acct = resolve_applications(rows_no_acct)
        self.assertNotEqual(
            res_no_acct[0]["res_person_id"], res_no_acct[1]["res_person_id"]
        )

        # 2. Initial-first R. Nair followed by Rajesh Nair merges WITH shared account.
        rows_with_acct = [
            make_app(
                "J1",
                "2026-10-01T10:00:00",
                name="R. Nair",
                dob="1993-04-10",
                device_id="d_1",
                sim_hash="s_1",
                payout_account_hash="acct_same",
            ),
            make_app(
                "J2",
                "2026-10-01T10:10:00",
                name="Rajesh Nair",
                dob="1993-04-11",
                device_id="d_2",
                sim_hash="s_2",
                payout_account_hash="acct_same",
            ),
        ]
        res_with_acct = resolve_applications(rows_with_acct)
        self.assertEqual(
            res_with_acct[0]["res_person_id"], res_with_acct[1]["res_person_id"]
        )

        # 3. Initial-Only exact uniqueness guard: 2 matching anchored clusters -> do NOT merge.
        rows_ambig = [
            make_app(
                "U1",
                "2026-10-01T10:00:00",
                name="Rajesh Nair",
                dob="1993-04-10",
                device_id="d_u",
                sim_hash="s_u1",
                payout_account_hash="p_u1",
            ),
            make_app(
                "U2",
                "2026-10-01T10:05:00",
                name="Ritu Nair",
                dob="1993-04-10",
                device_id="d_u",
                sim_hash="s_u2",
                payout_account_hash="p_u2",
            ),
            make_app(
                "U3",
                "2026-10-01T10:10:00",
                name="R. Nair",
                dob="1993-04-10",
                device_id="d_u",
                sim_hash="s_u3",
                payout_account_hash="p_u3",
            ),
        ]
        res_ambig = resolve_applications(rows_ambig)
        self.assertEqual(len({r["res_person_id"] for r in res_ambig}), 3)

        # 4. Existing clusters never merge later; tie-break picks highest score then earliest cluster.
        rows_tie = [
            make_app(
                "C1",
                "2026-10-01T10:00:00",
                name="Ramesh Kalitaa",
                dob="1994-03-11",
                device_id="d_tie1",
                sim_hash="s_tie1",
                payout_account_hash="p_tie1",
            ),
            make_app(
                "C2",
                "2026-10-01T10:05:00",
                name="Ramesh Kalita",
                dob="1994-03-11",
                device_id="d_tie2",
                sim_hash="s_tie2",
                payout_account_hash="p_tie2",
            ),
            # Shares d_tie1 with C1 (0.9895) and s_tie2 with C2 (1.0); +/-1d skips Tier A -> picks C2.
            make_app(
                "C3",
                "2026-10-01T10:10:00",
                name="Ramesh Kalita",
                dob="1994-03-12",
                device_id="d_tie1",
                sim_hash="s_tie2",
                payout_account_hash="p_tie3",
            ),
            # Equal-score tie-break with default DOB (Tier A skipped): picks earliest cluster E1.
            make_app(
                "E1",
                "2026-10-02T10:00:00",
                name="Suresh Nair",
                dob="1994-01-01",
                device_id="d_e1",
                sim_hash="s_e1",
                payout_account_hash="p_e1",
            ),
            make_app(
                "E2",
                "2026-10-02T10:05:00",
                name="Suresh Nair",
                dob="1994-01-01",
                device_id="d_e2",
                sim_hash="s_e2",
                payout_account_hash="p_e2",
            ),
            make_app(
                "E3",
                "2026-10-02T10:10:00",
                name="Suresh Nair",
                dob="1994-01-01",
                device_id="d_e1",
                sim_hash="s_e2",
                payout_account_hash="p_e3",
            ),
        ]
        res_tie = {r["application_id"]: r for r in resolve_applications(rows_tie)}
        self.assertNotEqual(res_tie["C1"]["res_person_id"], res_tie["C2"]["res_person_id"])
        self.assertEqual(res_tie["C3"]["res_person_id"], res_tie["C2"]["res_person_id"])
        self.assertNotEqual(res_tie["E1"]["res_person_id"], res_tie["E2"]["res_person_id"])
        self.assertEqual(res_tie["E3"]["res_person_id"], res_tie["E1"]["res_person_id"])

    def test_transposition_marker_reversal_middle_and_single_token(self) -> None:
        self.assertEqual(damerau_levenshtein("amit", "aimt"), 1)
        rows = [
            # Adjacent transposition: Amit / Aimt.
            make_app(
                "T1",
                "2026-10-01T10:00:00",
                name="Amit Sharma",
                dob="1992-06-15",
                device_id="d_t",
                sim_hash="s_t1",
                payout_account_hash="p_t1",
            ),
            make_app(
                "T2",
                "2026-10-01T10:05:00",
                name="Aimt Sharma",
                dob="1992-06-15",
                device_id="d_t",
                sim_hash="s_t2",
                payout_account_hash="p_t2",
            ),
            # Generic marker: Priya Kumari / Priya Kumari Sharma.
            make_app(
                "G1",
                "2026-10-02T10:00:00",
                name="Priya Kumari",
                dob="1995-08-20",
                device_id="d_g",
                sim_hash="s_g1",
                payout_account_hash="p_g1",
            ),
            make_app(
                "G2",
                "2026-10-02T10:05:00",
                name="Priya Kumari Sharma",
                dob="1995-08-20",
                device_id="d_g",
                sim_hash="s_g2",
                payout_account_hash="p_g2",
            ),
            # Fuzzy 2-token reversal: Kalita Ramesh / Ramesh Kalitaa.
            make_app(
                "R1",
                "2026-10-03T10:00:00",
                name="Kalita Ramesh",
                dob="1991-03-11",
                device_id="d_r",
                sim_hash="s_r1",
                payout_account_hash="p_r1",
            ),
            make_app(
                "R2",
                "2026-10-03T10:05:00",
                name="Ramesh Kalitaa",
                dob="1991-11-03",
                device_id="d_r",
                sim_hash="s_r2",
                payout_account_hash="p_r2",
            ),
            # Middle-name initial overlap gate.
            make_app(
                "D1",
                "2026-10-04T10:00:00",
                name="Anil Kumar Sharma",
                dob="1990-02-05",
                device_id="d_d",
                sim_hash="s_d1",
                payout_account_hash="p_d1",
            ),
            make_app(
                "D2",
                "2026-10-04T10:05:00",
                name="Anil Mohan Sharma",
                dob="1990-02-05",
                device_id="d_d",
                sim_hash="s_d2",
                payout_account_hash="p_d2",
            ),
            make_app(
                "D3",
                "2026-10-04T10:10:00",
                name="Anil K. Sharma",
                dob="1990-02-05",
                device_id="d_d",
                sim_hash="s_d3",
                payout_account_hash="p_d3",
            ),
            # Single-token matches only if identical.
            make_app(
                "S1",
                "2026-10-05T10:00:00",
                name="Govind",
                dob="1989-07-04",
                device_id="d_s",
                sim_hash="s_s1",
                payout_account_hash="p_s1",
            ),
            make_app(
                "S2",
                "2026-10-05T10:05:00",
                name="Govinda",
                dob="1989-07-04",
                device_id="d_s",
                sim_hash="s_s2",
                payout_account_hash="p_s2",
            ),
        ]
        res = {r["application_id"]: r for r in resolve_applications(rows)}
        self.assertEqual(res["T1"]["res_person_id"], res["T2"]["res_person_id"])
        self.assertEqual(res["G1"]["res_person_id"], res["G2"]["res_person_id"])
        self.assertEqual(res["G2"]["er_max_name_sim"], 0.90)
        self.assertEqual(res["R1"]["res_person_id"], res["R2"]["res_person_id"])
        self.assertEqual(res["R2"]["er_max_name_sim"], 0.95)
        self.assertNotEqual(res["D1"]["res_person_id"], res["D2"]["res_person_id"])
        self.assertEqual(res["D1"]["res_person_id"], res["D3"]["res_person_id"])
        self.assertNotEqual(res["S1"]["res_person_id"], res["S2"]["res_person_id"])

    def test_bounded_soft_sessions_and_velocity(self) -> None:
        rows = [
            make_app("V1", "2026-10-01T01:00:00", pin_code="781001", ifsc="SBIN0001234", channel="android"),
            make_app("V2", "2026-10-01T01:12:00", pin_code="781001", ifsc="SBIN0001234", channel="android"),
            make_app("V3", "2026-10-01T01:24:00", pin_code="781001", ifsc="SBIN0001234", channel="android"),
            # Exactly 30 min from V1 start_ts and 6 min gap -> stays _s0.
            make_app("V4", "2026-10-01T01:30:00", pin_code="781001", ifsc="SBIN0001234", channel="android"),
            # 31 min from V1 start_ts (gap 1 min <= 15m) -> splits to _s1!
            make_app("V5", "2026-10-01T01:31:00", pin_code="781001", ifsc="SBIN0001234", channel="android"),
            # Different channel -> separate session; still counts toward branch & pin velocity!
            make_app("V6", "2026-10-01T01:40:00", pin_code="781001", ifsc="SBIN0001234", channel="web"),
            # Gap > 15 min from V5 (01:47 - 01:31 = 16 min) -> splits to _s2.
            make_app("V7", "2026-10-01T01:47:00", pin_code="781001", ifsc="SBIN0001234", channel="android"),
            # 61 min after V1 (02:01): V1 falls out of 60m window; V2..V7 remain (6 prior rows).
            make_app("V8", "2026-10-01T02:01:00", pin_code="781001", ifsc="SBIN0001234", channel="android"),
        ]
        res = {r["application_id"]: r for r in resolve_applications(rows)}
        self.assertEqual(res["V1"]["res_session_id"], "sess:781001:SBIN0001234:android_s0")
        self.assertEqual(res["V2"]["res_session_id"], "sess:781001:SBIN0001234:android_s0")
        self.assertEqual(res["V3"]["res_session_id"], "sess:781001:SBIN0001234:android_s0")
        self.assertEqual(res["V4"]["res_session_id"], "sess:781001:SBIN0001234:android_s0")
        self.assertEqual(res["V5"]["res_session_id"], "sess:781001:SBIN0001234:android_s1")
        self.assertEqual(res["V6"]["res_session_id"], "sess:781001:SBIN0001234:web_s0")
        self.assertEqual(res["V7"]["res_session_id"], "sess:781001:SBIN0001234:android_s2")

        self.assertEqual(res["V1"]["er_branch_15m_count"], 0)
        self.assertEqual(res["V1"]["er_branch_60m_count"], 0)
        self.assertEqual(res["V4"]["er_branch_15m_count"], 1)  # V3 at 01:24 (V2 at 01:12 is 18m ago)
        self.assertEqual(res["V4"]["er_branch_60m_count"], 3)  # V1, V2, V3
        self.assertEqual(res["V5"]["er_pin_15m_count"], 2)  # V3, V4
        self.assertEqual(res["V8"]["er_branch_15m_count"], 1)  # V7 at 01:47 (14m ago)
        self.assertEqual(res["V8"]["er_branch_60m_count"], 6)  # V2..V7 (V1 expired at 61m)
        self.assertEqual(res["V8"]["er_pin_60m_count"], 6)

    def test_sample_dataset_rings(self) -> None:
        sample_path = ROOT / "sample" / "applications.csv"
        with sample_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        res = {r["application_id"]: r for r in resolve_applications(rows)}
        self.assertEqual(len(res), 200)

        # R1: shared payout account across 5 distinct people & branches.
        r1 = [res[f"A0001{i}"] for i in range(1, 6)]
        self.assertEqual(len({r["res_account_id"] for r in r1}), 1)
        self.assertEqual(len({r["res_branch_id"] for r in r1}), 5)
        self.assertEqual(len({r["res_person_id"] for r in r1}), 5)

        # R2: Ramesh Kalita typos/initials/+/-1d DOB on shared device.
        r2 = {aid: res[aid] for aid in ("A00061", "A00062", "A00063", "A00064", "A00065")}
        self.assertEqual(len({r["res_device_id"] for r in r2.values()}), 1)
        merged_r2 = {
            r2["A00061"]["res_person_id"],
            r2["A00062"]["res_person_id"],
            r2["A00063"]["res_person_id"],
            r2["A00065"]["res_person_id"],
        }
        self.assertEqual(len(merged_r2), 1)
        # A00064 ("Ramesh K") has trailing 1-char surname so stays separate person on shared device.
        self.assertNotEqual(
            r2["A00064"]["res_person_id"], r2["A00061"]["res_person_id"]
        )

        # R3: shared device across 3 distinct people.
        r3 = [res[aid] for aid in ("A00151", "A00152", "A00153")]
        self.assertEqual(len({r["res_device_id"] for r in r3}), 1)
        self.assertEqual(len({r["res_person_id"] for r in r3}), 3)

    def test_ro_ratio_parity_and_testcases_benchmark(self) -> None:
        rng = random.Random(2026)
        alphabet = "abcklmnprstuvxyz"
        sample_tokens = [
            "a", "aa", "aba", "baab", "ramesh", "rmesh", "kalita", "kalitaa",
            "gopalakrishnan", "gopalakreeshnan", "sharma", "sahrma", "amit", "aimt",
        ]
        for _ in range(500):
            la = rng.randint(1, 14)
            lb = rng.randint(1, 14)
            sample_tokens.append("".join(rng.choice(alphabet) for _ in range(la)))
            sample_tokens.append("".join(rng.choice(alphabet) for _ in range(lb)))
        for idx in range(0, len(sample_tokens) - 1, 2):
            a, b = sample_tokens[idx], sample_tokens[idx + 1]
            expected = SequenceMatcher(None, a, b).ratio()
            actual = _ro_ratio(a, b, _token_mask_info(a), _token_mask_info(b))
            self.assertAlmostEqual(actual, expected, places=12, msg=f"Pair: {a!r}, {b!r}")

        tc_path = ROOT / "testcases" / "applications.csv"
        if tc_path.exists():
            with tc_path.open(encoding="utf-8", newline="") as f:
                tc_rows = list(csv.DictReader(f))
            resolver = CausalEntityResolver()
            t0 = time.perf_counter()
            out = resolver.resolve_applications(tc_rows)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(len(out), len(tc_rows))
            for r in out:
                self.assertTrue(r["res_account_id"].startswith("acct:"))
                self.assertTrue(r["res_device_id"].startswith("dev:"))
                self.assertTrue(r["res_sim_id"].startswith("sim:"))
                self.assertTrue(r["res_person_id"].startswith("per:P"))
                self.assertGreaterEqual(r["er_max_name_sim"], 0.0)
                self.assertLessEqual(r["er_max_name_sim"], 1.0)
                self.assertGreaterEqual(r["er_branch_15m_count"], 0)
                self.assertGreaterEqual(r["er_branch_60m_count"], r["er_branch_15m_count"])
                self.assertGreaterEqual(r["er_pin_15m_count"], 0)
                self.assertGreaterEqual(r["er_pin_60m_count"], r["er_pin_15m_count"])
            self.assertLess(elapsed_ms, 5000.0)
            print(f"\nBenchmark testcases ({len(tc_rows)} rows): {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
