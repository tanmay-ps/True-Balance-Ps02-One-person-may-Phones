#!/usr/bin/env python3
"""Deterministic synthetic data generator for PS-02: One Person, Many Phones.

Generates compliant Indian digital lending application records and ground-truth
fraud ring labels under RBI Digital Lending Directions (2025) and Google Play
Financial Services Policy (strictly no contacts, call logs, or SMS).

Usage:
    python generator/generate.py
    python generator/generate.py --out-dir testcases --rows 5000 --fraud-ratio 0.064 --seed 2026
    python generator/generate.py --out-dir data/lofo/no_burst --exclude-family coordinated_branch_burst
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

try:
    from indic_faker import IndicFaker

    HAS_INDIC_FAKER = True
except Exception:  # pragma: no cover - clean fallback path
    IndicFaker = None
    HAS_INDIC_FAKER = False

try:
    from faker import Faker

    HAS_FAKER = True
except Exception:  # pragma: no cover - pure stdlib fallback path
    Faker = None
    HAS_FAKER = False


WINDOW_START = datetime(2026, 9, 1, 0, 0, 0)
WINDOW_END = datetime(2026, 11, 29, 23, 59, 59)
TOTAL_DAYS = 90  # Sept (30) + Oct (31) + Nov (29) = 90 days inclusive
TOTAL_SECONDS = int((WINDOW_END - WINDOW_START).total_seconds())

CSV_COLUMNS = [
    "application_id",
    "ts",
    "name",
    "dob",
    "pin_code",
    "device_id",
    "sim_hash",
    "payout_account_hash",
    "ifsc",
    "amount",
    "channel",
]
LABEL_COLUMNS = ["application_id", "ring_id"]

CORE_FAMILIES = (
    "shared_payout_mule",
    "device_farm_fuzzy_id",
    "burner_sim_hopper",
    "identifier_rotation_relay",
    "coordinated_branch_burst",
)
HYBRID_FAMILIES = (
    "bursting_mule_farm",
    "fuzzy_relay_chain",
)
ALL_FAMILIES = CORE_FAMILIES + HYBRID_FAMILIES

# Family selection weights and minimum ring sizes (all rings stay within 4..9).
FAMILY_CONFIG = {
    "shared_payout_mule": {"weight": 1.00, "min_size": 4, "max_size": 9},
    "device_farm_fuzzy_id": {"weight": 1.00, "min_size": 4, "max_size": 9},
    "burner_sim_hopper": {"weight": 1.00, "min_size": 4, "max_size": 9},
    "identifier_rotation_relay": {"weight": 1.00, "min_size": 5, "max_size": 9},
    "coordinated_branch_burst": {"weight": 1.00, "min_size": 4, "max_size": 9},
    "bursting_mule_farm": {"weight": 0.625, "min_size": 5, "max_size": 9},
    "fuzzy_relay_chain": {"weight": 0.625, "min_size": 5, "max_size": 9},
}

# Diurnal application weights by hour (00..23):
# Sparse overnight (01:00-05:00 ~1.7%), active daytime/evening (08:00-22:00 ~84.6%).
HOURLY_WEIGHTS = [
    1.0, 0.5, 0.4, 0.4, 0.6, 1.1,
    2.5, 4.0, 6.0, 7.2, 7.8, 7.5,
    6.8, 6.2, 6.0, 6.2, 6.8, 7.5,
    7.8, 7.6, 6.5, 5.2, 3.0, 1.4,
]

CHANNELS = ("android", "web", "ios")
CHANNEL_WEIGHTS = (0.82, 0.11, 0.07)

# Instant-loan ticket slabs (INR 1,000 to 50,000) skewed toward small tickets.
AMOUNT_SLABS = (
    (1000, 12.0),
    (2000, 14.0),
    (3000, 13.0),
    (5000, 16.0),
    (7500, 7.0),
    (8000, 9.0),
    (10000, 11.0),
    (12000, 4.0),
    (15000, 5.0),
    (20000, 4.0),
    (25000, 2.0),
    (30000, 1.5),
    (40000, 0.8),
    (50000, 0.7),
)
UNIFORM_BURST_AMOUNTS = (10000, 15000, 20000, 25000, 30000, 40000, 50000)

BANK_PREFIXES = (
    "SBIN", "HDFC", "ICIC", "AXIS", "PUNB", "BARB", "CNRB", "UBIN",
    "IDIB", "UCBA", "CBIN", "KKBK", "INDB", "IOBA", "YESB", "FDRL",
)

# Regional linguistic locales paired with Tier 2-4 PIN codes and fallback name tables.
LOCALE_SPECS = {
    "hi": {
        "weight": 0.36,
        "pins": [
            "302012", "302001", "226010", "226001", "845401", "851101",
            "221001", "208001", "452001", "462001", "800001", "834001",
        ],
        "first": [
            "Rahul", "Amit", "Vikram", "Rohit", "Suresh", "Manoj", "Gaurav",
            "Ajay", "Deepak", "Pooja", "Neha", "Anjali", "Priya", "Rekha",
        ],
        "last": [
            "Sharma", "Verma", "Kumar", "Singh", "Mishra", "Yadav", "Patel",
            "Tiwari", "Gupta", "Pandey", "Chauhan", "Joshi",
        ],
    },
    "bn": {
        "weight": 0.22,
        "pins": [
            "781001", "781039", "786001", "785001", "784001", "788001",
            "734001", "713201", "732101", "711101",
        ],
        "first": [
            "Abhinav", "Somnath", "Bikash", "Ramesh", "Arjun", "Subham",
            "Rupali", "Dola", "Sneha", "Ananya", "Mousumi", "Koyel",
        ],
        "last": [
            "Banerjee", "Chatterjee", "Chakraborty", "Das", "Ghosh", "Sen",
            "Kalita", "Baruah", "Gogoi", "Saikia", "Bora", "Dutta",
        ],
    },
    "ta": {
        "weight": 0.16,
        "pins": [
            "625001", "625014", "641001", "620001", "636001", "627001", "632001",
        ],
        "first": [
            "Praveen", "Karthik", "Senthil", "Aravind", "Vignesh", "Murugan",
            "Parvathi", "Sumathi", "Divya", "Lakshmi", "Kavya", "Revathi",
        ],
        "last": [
            "Subramanian", "Iyer", "Chellam", "Sundaram", "Natarajan", "Rajan",
            "Krishnan", "Balasubramanian", "Pillai", "Murugan",
        ],
    },
    "te": {
        "weight": 0.16,
        "pins": [
            "520001", "530001", "506001", "517501", "522001", "505001",
        ],
        "first": [
            "Siddharth", "Siva", "Naveen", "Ramesh", "Srinivas", "Venkatesh",
            "Geetha", "Malathi", "Swathi", "Padma", "Lavanya", "Sirisha",
        ],
        "last": [
            "Reddy", "Rao", "Naidu", "Sarma", "Choudhary", "Prasad",
            "Suryanarayana", "Varma", "Raju", "Babu",
        ],
    },
    "ml": {
        "weight": 0.10,
        "pins": [
            "682001", "682016", "673001", "680001", "695001", "670001",
        ],
        "first": [
            "Aditya", "Nikhil", "Arun", "Rakesh", "Vineeth", "Deepu",
            "Saritha", "Meera", "Lakshmi", "Anju", "Reshma", "Nisha",
        ],
        "last": [
            "Nair", "Menon", "Pillai", "Kurian", "Jacob", "Jose",
            "Muralidharan", "Varughese", "Thomas", "Panicker",
        ],
    },
}

COMMON_NAMES = (
    "Rahul Kumar",
    "Priya Sharma",
    "Amit Singh",
    "Pooja Devi",
    "Rakesh Verma",
    "Sunita Devi",
    "Deepak Kumar",
    "Anjali Kumari",
)

ALL_PINS = [pin for spec in LOCALE_SPECS.values() for pin in spec["pins"]]
PIN_TO_LOCALE = {
    pin: loc for loc, spec in LOCALE_SPECS.items() for pin in spec["pins"]
}

RE_APP_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
RE_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
RE_DOB = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RE_PIN = re.compile(r"^[1-9][0-9]{5}$")
RE_IFSC = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")


def build_branch_catalog(seed: int) -> dict[str, list[str]]:
    """Build deterministic bank branch IFSC pools per Tier 2-4 PIN code."""
    branch_rng = random.Random(seed ^ 0x5A5A5A5A)
    catalog: dict[str, list[str]] = {}
    for pin in ALL_PINS:
        branches: list[str] = []
        for bank in BANK_PREFIXES:
            code = branch_rng.randint(100, 999999)
            branches.append(f"{bank}0{code:06d}")
        catalog[pin] = branches
    return catalog


class NameGenerator:
    """Regional Latin-script Indian name generator using indic-faker with fallback."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed + 17)
        self._locales = tuple(LOCALE_SPECS.keys())
        self._weights = tuple(LOCALE_SPECS[loc]["weight"] for loc in self._locales)
        self._indic: dict[str, object] = {}
        self._en_in = None

        if HAS_INDIC_FAKER:
            try:
                for idx, loc in enumerate(self._locales):
                    self._indic[loc] = IndicFaker(language=loc, seed=seed + 101 * (idx + 1))
            except Exception:
                self._indic.clear()

        if not self._indic and HAS_FAKER:
            try:
                self._en_in = Faker("en_IN")
                self._en_in.seed_instance(seed + 303)
            except Exception:
                self._en_in = None

    def pick_locale(self) -> str:
        return self._rng.choices(self._locales, weights=self._weights, k=1)[0]

    def sample_name(self, locale: str | None = None) -> tuple[str, str, str]:
        """Return (full_name, first_name, last_name) in clean Latin ASCII."""
        loc = locale or self.pick_locale()
        for _ in range(10):
            raw = ""
            try:
                if loc in self._indic:
                    raw = self._indic[loc].name()
                elif self._en_in is not None:
                    raw = self._en_in.name()
                else:
                    spec = LOCALE_SPECS[loc]
                    raw = f"{self._rng.choice(spec['first'])} {self._rng.choice(spec['last'])}"
            except Exception:
                spec = LOCALE_SPECS[loc]
                raw = f"{self._rng.choice(spec['first'])} {self._rng.choice(spec['last'])}"

            cleaned = self._clean_latin_name(raw)
            if cleaned:
                parts = cleaned.split()
                if len(parts) >= 2:
                    return cleaned, parts[0], parts[-1]

        spec = LOCALE_SPECS[loc]
        first = self._rng.choice(spec["first"])
        last = self._rng.choice(spec["last"])
        return f"{first} {last}", first, last

    @staticmethod
    def _clean_latin_name(raw: str) -> str:
        text = " ".join(raw.replace(",", " ").split())
        if not text or not text.isascii():
            return ""
        # Strip honorifics if fallback Faker emits them.
        parts = [p for p in text.split() if p.rstrip(".") not in {"Mr", "Mrs", "Ms", "Dr", "Prof"}]
        return " ".join(parts)


def perturb_name(base_name: str, rng: random.Random, used: set[str]) -> str:
    """Create realistic typo, phonetic, or initial variants for a Latin Indian name."""
    parts = base_name.split()
    first = parts[0]
    last = parts[-1] if len(parts) > 1 else "Kumar"

    candidates: list[str] = []
    # Initial forms (e.g., "R. Kalita", "Ramesh K")
    candidates.append(f"{first[0]}. {last}")
    candidates.append(f"{first[0]} {last}")
    candidates.append(f"{first} {last[0]}")
    candidates.append(f"{first} {last[0]}.")

    # Doubled trailing or internal character (e.g., "Ramesh Kalitaa")
    candidates.append(f"{first} {last}{last[-1]}")
    if len(first) >= 4:
        candidates.append(f"{first[:-1]}{first[-2]}{first[-1]} {last}")

    # Dropped interior vowel (e.g., "Rmesh Kalita")
    for idx in range(1, len(first) - 1):
        if first[idx].lower() in "aeiou":
            candidates.append(f"{first[:idx]}{first[idx + 1:]} {last}")
            break
    for idx in range(1, len(last) - 1):
        if last[idx].lower() in "aeiou":
            candidates.append(f"{first} {last[:idx]}{last[idx + 1:]}")
            break

    # Adjacent transposition typo
    if len(first) >= 4:
        candidates.append(f"{first[0]}{first[2]}{first[1]}{first[3:]} {last}")
    if len(last) >= 4:
        candidates.append(f"{first} {last[0]}{last[2]}{last[1]}{last[3:]}")

    # Common Indian transliteration / phonetic swaps
    phonetic_rules = (
        ("ee", "i"), ("oo", "u"), ("aa", "a"), ("sh", "s"),
        ("th", "t"), ("dh", "d"), ("v", "w"), ("ph", "f"),
        ("i", "ee"), ("u", "oo"), ("s", "sh"),
    )
    for src, dst in phonetic_rules:
        if src in first.lower():
            idx = first.lower().find(src)
            if idx > 0:
                candidates.append(f"{first[:idx]}{dst}{first[idx + len(src):]} {last}")
        if src in last.lower():
            idx = last.lower().find(src)
            if idx > 0:
                candidates.append(f"{first} {last[:idx]}{dst}{last[idx + len(src):]}")

    # Deduplicate and filter out exact base or already-used names when possible.
    rng.shuffle(candidates)
    for cand in candidates:
        cand = " ".join(cand.split())
        if cand and cand != base_name and cand not in used:
            used.add(cand)
            return cand

    # Guaranteed distinct fallback suffix if all standard variants were exhausted.
    for cand in candidates:
        if cand and cand != base_name:
            return cand
    return f"{first} {last[0]}."


class IdFactory:
    """Collision-free generator for opaque device, SIM, and payout identifiers."""

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng
        self._used_devices: set[str] = set()
        self._used_sims: set[str] = set()
        self._used_payouts: set[str] = set()
        self.device_channel: dict[str, str] = {}
        self.payout_ifsc: dict[str, str] = {}

    def _next_hex(self, seen: set[str], prefix: str = "") -> str:
        while True:
            token = f"{prefix}{self._rng.getrandbits(64):016x}"
            if token not in seen:
                seen.add(token)
                return token

    def new_device(self, channel: str | None = None) -> tuple[str, str]:
        ch = channel or self._rng.choices(CHANNELS, weights=CHANNEL_WEIGHTS, k=1)[0]
        dev = self._next_hex(self._used_devices, prefix="d_")
        self.device_channel[dev] = ch
        return dev, ch

    def new_sim(self) -> str:
        return self._next_hex(self._used_sims)

    def new_payout(self, ifsc: str) -> str:
        payout = self._next_hex(self._used_payouts)
        self.payout_ifsc[payout] = ifsc
        return payout


def sample_dob(rng: random.Random, force_jan1: bool = False) -> date:
    """Sample realistic adult borrower DOB (1968-2005)."""
    year = rng.randint(1968, 2005)
    if force_jan1:
        return date(year, 1, 1)
    start = date(year, 1, 1)
    end = date(year, 12, 31)
    return start + timedelta(days=rng.randint(0, (end - start).days))


def shift_dob(base_dob: date, rng: random.Random, min_abs: int = 1, max_abs: int = 2) -> date:
    """Shift DOB by +/- 1..2 days while preserving a valid calendar date."""
    deltas = [d for d in range(-max_abs, max_abs + 1) if abs(d) >= min_abs]
    return base_dob + timedelta(days=rng.choice(deltas))


def sample_diurnal_ts(rng: random.Random) -> datetime:
    """Sample timestamp in the 90-day window following diurnal lending traffic."""
    day_offset = rng.randint(0, TOTAL_DAYS - 1)
    hour = rng.choices(range(24), weights=HOURLY_WEIGHTS, k=1)[0]
    minute = rng.randint(0, 59)
    second = rng.randint(0, 59)
    return WINDOW_START + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)


def clamp_ts(dt: datetime) -> datetime:
    if dt < WINDOW_START:
        return WINDOW_START
    if dt > WINDOW_END:
        return WINDOW_END
    return dt


def sample_skewed_amount(rng: random.Random) -> int:
    """Sample right-skewed instant-loan amount in INR 1,000..50,000."""
    values = [v for v, _ in AMOUNT_SLABS]
    weights = [w for _, w in AMOUNT_SLABS]
    base = rng.choices(values, weights=weights, k=1)[0]
    # Add occasional non-slab 500-rupee multiples (~12%) so amounts are not over-quantized.
    if rng.random() < 0.12:
        jitter = rng.choice((-1000, -500, 500, 1000, 1500))
        return max(1000, min(50000, base + jitter))
    return base


def pick_ifsc(
    pin_code: str,
    branch_catalog: dict[str, list[str]],
    rng: random.Random,
    local_prob: float = 0.78,
) -> str:
    """Pick a local branch IFSC most of the time, or a cross-city branch."""
    if rng.random() < local_prob:
        return rng.choice(branch_catalog[pin_code])
    other_pin = rng.choice(ALL_PINS)
    return rng.choice(branch_catalog[other_pin])


def pick_pin_for_locale(locale: str, rng: random.Random) -> str:
    return rng.choice(LOCALE_SPECS[locale]["pins"])


def make_row(
    ts: datetime,
    name: str,
    dob: date,
    pin_code: str,
    device_id: str,
    sim_hash: str,
    payout_account_hash: str,
    ifsc: str,
    amount: int,
    channel: str,
) -> dict[str, str]:
    return {
        "application_id": "",
        "ts": clamp_ts(ts).strftime("%Y-%m-%dT%H:%M:%S"),
        "name": name,
        "dob": dob.strftime("%Y-%m-%d"),
        "pin_code": pin_code,
        "device_id": device_id,
        "sim_hash": sim_hash,
        "payout_account_hash": payout_account_hash,
        "ifsc": ifsc,
        "amount": str(amount),
        "channel": channel,
    }


def allocate_ring_sizes(
    target_fraud_rows: int,
    active_families: list[str],
    rng: random.Random,
) -> dict[str, list[int]]:
    """Allocate per-family ring sizes (4..9) summing exactly to target_fraud_rows."""
    if target_fraud_rows == 0 or not active_families:
        return {f: [] for f in active_families}

    min_needed = sum(FAMILY_CONFIG[f]["min_size"] for f in active_families)
    if target_fraud_rows < min_needed:
        raise ValueError(
            f"Target fraud rows ({target_fraud_rows}) too small for {len(active_families)} "
            f"active families (minimum {min_needed})."
        )

    # Largest-remainder allocation of integer row budgets per family above min_size.
    weights = [FAMILY_CONFIG[f]["weight"] for f in active_families]
    weight_sum = sum(weights)
    budgets = {f: FAMILY_CONFIG[f]["min_size"] for f in active_families}
    extra = target_fraud_rows - min_needed

    raw_shares = [(f, extra * (FAMILY_CONFIG[f]["weight"] / weight_sum)) for f in active_families]
    for f, share in raw_shares:
        budgets[f] += int(share)
    remainder = target_fraud_rows - sum(budgets.values())
    raw_shares.sort(key=lambda item: item[1] - int(item[1]), reverse=True)
    for idx in range(remainder):
        budgets[raw_shares[idx][0]] += 1

    # Partition each family's budget into rings of size [min_size..max_size].
    result: dict[str, list[int]] = {}
    for fam in active_families:
        cfg = FAMILY_CONFIG[fam]
        min_sz, max_sz = cfg["min_size"], cfg["max_size"]
        rem = budgets[fam]
        sizes: list[int] = []
        # Mildly center-weighted distribution so mean ring size stays ~6.3-6.6 (~50 rings for 320 rows).
        size_choices = list(range(min_sz, max_sz + 1))
        size_weights = [1.0 + max(0.0, 2.0 - abs(s - 6.3)) for s in size_choices]

        while rem > 0:
            if rem <= max_sz:
                if rem >= 2 * min_sz and rng.random() < 0.55:
                    a = rng.randint(min_sz, rem - min_sz)
                    sizes.extend([a, rem - a])
                else:
                    sizes.append(rem)
                rem = 0
            else:
                valid = [
                    (s, w)
                    for s, w in zip(size_choices, size_weights)
                    if rem - s == 0 or rem - s >= min_sz
                ]
                s = rng.choices([x[0] for x in valid], weights=[x[1] for x in valid], k=1)[0]
                sizes.append(s)
                rem -= s
        result[fam] = sizes
    return result


def sample_daytime_burst_start(rng: random.Random, max_span_hours: int = 12) -> datetime:
    """Pick a safe burst anchor inside the 90-day window without overflowing WINDOW_END."""
    day_offset = rng.randint(0, TOTAL_DAYS - 2)
    hour = rng.randint(7, 20)
    minute = rng.randint(0, 59)
    dt = WINDOW_START + timedelta(days=day_offset, hours=hour, minutes=minute)
    latest = WINDOW_END - timedelta(hours=max_span_hours + 1)
    return min(dt, latest)


def sample_night_burst_start(rng: random.Random) -> datetime:
    """Pick a late-night burst anchor allowing all events within 01:00-03:55."""
    day_offset = rng.randint(0, TOTAL_DAYS - 1)
    minute = rng.randint(5, 80)  # 01:05 .. 02:20, leaving >= 95 min before 03:55
    return WINDOW_START + timedelta(days=day_offset, hours=1, minutes=minute)


def pick_unique_night_branch(
    rng: random.Random,
    names: NameGenerator,
    branches: dict[str, list[str]],
    used_burst_slots: set[tuple[date, str, str]],
) -> tuple[datetime, str, str, str]:
    """Pick a (night_ts, pin_code, ifsc) tuple that does not collide with another burst."""
    for _ in range(50):
        loc = names.pick_locale()
        pin = pick_pin_for_locale(loc, rng)
        ifsc = rng.choice(branches[pin])
        ts = sample_night_burst_start(rng)
        slot = (ts.date(), pin, ifsc)
        if slot not in used_burst_slots:
            used_burst_slots.add(slot)
            return ts, pin, ifsc, loc
    loc = names.pick_locale()
    pin = pick_pin_for_locale(loc, rng)
    ifsc = rng.choice(branches[pin])
    ts = sample_night_burst_start(rng)
    return ts, pin, ifsc, loc


# ---------------------------------------------------------------------------
# Stage B: 7 Adversarial Attack Family Builders
# ---------------------------------------------------------------------------


def build_shared_payout_mule(
    size: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Distinct individuals/devices funneling loans into 1-2 bridged mule payouts."""
    num_mules = 1 if size <= 5 else 2
    mule_pins = [rng.choice(ALL_PINS) for _ in range(num_mules)]
    mule_ifscs = [pick_ifsc(p, branches, rng, local_prob=1.0) for p in mule_pins]
    mule_payouts = [ids.new_payout(ifsc) for ifsc in mule_ifscs]

    base_ts = sample_daytime_burst_start(rng, max_span_hours=8)
    ts = base_ts
    rows: list[dict[str, str]] = []

    # When 2 mule payouts exist, one shared device bridges the two mule pools cleanly.
    bridge_idx = rng.randint(1, size - 1) if num_mules == 2 else -1
    bridge_device, bridge_channel = ids.new_device() if num_mules == 2 else ("", "")

    for i in range(size):
        if i > 0:
            ts += timedelta(minutes=rng.randint(12, 48), seconds=rng.randint(0, 59))
        loc = names.pick_locale()
        full_name, _, _ = names.sample_name(loc)
        pin = pick_pin_for_locale(loc, rng)
        dob = sample_dob(rng)
        sim = ids.new_sim()

        if num_mules == 1:
            mule_idx = 0
            dev, ch = ids.new_device()
        else:
            mule_idx = 0 if i < bridge_idx else 1
            if i in (bridge_idx - 1, bridge_idx):
                dev, ch = bridge_device, bridge_channel
            else:
                dev, ch = ids.new_device()

        payout = mule_payouts[mule_idx]
        ifsc = mule_ifscs[mule_idx]
        rows.append(
            make_row(ts, full_name, dob, pin, dev, sim, payout, ifsc, sample_skewed_amount(rng), ch)
        )
    return rows


def build_device_farm_fuzzy_id(
    size: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
) -> list[dict[str, str]]:
    """1-2 farm devices cycling burner SIMs and fuzzy name + +/-1-2d DOB shifts."""
    num_devices = 1 if size <= 5 or rng.random() < 0.6 else 2
    farm_devs = [
        ids.new_device(channel=rng.choices(("android", "web"), weights=(0.9, 0.1), k=1)[0])
        for _ in range(num_devices)
    ]

    loc = names.pick_locale()
    base_name, _, _ = names.sample_name(loc)
    base_dob = sample_dob(rng)
    used_variants: set[str] = {base_name}

    ts = sample_daytime_burst_start(rng, max_span_hours=10)
    rows: list[dict[str, str]] = []
    for i in range(size):
        if i > 0:
            ts += timedelta(minutes=rng.randint(15, 75), seconds=rng.randint(0, 59))
        dev, ch = farm_devs[0] if num_devices == 1 else farm_devs[i % 2]
        app_name = base_name if i == 0 else perturb_name(base_name, rng, used_variants)
        app_dob = base_dob if i == 0 else shift_dob(base_dob, rng, min_abs=1, max_abs=2)
        pin = pick_pin_for_locale(loc if rng.random() < 0.6 else names.pick_locale(), rng)
        ifsc = pick_ifsc(pin, branches, rng, local_prob=0.8)
        sim = ids.new_sim()
        payout = ids.new_payout(ifsc)
        rows.append(
            make_row(ts, app_name, app_dob, pin, dev, sim, payout, ifsc, sample_skewed_amount(rng), ch)
        )
    return rows


def build_burner_sim_hopper(
    size: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Pool of 2 SIMs rotated across separate devices and distant PIN codes within hours."""
    sim_pool = [ids.new_sim(), ids.new_sim()]
    # Distant locales so consecutive rows hop across physically impossible geography within hours.
    locales = list(LOCALE_SPECS.keys())
    rng.shuffle(locales)

    # Bridge the two SIM halves with a shared persona (fuzzy name + +/-1d DOB) so all k rows form 1 ring
    # despite using strictly distinct devices and fresh payout accounts.
    bridge_loc = locales[0]
    bridge_name, _, _ = names.sample_name(bridge_loc)
    bridge_dob = sample_dob(rng)
    used_variants: set[str] = {bridge_name}
    bridge_idx_a = 0
    bridge_idx_b = 1  # Uses sim_pool[1] while index 0 uses sim_pool[0]

    ts = sample_daytime_burst_start(rng, max_span_hours=8)
    rows: list[dict[str, str]] = []
    for i in range(size):
        if i > 0:
            ts += timedelta(minutes=rng.randint(18, 65), seconds=rng.randint(0, 59))
        sim = sim_pool[i % 2]
        loc = locales[i % len(locales)]
        pin = pick_pin_for_locale(loc, rng)
        dev, ch = ids.new_device()
        ifsc = pick_ifsc(pin, branches, rng, local_prob=0.75)
        payout = ids.new_payout(ifsc)

        if i == bridge_idx_a:
            app_name, app_dob = bridge_name, bridge_dob
        elif i == bridge_idx_b:
            app_name = perturb_name(bridge_name, rng, used_variants)
            app_dob = shift_dob(bridge_dob, rng, min_abs=1, max_abs=1)
        else:
            app_name, _, _ = names.sample_name(loc)
            app_dob = sample_dob(rng)

        rows.append(
            make_row(ts, app_name, app_dob, pin, dev, sim, payout, ifsc, sample_skewed_amount(rng), ch)
        )
    return rows


def build_identifier_rotation_relay(
    size: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Multi-hop relay sharing 1 rotating attribute per hop: device -> sim -> payout -> fuzzy name+dob."""
    loc = names.pick_locale()
    curr_name, _, _ = names.sample_name(loc)
    curr_dob = sample_dob(rng)
    curr_pin = pick_pin_for_locale(loc, rng)
    curr_dev, curr_ch = ids.new_device()
    curr_sim = ids.new_sim()
    curr_ifsc = pick_ifsc(curr_pin, branches, rng)
    curr_payout = ids.new_payout(curr_ifsc)
    used_variants: set[str] = {curr_name}

    ts = sample_daytime_burst_start(rng, max_span_hours=11)
    rows = [
        make_row(
            ts, curr_name, curr_dob, curr_pin, curr_dev, curr_sim, curr_payout,
            curr_ifsc, sample_skewed_amount(rng), curr_ch,
        )
    ]

    link_cycle = ("device", "sim", "payout", "fuzzy_id")
    for hop in range(1, size):
        ts += timedelta(minutes=rng.randint(20, 85), seconds=rng.randint(0, 59))
        link = link_cycle[(hop - 1) % len(link_cycle)]

        next_loc = names.pick_locale()
        next_pin = pick_pin_for_locale(next_loc, rng)
        next_name, _, _ = names.sample_name(next_loc)
        next_dob = sample_dob(rng)
        next_dev, next_ch = ids.new_device()
        next_sim = ids.new_sim()
        next_ifsc = pick_ifsc(next_pin, branches, rng)
        next_payout = ids.new_payout(next_ifsc)

        if link == "device":
            next_dev, next_ch = curr_dev, curr_ch
        elif link == "sim":
            next_sim = curr_sim
        elif link == "payout":
            next_payout = curr_payout
            next_ifsc = curr_ifsc
        elif link == "fuzzy_id":
            next_name = perturb_name(curr_name, rng, used_variants)
            next_dob = shift_dob(curr_dob, rng, min_abs=1, max_abs=1)
            used_variants.add(next_name)

        curr_name, curr_dob, curr_pin = next_name, next_dob, next_pin
        curr_dev, curr_ch = next_dev, next_ch
        curr_sim, curr_payout, curr_ifsc = next_sim, next_payout, next_ifsc

        rows.append(
            make_row(
                ts, curr_name, curr_dob, curr_pin, curr_dev, curr_sim, curr_payout,
                curr_ifsc, sample_skewed_amount(rng), curr_ch,
            )
        )
    return rows


def build_coordinated_branch_burst(
    size: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
    used_burst_slots: set[tuple[date, str, str]],
) -> list[dict[str, str]]:
    """Zero shared hardware/accounts; synchronized 01:00-04:00 burst at identical pin+ifsc & round amount."""
    ts, shared_pin, shared_ifsc, loc = pick_unique_night_branch(
        rng, names, branches, used_burst_slots
    )
    uniform_amount = rng.choice(UNIFORM_BURST_AMOUNTS)

    max_step_sec = max(60, (75 * 60) // max(1, size - 1))
    rows: list[dict[str, str]] = []
    for i in range(size):
        if i > 0:
            ts += timedelta(seconds=rng.randint(45, max_step_sec))
        app_name, _, _ = names.sample_name(loc)
        app_dob = sample_dob(rng)
        dev, ch = ids.new_device()
        sim = ids.new_sim()
        payout = ids.new_payout(shared_ifsc)
        rows.append(
            make_row(ts, app_name, app_dob, shared_pin, dev, sim, payout, shared_ifsc, uniform_amount, ch)
        )
    return rows


def build_bursting_mule_farm(
    size: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
    used_burst_slots: set[tuple[date, str, str]],
) -> list[dict[str, str]]:
    """Hybrid: late-night device farm with fuzzy IDs funneling into 2 mule payouts at same pin+ifsc."""
    ts, shared_pin, shared_ifsc, loc = pick_unique_night_branch(
        rng, names, branches, used_burst_slots
    )
    mule_payouts = [ids.new_payout(shared_ifsc), ids.new_payout(shared_ifsc)]

    num_devices = 1 if size <= 5 or rng.random() < 0.5 else 2
    farm_devs = [
        ids.new_device(channel=rng.choices(("android", "web"), weights=(0.9, 0.1), k=1)[0])
        for _ in range(num_devices)
    ]

    base_name, _, _ = names.sample_name(loc)
    base_dob = sample_dob(rng)
    used_variants: set[str] = {base_name}

    max_step_sec = max(60, (75 * 60) // max(1, size - 1))
    rows: list[dict[str, str]] = []
    for i in range(size):
        if i > 0:
            ts += timedelta(seconds=rng.randint(45, max_step_sec))
        dev, ch = farm_devs[0] if num_devices == 1 else farm_devs[i % 2]
        payout = mule_payouts[0] if i < size // 2 else mule_payouts[1]
        app_name = base_name if i == 0 else perturb_name(base_name, rng, used_variants)
        app_dob = base_dob if i == 0 else shift_dob(base_dob, rng, min_abs=1, max_abs=2)
        sim = ids.new_sim()
        rows.append(
            make_row(
                ts, app_name, app_dob, shared_pin, dev, sim, payout, shared_ifsc,
                sample_skewed_amount(rng), ch,
            )
        )
    return rows


def build_fuzzy_relay_chain(
    size: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Hybrid: relay where middle bridge has zero hardware/account overlap, linked only by fuzzy name+dob."""
    mid = size // 2  # Left: 0..mid-1, Right: mid..size-1, bridge at mid-1 -> mid

    loc = names.pick_locale()
    curr_name, _, _ = names.sample_name(loc)
    curr_dob = sample_dob(rng)
    curr_pin = pick_pin_for_locale(loc, rng)
    curr_dev, curr_ch = ids.new_device()
    curr_sim = ids.new_sim()
    curr_ifsc = pick_ifsc(curr_pin, branches, rng)
    curr_payout = ids.new_payout(curr_ifsc)
    used_variants: set[str] = {curr_name}

    ts = sample_daytime_burst_start(rng, max_span_hours=11)
    rows = [
        make_row(
            ts, curr_name, curr_dob, curr_pin, curr_dev, curr_sim, curr_payout,
            curr_ifsc, sample_skewed_amount(rng), curr_ch,
        )
    ]

    hw_links = ("device", "sim", "payout")
    for hop in range(1, size):
        ts += timedelta(minutes=rng.randint(20, 80), seconds=rng.randint(0, 59))
        next_loc = names.pick_locale()
        next_pin = pick_pin_for_locale(next_loc, rng)
        next_name, _, _ = names.sample_name(next_loc)
        next_dob = sample_dob(rng)
        next_dev, next_ch = ids.new_device()
        next_sim = ids.new_sim()
        next_ifsc = pick_ifsc(next_pin, branches, rng)
        next_payout = ids.new_payout(next_ifsc)

        if hop == mid:
            # Middle bridge: strictly zero hardware, SIM, payout, or branch overlap.
            while next_pin == curr_pin:
                next_pin = pick_pin_for_locale(names.pick_locale(), rng)
                next_ifsc = pick_ifsc(next_pin, branches, rng)
                next_payout = ids.new_payout(next_ifsc)
            next_name = perturb_name(curr_name, rng, used_variants)
            next_dob = shift_dob(curr_dob, rng, min_abs=1, max_abs=1)
        else:
            link = hw_links[(hop - 1) % len(hw_links)]
            if link == "device":
                next_dev, next_ch = curr_dev, curr_ch
            elif link == "sim":
                next_sim = curr_sim
            else:
                next_payout = curr_payout
                next_ifsc = curr_ifsc

        curr_name, curr_dob, curr_pin = next_name, next_dob, next_pin
        curr_dev, curr_ch = next_dev, next_ch
        curr_sim, curr_payout, curr_ifsc = next_sim, next_payout, next_ifsc

        rows.append(
            make_row(
                ts, curr_name, curr_dob, curr_pin, curr_dev, curr_sim, curr_payout,
                curr_ifsc, sample_skewed_amount(rng), curr_ch,
            )
        )
    return rows


FAMILY_BUILDERS: dict[str, Callable[..., list[dict[str, str]]]] = {
    "shared_payout_mule": build_shared_payout_mule,
    "device_farm_fuzzy_id": build_device_farm_fuzzy_id,
    "burner_sim_hopper": build_burner_sim_hopper,
    "identifier_rotation_relay": build_identifier_rotation_relay,
    "coordinated_branch_burst": build_coordinated_branch_burst,
    "bursting_mule_farm": build_bursting_mule_farm,
    "fuzzy_relay_chain": build_fuzzy_relay_chain,
}


# ---------------------------------------------------------------------------
# Stage A: Legitimate Background & Benign Hard Negatives
# ---------------------------------------------------------------------------


def build_repeat_borrowers(
    target_rows: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Generate ~1.5% legitimate repeat borrowers (same identity/device/SIM/account, 30-75d apart)."""
    rows: list[dict[str, str]] = []
    # Mix mostly 2-loan borrowers with a few 3-loan borrowers (~32-38d apart inside the 90-day window).
    while len(rows) + 2 <= target_rows:
        loc = names.pick_locale()
        full_name, _, _ = names.sample_name(loc)
        dob = sample_dob(rng, force_jan1=(rng.random() < 0.035))
        pin = pick_pin_for_locale(loc, rng)
        dev, ch = ids.new_device()
        sim = ids.new_sim()
        ifsc = pick_ifsc(pin, branches, rng)
        payout = ids.new_payout(ifsc)

        use_triplet = (len(rows) + 3 <= target_rows) and (rng.random() < 0.14)
        if use_triplet:
            d0 = rng.randint(0, 14)
            d1 = d0 + rng.randint(31, 37)
            d2 = d1 + rng.randint(31, 37)
            day_offsets = (d0, d1, d2)
        else:
            gap = rng.randint(30, 75)
            d0 = rng.randint(0, max(0, TOTAL_DAYS - 1 - gap))
            day_offsets = (d0, d0 + gap)

        for d_off in day_offsets:
            hour = rng.choices(range(24), weights=HOURLY_WEIGHTS, k=1)[0]
            ts = WINDOW_START + timedelta(
                days=d_off, hours=hour, minutes=rng.randint(0, 59), seconds=rng.randint(0, 59)
            )
            rows.append(
                make_row(
                    ts, full_name, dob, pin, dev, sim, payout, ifsc,
                    sample_skewed_amount(rng), ch,
                )
            )
    return rows


def build_household_pairs(
    target_rows: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Generate ~1.0% benign household/twin pairs sharing surname, pin, ifsc, or family device."""
    rows: list[dict[str, str]] = []
    num_pairs = target_rows // 2
    for idx in range(num_pairs):
        loc = names.pick_locale()
        _, first_a, last = names.sample_name(loc)
        _, first_b, _ = names.sample_name(loc)
        while first_b == first_a:
            _, first_b, _ = names.sample_name(loc)

        pin = pick_pin_for_locale(loc, rng)
        shared_ifsc = rng.choice(branches[pin])
        dob_a = sample_dob(rng)

        mode = idx % 3
        if mode == 0:
            # Shared family smartphone + surname + PIN + local IFSC, separate SIM & payout.
            shared_dev, ch = ids.new_device()
            dev_a = dev_b = shared_dev
            ch_a = ch_b = ch
            dob_b = sample_dob(rng)
        elif mode == 1:
            # Twins: identical DOB + surname + PIN + local IFSC, separate hardware & payout.
            dev_a, ch_a = ids.new_device()
            dev_b, ch_b = ids.new_device()
            dob_b = dob_a
        else:
            # Household members at same address PIN + bank branch IFSC + surname.
            dev_a, ch_a = ids.new_device()
            dev_b, ch_b = ids.new_device()
            dob_b = sample_dob(rng)

        ts_a = sample_diurnal_ts(rng)
        # Household members apply days/weeks apart, never in a synchronized burst.
        delta_days = rng.randint(5, 45)
        ts_b = ts_a + timedelta(days=delta_days)
        if ts_b > WINDOW_END:
            ts_b = ts_a - timedelta(days=delta_days)

        for full_name, dob, dev, ch, ts in (
            (f"{first_a} {last}", dob_a, dev_a, ch_a, ts_a),
            (f"{first_b} {last}", dob_b, dev_b, ch_b, ts_b),
        ):
            sim = ids.new_sim()
            ifsc = shared_ifsc if mode in (1, 2) or rng.random() < 0.6 else pick_ifsc(pin, branches, rng)
            payout = ids.new_payout(ifsc)
            rows.append(
                make_row(ts, full_name, dob, pin, dev, sim, payout, ifsc, sample_skewed_amount(rng), ch)
            )
    return rows


def build_legitimate_background(
    count: int,
    rng: random.Random,
    names: NameGenerator,
    ids: IdFactory,
    branches: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Generate unique honest background applications with occasional Jan-1 DOBs and common names."""
    rows: list[dict[str, str]] = []
    for _ in range(count):
        loc = names.pick_locale()
        pin = pick_pin_for_locale(loc, rng)
        if rng.random() < 0.014:
            full_name = rng.choice(COMMON_NAMES)
        else:
            full_name, _, _ = names.sample_name(loc)
        dob = sample_dob(rng, force_jan1=(rng.random() < 0.036))
        dev, ch = ids.new_device()
        sim = ids.new_sim()
        ifsc = pick_ifsc(pin, branches, rng)
        payout = ids.new_payout(ifsc)
        ts = sample_diurnal_ts(rng)
        rows.append(
            make_row(ts, full_name, dob, pin, dev, sim, payout, ifsc, sample_skewed_amount(rng), ch)
        )
    return rows


# ---------------------------------------------------------------------------
# Stage C: Validation & Export
# ---------------------------------------------------------------------------


def validate_dataset(
    app_rows: list[dict[str, str]],
    label_rows: list[dict[str, str]],
    expected_rows: int,
    active_families: list[str],
    ring_meta: dict[str, str],
) -> None:
    """Run strict schema, competition rule, and referential integrity assertions."""
    assert len(app_rows) == expected_rows, f"Expected {expected_rows} rows, got {len(app_rows)}"
    assert list(app_rows[0].keys()) == CSV_COLUMNS, f"Unexpected columns: {list(app_rows[0].keys())}"

    seen_app_ids: set[str] = set()
    account_to_ifsc: dict[str, str] = {}

    for r in app_rows:
        aid = r["application_id"]
        assert RE_APP_ID.match(aid), f"Invalid application_id: {aid}"
        assert aid not in seen_app_ids, f"Duplicate application_id: {aid}"
        seen_app_ids.add(aid)

        assert RE_TS.match(r["ts"]), f"Invalid ts format: {r['ts']}"
        dt = datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%S")
        assert WINDOW_START <= dt <= WINDOW_END, f"ts outside 90-day window: {r['ts']}"

        assert r["name"] and r["name"].isascii() and "," not in r["name"], f"Invalid name: {r['name']}"
        assert RE_DOB.match(r["dob"]), f"Invalid dob format: {r['dob']}"
        dob_dt = datetime.strptime(r["dob"], "%Y-%m-%d").date()
        assert date(1960, 1, 1) <= dob_dt <= date(2008, 12, 31), f"Out-of-range dob: {r['dob']}"

        assert RE_PIN.match(r["pin_code"]), f"Invalid pin_code: {r['pin_code']}"
        assert r["device_id"], "Empty device_id"
        assert r["sim_hash"], "Empty sim_hash"
        assert r["payout_account_hash"], "Empty payout_account_hash"
        assert RE_IFSC.match(r["ifsc"]), f"Invalid ifsc: {r['ifsc']}"

        # Invariant: a single payout account lives at exactly one IFSC branch.
        acct = r["payout_account_hash"]
        expected_ifsc = account_to_ifsc.setdefault(acct, r["ifsc"])
        assert expected_ifsc == r["ifsc"], (
            f"Payout account {acct} appeared with multiple IFSCs: {expected_ifsc} vs {r['ifsc']}"
        )

        amt = int(r["amount"])
        assert 1000 <= amt <= 50000, f"Amount out of range: {amt}"
        assert r["channel"] in CHANNELS, f"Invalid channel: {r['channel']}"

    if expected_rows == 5000:
        assert 100 <= len(label_rows) <= 500, f"labels count {len(label_rows)} outside [100, 500]"
    else:
        lo = max(1, int(0.02 * expected_rows))
        hi = max(lo, int(0.10 * expected_rows))
        assert lo <= len(label_rows) <= hi, f"labels count {len(label_rows)} outside [{lo}, {hi}]"

    labelled_ids: set[str] = set()
    ring_counts: Counter[str] = Counter()
    for lbl in label_rows:
        assert list(lbl.keys()) == LABEL_COLUMNS
        aid = lbl["application_id"]
        rid = lbl["ring_id"]
        assert aid in seen_app_ids, f"Labelled application_id missing in applications.csv: {aid}"
        assert aid not in labelled_ids, f"Duplicate labelled application_id: {aid}"
        labelled_ids.add(aid)
        ring_counts[rid] += 1

    assert len(ring_counts) >= 3, f"Expected >= 3 rings, got {len(ring_counts)}"
    for rid, cnt in ring_counts.items():
        assert 4 <= cnt <= 9, f"Ring {rid} size {cnt} outside [4, 9]"
        assert ring_meta[rid] in active_families, f"Unexpected family {ring_meta[rid]} for {rid}"


def generate_dataset(
    out_dir: Path,
    rows: int = 5000,
    fraud_ratio: float = 0.064,
    seed: int = 2026,
    excluded_families: list[str] | None = None,
) -> dict[str, object]:
    """Generate applications.csv and labels.csv deterministically and validate outputs."""
    excluded_set = set(excluded_families or [])
    unknown = excluded_set - set(ALL_FAMILIES)
    if unknown:
        raise ValueError(f"Unknown attack family name(s): {sorted(unknown)}. Valid: {list(ALL_FAMILIES)}")

    active_families = [f for f in ALL_FAMILIES if f not in excluded_set]
    if not active_families:
        raise ValueError("Cannot exclude all attack families; at least one must remain active.")

    rng = random.Random(seed)
    names = NameGenerator(seed=seed)
    ids = IdFactory(rng=rng)
    branches = build_branch_catalog(seed=seed)

    target_fraud_rows = round(rows * fraud_ratio)
    ring_plan = allocate_ring_sizes(target_fraud_rows, active_families, rng)

    tagged_records: list[tuple[dict[str, str], str | None]] = []
    ring_meta: dict[str, str] = {}
    family_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"rings": 0, "rows": 0})

    # Build raw rings in deterministic family order, then shuffle ring IDs so numbering does not leak family.
    used_burst_slots: set[tuple[date, str, str]] = set()
    raw_rings: list[tuple[str, list[dict[str, str]]]] = []
    for fam in active_families:
        builder = FAMILY_BUILDERS[fam]
        for sz in ring_plan[fam]:
            if fam in ("coordinated_branch_burst", "bursting_mule_farm"):
                ring_rows = builder(sz, rng, names, ids, branches, used_burst_slots)
            else:
                ring_rows = builder(sz, rng, names, ids, branches)
            raw_rings.append((fam, ring_rows))
            family_stats[fam]["rings"] += 1
            family_stats[fam]["rows"] += len(ring_rows)

    rng.shuffle(raw_rings)
    for idx, (fam, ring_rows) in enumerate(raw_rings, start=1):
        rid = f"R{idx:02d}" if len(raw_rings) < 100 else f"R{idx:03d}"
        ring_meta[rid] = fam
        for r in ring_rows:
            tagged_records.append((r, rid))

    fraud_count = len(tagged_records)
    honest_budget = rows - fraud_count
    if honest_budget < 0:
        raise ValueError(f"Fraud rows ({fraud_count}) exceed total rows ({rows}).")

    repeat_target = min(honest_budget, round(rows * 0.015))
    repeat_rows = build_repeat_borrowers(repeat_target, rng, names, ids, branches)

    household_target = min(honest_budget - len(repeat_rows), round(rows * 0.010))
    household_rows = build_household_pairs(household_target, rng, names, ids, branches)

    bg_count = honest_budget - len(repeat_rows) - len(household_rows)
    bg_rows = build_legitimate_background(bg_count, rng, names, ids, branches)

    for r in repeat_rows + household_rows + bg_rows:
        tagged_records.append((r, None))

    # Stage C: shuffle all rows, assign sequential IDs, write CSVs, validate.
    rng.shuffle(tagged_records)
    width = max(5, len(str(rows)))
    app_rows: list[dict[str, str]] = []
    label_rows: list[dict[str, str]] = []

    for idx, (row, rid) in enumerate(tagged_records, start=1):
        aid = f"A{idx:0{width}d}"
        row["application_id"] = aid
        app_rows.append(row)
        if rid is not None:
            label_rows.append({"application_id": aid, "ring_id": rid})

    validate_dataset(app_rows, label_rows, rows, active_families, ring_meta)

    out_dir.mkdir(parents=True, exist_ok=True)
    app_path = out_dir / "applications.csv"
    lbl_path = out_dir / "labels.csv"

    with app_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(app_rows)

    with lbl_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(label_rows)

    return {
        "out_dir": str(out_dir),
        "rows": len(app_rows),
        "fraud_rows": len(label_rows),
        "fraud_pct": round(100.0 * len(label_rows) / len(app_rows), 2),
        "num_rings": len(ring_meta),
        "excluded_families": sorted(excluded_set),
        "active_families": active_families,
        "family_breakdown": {fam: dict(family_stats[fam]) for fam in active_families},
        "hard_negatives": {
            "repeat_borrower_rows": len(repeat_rows),
            "household_twin_rows": len(household_rows),
        },
        "indic_faker_used": bool(names._indic),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Deterministic synthetic data generator for PS-02: One Person, Many Phones."
    )
    ap.add_argument(
        "--out-dir",
        default="testcases",
        help="Output directory for applications.csv and labels.csv (default: testcases)",
    )
    ap.add_argument("--rows", type=int, default=5000, help="Total application rows (default: 5000)")
    ap.add_argument("--fraud-ratio", type=float, default=0.064, help="Target fraud fraction (default: 0.064)")
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed (default: 2026)")
    ap.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Attack family to exclude for LOFO splits (repeatable or comma-separated)",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    excluded: list[str] = []
    for item in args.exclude_family:
        excluded.extend(part.strip() for part in item.split(",") if part.strip())

    summary = generate_dataset(
        out_dir=Path(args.out_dir),
        rows=args.rows,
        fraud_ratio=args.fraud_ratio,
        seed=args.seed,
        excluded_families=excluded,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()