"""PS-02 synthetic lending data: 15 fraud attack families + 5 hard-negative groups.

generate_dataset() returns (applications, labels, er_ground_truth) DataFrames.
Run as a script to write the three CSV files.

Assumptions:
  * The default time span is 180 days. Under randomize_regime the span is 31-180 days;
    batches shorter than 97 days cannot hold a > 90-day recycled SIM, so that group
    is left out of those batches. Repeat-borrower gaps are capped at span - 1.
  * Family 10 has 2 rows per ring (12 rings); Family 15 has 7 rows per ring
    (3 spokes, broker, 3 leaves).
"""
import argparse
import os
import random
from datetime import date, datetime, timedelta

import pandas as pd

APPLICATION_COLUMNS = [
    "application_id", "ts", "name", "dob", "pin_code", "device_id", "sim_hash",
    "payout_account_hash", "ifsc", "amount", "channel",
]
LABEL_COLUMNS = ["application_id", "is_fraud", "ring_id", "attack_family"]
TRUTH_COLUMNS = ["application_id", "true_person_id", "true_sim_session_id",
                 "hard_negative_type"]

FAMILIES = [
    "F01_shared_payout_funnel", "F02_device_farm_id_tweaks", "F03_recycled_burner_sim",
    "F04_identifier_rotation_chain", "F05_coordinated_script_burst",
    "F06_agent_straw_borrowers", "F07_slow_drip_sleeper", "F08_pure_identity_reuse",
    "F09_cross_channel_mesh", "F10_small_tight_pair", "F11_first_party_stacking",
    "F12_test_and_drain", "F13_geo_teleport_device", "F14_nocturnal_emulator_sweep",
    "F15_hub_spoke_broker",
]
HARD_NEGATIVES = [
    "honest_repeat_borrower", "family_shared_phone", "busy_daytime_branch",
    "recycled_sim", "honest_commuter",
]

MALE = ("Amit Rahul Suresh Ramesh Rajesh Sanjay Vijay Ajay Deepak Manoj Anil Sunil Ravi "
        "Arjun Vikram Karthik Prakash Ashok Dinesh Mahesh Naveen Rohit Sachin Saurabh "
        "Sourabh Gaurav Nitin Pankaj Alok Vivek Abhishek Harish Girish Mukesh Yogesh "
        "Kishore Santosh Pradeep Sandeep Kuldeep Manish Ankit Kiran Debojit Bikash "
        "Pranjal Hemanta Jitendra Surendra Narendra Lokesh Senthil Murugan Venkatesh "
        "Srinivas Joseph Thomas Harpreet Gurpreet Mohammed Irfan Imran Salman Arif").split()
FEMALE = ("Priya Neha Sneha Riya Pooja Anjali Sunita Anita Kavita Rupali Rekha Meena "
          "Seema Geeta Sita Lakshmi Divya Swati Shreya Nisha Ritu Komal Jyoti Aarti "
          "Bharati Mamata Moushumi Nabanita Deepika Aishwarya Revathi Meenakshi Gayathri "
          "Harini Sushma Vandana Archana Kalpana Shalini Preeti Sonal Farida Nasreen "
          "Shabnam Ayesha Simran Manpreet Mary Juli Pinki").split()
SURNAMES = ("Sharma Verma Das Nair Kalita Singh Gupta Patel Patil Tiwari Tewari Mishra Jha "
            "Yadav Choudhury Chatterjee Banerjee Mukherjee Ghosh Bose Dutta Saikia Deka "
            "Bora Reddy Rao Naidu Iyer Menon Pillai Kumar Joshi Kulkarni Deshmukh Jain "
            "Agarwal Meena Gill Sandhu Ansari Khan Sheikh Hussain Fernandes Dsouza Roy "
            "Sinha Pandey Shukla Dubey Thakur Chauhan Rathore Shekhawat Hegde Shetty "
            "Gowda Krishnan Raman Baruah Hazarika Mahato Paswan Prasad Saxena").split()
MUSLIM_SURNAMES = ["Ansari", "Khan", "Sheikh", "Hussain"]
MIDDLES_M = ["Kumar", "Kumar", "Singh", "Prasad", "Lal", "Chandra", "Nath", "Mohan"]
MIDDLES_F = ["Kumari", "Kumari", "Devi", "Rani", "Bala"]

# region -> (first pin of the region, state-neutral bank codes used there)
REGIONS = [781000, 851100, 800000, 302000, 110000, 400000, 560000, 600000, 700000,
           500000, 226000, 682000, 411000]
BANKS = ["SBIN", "HDFC", "ICIC", "UTIB", "BARB", "PUNB", "IDIB", "UBIN", "CNRB"]

# (given name A, given name B, gender A, gender B)
NAMED_TWINS = [("Neha", "Sneha", "F", "F"), ("Priya", "Riya", "F", "F"),
               ("Ravi", "Rani", "M", "F"), ("Anil", "Anila", "M", "F")]
KNOWN_LIMIT_TWINS = [("Ankit", "Ankita", "M", "F"), ("Kiran", "Karan", "F", "M"),
                     ("Ramesh", "Rajesh", "M", "M")]

BASE_TIME = datetime(2026, 4, 1)


class _Builder(object):
    def __init__(self, n_rows, seed, randomize_regime):
        self.rng = random.Random(seed)
        self.n_rows = n_rows
        self.randomize = randomize_regime
        if randomize_regime:
            self.fraud_rate = self.rng.uniform(0.03, 0.10)
            self.span = self.rng.randint(31, 180)
            self.typo_rate = self.rng.uniform(0.25, 0.75)
            self.size_bias = self.rng.uniform(0.6, 1.6)
        else:
            self.fraud_rate, self.span, self.typo_rate, self.size_bias = 0.075, 180, 0.5, 1.0
        self.rows = []
        self.identities = set()
        self.person_total = 0
        self.ring_total = 0
        self.pins = []
        self.branches = {}
        for base in REGIONS:
            for offset in self.rng.sample(range(1, 90), 24):
                pin = str(base + offset)
                self.pins.append(pin)
                self.branches[pin] = [self._ifsc() for _ in range(self.rng.randint(1, 3))]

    # -- primitive values ---------------------------------------------------
    def _ifsc(self, bank=None):
        return "%s0%06d" % (bank or self.rng.choice(BANKS), self.rng.randrange(1000000))

    def _hex(self):
        return "%016x" % self.rng.getrandbits(64)

    def device(self):
        return "d_" + self._hex()

    def ids(self):
        return {"dev": self.device(), "sim": self._hex(), "acc": self._hex()}

    def pin(self):
        return self.rng.choice(self.pins)

    def ifsc(self, pin):
        return self.rng.choice(self.branches[pin])

    def channel(self):
        return "android" if self.rng.random() < 0.72 else "web"

    def amount(self, low=1000, high=50000):
        step = 1000 if self.rng.random() < 0.6 else 500
        if self.rng.random() < 0.05:
            return self.rng.randint(low, high)
        return self.rng.randint((low + step - 1) // step, high // step) * step

    def size(self, low, high):
        position = self.rng.random() ** (1.0 / self.size_bias)
        return min(high, low + int(position * (high - low + 1)))

    # -- time -----------------------------------------------------------------
    def at(self, day, hour_low=8.0, hour_high=22.0):
        seconds = int(self.rng.uniform(hour_low, hour_high) * 3600)
        return BASE_TIME + timedelta(days=day, seconds=seconds)

    def background_time(self):
        day = self.rng.randrange(self.span)
        if self.rng.random() < 0.035:
            return self.at(day, 0.0, 6.0)
        return self.at(day, 7.0, 23.5)

    def start_day(self, duration_days=0):
        return self.rng.randint(0, max(0, self.span - 1 - int(duration_days)))

    def spread(self, count, max_days):
        """count ordered daytime timestamps inside a window of at most max_days."""
        length = min(max_days, self.span - 1)
        first = self.start_day(length)
        days = [first] + [first + self.rng.randint(0, length) for _ in range(count - 1)]
        return sorted(self.at(d) for d in days)

    # -- people ---------------------------------------------------------------
    def dob(self, allow_default=True):
        born = date(1966, 1, 1) + timedelta(days=self.rng.randrange(40 * 365))
        if allow_default and self.rng.random() < 0.03:
            born = date(born.year, 1, 1)
        elif not allow_default and born.month == 1 and born.day == 1:
            born = born.replace(day=2)
        return born

    def person(self, first=None, last=None, gender=None, dob=None, allow_default=True,
               middle=None):
        rng = self.rng
        while True:
            sex = gender or ("M" if rng.random() < 0.62 else "F")
            given = first or rng.choice(MALE if sex == "M" else FEMALE)
            if given == "Mohammed" or given in ("Irfan", "Imran", "Salman", "Arif"):
                family = last or rng.choice(MUSLIM_SURNAMES)
            else:
                family = last or rng.choice(SURNAMES)
            mid = middle
            if mid is None:
                mid = ""
                if rng.random() < 0.16:
                    mid = rng.choice(MIDDLES_M if sex == "M" else MIDDLES_F)
            born = dob or self.dob(allow_default)
            key = (given.lower(), mid.lower(), family.lower(), born)
            if key not in self.identities:
                break
        self.identities.add(key)
        self.person_total += 1
        return {"id": "T%05d" % self.person_total, "first": given, "middle": mid,
                "last": family, "sex": sex, "dob": born}

    @staticmethod
    def full_name(p):
        return " ".join(part for part in (p["first"], p["middle"], p["last"]) if part)

    def honorific(self, p, name):
        if p["sex"] == "M":
            title = self.rng.choice(["Mr.", "Mr", "Shri", "Dr."])
        else:
            title = self.rng.choice(["Mrs.", "Ms.", "Smt.", "Miss", "Dr."])
        return "%s %s" % (title, name)

    # -- KYC noise ------------------------------------------------------------
    def _typo(self, token):
        i = self.rng.randrange(1, len(token))
        letter = self.rng.choice("aeiounrstlm")
        kind = self.rng.choice(["sub", "del", "ins"])
        if kind == "sub":
            return token[:i] + letter + token[i + 1:]
        if kind == "del":
            return token[:i] + token[i + 1:]
        return token[:i] + letter + token[i:]

    def _phonetic_variant(self, token):
        rules = [("aa", "a"), ("ee", "i"), ("oo", "u"), ("sh", "s"), ("v", "w"),
                 ("th", "t"), ("i", "ee"), ("u", "oo"), ("y", "i"), ("au", "ou"),
                 ("e", "a")]
        low = token.lower()
        options = [(a, b) for a, b in rules if low.find(a, 1) > 0]
        if not options:
            return token
        a, b = self.rng.choice(options)
        at = low.find(a, 1)
        return (low[:at] + b + low[at + len(a):]).capitalize()

    def noisy(self, p, allow_initial=True):
        """One KYC variant of a person as (name, dob)."""
        rng = self.rng
        first, mid, last, born = p["first"], p["middle"], p["last"], p["dob"]
        kinds = ["honorific", "dob_day"]
        if first == "Mohammed":
            kinds += ["md", "md", "md"]
        if self._phonetic_variant(first) != first:
            kinds += ["phonetic", "phonetic"]
        if len(last) >= 5:
            kinds.append("typo")
        if len(first) >= 4:
            kinds.append("transpose")
        if mid:
            kinds += ["middle_drop", "middle_drop"]
        if born.day <= 12 and born.day != born.month:
            kinds.append("dob_swap")
        if allow_initial:
            kinds.append("initial")
        kind = rng.choice(kinds)

        if kind == "md":
            first = rng.choice(["Md.", "Mohd.", "Muhammad"])
        elif kind == "phonetic":
            first = self._phonetic_variant(first)
        elif kind == "typo":
            last = self._typo(last)
        elif kind == "transpose":
            i = rng.randrange(1, len(first) - 1)
            first = first[:i] + first[i + 1] + first[i] + first[i + 2:]
        elif kind == "middle_drop":
            mid = ""
        elif kind == "dob_day":
            born = born + timedelta(days=rng.choice([-1, 1]))
        elif kind == "dob_swap":
            born = date(born.year, born.day, born.month)

        name = self.full_name({"first": first, "middle": mid, "last": last})
        if kind == "honorific":
            name = self.honorific(p, name)
        elif kind == "initial":
            if mid:
                name = "%s%s %s" % (p["first"][0], mid[0], last)    # SK Sharma
            elif rng.random() < 0.5:
                name = "%s. %s" % (p["first"][0], last)             # R. Kalita
            else:
                name = "%s %s." % (last, p["first"][0])             # Nair K.
        return name, born

    # -- row emission ---------------------------------------------------------
    def add(self, ts, person, ids, pin, ifsc=None, amount=None, channel=None,
            family="", ring="", hard="", variant=None, sim_session=0):
        name, born = variant or (self.full_name(person), person["dob"])
        self.rows.append({
            "ts": ts, "name": name, "dob": born.strftime("%d-%m-%Y"), "pin_code": pin,
            "device_id": ids["dev"], "sim_hash": ids["sim"],
            "payout_account_hash": ids["acc"], "ifsc": ifsc or self.ifsc(pin),
            "amount": int(amount if amount is not None else self.amount()),
            "channel": channel or self.channel(),
            "is_fraud": 1 if family else 0, "ring_id": ring, "attack_family": family,
            "true_person_id": person["id"],
            "true_sim_session_id": "%s_s%d" % (ids["sim"], sim_session),
            "hard_negative_type": hard,
        })

    def maybe_noisy(self, person, index, allow_initial=True):
        """The first application is always clean; later ones carry noise at typo_rate."""
        if index > 0 and self.rng.random() < self.typo_rate:
            return self.noisy(person, allow_initial)
        return None

    # =========================================================================
    # Fraud families. Each builds one ring of about `size` rows.
    # =========================================================================
    def f01(self, size, tag):
        acc = self._hex()
        for ts in self.spread(size, 20):
            ids = self.ids()
            ids["acc"] = acc
            self.add(ts, self.person(), ids, self.pin(), **tag)

    def f02(self, size, tag):
        person = self.person(allow_default=False)
        dev, pin = self.device(), self.pin()
        for k, ts in enumerate(self.spread(size, 6)):
            ids = self.ids()
            ids["dev"] = dev
            variant = None
            if k > 0:
                variant = self.noisy(person, allow_initial=False)
            self.add(ts, person, ids, pin, variant=variant, **tag)

    def f03(self, size, tag):
        sim = self._hex()
        for ts, pin in zip(self.spread(size, 60), self.rng.sample(self.pins, size)):
            ids = self.ids()
            ids["sim"] = sim
            self.add(ts, self.person(), ids, pin, **tag)

    def f04(self, size, tag):
        chain = [self.ids() for _ in range(size)]
        for k in range(1, size):
            key = ("dev", "sim", "acc")[(k - 1) % 3]
            chain[k][key] = chain[k - 1][key]
        for ids, ts in zip(chain, self.spread(size, 5)):
            self.add(ts, self.person(), ids, self.pin(), **tag)

    def f05(self, size, tag):
        pin = self.pin()
        start = self.at(self.start_day(), 10.0, 20.0)
        amount = self.amount(15000, 45000)
        offsets = sorted(self.rng.sample(range(0, 840), size))
        for offset, bank in zip(offsets, self.rng.sample(BANKS * 2, size)):
            self.add(start + timedelta(seconds=offset), self.person(), self.ids(), pin,
                     ifsc=self._ifsc(bank), amount=amount, channel="web", **tag)

    def f06(self, size, tag):
        pin = self.pin()
        ifsc = self.ifsc(pin)
        hours = self.rng.uniform(1.0, 6.0)
        start = self.at(self.start_day(), 9.0, 18.0 - hours)
        offsets = sorted(self.rng.sample(range(int(hours * 3600)), size))
        for offset in offsets:
            self.add(start + timedelta(seconds=offset), self.person(), self.ids(), pin,
                     ifsc=ifsc, amount=self.amount(40000, 50000), **tag)

    def f07(self, size, tag):
        key = self.rng.choice(["acc", "sim"])
        shared = self._hex()
        length = min(self.rng.randint(20, 85), self.span - 1)
        first = self.start_day(length)
        days = [first + round(length * k / (size - 1.0)) for k in range(size)]
        for day in days:
            ids = self.ids()
            ids[key] = shared
            self.add(self.at(day), self.person(), ids, self.pin(), **tag)

    def f08(self, size, tag):
        person = self.person(allow_default=False)
        for k, ts in enumerate(self.spread(size, 45)):
            name = self.full_name(person)
            if k > 0 and self.rng.random() < self.typo_rate:
                name = self.honorific(person, name)     # normalises to the same name
            self.add(ts, person, self.ids(), self.pin(), variant=(name, person["dob"]),
                     **tag)

    def f09(self, size, tag):
        people = [self.person(allow_default=False) for _ in range(2)]
        devs = [self.device(), self.device()]
        sims = [self._hex(), self._hex()]
        accs = [self._hex(), self._hex()]
        pin = self.pin()
        combos = [(0, 0, 0), (0, 0, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0), (1, 0, 1), (0, 1, 1)]
        seen = [0, 0]
        for k, ts in enumerate(self.spread(size, 4)):
            d, s, a = combos[k % len(combos)]
            who = k % 2
            ids = {"dev": devs[d], "sim": sims[s], "acc": accs[a]}
            variant = self.maybe_noisy(people[who], seen[who])
            seen[who] += 1
            self.add(ts, people[who], ids, pin, channel=("android", "web")[k % 2],
                     variant=variant, **tag)

    def f10(self, size, tag):
        first_ids, second_ids = self.ids(), self.ids()
        second_ids["dev"] = first_ids["dev"]
        other = self.rng.choice(["acc", "sim"])
        second_ids["acc"] = first_ids["acc"]
        if other == "sim":
            second_ids["sim"] = first_ids["sim"]
        pin = self.pin()
        start = self.at(self.start_day(), 9.0, 21.0)
        self.add(start, self.person(), first_ids, pin, **tag)
        self.add(start + timedelta(seconds=self.rng.randint(40, 570)), self.person(),
                 second_ids, pin, **tag)

    def f11(self, size, tag):
        person, ids, pin = self.person(), self.ids(), self.pin()
        ifsc, amount = self.ifsc(pin), self.amount(20000, 50000)
        start = self.at(self.start_day(), 8.0, 23.0)
        window = self.rng.randint(60, 1190)
        offsets = [0] + sorted(self.rng.sample(range(1, window), size - 1))
        for k, offset in enumerate(offsets):
            self.add(start + timedelta(seconds=offset), person, ids, pin, ifsc=ifsc,
                     amount=amount, channel=("android", "web")[k % 2], **tag)

    def f12(self, size, tag):
        key = self.rng.choice(["acc", "sim"])
        shared = self._hex()
        start = self.at(self.start_day(), 9.0, 19.0)
        gaps = [0] + sorted(self.rng.sample(range(15 * 60, 90 * 60), size - 1))
        for k, gap in enumerate(gaps):
            ids = self.ids()
            ids[key] = shared
            amount = self.amount(1000, 2000) if k == 0 else self.amount(40000, 50000)
            self.add(start + timedelta(seconds=gap), self.person(), ids, self.pin(),
                     amount=amount, **tag)

    def f13(self, size, tag):
        dev = self.device()
        by_zone = {}
        for pin in self.pins:
            by_zone.setdefault(pin[0], []).append(pin)
        zones = self.rng.sample(sorted(by_zone), 3)
        start = self.at(self.start_day(), 8.0, 22.0)
        offsets = [0] + sorted(self.rng.sample(range(60, 28 * 60), size - 1))
        for k, offset in enumerate(offsets):
            ids = self.ids()
            ids["dev"] = dev
            self.add(start + timedelta(seconds=offset), self.person(), ids,
                     self.rng.choice(by_zone[zones[k % 3]]), **tag)

    def f14(self, size, tag):
        pin = self.pin()
        ifsc = self.ifsc(pin)
        ts = self.at(self.start_day(), 0.0, 3.75)
        for _ in range(size):
            self.add(ts, self.person(), self.ids(), pin, ifsc=ifsc, channel="android", **tag)
            ts += timedelta(seconds=self.rng.randint(120, 300))

    def f15(self, size, tag):
        broker = self.ids()
        spokes = [self.ids() for _ in range(3)]
        leaves = [self.ids() for _ in range(3)]
        for spoke, key in zip(spokes, ("dev", "sim", "acc")):
            spoke[key] = broker[key]
        for leaf, spoke, key in zip(leaves, spokes, ("acc", "dev", "sim")):
            leaf[key] = spoke[key]
        times = self.spread(7, 10)
        for ids, ts in zip(spokes + [broker] + leaves, times):
            self.add(ts, self.person(), ids, self.pin(), **tag)

    def build_fraud(self):
        # family -> (min size, max size)
        sizes = [(4, 8), (4, 6), (4, 6), (4, 4), (5, 10), (4, 8), (3, 5), (3, 6),
                 (4, 7), (2, 2), (4, 6), (4, 6), (3, 5), (4, 8), (7, 7)]
        quota = max(1, int(round(self.n_rows * self.fraud_rate / 15.0)))
        for number, (name, (low, high)) in enumerate(zip(FAMILIES, sizes), start=1):
            build = getattr(self, "f%02d" % number)
            remaining = quota
            made = 0
            while made == 0 or remaining >= low:
                size = self.size(low, high)
                if 0 < remaining - size < low:      # avoid an unfillable remainder
                    if remaining <= high:
                        size = remaining
                    else:
                        size = max(low, remaining - low)
                size = max(low, min(size, remaining if remaining >= low else low))
                self.ring_total += 1
                build(size, {"family": name, "ring": "R%04d" % self.ring_total})
                remaining -= size
                made += 1

    # =========================================================================
    # Hard negatives (all clean)
    # =========================================================================
    def scaled(self, count):
        return max(1, int(round(count * self.n_rows / 5000.0)))

    def hn_repeat_borrowers(self):
        for _ in range(self.scaled(80)):
            person, ids, pin = self.person(), self.ids(), self.pin()
            ifsc = self.ifsc(pin)
            gap_high = min(90, self.span - 1)
            count = 3 if self.rng.random() < 0.4 and self.span > 61 else 2
            while True:
                gaps = [self.rng.randint(30, max(30, gap_high)) for _ in range(count - 1)]
                if sum(gaps) <= self.span - 1:
                    break
            day = self.start_day(sum(gaps))
            for k in range(count):
                variant = self.maybe_noisy(person, k)
                self.add(self.at(day), person, ids, pin, ifsc=ifsc, variant=variant,
                         hard="honest_repeat_borrower")
                if k < count - 1:
                    day += gaps[k]

    def _family_pair(self, a, b, pin):
        dev = self.device()
        day = self.start_day(12)
        second_day = day + self.rng.randint(1, 12)
        for person, when in ((a, day), (b, second_day)):
            ids = self.ids()
            ids["dev"] = dev
            self.add(self.at(when), person, ids, pin, hard="family_shared_phone")

    def hn_family_phones(self):
        total = self.scaled(40)
        plan = []
        for k in range(total):
            if k % 40 < 20:
                plan.append(NAMED_TWINS[k % 4])
            elif k % 40 < 26:
                plan.append(KNOWN_LIMIT_TWINS[k % 3])
            else:
                plan.append(None)
        for spec in plan:
            surname = self.rng.choice(SURNAMES)
            pin = self.pin()
            if spec:                                    # twins: same DOB
                born = self.dob(allow_default=False)
                a = self.person(spec[0], surname, spec[2], born, middle="")
                b = self.person(spec[1], surname, spec[3], born, middle="")
            else:                                       # relatives: different DOBs
                a = self.person(last=surname)
                b = self.person(last=surname)
            self._family_pair(a, b, pin)

    def hn_busy_branches(self):
        for _ in range(self.scaled(22)):
            pin = self.pin()
            ifsc = self._ifsc(self.rng.choice(["SBIN", "HDFC"]))
            start = self.at(self.start_day(), 10.0, 15.0)
            for offset in self.rng.sample(range(7200), self.rng.randint(5, 8)):
                self.add(start + timedelta(seconds=offset), self.person(), self.ids(), pin,
                         ifsc=ifsc, hard="busy_daytime_branch")

    def hn_recycled_sims(self):
        if self.span < 97:
            return
        for _ in range(self.scaled(30)):
            sim = self._hex()
            gap = self.rng.randint(95, self.span - 1)
            day = self.start_day(gap + 1)
            early, late = self.ids(), self.ids()
            early["sim"] = late["sim"] = sim
            self.add(self.at(day), self.person(), early, self.pin(), hard="recycled_sim")
            self.add(self.at(day + gap), self.person(), late, self.pin(),
                     hard="recycled_sim", sim_session=1)

    def hn_commuters(self):
        for _ in range(self.scaled(40)):
            person, ids = self.person(), self.ids()
            home = self.pin()
            work = str(int(home) + 1)
            self.branches.setdefault(work, [self._ifsc()])
            day = self.start_day(20)
            self.add(self.at(day, 7.0, 10.0), person, ids, home,
                     hard="honest_commuter")
            later = day + self.rng.choice([0, 0, self.rng.randint(1, 20)])
            self.add(self.at(later, 18.5, 22.0), person, ids, work,
                     variant=self.maybe_noisy(person, 1), hard="honest_commuter")

    # =========================================================================
    # Background traffic
    # =========================================================================
    def build_background(self):
        while len(self.rows) < self.n_rows:
            person, pin = self.person(), self.pin()
            variant = None
            roll = self.rng.random()
            name = self.full_name(person)
            if roll < 0.06:
                variant = (self.honorific(person, name), person["dob"])
            elif roll < 0.09:
                variant = ("%s %s" % (person["last"], person["first"][0]), person["dob"])
            elif person["first"] == "Mohammed" and roll < 0.6:
                variant = ("%s %s" % (self.rng.choice(["Md.", "Mohd."]), person["last"]),
                           person["dob"])
            self.add(self.background_time(), person, self.ids(), pin, variant=variant)

    def build(self):
        self.build_fraud()
        self.hn_repeat_borrowers()
        self.hn_family_phones()
        self.hn_busy_branches()
        self.hn_recycled_sims()
        self.hn_commuters()
        if len(self.rows) > self.n_rows:
            raise ValueError("n_rows=%d is too small for this regime" % self.n_rows)
        self.build_background()

        self.rng.shuffle(self.rows)         # raw CSV order must not follow ts
        for number, row in enumerate(self.rows, start=1):
            row["application_id"] = "A%05d" % number
            row["ts"] = row["ts"].strftime("%Y-%m-%dT%H:%M:%S")
        frame = pd.DataFrame(self.rows)
        return (frame[APPLICATION_COLUMNS].copy(), frame[LABEL_COLUMNS].copy(),
                frame[TRUTH_COLUMNS].copy())


def generate_dataset(n_rows=5000, seed=42, randomize_regime=False):
    """Return (applications, labels, er_ground_truth). Deterministic for a given input."""
    if not 1500 <= n_rows <= 99999:
        raise ValueError("n_rows must be between 1500 and 99999")
    return _Builder(n_rows, seed, randomize_regime).build()


def write_dataset(frames, out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    names = ("applications.csv", "labels.csv", "er_ground_truth.csv")
    paths = [os.path.join(out_dir, name) for name in names]
    for frame, path in zip(frames, paths):
        frame.to_csv(path, index=False)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Generate PS-02 synthetic lending data")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--randomize-regime", action="store_true")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    frames = generate_dataset(args.rows, args.seed, args.randomize_regime)
    for path in write_dataset(frames, args.out):
        print("wrote %s" % path)
    print("rows=%d fraud_rate=%.2f%%" % (len(frames[0]), 100 * frames[1]["is_fraud"].mean()))


if __name__ == "__main__":
    main()
