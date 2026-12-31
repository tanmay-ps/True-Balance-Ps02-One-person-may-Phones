"""TRAINING / STRESS augmentation only. src/generator.py is frozen and only reused.

Honest look-alikes (y=0): cafe/shop phones, scheme-day crowds, families/neighbours on one
phone, blank device_id clusters. Fraud (y=1): zero-hardware burst rings with no shared ID.
"""
from datetime import timedelta

import pandas as pd

from .generator import APPLICATION_COLUMNS, LABEL_COLUMNS, TRUTH_COLUMNS, _Builder

ZERO_HW = "Z_zero_hardware_burst"


def augment(frames, seed, scale=1.0, stress=False):
    """Return (apps, labels, truth) with the extra rows appended."""
    apps, labels, truth = frames
    b = _Builder(len(apps), seed * 1000 + (991 if stress else 7), False)
    rng = b.rng
    stamps = pd.to_datetime(apps["ts"])
    b.span = max(31, (stamps.max() - stamps.min()).days)

    def crowd_member(ts, pin, ifsc, amount, hard, ids=None, channel=None, family="",
                     ring=""):
        b.add(ts, b.person(), ids or b.ids(), pin, ifsc=ifsc, amount=amount,
              channel=channel, family=family, ring=ring, hard=hard)

    # cafe / shop phones: many unrelated customers over many days
    cafe_sizes = [150] if stress else [150, rng.randint(30, 90)]
    for size in cafe_sizes:
        pin, device = b.pin(), b.device()
        ifsc = b.ifsc(pin)
        for _ in range(int(round(size * scale))):
            ids = b.ids()
            ids["dev"] = device
            crowd_member(b.at(rng.randrange(b.span), 9, 20), pin, ifsc, None,
                         "aug_cafe_phone", ids)
    # scheme days: a short rush at one branch, many on the scheme amount
    for _ in range(3 if stress else 2):
        pin = b.pin()
        ifsc, scheme = b.ifsc(pin), rng.choice([10000, 15000, 20000, 25000, 50000])
        start = b.at(rng.randrange(b.span), 9, 13)
        hours = rng.uniform(1.0, 5.0)
        for _ in range(rng.randint(20, 80 if stress else 50)):
            crowd_member(start + timedelta(seconds=rng.uniform(0, hours * 3600)), pin, ifsc,
                         scheme if rng.random() < 0.7 else None, "aug_scheme_day")
    # families and neighbours on one phone
    for _ in range(int(round(25 * scale))):
        pin, device = b.pin(), b.device()
        day = rng.randrange(b.span)
        for _ in range(rng.randint(2, 4)):
            ids = b.ids()
            ids["dev"] = device
            crowd_member(b.at(min(b.span - 1, day + rng.randint(0, 10))), pin, None, None,
                         "aug_family_phone", ids)
    # blank device_id clusters
    for _ in range(6):
        pin = b.pin()
        ifsc, day = b.ifsc(pin), rng.randrange(b.span)
        for _ in range(rng.randint(6, 14)):
            ids = b.ids()
            ids["dev"] = ""
            crowd_member(b.at(day, 9, 18), pin, ifsc, None, "aug_blank_device", ids)
    # zero-hardware burst rings
    for number in range(8):
        pin = b.pin()
        style = number % 4
        day, ifsc = rng.randrange(b.span), b.ifsc(pin)
        size = rng.randint(4, 12 if stress else 9)
        if style == 3:                                  # neighbouring PINs, one amount
            pins = [pin, str(int(pin) + 1), str(int(pin) + 2)]
            for p in pins:
                b.branches.setdefault(p, [b._ifsc()])
        start = b.at(day, 0.0, 3.5) if style == 2 else b.at(day, 9, 17)
        window = [rng.randint(300, 1100), rng.randint(3600, 18000),
                  rng.randint(900, 2400), rng.randint(200, 900)][style]
        amount = rng.randint(15, 49) * 1000
        for _ in range(size):
            where = rng.choice(pins) if style == 3 else pin
            crowd_member(start + timedelta(seconds=rng.uniform(0, window)), where,
                         None if style in (0, 3) else ifsc,
                         [amount, rng.randint(40, 50) * 1000, None, amount][style], "",
                         channel=["web", None, "android", "web"][style], family=ZERO_HW,
                         ring="Z%d_%d" % (seed, number))

    offset = 50000
    for k, row in enumerate(b.rows, start=1):
        row["application_id"] = "A%05d" % (offset + k)
        row["ts"] = row["ts"].strftime("%Y-%m-%dT%H:%M:%S")
    extra = pd.DataFrame(b.rows)
    return tuple(pd.concat([old, extra[cols]], ignore_index=True) for old, cols in
                 ((apps, APPLICATION_COLUMNS), (labels, LABEL_COLUMNS), (truth, TRUTH_COLUMNS)))
