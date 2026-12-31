"""PS-02 Entity Resolution (V4): causal, point-in-time, standard library + numpy/pandas.

Every row is resolved only against rows strictly earlier in (ts, application_id)
order. Existing person clusters never merge.

Assumptions where the V4 text is open to interpretation:
  A1. "Exact token sequence match (t1 == t2)" uses the Step 4A items 1-4 tokens
      (before the phonetic skeleton). The skeleton only feeds sim() and first letters.
  A2. A cluster's score is its weakest name comparison (every name must pass).
  A3. First-Letter & Account Guard: the arriving row must share res_account_id with a
      row carrying that differing name inside the cluster.
  A4. Initial letters match if the raw OR the phonetic first letters are equal.
  A5. Literal "nan" / "none" / "null" strings are blank. An IFSC that is not 11
      characters is blank.
"""
import re
from collections import deque
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np
import pandas as pd

INPUT_COLUMNS = [
    "application_id", "ts", "name", "dob", "pin_code", "device_id", "sim_hash",
    "payout_account_hash", "ifsc", "amount", "channel",
]
OUTPUT_COLUMNS = [
    "res_account_id", "res_branch_id", "res_device_id", "res_sim_id",
    "res_person_id", "er_max_name_sim", "res_session_id", "er_branch_15m_count",
    "er_branch_60m_count", "er_pin_15m_count", "er_pin_60m_count",
]

HONORIFICS = frozenset(["mr", "mrs", "ms", "miss", "shri", "smt", "dr", "late"])
MD_FORMS = frozenset(["md", "mohd", "muhammad"])
NO_SPLIT = frozenset(["km", "kr", "ch"])
MARKERS = frozenset(["kumar", "kumari", "devi", "lal", "prasad"])
NULL_STRINGS = frozenset(["", "nan", "none", "null", "<na>", "nat"])
VOWELS = frozenset("aeiou")

SIM_SPLIT_SECONDS = 90 * 86400
SESSION_GAP_SECONDS = 15 * 60
SESSION_SPAN_SECONDS = 30 * 60
WINDOW_15M = 15 * 60
WINDOW_60M = 60 * 60

_DOB_DMY = re.compile(r"^\d{2}-\d{2}-\d{4}$")
_DOB_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# --------------------------------------------------------------------------
# Field normalisation
# --------------------------------------------------------------------------
def normalize_text(value):
    """Trimmed string, or "" for any null / blank value."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in NULL_STRINGS else text


def normalize_id(value):
    return normalize_text(value).lower()


def normalize_pin(value):
    text = normalize_text(value)
    head, dot, tail = text.partition(".")
    if dot and head.isdigit() and tail.strip("0") == "":
        return head
    return text


def normalize_ifsc(value):
    text = normalize_text(value).upper()
    return text if len(text) == 11 else ""


@lru_cache(maxsize=None)
def _tokenize(lowered):
    """Step 4A items 1-4."""
    tokens = [t for t in re.sub(r"[^a-z]+", " ", lowered).split() if t not in HONORIFICS]
    tokens = ["mohammed" if t in MD_FORMS else t for t in tokens]
    if (len(tokens) >= 2 and len(tokens[0]) == 2 and tokens[0] not in NO_SPLIT
            and not VOWELS.intersection(tokens[0])):
        tokens = [tokens[0][0], tokens[0][1]] + tokens[1:]
    if len(tokens) == 2 and len(tokens[0]) > 1 and len(tokens[1]) == 1:
        tokens = [tokens[1], tokens[0]]
    return tuple(tokens)


def normalize_name(value):
    return _tokenize(normalize_text(value).lower())


@lru_cache(maxsize=None)
def phonetic(token):
    """Step 4A item 5: Indic phonetic skeleton."""
    s = token.replace("ksh", "x").replace("ph", "f").replace("sh", "s")
    s = re.sub(r"([bdgjkt])h", r"\1", s)
    s = s.replace("v", "w").replace("z", "j")
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = re.sub(r"c(?!h)", "k", s)
    s = s.replace("y", "i").replace("ee", "i").replace("oo", "u").replace("aa", "a")
    return re.sub(r"(.)\1+", r"\1", s)


def parse_dob(value):
    """Explicit pattern parsing: DD-MM-YYYY or YYYY-MM-DD. Returns date or None."""
    if isinstance(value, (datetime, date)) and not pd.isna(value):
        return date(value.year, value.month, value.day)
    text = normalize_text(value)
    if _DOB_DMY.match(text):
        fmt = "%d-%m-%Y"
    elif _DOB_ISO.match(text):
        fmt = "%Y-%m-%d"
    else:
        return None
    try:
        return datetime.strptime(text, fmt).date()
    except ValueError:
        return None


def is_default_dob(dob):
    return dob is not None and dob.month == 1 and dob.day == 1


def is_initial_only(tokens):
    return len(tokens) >= 2 and len(tokens[0]) == 1


# --------------------------------------------------------------------------
# Step 4B / 4C
# --------------------------------------------------------------------------
def _swapped_month_day(dob):
    try:
        return date(dob.year, dob.day, dob.month)
    except ValueError:
        return None


def loose_dob(a, b):
    if a is None or b is None:
        return False
    if abs((a - b).days) <= 1:
        return True
    return a.year == b.year and a.month == b.day and a.day == b.month


def loose_dob_keys(dob):
    """All dates loose-compatible with dob (crosses the year only on Dec 31 / Jan 1)."""
    keys = [dob]
    for step in (-1, 1):
        try:
            keys.append(dob + timedelta(days=step))
        except OverflowError:
            pass
    swapped = _swapped_month_day(dob)
    if swapped is not None and swapped not in keys:
        keys.append(swapped)
    return keys


@lru_cache(maxsize=None)
def damerau_levenshtein(x, y):
    """Edit distance where an adjacent swap counts as one edit."""
    if x == y:
        return 0
    prev2, prev = None, list(range(len(y) + 1))
    for i in range(1, len(x) + 1):
        cur = [i] + [0] * len(y)
        for j in range(1, len(y) + 1):
            cost = 0 if x[i - 1] == y[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and x[i - 1] == y[j - 2] and x[i - 2] == y[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


@lru_cache(maxsize=None)
def token_sim(x, y):
    raw = SequenceMatcher(None, x, y).ratio()
    sound = SequenceMatcher(None, phonetic(x), phonetic(y)).ratio()
    return max(raw, 0.97 * sound)


def _surname_ok(l1, l2, last_sim):
    return last_sim >= 0.85 or (min(len(l1), len(l2)) >= 5 and damerau_levenshtein(l1, l2) == 1)


def _same_initial(x, y):
    return x[0] == y[0] or phonetic(x)[0] == phonetic(y)[0]


def _marker_match(a, b):
    short, long_ = (a, b) if len(a) == 2 else (b, a)
    if len(short) != 2 or len(long_) != 3 or short[1] not in MARKERS:
        return False
    if len(short[0]) == 1 or len(long_[0]) == 1:
        return False
    return token_sim(short[0], long_[0]) >= 0.88 and token_sim(short[1], long_[1]) >= 0.88


class Match(object):
    __slots__ = ("total", "marker", "last_ok", "middle_ok", "first_ok",
                 "transposition", "first_letter_differs")

    def __init__(self, total, marker=False, last_ok=False, middle_ok=False,
                 first_ok=False, transposition=False, first_letter_differs=False):
        self.total = total
        self.marker = marker
        self.last_ok = last_ok
        self.middle_ok = middle_ok
        self.first_ok = first_ok
        self.transposition = transposition
        self.first_letter_differs = first_letter_differs


@lru_cache(maxsize=None)
def compare_names(a, b):
    """Step 4C. a = arriving tokens, b = prior tokens."""
    if not a or not b:
        return Match(0.0)
    if len(a) == 1 or len(b) == 1:
        if a == b:
            return Match(1.0, last_ok=True, middle_ok=True, first_ok=True)
        return Match(0.0)
    if a == b:
        return Match(1.0, last_ok=True, middle_ok=True, first_ok=True)

    initial = len(a[0]) == 1 or len(b[0]) == 1
    g1, l1, g2, l2 = a[0], a[-1], b[0], b[-1]
    if _marker_match(a, b):
        differs = phonetic(g1)[0] != phonetic(g2)[0]
        return Match(0.90, marker=True, middle_ok=True, first_letter_differs=differs)

    first_sim, last_sim = token_sim(g1, g2), token_sim(l1, l2)
    last_ok = _surname_ok(l1, l2, last_sim)
    swapped = False
    if len(a) == 2 and len(b) == 2 and not initial:
        swap_first, swap_last = token_sim(g1, b[1]), token_sim(l1, b[0])
        if _surname_ok(l1, b[0], swap_last):
            straight = 0.65 * first_sim + 0.35 * last_sim if last_ok else 0.5 * last_sim
            if 0.65 * swap_first + 0.35 * swap_last > straight:
                g2, l2 = b[1], b[0]
                first_sim, last_sim, last_ok, swapped = swap_first, swap_last, True, True

    mid1, mid2 = a[1:-1], b[1:-1]
    middle_ok = not (mid1 and mid2) or bool({m[0] for m in mid1} & {m[0] for m in mid2})

    if not last_ok:
        total = 0.5 * last_sim
    elif not middle_ok:
        total = 0.0
    elif initial:
        total = 0.88 if _same_initial(g1, g2) else 0.0
    else:
        total = 0.65 * first_sim + 0.35 * last_sim
    if swapped:
        total = min(total, 0.95)

    if initial:
        return Match(total, last_ok=last_ok, middle_ok=middle_ok,
                     first_ok=_same_initial(g1, g2))

    distance = damerau_levenshtein(g1, g2)
    transposition = distance == 1 and len(g1) >= 4 and sorted(g1) == sorted(g2)
    first_ok = (first_sim >= 0.88 or (distance == 1 and min(len(g1), len(g2)) >= 5)
                or transposition)
    return Match(total, last_ok=last_ok, middle_ok=middle_ok, first_ok=first_ok,
                 transposition=transposition,
                 first_letter_differs=phonetic(g1)[0] != phonetic(g2)[0])


def _passes_tier_b(match, account_shared_with_name):
    if not match.marker:
        if not (match.last_ok and match.middle_ok and match.first_ok):
            return False
        if match.total < 0.85 and not match.transposition:
            return False
    return account_shared_with_name or not match.first_letter_differs


# --------------------------------------------------------------------------
# Step 4D: person clustering
# --------------------------------------------------------------------------
class _Cluster(object):
    __slots__ = ("full", "initial", "accounts")

    def __init__(self):
        self.full = {}      # (tokens, dob) -> set of accounts used by that name
        self.initial = {}   # (tokens, dob) -> set of accounts
        self.accounts = set()


class _PersonResolver(object):
    def __init__(self):
        self.clusters = []
        self.anchors = {}   # (kind, id) -> set of cluster ids
        self.exact = {}     # (tokens, dob) -> set of cluster ids (Tier A lookup)
        self.blocks = {}    # birth year -> dob -> set of name token tuples

    def _max_name_sim(self, tokens, dob):
        best = 0.0
        if not tokens or dob is None:
            return best
        for key in loose_dob_keys(dob):
            for other in self.blocks.get(key.year, {}).get(key, ()):
                total = compare_names(tokens, other).total
                if total > best:
                    best = total
        return best

    def _score_initial_only(self, tokens, dob, names):
        worst = 1.0
        for other, other_dob in names:
            if not loose_dob(dob, other_dob):
                return None
            total = compare_names(tokens, other).total
            if total < 0.88:
                return None
            worst = min(worst, total)
        return worst

    def _choose_for_initial(self, tokens, dob, anchored):
        passing = [cid for cid in anchored
                   if self._score_initial_only(
                       tokens, dob,
                       self.clusters[cid].full or self.clusters[cid].initial) is not None]
        return passing[0] if len(passing) == 1 else None

    def _choose_for_full(self, tokens, dob, account, anchored):
        tier_a = set()
        if len(tokens) >= 2 and not is_default_dob(dob):
            tier_a = self.exact.get((tokens, dob), set())
        best_score, best_cid = -1.0, None
        for cid in sorted(anchored | tier_a):
            cluster = self.clusters[cid]
            score = None
            if cluster.full:
                if cid in tier_a and all(key == (tokens, dob) for key in cluster.full):
                    score = 1.0
                elif cid in anchored:
                    score = self._score_tier_b(tokens, dob, account, cluster)
            elif account and account in cluster.accounts:
                score = self._score_initial_only(tokens, dob, cluster.initial)
            if score is not None and score > best_score:
                best_score, best_cid = score, cid
        return best_cid

    @staticmethod
    def _score_tier_b(tokens, dob, account, cluster):
        worst = 1.0
        for (other, other_dob), accounts in cluster.full.items():
            if not loose_dob(dob, other_dob):
                return None
            match = compare_names(tokens, other)
            if not _passes_tier_b(match, bool(account) and account in accounts):
                return None
            worst = min(worst, match.total)
        return worst

    def add(self, tokens, dob, device, sim, account):
        max_sim = self._max_name_sim(tokens, dob)
        keys = [k for k in (("d", device), ("s", sim), ("a", account)) if k[1]]
        cid = None
        if tokens and dob is not None:
            anchored = set()
            for key in keys:
                anchored |= self.anchors.get(key, set())
            if is_initial_only(tokens):
                cid = self._choose_for_initial(tokens, dob, sorted(anchored))
            else:
                cid = self._choose_for_full(tokens, dob, account, anchored)
        if cid is None:
            cid = len(self.clusters)
            self.clusters.append(_Cluster())

        cluster = self.clusters[cid]
        if account:
            cluster.accounts.add(account)
        for key in keys:
            self.anchors.setdefault(key, set()).add(cid)
        if tokens and dob is not None:
            store = cluster.initial if is_initial_only(tokens) else cluster.full
            accounts = store.setdefault((tokens, dob), set())
            if account:
                accounts.add(account)
            if not is_initial_only(tokens):
                self.exact.setdefault((tokens, dob), set()).add(cid)
            self.blocks.setdefault(dob.year, {}).setdefault(dob, set()).add(tokens)
        return cid, max_sim


# --------------------------------------------------------------------------
# Rule 3: SIM sessions
# --------------------------------------------------------------------------
class _SimState(object):
    __slots__ = ("session", "last_ts", "devices", "accounts", "identities")

    def __init__(self):
        self.session = 0
        self.last_ts = None
        self.devices = set()
        self.accounts = set()
        self.identities = set()


def _resolve_sim(states, sim, ts, device, account, tokens, dob):
    if not sim:
        return ""
    state = states.get(sim)
    if state is None:
        state = states[sim] = _SimState()
    identity = (tokens, dob) if tokens and dob is not None else None
    if state.last_ts is not None and ts - state.last_ts > SIM_SPLIT_SECONDS:
        linked = ((device and device in state.devices)
                  or (account and account in state.accounts)
                  or (identity is not None and identity in state.identities))
        if not linked:
            state.session += 1
            state.devices, state.accounts, state.identities = set(), set(), set()
    state.last_ts = ts
    if device:
        state.devices.add(device)
    if account:
        state.accounts.add(account)
    if identity is not None:
        state.identities.add(identity)
    return "%s_s%d" % (sim, state.session)


# --------------------------------------------------------------------------
# Rule 5: sessions and sliding-window velocity
# --------------------------------------------------------------------------
def _window_counts(windows, key, ts):
    """Counts of strictly prior events within 15 and 60 minutes, then record ts."""
    pair = windows.get(key)
    if pair is None:
        pair = windows[key] = (deque(), deque())
    counts = []
    for queue, width in zip(pair, (WINDOW_15M, WINDOW_60M)):
        while queue and ts - queue[0] > width:
            queue.popleft()
        counts.append(len(queue))
        queue.append(ts)
    return counts


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def resolve_entities(df):
    """Return a copy of df (same rows, same order) with the 11 ER columns appended."""
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("missing input columns: %s" % ", ".join(missing))

    n = len(df)
    app_ids = [str(v) for v in df["application_id"].tolist()]
    if len(set(app_ids)) != n:
        raise ValueError("application_id must be unique")
    stamps = pd.to_datetime(df["ts"], format="ISO8601")
    if stamps.isna().any():
        raise ValueError("ts contains null or unparseable values")
    seconds = stamps.to_numpy().astype("datetime64[s]").astype(np.int64).tolist()

    accounts = [normalize_id(v) for v in df["payout_account_hash"].tolist()]
    devices = [normalize_id(v) for v in df["device_id"].tolist()]
    sims = [normalize_id(v) for v in df["sim_hash"].tolist()]
    branches = [normalize_ifsc(v) for v in df["ifsc"].tolist()]
    pins = [normalize_pin(v) for v in df["pin_code"].tolist()]
    channels = [normalize_id(v) for v in df["channel"].tolist()]
    names = [normalize_name(v) for v in df["name"].tolist()]
    dobs = [parse_dob(v) for v in df["dob"].tolist()]

    res_sim = [""] * n
    res_person = [""] * n
    max_sim = np.zeros(n, dtype=np.float64)
    res_session = [""] * n
    counts = np.zeros((n, 4), dtype=np.int64)

    people = _PersonResolver()
    sim_states, sessions, branch_windows, pin_windows = {}, {}, {}, {}
    session_total = 0

    for i in sorted(range(n), key=lambda k: (seconds[k], app_ids[k])):
        ts = seconds[i]
        res_sim[i] = _resolve_sim(sim_states, sims[i], ts, devices[i], accounts[i],
                                  names[i], dobs[i])
        cid, best = people.add(names[i], dobs[i], devices[i], res_sim[i], accounts[i])
        res_person[i] = "P%05d" % cid
        max_sim[i] = best

        if pins[i] and branches[i] and channels[i]:
            key = (pins[i], branches[i], channels[i])
            session = sessions.get(key)     # [first_ts, last_ts, session_id]
            if (session is None or ts - session[1] > SESSION_GAP_SECONDS
                    or ts - session[0] > SESSION_SPAN_SECONDS):
                session = sessions[key] = [ts, ts, "S%06d" % session_total]
                session_total += 1
            session[1] = ts
            res_session[i] = session[2]
            counts[i, 0:2] = _window_counts(branch_windows, key, ts)
        if pins[i]:
            counts[i, 2:4] = _window_counts(pin_windows, pins[i], ts)

    out = df.copy()
    values = [accounts, branches, devices, res_sim, res_person, max_sim, res_session,
              counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3]]
    for column, value in zip(OUTPUT_COLUMNS, values):
        out[column] = value
    return out


def clear_caches():
    """Reset memoised string work (used for cold-start benchmarking)."""
    for fn in (_tokenize, phonetic, damerau_levenshtein, token_sim, compare_names):
        fn.cache_clear()
