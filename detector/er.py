"""Deterministic, point-in-time Causal Entity Resolution Engine (Spec V3.1) for PS-02.

Sits between raw ``applications.csv`` ingestion and downstream Graph + LightGBM
detectors. Implemented purely with Python's standard library so it adds zero
external runtime dependencies and executes in <150 ms on 5,000 rows.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
import re
from typing import Any, Iterable, Mapping

PERMITTED_COLUMNS: tuple[str, ...] = (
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
)

HARD_ANCHOR_COLUMNS: tuple[str, ...] = (
    "res_account_id",
    "res_device_id",
    "res_sim_id",
    "res_person_id",
)

SOFT_CONTEXT_COLUMNS: tuple[str, ...] = (
    "res_branch_id",
    "res_session_id",
    "er_max_name_sim",
    "er_branch_15m_count",
    "er_branch_60m_count",
    "er_pin_15m_count",
    "er_pin_60m_count",
)

NULL_STRINGS: frozenset[str] = frozenset({"", "null", "none", "nan", "na"})
HONORIFICS: frozenset[str] = frozenset(
    {"mr", "mrs", "ms", "miss", "shri", "smt", "dr", "late"}
)
NAME_EXPANSIONS: dict[str, str] = {
    "md": "mohammed",
    "mohd": "mohammed",
    "muhammad": "mohammed",
}
KEEP_TWO_CONSONANT: frozenset[str] = frozenset({"km", "kr", "ch"})
VOWELS: frozenset[str] = frozenset("aeiou")
GENERIC_MARKERS: frozenset[str] = frozenset(
    {"kumar", "kumari", "devi", "lal", "prasad"}
)

_ONE_DAY = timedelta(days=1)
_SIM_REASSIGN_WINDOW = timedelta(days=90)
_SESSION_GAP_WINDOW = timedelta(minutes=15)
_SESSION_ELAPSED_WINDOW = timedelta(minutes=30)
_WINDOW_15M = timedelta(minutes=15)
_WINDOW_60M = timedelta(minutes=60)

_RE_NON_ALPHA = re.compile(r"[^a-z]+")
_RE_ASPIRATED = re.compile(r"([bdgjkt])h")
_RE_C_NOT_H = re.compile(r"c(?!h)")
_RE_REPEAT_CHAR = re.compile(r"(.)\1+")
_PHONETIC_TRANS = str.maketrans({"v": "w", "z": "j", "y": "i"})

_PHONETIC_CACHE: dict[str, str] = {}
_MASK_CACHE: dict[str, tuple[int, int]] = {}


def clean_value(value: Any) -> str:
    """Normalize blank, whitespace-only, or null-like values to ``""``."""
    if value is None:
        return ""
    text = value if type(value) is str else str(value)
    text = text.strip()
    if not text or (len(text) <= 4 and text.lower() in NULL_STRINGS):
        return ""
    return text


def parse_ts(ts_str: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a naive UTC/local datetime."""
    if not ts_str:
        raise ValueError("Missing required timestamp 'ts'")
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def parse_dob(dob_str: str) -> tuple[date | None, str]:
    """Parse an ISO-8601 date string; invalid or null DOBs return ``(None, "")``."""
    if not dob_str:
        return None, ""
    try:
        parsed = date.fromisoformat(dob_str)
    except ValueError:
        return None, ""
    iso = dob_str if len(dob_str) == 10 and dob_str[4] == "-" else parsed.isoformat()
    return parsed, iso


def is_default_dob(dob: date | None) -> bool:
    """Return True if ``dob`` is the synthetic/KYC default ``YYYY-01-01``."""
    return dob is not None and dob.month == 1 and dob.day == 1


def strict_dob_match(dob1: date | None, dob2: date | None) -> bool:
    """Return True iff both DOBs are present and identical."""
    return dob1 is not None and dob2 is not None and dob1 == dob2


def loose_dob_match(dob1: date | None, dob2: date | None) -> bool:
    """Return True for identical, +/-1 day, or same-year month/day-swapped DOBs."""
    if dob1 is None or dob2 is None:
        return False
    if dob1 == dob2:
        return True
    if abs((dob1 - dob2).days) <= 1:
        return True
    return (
        dob1.year == dob2.year
        and dob1.month == dob2.day
        and dob1.day == dob2.month
    )


def compatible_dobs(dob: date | None) -> tuple[date, ...]:
    """Return all distinct dates that satisfy ``loose_dob_match`` with ``dob``."""
    if dob is None:
        return ()
    d_prev = dob - _ONE_DAY
    d_next = dob + _ONE_DAY
    if dob.day <= 12 and dob.day != dob.month:
        return (dob, d_prev, d_next, date(dob.year, dob.day, dob.month))
    return (dob, d_prev, d_next)


def phonetic_skeleton(token: str) -> str:
    """Compute the Spec V3.1 Indic phonetic skeleton for an alpha token."""
    if not token:
        return ""
    cached = _PHONETIC_CACHE.get(token)
    if cached is not None:
        return cached
    s = token.replace("ksh", "x").replace("ph", "f").replace("sh", "s")
    s = _RE_ASPIRATED.sub(r"\1", s)
    s = s.replace("ee", "i").replace("oo", "u").replace("aa", "a")
    s = s.translate(_PHONETIC_TRANS)
    s = _RE_C_NOT_H.sub("k", s)
    s = _RE_REPEAT_CHAR.sub(r"\1", s)
    _PHONETIC_CACHE[token] = s
    return s


def _token_mask_info(token: str) -> tuple[int, int]:
    """Return ``(26-bit char mask, repeat_count)`` for an alpha token."""
    cached = _MASK_CACHE.get(token)
    if cached is not None:
        return cached
    mask = 0
    for ch in token:
        bit = ord(ch) - 97
        if 0 <= bit < 26:
            mask |= 1 << bit
        else:
            info = ((1 << 26) - 1, len(token))
            _MASK_CACHE[token] = info
            return info
    info = (mask, len(token) - mask.bit_count())
    _MASK_CACHE[token] = info
    return info


@dataclass(frozen=True, slots=True)
class NormalizedName:
    """Normalized alpha tokens, phonetic tokens, character masks, and initial-only flag."""

    tokens: tuple[str, ...]
    phonetic_tokens: tuple[str, ...]
    initial_only: bool
    token_masks: tuple[tuple[int, int], ...] = ()
    phon_masks: tuple[tuple[int, int], ...] = ()

    @property
    def canonical(self) -> str:
        return " ".join(self.tokens)


_EMPTY_NAME = NormalizedName(
    tokens=(),
    phonetic_tokens=(),
    initial_only=False,
    token_masks=(),
    phon_masks=(),
)


def normalize_name(raw_name: Any) -> NormalizedName:
    """Apply Step 4A text normalization, honorific removal, and phonetic skeleton."""
    cleaned = clean_value(raw_name)
    if not cleaned:
        return _EMPTY_NAME

    lowered = cleaned.lower()
    if lowered.replace(" ", "").isalpha():
        raw_tokens = lowered.split()
    else:
        alpha = _RE_NON_ALPHA.sub(" ", lowered).strip()
        if not alpha:
            return _EMPTY_NAME
        raw_tokens = alpha.split()

    tokens = [
        NAME_EXPANSIONS.get(tok, tok)
        for tok in raw_tokens
        if tok not in HONORIFICS
    ]
    if not tokens:
        return _EMPTY_NAME

    # Split leading 2-consonant initials (e.g. "SK Sharma" -> "s", "k", "sharma").
    t0 = tokens[0]
    if (
        len(tokens) >= 2
        and len(t0) == 2
        and t0 not in KEEP_TWO_CONSONANT
        and t0[0] not in VOWELS
        and t0[1] not in VOWELS
    ):
        tokens = [t0[0], t0[1]] + tokens[1:]

    initial_only = len(tokens) >= 2 and len(tokens[0]) == 1
    phonetics = tuple(phonetic_skeleton(t) for t in tokens)
    return NormalizedName(
        tokens=tuple(tokens),
        phonetic_tokens=phonetics,
        initial_only=initial_only,
        token_masks=tuple(_token_mask_info(t) for t in tokens),
        phon_masks=tuple(_token_mask_info(p) for p in phonetics),
    )


def damerau_levenshtein(a: str, b: str) -> int:
    """Compute restricted Damerau-Levenshtein (OSA) edit distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la

    prev2: list[int] = []
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            best = min(prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                trans = prev2[j - 2] + 1
                if trans < best:
                    best = trans
            curr[j] = best
        prev2 = prev1
        prev1 = curr
    return prev1[lb]


@dataclass(frozen=True, slots=True)
class NameComparison:
    """Detailed result of comparing two normalized names under Step 4C."""

    score: float
    marker_match: bool
    sur_sim: float
    middle_ok: bool
    first_ok: bool
    transposition_match: bool
    tier_b_match: bool
    first_letters_match: bool


_ZERO_NAME_COMP = NameComparison(
    score=0.0,
    marker_match=False,
    sur_sim=0.0,
    middle_ok=False,
    first_ok=False,
    transposition_match=False,
    tier_b_match=False,
    first_letters_match=False,
)


def _ro_ratio(
    a: str, b: str, mx_info: tuple[int, int], my_info: tuple[int, int]
) -> float:
    """Exact Ratcliff-Obershelp ratio matching ``SequenceMatcher(None, a, b).ratio()``."""
    if a == b:
        return 1.0
    shared = mx_info[0] & my_info[0]
    if not shared:
        return 0.0
    la, lb = len(a), len(b)
    if la >= 200 or lb >= 200:
        return SequenceMatcher(None, a, b).ratio()
    if shared.bit_count() == 1 and (mx_info[1] == 0 or my_info[1] == 0):
        return 2.0 / (la + lb)
    if a in b:
        return (2.0 * la) / (la + lb)
    if b in a:
        return (2.0 * lb) / (la + lb)

    total = 0
    stack = [(0, la, 0, lb)]
    bfind = b.find
    while stack:
        alo, ahi, blo, bhi = stack.pop()
        best_i = best_j = best_k = 0
        i = alo
        while i + best_k < ahi:
            k = best_k + 1
            j = bfind(a[i : i + k], blo, bhi)
            if j != -1:
                while i + k < ahi and j + k < bhi and a[i + k] == b[j + k]:
                    k += 1
                best_i, best_j, best_k = i, j, k
                while True:
                    j2 = bfind(a[i : i + best_k], j + 1, bhi)
                    if j2 == -1:
                        break
                    k2 = best_k
                    if i + k2 < ahi and j2 + k2 < bhi and a[i + k2] == b[j2 + k2]:
                        while (
                            i + k2 < ahi
                            and j2 + k2 < bhi
                            and a[i + k2] == b[j2 + k2]
                        ):
                            k2 += 1
                        best_i, best_j, best_k = i, j2, k2
                    j = j2
            i += 1
        if best_k:
            total += best_k
            if best_i > alo and best_j > blo:
                stack.append((alo, best_i, blo, best_j))
            if best_i + best_k < ahi and best_j + best_k < bhi:
                stack.append((best_i + best_k, ahi, best_j + best_k, bhi))
    return (2.0 * total) / (la + lb)


def _ratio_ub(la: int, ma: int, ea: int, lb: int, mb: int, eb: int) -> float:
    shared = (ma & mb).bit_count()
    if shared == 0:
        return 0.0
    m_ub = la if la < lb else lb
    ub_a = shared + ea
    ub_b = shared + eb
    if ub_a < m_ub:
        m_ub = ub_a
    if ub_b < m_ub:
        m_ub = ub_b
    return (2.0 * m_ub) / (la + lb)


def _middle_initials_ok(n1: NormalizedName, n2: NormalizedName) -> bool:
    mid1 = n1.tokens[1:-1]
    mid2 = n2.tokens[1:-1]
    if not mid1 or not mid2:
        return True
    raw1 = {t[0] for t in mid1}
    raw2 = {t[0] for t in mid2}
    if raw1 & raw2:
        return True
    phon1 = {t[0] for t in n1.phonetic_tokens[1:-1] if t}
    phon2 = {t[0] for t in n2.phonetic_tokens[1:-1] if t}
    return bool(phon1 & phon2)


@dataclass(slots=True)
class _SimState:
    session_idx: int
    last_ts: datetime
    dev0: str = ""
    acct0: str = ""
    id0: tuple[tuple[str, ...], str] | None = None
    extra_devices: set[str] | None = None
    extra_accounts: set[str] | None = None
    extra_identities: set[tuple[tuple[str, ...], str]] | None = None

    def add_anchors(
        self, dev: str, acct: str, identity: tuple[tuple[str, ...], str] | None
    ) -> None:
        if dev:
            if not self.dev0 or self.dev0 == dev:
                self.dev0 = dev
            elif self.extra_devices is None:
                self.extra_devices = {self.dev0, dev}
            else:
                self.extra_devices.add(dev)
        if acct:
            if not self.acct0 or self.acct0 == acct:
                self.acct0 = acct
            elif self.extra_accounts is None:
                self.extra_accounts = {self.acct0, acct}
            else:
                self.extra_accounts.add(acct)
        if identity is not None:
            if self.id0 is None or self.id0 == identity:
                self.id0 = identity
            elif self.extra_identities is None:
                self.extra_identities = {self.id0, identity}
            else:
                self.extra_identities.add(identity)

    def shares_any(
        self, dev: str, acct: str, identity: tuple[tuple[str, ...], str] | None
    ) -> bool:
        if dev and (
            dev == self.dev0
            or (self.extra_devices is not None and dev in self.extra_devices)
        ):
            return True
        if acct and (
            acct == self.acct0
            or (self.extra_accounts is not None and acct in self.extra_accounts)
        ):
            return True
        if identity is not None and (
            identity == self.id0
            or (
                self.extra_identities is not None
                and identity in self.extra_identities
            )
        ):
            return True
        return False

    def clear_anchors(self) -> None:
        self.dev0 = ""
        self.acct0 = ""
        self.id0 = None
        self.extra_devices = None
        self.extra_accounts = None
        self.extra_identities = None


@dataclass(slots=True)
class _PersonCluster:
    cluster_id: int
    person_id: str
    full_name0: NormalizedName | None = None
    dob0: date | None = None
    extra_full_names: list[tuple[NormalizedName, date | None]] | None = None
    initial_names: list[tuple[NormalizedName, date | None]] | None = None
    acct0: str = ""
    extra_accounts: set[str] | None = None

    def add_full_name(self, name: NormalizedName, dob: date | None) -> None:
        if self.full_name0 is None:
            self.full_name0 = name
            self.dob0 = dob
        elif self.extra_full_names is None:
            self.extra_full_names = [(self.full_name0, self.dob0), (name, dob)]
        else:
            self.extra_full_names.append((name, dob))

    def add_initial_name(self, name: NormalizedName, dob: date | None) -> None:
        if self.initial_names is None:
            self.initial_names = [(name, dob)]
        else:
            self.initial_names.append((name, dob))

    def add_account(self, acct: str) -> None:
        if not acct:
            return
        if not self.acct0 or self.acct0 == acct:
            self.acct0 = acct
        elif self.extra_accounts is None:
            self.extra_accounts = {self.acct0, acct}
        else:
            self.extra_accounts.add(acct)

    def full_pairs(self) -> tuple[tuple[NormalizedName, date | None], ...] | list[tuple[NormalizedName, date | None]]:
        if self.full_name0 is None:
            return ()
        if self.extra_full_names is not None:
            return self.extra_full_names
        return ((self.full_name0, self.dob0),)

    def shares_account(self, acct: str) -> bool:
        if not acct:
            return False
        if acct == self.acct0:
            return True
        return self.extra_accounts is not None and acct in self.extra_accounts


@dataclass(slots=True)
class _SoftSessionState:
    session_idx: int
    start_ts: datetime
    prev_ts: datetime


class CausalEntityResolver:
    """Stateful, point-in-time Entity Resolution engine implementing Spec V3.1."""

    def __init__(self) -> None:
        self._token_sim_cache: dict[tuple[str, str], float] = {}
        self._name_cache: dict[str, NormalizedName] = {}
        self._dob_cache: dict[str, tuple[date | None, str]] = {}
        self.reset()

    def reset(self) -> None:
        """Clear accumulated causal state so the resolver can process a fresh stream."""
        self._sim_states: dict[str, _SimState] = {}
        self._clusters: list[_PersonCluster] = []
        self._clusters_by_anchor: dict[str, int | list[int]] = {}
        self._tier_a_index: dict[tuple[tuple[str, ...], date], int] = {}
        self._prior_by_dob: dict[date, NormalizedName | list[NormalizedName]] = {}
        self._soft_sessions: dict[tuple[str, str, str], _SoftSessionState] = {}
        self._branch_events: dict[str, datetime | deque[datetime]] = {}
        self._pin_events: dict[str, datetime | deque[datetime]] = {}

    def _token_sim_with_masks(
        self,
        x: str,
        y: str,
        px: str,
        py: str,
        mx_info: tuple[int, int],
        my_info: tuple[int, int],
        pmx_info: tuple[int, int],
        pmy_info: tuple[int, int],
    ) -> float:
        if x == y:
            return 1.0
        key = (x, y) if x <= y else (y, x)
        cached = self._token_sim_cache.get(key)
        if cached is not None:
            return cached

        lx, ly = len(x), len(y)
        if px == py and lx + ly < 33:
            self._token_sim_cache[key] = 0.97
            return 0.97

        raw_ratio = _ro_ratio(x, y, mx_info, my_info)
        if raw_ratio >= 0.97:
            self._token_sim_cache[key] = raw_ratio
            return raw_ratio

        phon_ub = _ratio_ub(
            len(px), pmx_info[0], pmx_info[1], len(py), pmy_info[0], pmy_info[1]
        )
        if 0.97 * phon_ub <= raw_ratio:
            self._token_sim_cache[key] = raw_ratio
            return raw_ratio

        phon_ratio = (
            1.0 if px == py else _ro_ratio(px, py, pmx_info, pmy_info)
        )
        val = max(raw_ratio, 0.97 * phon_ratio)
        self._token_sim_cache[key] = val
        return val

    def _token_sim_ub(
        self,
        x: str,
        y: str,
        px: str,
        py: str,
        mx_info: tuple[int, int],
        my_info: tuple[int, int],
        pmx_info: tuple[int, int],
        pmy_info: tuple[int, int],
    ) -> float:
        if x == y:
            return 1.0
        key = (x, y) if x <= y else (y, x)
        cached = self._token_sim_cache.get(key)
        if cached is not None:
            return cached
        raw_ub = _ratio_ub(
            len(x), mx_info[0], mx_info[1], len(y), my_info[0], my_info[1]
        )
        phon_ub = 0.97 * _ratio_ub(
            len(px), pmx_info[0], pmx_info[1], len(py), pmy_info[0], pmy_info[1]
        )
        return raw_ub if raw_ub > phon_ub else phon_ub

    def _get_normalized_name(self, cleaned_name: str) -> NormalizedName:
        if not cleaned_name:
            return _EMPTY_NAME
        cached = self._name_cache.get(cleaned_name)
        if cached is not None:
            return cached
        norm = normalize_name(cleaned_name)
        self._name_cache[cleaned_name] = norm
        return norm

    def _get_parsed_dob(self, dob_str: str) -> tuple[date | None, str]:
        if not dob_str:
            return None, ""
        cached = self._dob_cache.get(dob_str)
        if cached is not None:
            return cached
        parsed = parse_dob(dob_str)
        self._dob_cache[dob_str] = parsed
        return parsed

    def compare_names(self, n1: NormalizedName, n2: NormalizedName) -> NameComparison:
        """Compare two normalized names under Step 4C tokenized similarity rules."""
        t1, t2 = n1.tokens, n2.tokens
        if not t1 or not t2:
            return _ZERO_NAME_COMP

        if len(t1) == 1 or len(t2) == 1:
            if t1 == t2:
                return NameComparison(
                    score=1.0,
                    marker_match=False,
                    sur_sim=1.0,
                    middle_ok=True,
                    first_ok=True,
                    transposition_match=False,
                    tier_b_match=True,
                    first_letters_match=True,
                )
            return _ZERO_NAME_COMP

        if t1 == t2:
            return NameComparison(
                score=1.0,
                marker_match=False,
                sur_sim=1.0,
                middle_ok=True,
                first_ok=True,
                transposition_match=False,
                tier_b_match=True,
                first_letters_match=True,
            )

        p1, p2 = n1.phonetic_tokens, n2.phonetic_tokens
        tm1 = n1.token_masks or tuple(_token_mask_info(t) for t in t1)
        tm2 = n2.token_masks or tuple(_token_mask_info(t) for t in t2)
        pm1 = n1.phon_masks or tuple(_token_mask_info(p) for p in p1)
        pm2 = n2.phon_masks or tuple(_token_mask_info(p) for p in p2)
        middle_ok = _middle_initials_ok(n1, n2)

        # Initial-only names: score 0.88 iff surname >= 0.85, middle_ok, and first letters match.
        if n1.initial_only or n2.initial_only:
            sur_sim = self._token_sim_with_masks(
                t1[-1], t2[-1], p1[-1], p2[-1], tm1[-1], tm2[-1], pm1[-1], pm2[-1]
            )
            g1, g2 = t1[0], t2[0]
            pg1, pg2 = p1[0], p2[0]
            init_letter_match = (g1[0] == g2[0]) or (pg1[0] == pg2[0])
            if sur_sim >= 0.85 and middle_ok and init_letter_match:
                score = 0.88
            else:
                first_sim = self._token_sim_with_masks(
                    g1, g2, pg1, pg2, tm1[0], tm2[0], pm1[0], pm2[0]
                )
                score = 0.65 * first_sim + 0.35 * sur_sim
            return NameComparison(
                score=round(score, 6),
                marker_match=False,
                sur_sim=sur_sim,
                middle_ok=middle_ok,
                first_ok=False,
                transposition_match=False,
                tier_b_match=False,
                first_letters_match=init_letter_match,
            )

        # Trailing generic marker match (2-token vs 3-token).
        marker_match = False
        if (len(t1) == 2 and len(t2) == 3) or (len(t1) == 3 and len(t2) == 2):
            if len(t1) == 2:
                st, sp, stm, spm = t1, p1, tm1, pm1
                lt, lp, ltm, lpm = t2, p2, tm2, pm2
            else:
                st, sp, stm, spm = t2, p2, tm2, pm2
                lt, lp, ltm, lpm = t1, p1, tm1, pm1
            if st[1] in GENERIC_MARKERS:
                s0 = self._token_sim_with_masks(
                    st[0], lt[0], sp[0], lp[0], stm[0], ltm[0], spm[0], lpm[0]
                )
                if s0 >= 0.88:
                    s1 = self._token_sim_with_masks(
                        st[1], lt[1], sp[1], lp[1], stm[1], ltm[1], spm[1], lpm[1]
                    )
                    if s1 >= 0.88:
                        marker_match = True

        g1, s1 = t1[0], t1[-1]
        pg1, ps1 = p1[0], p1[-1]
        g2, s2 = t2[0], t2[-1]
        pg2, ps2 = p2[0], p2[-1]

        first_sim = self._token_sim_with_masks(
            g1, g2, pg1, pg2, tm1[0], tm2[0], pm1[0], pm2[0]
        )
        sur_sim = self._token_sim_with_masks(
            s1, s2, ps1, ps2, tm1[-1], tm2[-1], pm1[-1], pm2[-1]
        )
        total = 0.65 * first_sim + 0.35 * sur_sim

        # Fuzzy 2-token reversal.
        if not marker_match and len(t1) == 2 and len(t2) == 2 and total < 0.95:
            if (
                self._token_sim_ub(
                    t1[1], t2[0], p1[1], p2[0], tm1[1], tm2[0], pm1[1], pm2[0]
                )
                >= 0.85
            ):
                sw_sur = self._token_sim_with_masks(
                    t1[1], t2[0], p1[1], p2[0], tm1[1], tm2[0], pm1[1], pm2[0]
                )
                if sw_sur >= 0.85:
                    sw_first = self._token_sim_with_masks(
                        t1[0], t2[1], p1[0], p2[1], tm1[0], tm2[1], pm1[0], pm2[1]
                    )
                    sw_total = min(0.95, 0.65 * sw_first + 0.35 * sw_sur)
                    if sw_total > total:
                        g2, s2 = t2[1], t2[0]
                        pg2, ps2 = p2[1], p2[0]
                        first_sim, sur_sim = sw_first, sw_sur
                        total = sw_total

        dl_g = (
            damerau_levenshtein(g1, g2)
            if abs(len(g1) - len(g2)) <= 1
            else 2
        )
        transposition_match = (
            dl_g == 1 and sorted(g1) == sorted(g2) and len(g1) >= 4
        )
        first_ok = (
            first_sim >= 0.88
            or (dl_g == 1 and min(len(g1), len(g2)) >= 5)
            or transposition_match
        )
        first_letters_match = pg1[0] == pg2[0]

        score = 0.90 if marker_match else total
        tier_b_match = marker_match or (
            sur_sim >= 0.85
            and middle_ok
            and first_ok
            and (score >= 0.85 or transposition_match)
        )
        return NameComparison(
            score=round(score, 6),
            marker_match=marker_match,
            sur_sim=sur_sim,
            middle_ok=middle_ok,
            first_ok=first_ok,
            transposition_match=transposition_match,
            tier_b_match=tier_b_match,
            first_letters_match=first_letters_match,
        )

    def _fast_name_score(self, n1: NormalizedName, n2: NormalizedName) -> float:
        """Compute Step 4C ``total`` score fast for non-exact full/initial pairs."""
        t1, t2 = n1.tokens, n2.tokens
        lt1, lt2 = len(t1), len(t2)
        if lt1 == 1 or lt2 == 1:
            return 1.0 if t1 == t2 else 0.0
        if t1 == t2:
            return 1.0
        if n1.initial_only or n2.initial_only:
            return self.compare_names(n1, n2).score

        if (lt1 == 2 and lt2 == 3) or (lt1 == 3 and lt2 == 2):
            short_t = t1 if lt1 == 2 else t2
            if short_t[1] in GENERIC_MARKERS:
                return self.compare_names(n1, n2).score

        p1, p2 = n1.phonetic_tokens, n2.phonetic_tokens
        tm1, tm2 = n1.token_masks, n2.token_masks
        pm1, pm2 = n1.phon_masks, n2.phon_masks

        first_sim = self._token_sim_with_masks(
            t1[0], t2[0], p1[0], p2[0], tm1[0], tm2[0], pm1[0], pm2[0]
        )
        sur_sim = self._token_sim_with_masks(
            t1[-1], t2[-1], p1[-1], p2[-1], tm1[-1], tm2[-1], pm1[-1], pm2[-1]
        )
        total = 0.65 * first_sim + 0.35 * sur_sim

        if lt1 == 2 and lt2 == 2 and total < 0.95:
            if (
                self._token_sim_ub(
                    t1[1], t2[0], p1[1], p2[0], tm1[1], tm2[0], pm1[1], pm2[0]
                )
                >= 0.85
            ):
                sw_sur = self._token_sim_with_masks(
                    t1[1], t2[0], p1[1], p2[0], tm1[1], tm2[0], pm1[1], pm2[0]
                )
                if sw_sur >= 0.85:
                    sw_first = self._token_sim_with_masks(
                        t1[0], t2[1], p1[0], p2[1], tm1[0], tm2[1], pm1[0], pm2[1]
                    )
                    sw_total = min(0.95, 0.65 * sw_first + 0.35 * sw_sur)
                    if sw_total > total:
                        total = sw_total
        return round(total, 6)

    def _compute_max_name_sim(
        self,
        norm_name: NormalizedName,
        dob: date | None,
    ) -> float:
        if not norm_name.tokens or dob is None:
            return 0.0
        best = 0.0
        prior_map = self._prior_by_dob
        d_prev = dob - _ONE_DAY
        d_next = dob + _ONE_DAY
        if dob.day <= 12 and dob.day != dob.month:
            cand_dobs: tuple[date, ...] = (
                dob,
                d_prev,
                d_next,
                date(dob.year, dob.day, dob.month),
            )
        else:
            cand_dobs = (dob, d_prev, d_next)

        t1 = norm_name.tokens
        p1 = norm_name.phonetic_tokens
        tm1 = norm_name.token_masks
        pm1 = norm_name.phon_masks
        lt1 = len(t1)
        is_init1 = norm_name.initial_only
        ub_fn = self._token_sim_ub

        for cand_dob in cand_dobs:
            entry = prior_map.get(cand_dob)
            if entry is None:
                continue
            priors = (entry,) if type(entry) is NormalizedName else entry
            for prior in priors:
                t2 = prior.tokens
                if t1 == t2:
                    return 1.0
                if lt1 == 1 or len(t2) == 1:
                    continue
                if best > 0.0 and not is_init1 and not prior.initial_only:
                    if not (
                        (lt1 == 2 and len(t2) == 3 and t1[1] in GENERIC_MARKERS)
                        or (lt1 == 3 and len(t2) == 2 and t2[1] in GENERIC_MARKERS)
                    ):
                        p2 = prior.phonetic_tokens
                        tm2 = prior.token_masks
                        pm2 = prior.phon_masks
                        ub_straight = 0.65 * ub_fn(
                            t1[0], t2[0], p1[0], p2[0], tm1[0], tm2[0], pm1[0], pm2[0]
                        ) + 0.35 * ub_fn(
                            t1[-1],
                            t2[-1],
                            p1[-1],
                            p2[-1],
                            tm1[-1],
                            tm2[-1],
                            pm1[-1],
                            pm2[-1],
                        )
                        if ub_straight <= best:
                            if not (
                                lt1 == 2
                                and len(t2) == 2
                                and best < 0.95
                                and ub_fn(
                                    t1[1],
                                    t2[0],
                                    p1[1],
                                    p2[0],
                                    tm1[1],
                                    tm2[0],
                                    pm1[1],
                                    pm2[0],
                                )
                                >= 0.85
                                and min(
                                    0.95,
                                    0.65
                                    * ub_fn(
                                        t1[0],
                                        t2[1],
                                        p1[0],
                                        p2[1],
                                        tm1[0],
                                        tm2[1],
                                        pm1[0],
                                        pm2[1],
                                    )
                                    + 0.35
                                    * ub_fn(
                                        t1[1],
                                        t2[0],
                                        p1[1],
                                        p2[0],
                                        tm1[1],
                                        tm2[0],
                                        pm1[1],
                                        pm2[0],
                                    ),
                                )
                                > best
                            ):
                                continue
                score = self._fast_name_score(norm_name, prior)
                if score > best:
                    best = score
                    if best >= 1.0:
                        return 1.0
        return round(best, 6)

    def _anchored_candidates(
        self,
        res_device_id: str,
        res_sim_id: str,
        res_account_id: str,
    ) -> list[int]:
        by_anchor = self._clusters_by_anchor
        e_dev = by_anchor.get(res_device_id) if res_device_id else None
        e_sim = by_anchor.get(res_sim_id) if res_sim_id else None
        e_acct = by_anchor.get(res_account_id) if res_account_id else None
        if e_dev is None and e_sim is None and e_acct is None:
            return []
        ordered: list[int] = []
        seen: set[int] = set()
        for entry in (e_dev, e_sim, e_acct):
            if entry is None:
                continue
            if type(entry) is int:
                if entry not in seen:
                    seen.add(entry)
                    ordered.append(entry)
            else:
                for cid in entry:
                    if cid not in seen:
                        seen.add(cid)
                        ordered.append(cid)
        return ordered

    def _add_anchor_ref(self, anchor: str, cid: int) -> None:
        if not anchor:
            return
        by_anchor = self._clusters_by_anchor
        existing = by_anchor.get(anchor)
        if existing is None:
            by_anchor[anchor] = cid
        elif type(existing) is int:
            if existing != cid:
                by_anchor[anchor] = [existing, cid]
        elif cid not in existing:
            existing.append(cid)

    def _resolve_person(
        self,
        norm_name: NormalizedName,
        dob: date | None,
        res_device_id: str,
        res_sim_id: str,
        res_account_id: str,
    ) -> str:
        if not norm_name.tokens:
            return ""

        matched_cid: int | None = None

        if not norm_name.initial_only:
            # Tier A (Anchor-Free): exact full-name token sequence + exact non-default DOB.
            if dob is not None and not is_default_dob(dob):
                matched_cid = self._tier_a_index.get((norm_name.tokens, dob))

            # Tier B (Anchored): shared device, SIM, or account + loose DOB + name gate.
            if matched_cid is None and dob is not None:
                candidates = self._anchored_candidates(
                    res_device_id, res_sim_id, res_account_id
                )
                if candidates:
                    best_key: tuple[float, int] | None = None
                    for cid in candidates:
                        cluster = self._clusters[cid]
                        shares_account = cluster.shares_account(res_account_id)
                        if cluster.full_name0 is not None:
                            for c_name, c_dob in cluster.full_pairs():
                                if not loose_dob_match(dob, c_dob):
                                    continue
                                comp = self.compare_names(norm_name, c_name)
                                if not comp.tier_b_match:
                                    continue
                                if not comp.first_letters_match and not shares_account:
                                    continue
                                cand_key = (comp.score, -cid)
                                if best_key is None or cand_key > best_key:
                                    best_key = cand_key
                        elif shares_account and cluster.initial_names is not None:
                            for c_name, c_dob in cluster.initial_names:
                                if not loose_dob_match(dob, c_dob):
                                    continue
                                comp = self.compare_names(norm_name, c_name)
                                if comp.score >= 0.88:
                                    cand_key = (comp.score, -cid)
                                    if best_key is None or cand_key > best_key:
                                        best_key = cand_key

                    if best_key is not None:
                        matched_cid = -best_key[1]
        else:
            # Initial-Only Gate: strong anchor + exact uniqueness (len == 1) + loose DOB + score >= 0.88.
            if dob is not None:
                candidates = self._anchored_candidates(
                    res_device_id, res_sim_id, res_account_id
                )
                if candidates:
                    passing_cids: list[int] = []
                    for cid in candidates:
                        cluster = self._clusters[cid]
                        pool = (
                            cluster.full_pairs()
                            if cluster.full_name0 is not None
                            else (cluster.initial_names or ())
                        )
                        for c_name, c_dob in pool:
                            if not loose_dob_match(dob, c_dob):
                                continue
                            if self.compare_names(norm_name, c_name).score >= 0.88:
                                passing_cids.append(cid)
                                break
                    if len(passing_cids) == 1:
                        matched_cid = passing_cids[0]

        if matched_cid is None:
            cid = len(self._clusters)
            pid = f"per:P{cid + 1:05d}"
            if norm_name.initial_only:
                cluster = _PersonCluster(
                    cluster_id=cid,
                    person_id=pid,
                    initial_names=[(norm_name, dob)],
                    acct0=res_account_id,
                )
            else:
                cluster = _PersonCluster(
                    cluster_id=cid,
                    person_id=pid,
                    full_name0=norm_name,
                    dob0=dob,
                    acct0=res_account_id,
                )
                if dob is not None and not is_default_dob(dob):
                    self._tier_a_index.setdefault((norm_name.tokens, dob), cid)
            self._clusters.append(cluster)
        else:
            cluster = self._clusters[matched_cid]
            cid = cluster.cluster_id
            cluster.add_account(res_account_id)
            if norm_name.initial_only:
                cluster.add_initial_name(norm_name, dob)
            else:
                cluster.add_full_name(norm_name, dob)
                if dob is not None and not is_default_dob(dob):
                    self._tier_a_index.setdefault((norm_name.tokens, dob), cid)

        self._add_anchor_ref(res_device_id, cid)
        self._add_anchor_ref(res_sim_id, cid)
        self._add_anchor_ref(res_account_id, cid)
        return cluster.person_id

    @staticmethod
    def _advance_velocity_pair(
        store: dict[str, datetime | deque[datetime]],
        key: str,
        ts: datetime,
    ) -> tuple[int, int]:
        if not key:
            return 0, 0
        entry = store.get(key)
        if entry is None:
            store[key] = ts
            return 0, 0
        if type(entry) is datetime:
            diff = ts - entry
            if diff > _WINDOW_60M:
                store[key] = ts
                return 0, 0
            store[key] = deque((entry, ts))
            return (1 if diff <= _WINDOW_15M else 0), 1

        while entry and (ts - entry[0]) > _WINDOW_60M:
            entry.popleft()
        c60 = len(entry)
        c15 = 0
        for prev in reversed(entry):
            if (ts - prev) > _WINDOW_15M:
                break
            c15 += 1
        entry.append(ts)
        return c15, c60

    def _evaluate_prepared_row(
        self,
        row: dict[str, Any],
        ts: datetime,
    ) -> dict[str, Any]:
        payout_hash = row["payout_account_hash"]
        ifsc = row["ifsc"]
        device_id = row["device_id"]
        sim_hash = row["sim_hash"]
        pin_code = row["pin_code"]
        raw_ch = row["channel"]
        channel = raw_ch.lower() if raw_ch else ""

        # Rule 1 — Account & Branch.
        res_account_id = f"acct:{payout_hash.lower()}" if payout_hash else ""
        res_branch_id = ifsc.upper() if len(ifsc) == 11 else ""

        # Rule 2 — Device.
        res_device_id = f"dev:{device_id.lower()}" if device_id else ""

        # Rule 4A & 4B — Normalize name and parse DOB before SIM & Person resolution.
        norm_name = self._get_normalized_name(row["name"])
        dob, dob_str = self._get_parsed_dob(row["dob"])

        # Rule 3 — SIM with 90-day reassignment split.
        if not sim_hash:
            res_sim_id = ""
        else:
            sim_key = sim_hash.lower()
            identity = (
                (norm_name.tokens, dob_str)
                if norm_name.tokens and dob_str
                else None
            )
            sim_state = self._sim_states.get(sim_key)
            if sim_state is None:
                sim_state = _SimState(
                    session_idx=0,
                    last_ts=ts,
                    dev0=res_device_id,
                    acct0=res_account_id,
                    id0=identity,
                )
                self._sim_states[sim_key] = sim_state
                res_sim_id = f"sim:{sim_key}_s0"
            else:
                if ts - sim_state.last_ts > _SIM_REASSIGN_WINDOW:
                    if not sim_state.shares_any(
                        res_device_id, res_account_id, identity
                    ):
                        sim_state.session_idx += 1
                        sim_state.clear_anchors()
                sim_state.last_ts = ts
                sim_state.add_anchors(res_device_id, res_account_id, identity)
                res_sim_id = f"sim:{sim_key}_s{sim_state.session_idx}"

        # Rule 4C & 4D — Max prior loose-DOB name similarity and Two-Tier Person Merge.
        er_max_name_sim = self._compute_max_name_sim(norm_name, dob)
        res_person_id = self._resolve_person(
            norm_name=norm_name,
            dob=dob,
            res_device_id=res_device_id,
            res_sim_id=res_sim_id,
            res_account_id=res_account_id,
        )

        # Update prior DOB index strictly after evaluating row i.
        if norm_name.tokens and dob is not None:
            prior_entry = self._prior_by_dob.get(dob)
            if prior_entry is None:
                self._prior_by_dob[dob] = norm_name
            elif type(prior_entry) is NormalizedName:
                self._prior_by_dob[dob] = [prior_entry, norm_name]
            else:
                prior_entry.append(norm_name)

        # Rule 5 — Bounded soft sessions and strictly prior sliding-window velocity.
        if not pin_code or not res_branch_id or not channel:
            res_session_id = ""
        else:
            skey = (pin_code, res_branch_id, channel)
            sstate = self._soft_sessions.get(skey)
            if sstate is None:
                self._soft_sessions[skey] = _SoftSessionState(
                    session_idx=0, start_ts=ts, prev_ts=ts
                )
                res_session_id = (
                    f"sess:{pin_code}:{res_branch_id}:{channel}_s0"
                )
            else:
                if (ts - sstate.prev_ts) <= _SESSION_GAP_WINDOW and (
                    ts - sstate.start_ts
                ) <= _SESSION_ELAPSED_WINDOW:
                    sstate.prev_ts = ts
                else:
                    sstate.session_idx += 1
                    sstate.start_ts = ts
                    sstate.prev_ts = ts
                res_session_id = f"sess:{pin_code}:{res_branch_id}:{channel}_s{sstate.session_idx}"

        er_branch_15m_count, er_branch_60m_count = self._advance_velocity_pair(
            self._branch_events, res_branch_id, ts
        )
        er_pin_15m_count, er_pin_60m_count = self._advance_velocity_pair(
            self._pin_events, pin_code, ts
        )

        row["res_account_id"] = res_account_id
        row["res_device_id"] = res_device_id
        row["res_sim_id"] = res_sim_id
        row["res_person_id"] = res_person_id
        row["res_branch_id"] = res_branch_id
        row["res_session_id"] = res_session_id
        row["er_max_name_sim"] = er_max_name_sim
        row["er_branch_15m_count"] = er_branch_15m_count
        row["er_branch_60m_count"] = er_branch_60m_count
        row["er_pin_15m_count"] = er_pin_15m_count
        row["er_pin_60m_count"] = er_pin_60m_count
        return row

    def resolve_applications(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        preserve_order: bool = False,
    ) -> list[dict[str, Any]]:
        """Sort rows by ``(ts, application_id)``, evaluate causally, and return enriched rows."""
        self.reset()
        nulls = NULL_STRINGS
        fromisoformat = datetime.fromisoformat
        utc = timezone.utc

        def _clean(val: Any) -> str:
            if val is None:
                return ""
            s = val if type(val) is str else str(val)
            s = s.strip()
            return "" if (not s or (len(s) <= 4 and s.lower() in nulls)) else s

        prepared: list[tuple[datetime, str, int, dict[str, Any]]] = []
        for idx, raw in enumerate(rows):
            rget = raw.get
            app_id = _clean(rget("application_id", ""))
            ts_str = _clean(rget("ts", ""))
            if not ts_str:
                raise ValueError("Missing required timestamp 'ts'")
            ts = fromisoformat(ts_str)
            if ts.tzinfo is not None:
                ts = ts.astimezone(utc).replace(tzinfo=None)

            raw_amt = rget("amount", "")
            if (
                isinstance(raw_amt, (int, float))
                and not isinstance(raw_amt, bool)
            ):
                amt: Any = raw_amt
            else:
                amt = _clean(raw_amt)

            row: dict[str, Any] = {
                "application_id": app_id,
                "ts": ts_str,
                "name": _clean(rget("name", "")),
                "dob": _clean(rget("dob", "")),
                "pin_code": _clean(rget("pin_code", "")),
                "device_id": _clean(rget("device_id", "")),
                "sim_hash": _clean(rget("sim_hash", "")),
                "payout_account_hash": _clean(rget("payout_account_hash", "")),
                "ifsc": _clean(rget("ifsc", "")),
                "amount": amt,
                "channel": _clean(rget("channel", "")),
            }
            prepared.append((ts, app_id, idx, row))

        prepared.sort(key=lambda item: (item[0], item[1]))

        if preserve_order:
            results: list[dict[str, Any] | None] = [None] * len(prepared)
            for ts, _, orig_idx, row in prepared:
                results[orig_idx] = self._evaluate_prepared_row(row, ts)
            return [r for r in results if r is not None]

        return [
            self._evaluate_prepared_row(row, ts)
            for ts, _, _, row in prepared
        ]


def resolve_applications(
    rows: Iterable[Mapping[str, Any]],
    *,
    preserve_order: bool = False,
) -> list[dict[str, Any]]:
    """Run Spec V3.1 causal entity resolution on application rows."""
    return CausalEntityResolver().resolve_applications(
        rows, preserve_order=preserve_order
    )
