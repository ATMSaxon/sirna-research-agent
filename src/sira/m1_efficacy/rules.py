"""Published sequence rules for siRNA selection, as an outside reference point.

The learned models in this project are compared against each other and against a
constant predictor, which says whether features help but not whether the whole
family is any good. The two rule sets below were published before any of it and
are fitted to nothing here, so they give a reference that owes nothing to this
data.

Reynolds et al. (2004), Nature Biotechnology 22, 326-330, score a sense strand
against eight criteria and keep the candidates with high totals. Ui-Tei et al.
(2004), Nucleic Acids Research 32, 936-948, use four criteria and treat the first
two as necessary. Both sets are stated on the sense strand, which is the reverse
complement of the guide strand this project stores.

The third Reynolds criterion asks for the absence of internal repeats, judged by
the melting temperature of the hairpin a sequence can form. No folding is done
here, so a repeated four letter word stands in for it, which is the part of the
criterion that a sequence rule can carry on its own.
"""

from __future__ import annotations

from sira.schemas import reverse_complement

RULE_SETS = ("reynolds", "uitei")

AU = frozenset("AU")
GC = frozenset("GC")


def _sense(guide: str) -> str:
    """The sense strand the published rules are written against."""
    return reverse_complement(guide.strip().upper().replace("T", "U"))


def _has_internal_repeat(sequence: str, word: int = 4) -> bool:
    seen: set[str] = set()
    for i in range(len(sequence) - word + 1):
        piece = sequence[i : i + word]
        if piece in seen:
            return True
        seen.add(piece)
    return False


def _longest_gc_run(sequence: str) -> int:
    longest = run = 0
    for letter in sequence:
        run = run + 1 if letter in GC else 0
        longest = max(longest, run)
    return longest


def reynolds_score(guide: str) -> int:
    """Count of the eight Reynolds criteria a candidate satisfies, from 0 to 8."""
    s = _sense(guide)
    if len(s) < 19:
        return 0
    gc = sum(1 for c in s[:19] if c in GC) / 19
    checks = [
        0.30 <= gc <= 0.52,
        sum(1 for c in s[14:19] if c in AU) >= 3,
        not _has_internal_repeat(s[:19]),
        s[18] == "A",
        s[2] == "A",
        s[9] == "U",
        s[18] not in GC,
        s[12] != "G",
    ]
    return sum(1 for ok in checks if ok)


def uitei_score(guide: str) -> int:
    """Count of the four Ui-Tei criteria a candidate satisfies, from 0 to 4."""
    s = _sense(guide)
    if len(s) < 19:
        return 0
    checks = [
        s[18] in AU,
        s[0] in GC,
        sum(1 for c in s[12:19] if c in AU) >= 4,
        _longest_gc_run(s[:19]) <= 9,
    ]
    return sum(1 for ok in checks if ok)


def score(rule_set: str, guide: str) -> float:
    if rule_set == "reynolds":
        return float(reynolds_score(guide))
    if rule_set == "uitei":
        return float(uitei_score(guide))
    raise ValueError(f"unknown rule set '{rule_set}'")
