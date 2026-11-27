"""Turn a guide and its features into the matrix a predictor sees.

The encoders are kept separate so the comparison the project asks for is a change
of encoder rather than a change of model. ``onehot`` is position specific, which
is what carries the known positional preferences such as a U at position 1 and an
A at position 19. ``kmer`` adds position independent composition. ``biophysics``
adds the M2 values, and is the only block that knows anything about the target
context.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from sira.schemas import FeatureVector

BASES = "ACGU"
BASE_INDEX = {b: i for i, b in enumerate(BASES)}


def onehot_names(length: int) -> list[str]:
    return [f"pos{p + 1}_{b}" for p in range(length) for b in BASES]


def onehot(guides: list[str], length: int | None = None) -> tuple[np.ndarray, list[str]]:
    """One column per position and base."""
    length = length or max(len(g) for g in guides)
    x = np.zeros((len(guides), length * len(BASES)), dtype=np.float64)
    for row, guide in enumerate(guides):
        for p, base in enumerate(guide[:length]):
            idx = BASE_INDEX.get(base)
            if idx is not None:
                x[row, p * len(BASES) + idx] = 1.0
    return x, onehot_names(length)


def kmer_names(k: int) -> list[str]:
    return ["".join(t) for t in product(BASES, repeat=k)]


def kmer(guides: list[str], k: int = 2) -> tuple[np.ndarray, list[str]]:
    """Frequency of every k-mer in the guide, independent of where it occurs."""
    names = kmer_names(k)
    index = {name: i for i, name in enumerate(names)}
    x = np.zeros((len(guides), len(names)), dtype=np.float64)
    for row, guide in enumerate(guides):
        total = max(1, len(guide) - k + 1)
        for p in range(len(guide) - k + 1):
            j = index.get(guide[p : p + k])
            if j is not None:
                x[row, j] += 1.0 / total
    return x, names


def biophysics(
    vectors: list[FeatureVector], names: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """The M2 values as a matrix, with a column only where every candidate has one.

    A feature that is missing for some candidates, which happens when a target
    window was not supplied, is dropped for the whole matrix rather than filled
    with a number the model would read as a measurement.
    """
    dicts = [v.as_dict() for v in vectors]
    if names is None:
        shared = set(dicts[0]) if dicts else set()
        for d in dicts[1:]:
            shared &= set(d)
        names = sorted(shared)
    x = np.array([[d.get(n, 0.0) for n in names] for d in dicts], dtype=np.float64)
    return x, list(names)


def build(
    guides: list[str],
    blocks: tuple[str, ...] = ("onehot",),
    vectors: list[FeatureVector] | None = None,
    biophysics_names: list[str] | None = None,
    guide_length: int = 19,
) -> tuple[np.ndarray, list[str]]:
    """Assemble the requested encoder blocks into one matrix and its column names."""
    parts: list[np.ndarray] = []
    names: list[str] = []
    for block in blocks:
        if block == "onehot":
            x, n = onehot(guides, guide_length)
        elif block == "kmer":
            x, n = kmer(guides, 2)
        elif block == "biophysics":
            if vectors is None:
                raise ValueError("the biophysics block needs feature vectors")
            x, n = biophysics(vectors, biophysics_names)
        else:
            raise ValueError(f"unknown encoder block '{block}'")
        parts.append(x)
        names.extend(f"{block}:{item}" for item in n)
    if not parts:
        raise ValueError("at least one encoder block is required")
    return np.hstack(parts), names
