"""Keyed random streams.

Every keyed stream is derived from a key rather than from a
running counter or a list position, so adding a calibration size, a model, or
a repeat never shifts the draws of anything else. A key is a tuple of
non-negative integers and strings; strings are mapped to integers with CRC-32,
which is stable across Python sessions and platforms (unlike ``hash``).

The primary pipeline seeds its streams with plain integers. The calibration
repeats, the repeated runs and the matched controls use these keyed streams.
"""

from __future__ import annotations

import zlib

import numpy as np

KeyPart = int | str


def _entropy(key: tuple[KeyPart, ...]) -> list[int]:
    words = []
    for part in key:
        if isinstance(part, str):
            words.append(zlib.crc32(part.encode("utf-8")))
        elif isinstance(part, (int, np.integer)) and not isinstance(part, bool):
            if part < 0:
                raise ValueError(f"seed key parts must be non-negative, got {part}")
            words.append(int(part))
        else:
            raise TypeError(f"seed key parts must be int or str, got {type(part).__name__}")
    if not words:
        raise ValueError("a seed key needs at least one part")
    return words


def keyed_seed(*key: KeyPart) -> int:
    """Return a 63-bit integer seed determined only by ``key``."""
    state = np.random.SeedSequence(_entropy(key)).generate_state(1, np.uint64)[0]
    return int(state >> np.uint64(1))


def keyed_rng(*key: KeyPart) -> np.random.Generator:
    """Return a generator whose stream is determined only by ``key``."""
    return np.random.default_rng(keyed_seed(*key))
